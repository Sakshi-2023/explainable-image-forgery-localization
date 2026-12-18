"""Robustness sweep: localization of vanilla TruFor and the dino adapter(s) under common post-processing.

Conditions: clean, JPEG 90/75/50, resize x0.5 (down then back up), Gaussian blur sigma 1.
Per set: up to --n fakes and --n reals (fixed sample). Metrics per image: IoU@0.5, F1 (positive class), TruFor-paper F1
(best / 0.5) on fakes; false-alarm area on reals. Rows -> OUT/robust_rows.jsonl (resumable);
summary -> OUT/ROBUST_TABLES.md.
"""
import os, io, argparse, numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image, ImageFilter
from xai_common import *

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=150); ap.add_argument('--seeds', default='0,1')
ap.add_argument('--sets', default='test_in,test_sdxl,test_lama,test_coco')
args = ap.parse_args()
RF = os.path.join(OUT, 'robust_rows.jsonl')
COND = ['clean', 'jpeg90', 'jpeg75', 'jpeg50', 'resize0.5', 'blur1']

rows = []; GEN = os.environ.get('GEN_DIR', '')
if GEN:
    g = pd.read_csv(os.path.join(GEN, 'manifest.csv')); g = g[g.qc_ok.astype(bool)]
    for _, r in g[g.split.str.startswith('test')].iterrows():
        rows.append(dict(set=r['split'], label=1, image=os.path.join(GEN, 'fake', r['gen'], f"{r['id']}.png"), mask=os.path.join(GEN, 'mask', f"{r['id']}.png")))
        rows.append(dict(set=r['split'], label=0, image=os.path.join(GEN, 'real', f"{r['id']}.png"), mask=''))
for _, r in manifest().iterrows(): rows.append(dict(set='test_coco', label=int(r['label']), image=r['image'], mask=r['mask']))
S = pd.DataFrame(rows); S = S[S.set.isin(args.sets.split(','))]
S = pd.concat([d.sample(n=min(args.n, len(d)), random_state=0) for _, d in S.groupby(['set', 'label'])]).reset_index(drop=True)
S['k'] = S.groupby(['set', 'label']).cumcount(); print(S.groupby(['set', 'label']).size())

trufor, _ = load_trufor(); models = {'vanilla': Model(trufor)}; dino = None
for sd in [int(x) for x in args.seeds.split(',') if x != '']:
    ck = os.path.join(OUT, f'adapter_dino_s{sd}.pt')
    if not os.path.isfile(ck): print('missing', ck); continue
    dino = dino or load_dino()
    fu = Fusion('dino', trufor.decode_head).to(DEVICE); fu.load_state_dict(torch.load(ck, map_location=DEVICE), strict=False); fu.eval()
    models[f'dino_s{sd}'] = Model(trufor, 'dino', fu, dino)
print('models', list(models))

done = set()
if os.path.isfile(RF):
    d0 = pd.read_json(RF, lines=True); done = set(zip(d0.set, d0.label, d0.k, d0.model, d0.cond))


def perturb(path, c):
    im = Image.open(path).convert('RGB')
    if c.startswith('jpeg'):
        b = io.BytesIO(); im.save(b, 'JPEG', quality=int(c[4:])); b.seek(0); im = Image.open(b).convert('RGB')
    elif c.startswith('resize'):
        w, h = im.size; s = float(c[6:]); im = im.resize((round(w * s), round(h * s)), Image.BICUBIC).resize((w, h), Image.BICUBIC)
    elif c == 'blur1':
        im = im.filter(ImageFilter.GaussianBlur(1))
    return torch.tensor(np.array(im).transpose(2, 0, 1), dtype=torch.float)[None].to(DEVICE) / 256.0


fh = open(RF, 'a')
for i, r in S.iterrows():
    gt = load_mask(r['mask'] if r['label'] == 1 else '', Image.open(r['image']).size[::-1])
    for c in COND:
        todo = [m for m in models if (r['set'], r['label'], r['k'], m, c) not in done]
        if not todo: continue
        x = perturb(r['image'], c)
        for m in todo:
            p = models[m].prob(x)[0].float().cpu().numpy(); row = dict(set=r['set'], label=int(r['label']), k=int(r['k']), model=m, cond=c)
            if r['label'] == 1:
                fb, f5 = trufor_f1(p, gt); pm = pos_metrics(p, gt); row.update(iou=pm['iou'], f1_pos=pm['f1_pos'], f1_best=fb, f1_fixed=f5, gt_frac=float(gt.mean()))
            else:
                row.update(fp_area=float((p > 0.5).mean()), score_max=float(p.max()))
            fh.write(pd.Series(row).to_json() + '\n')
    fh.flush()
    if i % 50 == 0: print(i, '/', len(S), flush=True)
fh.close()

D = pd.read_json(RF, lines=True).drop_duplicates(['set', 'label', 'k', 'model', 'cond'], keep='last')
md = ['# Robustness sweep\n', 'Fakes: mean IoU@0.5 (F1 best-threshold in brackets). Reals: mean false-alarm area. Fixed sample per set.\n']
for s in sorted(D.set.unique()):
    md += [f'\n## {s}\n', '| model | ' + ' | '.join(COND) + ' |', '|---' * (len(COND) + 1) + '|']
    for m in sorted(D.model.unique()):
        f = D[(D.set == s) & (D.model == m) & (D.label == 1)].groupby('cond'); rl = D[(D.set == s) & (D.model == m) & (D.label == 0)].groupby('cond').fp_area.mean()
        iou = f.iou.mean(); fb = f.f1_best.mean()
        md.append(f'| {m} IoU | ' + ' | '.join(f'{iou.get(c, np.nan):.3f} ({fb.get(c, np.nan):.3f})' for c in COND) + ' |')
        md.append(f'| {m} FP area | ' + ' | '.join(f'{rl.get(c, np.nan):.4f}' for c in COND) + ' |')
open(os.path.join(OUT, 'ROBUST_TABLES.md'), 'w', encoding='utf-8').write('\n'.join(md)); print('\n'.join(md))
