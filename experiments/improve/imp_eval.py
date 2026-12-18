"""Evaluate baseline and improved models, each with and without training-free post-processing.

Models: vanilla TruFor, dino_s0 (D1 adapter, from the explainability results folder), and every imp_*.pt in OUT.
Post-processing (thresholds/gates chosen on the clean SD1.5 VAL split only, never on test):
  raw    p > 0.5
  cal    p > t*            (t* maximises pooled F1 on val)
  gate   cal + image gate (top-1% mean prob < tau* -> empty map; tau* maximises val balanced accuracy)
         + remove connected components smaller than 0.2% of the image
  confw  same as gate but on p * TruFor-confidence (own t*, tau*)
Conditions: clean and JPEG-75. Sample: --n fakes + --n reals per test set (same sample as the robustness sweep).
Rows -> OUT/imp_rows.jsonl (resumable). Tables -> OUT/IMPROVE_TABLES.md.
"""
import os, io, glob, json, argparse, numpy as np, pandas as pd, torch
from PIL import Image
from scipy import ndimage
from sklearn.metrics import roc_auc_score
from imp_common import *

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=150); ap.add_argument('--sets', default='test_in,test_sdxl,test_lama,test_coco')
ap.add_argument('--xai_out', default=os.environ.get('XAI_OUT', ''), help='folder holding adapter_dino_s0.pt')
args = ap.parse_args()
RF = os.path.join(OUT, 'imp_rows.jsonl'); CAL = os.path.join(OUT, 'imp_calibration.json'); CONDS = ['clean', 'jpeg75']; PPS = ['raw', 'cal', 'gate', 'confw']
GEN = os.environ['GEN_DIR']; g = pd.read_csv(os.path.join(GEN, 'manifest.csv')); g = g[g.qc_ok.astype(bool)]
rows = []
for _, r in g[g.split.str.startswith('test') | (g.split == 'val')].iterrows():
    rows.append(dict(set=r['split'], label=1, image=os.path.join(GEN, 'fake', r['gen'], f"{r['id']}.png"), mask=os.path.join(GEN, 'mask', f"{r['id']}.png")))
    rows.append(dict(set=r['split'], label=0, image=os.path.join(GEN, 'real', f"{r['id']}.png"), mask=''))
for _, r in manifest().iterrows(): rows.append(dict(set='test_coco', label=int(r['label']), image=r['image'], mask=r['mask']))
A = pd.DataFrame(rows)
VAL = A[A.set == 'val'].reset_index(drop=True)
S = A[A.set.isin(args.sets.split(','))]
S = pd.concat([d.sample(n=min(args.n, len(d)), random_state=0) for _, d in S.groupby(['set', 'label'])]).reset_index(drop=True)
S['k'] = S.groupby(['set', 'label']).cumcount(); print(S.groupby(['set', 'label']).size())

# ---------- models ----------
trufor, _ = load_trufor(); models = {'vanilla': Model(trufor)}
ck0 = os.path.join(args.xai_out, 'adapter_dino_s0.pt')
if os.path.isfile(ck0):
    fu = Fusion('dino', trufor.decode_head).to(DEVICE); fu.load_state_dict(torch.load(ck0, map_location=DEVICE), strict=False); fu.eval()
    models['dino_s0'] = Model(trufor, 'dino', fu, load_dino())
for ck in sorted(glob.glob(os.path.join(OUT, 'imp_*.pt'))):
    if ck.endswith('_last.pt'): continue
    st = torch.load(ck, map_location='cpu'); d = DinoStream(st['arch'], st['lora_r']).to(DEVICE); d.load_state_dict(st['lora'], strict=False); d.eval()
    f = FusionW(d.dim, trufor.decode_head).to(DEVICE); f.load_state_dict(st['fusion'], strict=False); f.eval()
    models[os.path.basename(ck)[4:-3]] = Net(trufor, d, f)
print('models', list(models))


def jpeg(path, q=75):
    b = io.BytesIO(); Image.open(path).convert('RGB').save(b, 'JPEG', quality=q); b.seek(0); return to_t(Image.open(b).convert('RGB'))


def infer(M, x):
    p = M.prob(x)[0].float(); c = M.conf(x)[0].float()  # fp32, comparable with all earlier results
    return p.cpu().numpy(), c.cpu().numpy()


def img_score(p): q = p.ravel(); k = max(int(0.01 * q.size), 1); return float(np.partition(q, -k)[-k:].mean())


def cc_filter(b, frac=0.002):
    lab, n = ndimage.label(b)
    if n == 0: return b
    sz = ndimage.sum(b, lab, range(1, n + 1)); keep = np.zeros(n + 1, bool); keep[1:] = sz >= frac * b.size
    return keep[lab]


# ---------- calibration on clean val ----------
cal = json.load(open(CAL)) if os.path.isfile(CAL) else {}
TH = np.round(np.arange(0.05, 0.96, 0.05), 2)
for name, M in models.items():
    if name in cal: continue
    stats = {k: dict(tp=np.zeros(len(TH)), fp=np.zeros(len(TH)), fn=np.zeros(len(TH))) for k in ['p', 'pc']}; sc = {'p': [], 'pc': []}; lab = []
    for _, r in VAL.iterrows():
        p, c = infer(M, load_rgb(r['image']).to(DEVICE)); gt = load_mask(r['mask'] if r['label'] == 1 else '', p.shape)
        for key, m in [('p', p), ('pc', p * c)]:
            m4 = m[::4, ::4]; g4 = gt[::4, ::4]
            for i, t in enumerate(TH):
                b = m4 > t; stats[key]['tp'][i] += (b & g4).sum(); stats[key]['fp'][i] += (b & ~g4).sum(); stats[key]['fn'][i] += (~b & g4).sum()
            sc[key].append(img_score(m))
        lab.append(int(r['label']))
    cal[name] = {}; lab = np.array(lab)
    for key in ['p', 'pc']:
        s = stats[key]; f1 = 2 * s['tp'] / np.maximum(2 * s['tp'] + s['fp'] + s['fn'], 1); t = float(TH[int(np.argmax(f1))])
        v = np.array(sc[key]); cands = np.unique(v); ba = [((v[lab == 1] >= c).mean() + (v[lab == 0] < c).mean()) / 2 for c in cands]
        cal[name][key] = dict(t=t, val_f1=float(f1.max()), tau=float(cands[int(np.argmax(ba))]), val_bacc=float(max(ba)))
    json.dump(cal, open(CAL, 'w'), indent=1); print('calibrated', name, cal[name], flush=True)

# ---------- test ----------
done = set()
if os.path.isfile(RF): d0 = pd.read_json(RF, lines=True); done = set(zip(d0.set, d0.label, d0.k, d0.model, d0.cond))
fh = open(RF, 'a')
for i, r in S.iterrows():
    for c in CONDS:
        todo = [m for m in models if (r['set'], r['label'], r['k'], m, c) not in done]
        if not todo: continue
        x = (load_rgb(r['image']) if c == 'clean' else jpeg(r['image'])).to(DEVICE)
        for name in todo:
            p, conf = infer(models[name], x); gt = load_mask(r['mask'] if r['label'] == 1 else '', p.shape); C_ = cal[name]
            maps = dict(raw=p > 0.5, cal=p > C_['p']['t'])
            s_p, s_pc = img_score(p), img_score(p * conf)
            maps['gate'] = cc_filter(maps['cal']) if s_p >= C_['p']['tau'] else np.zeros_like(gt)
            maps['confw'] = cc_filter((p * conf) > C_['pc']['t']) if s_pc >= C_['pc']['tau'] else np.zeros_like(gt)
            row = dict(set=r['set'], label=int(r['label']), k=int(r['k']), model=name, cond=c, score=s_p, score_c=s_pc)
            for pp, b in maps.items():
                if r['label'] == 1:
                    tp = (b & gt).sum(); fp = (b & ~gt).sum(); fn = (~b & gt).sum()
                    row[f'{pp}_iou'] = float(tp / max(tp + fp + fn, 1)); row[f'{pp}_f1'] = float(2 * tp / max(2 * tp + fp + fn, 1))
                else:
                    row[f'{pp}_fp'] = float(b.mean())
            fh.write(pd.Series(row).to_json() + '\n')
    fh.flush()
    if i % 50 == 0: print(i, '/', len(S), flush=True)
fh.close()

# ---------- tables ----------
D = pd.read_json(RF, lines=True).drop_duplicates(['set', 'label', 'k', 'model', 'cond'], keep='last')
md = ['# Improvement results\n', 'Fakes: mean IoU (F1). Reals: mean false-alarm area. Image AUC from the top-1% score. Thresholds from clean SD1.5 val only.\n']
for c in CONDS:
    for s in sorted(D.set.unique()):
        md += [f'\n## {s} / {c}\n', '| model | ' + ' | '.join(f'{pp} IoU (F1)' for pp in PPS) + ' | ' + ' | '.join(f'{pp} FP' for pp in PPS) + ' | img AUC |', '|---' * (2 * len(PPS) + 2) + '|']
        for m in models:
            d = D[(D.set == s) & (D.model == m) & (D.cond == c)]; f = d[d.label == 1]; rl = d[d.label == 0]
            if f.empty: continue
            auc = roc_auc_score(d.label, d.score) if d.label.nunique() == 2 else np.nan
            md.append(f'| {m} | ' + ' | '.join(f"{f[pp + '_iou'].mean():.3f} ({f[pp + '_f1'].mean():.3f})" for pp in PPS) + ' | '
                      + ' | '.join(f"{rl[pp + '_fp'].mean():.4f}" for pp in PPS) + f' | {auc:.3f} |')
md += ['\n## Calibration (val)\n', '```', json.dumps(cal, indent=1), '```']
open(os.path.join(OUT, 'IMPROVE_TABLES.md'), 'w', encoding='utf-8').write('\n'.join(md)); print('\n'.join(md))
