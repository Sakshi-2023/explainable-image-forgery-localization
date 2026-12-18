"""Pending experiments: full robustness sweep + seed/ablation comparison with paired bootstrap.

Models: vanilla TruFor and every imp_{name}.pt in OUT whose name is in --models
(default: lora_b, lora_b_s1 = second seed, lora_b_noaug = no augmentation).
Conditions: clean, jpeg90, jpeg75, jpeg50, resize0.5, blur1 (same as the D1 robustness sweep), raw p > 0.5.
Sample: --n fakes + --n reals per test set, same sampling as imp_eval (random_state 0).
Rows -> OUT/pend_rows.jsonl (resumable). Tables -> OUT/PENDING_TABLES.md.
"""
import os, io, json, argparse, numpy as np, pandas as pd, torch
from PIL import Image, ImageFilter
from sklearn.metrics import roc_auc_score
from imp_common import *

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=150); ap.add_argument('--sets', default='test_in,test_sdxl,test_lama,test_coco')
ap.add_argument('--models', default='lora_b,lora_b_s1,lora_b_noaug'); ap.add_argument('--boot', type=int, default=2000)
ap.add_argument('--report_only', action='store_true')
ap.add_argument('--tag', default='', help='output suffix, e.g. _v2')
ap.add_argument('--conds', default='clean,jpeg90,jpeg75,jpeg50,resize0.5,blur1', help='also: social, vae (whole image through the SD1.5 VAE)')
ap.add_argument('--pairs', default='lora_b:vanilla,lora_b_s1:vanilla,lora_b_s1:lora_b,lora_b:lora_b_noaug', help='bootstrap comparisons a:b')
args = ap.parse_args()
RF = os.path.join(OUT, f'pend_rows{args.tag}.jsonl'); COND = args.conds.split(',')
KEY = ['set', 'label', 'k', 'model', 'cond']


def sample():
    GEN = os.environ['GEN_DIR']; g = pd.read_csv(os.path.join(GEN, 'manifest.csv')); g = g[g.qc_ok.astype(bool)]; rows = []
    for _, r in g[g.split.str.startswith('test')].iterrows():
        rows.append(dict(set=r['split'], label=1, image=os.path.join(GEN, 'fake', r['gen'], f"{r['id']}.png"), mask=os.path.join(GEN, 'mask', f"{r['id']}.png")))
        rows.append(dict(set=r['split'], label=0, image=os.path.join(GEN, 'real', f"{r['id']}.png"), mask=''))
    for _, r in manifest().iterrows(): rows.append(dict(set='test_coco', label=int(r['label']), image=r['image'], mask=r['mask']))
    S = pd.DataFrame(rows); S = S[S.set.isin(args.sets.split(','))]
    S = pd.concat([d.sample(n=min(args.n, len(d)), random_state=0) for _, d in S.groupby(['set', 'label'])]).reset_index(drop=True)
    S['k'] = S.groupby(['set', 'label']).cumcount(); return S


def perturb(path, c):
    im = Image.open(path).convert('RGB')
    if c.startswith('jpeg'):
        b = io.BytesIO(); im.save(b, 'JPEG', quality=int(c[4:])); b.seek(0); im = Image.open(b).convert('RGB')
    elif c.startswith('resize'):
        w, h = im.size; s = float(c[6:]); im = im.resize((round(w * s), round(h * s)), Image.BICUBIC).resize((w, h), Image.BICUBIC)
    elif c == 'blur1':
        im = im.filter(ImageFilter.GaussianBlur(1))
    elif c == 'social':  # downscale 0.75 -> JPEG 75 -> JPEG 85 (GT is resized to the output by load_mask)
        w, h = im.size; im = im.resize((round(w * .75), round(h * .75)), Image.BICUBIC)
        for q in (75, 85): b = io.BytesIO(); im.save(b, 'JPEG', quality=q); b.seek(0); im = Image.open(b).convert('RGB')
    elif c == 'vae': im = vae_rt(im)
    return to_t(im).to(DEVICE)


_vae = None
def vae_rt(im):
    global _vae
    if _vae is None:
        from diffusers import AutoencoderKL
        _vae = AutoencoderKL.from_pretrained('stable-diffusion-v1-5/stable-diffusion-inpainting', subfolder='vae', torch_dtype=torch.float32).to(DEVICE).eval()
    w, h = im.size; W, H = w // 8 * 8, h // 8 * 8; x = torch.tensor(np.asarray(im.crop((0, 0, W, H))).transpose(2, 0, 1).copy(), dtype=torch.float)[None].to(DEVICE) / 127.5 - 1
    with torch.no_grad(): y = _vae.decode(_vae.encode(x).latent_dist.mode()).sample
    out = im.copy(); out.paste(Image.fromarray(((y[0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()), (0, 0)); return out


def img_score(p): q = p.ravel(); k = max(int(0.01 * q.size), 1); return float(np.partition(q, -k)[-k:].mean())


if not args.report_only:
    S = sample(); print(S.groupby(['set', 'label']).size())
    trufor, _ = load_trufor(); models = {'vanilla': Model(trufor)}
    for name in args.models.split(','):
        ck = os.path.join(OUT, f'imp_{name}.pt')
        if not os.path.isfile(ck): print('MISSING (train it first):', ck); continue
        st = torch.load(ck, map_location='cpu'); d = DinoStream(st['arch'], st['lora_r']).to(DEVICE); d.load_state_dict(st['lora'], strict=False); d.eval()
        f = FusionW(d.dim, trufor.decode_head).to(DEVICE); f.load_state_dict(st['fusion'], strict=False); f.eval()
        models[name] = Net(trufor, d, f)
    print('models', list(models))
    done = set()
    if os.path.isfile(RF) and os.path.getsize(RF): d0 = pd.read_json(RF, lines=True); done = set(zip(*[d0[c] for c in KEY]))
    fh = open(RF, 'a')
    for i, r in S.iterrows():
        gt = None
        for c in COND:
            todo = [m for m in models if (r['set'], r['label'], r['k'], m, c) not in done]
            if not todo: continue
            x = perturb(r['image'], c)
            for m in todo:
                with torch.no_grad(): p = models[m].prob(x)[0].float().cpu().numpy()
                if gt is None or gt.shape != p.shape:
                    gt = load_mask(r['mask'] if r['label'] == 1 else '', p.shape)
                    if gt.shape != p.shape: gt = np.array(Image.fromarray(gt.astype(np.uint8) * 255).resize(p.shape[::-1], Image.NEAREST)) > 127
                b = p > 0.5; row = dict(set=r['set'], label=int(r['label']), k=int(r['k']), model=m, cond=c, score=img_score(p))
                if r['label'] == 1:
                    tp = (b & gt).sum(); fp = (b & ~gt).sum(); fn = (~b & gt).sum(); row['iou'] = float(tp / max(tp + fp + fn, 1))
                else:
                    row['fp'] = float(b.mean())
                fh.write(pd.Series(row).to_json() + '\n')
        fh.flush()
        if i % 50 == 0: print(i, '/', len(S), flush=True)
    fh.close()

# ---------- tables ----------
D = pd.read_json(RF, lines=True).drop_duplicates(KEY, keep='last'); M = list(dict.fromkeys(['vanilla'] + args.models.split(',')))
M = [m for m in M if m in set(D.model)]; sets = sorted(D.set.unique()); rng = np.random.default_rng(0)


def boot(a, b):  # paired bootstrap of mean(a - b) over images
    d = np.asarray(a) - np.asarray(b); i = rng.integers(0, len(d), (args.boot, len(d))); bs = d[i].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


md = ['# Pending experiments: robustness, second seed, no-augmentation ablation\n', 'Raw p > 0.5. Fakes: mean IoU. Reals: mean false-alarm area. AUC from the top-1% image score.\n']
for s in sets:
    md += [f'\n## {s}: mean IoU per condition\n', '| model | ' + ' | '.join(COND) + ' | drop clean->jpeg75 |', '|---' * (len(COND) + 2) + '|']
    for m in M:
        f = D[(D.set == s) & (D.model == m) & (D.label == 1)].groupby('cond').iou.mean()
        md.append(f'| {m} | ' + ' | '.join(f'{f.get(c, np.nan):.3f}' for c in COND) + f" | {f.get('clean', np.nan) - f.get('jpeg75', np.nan):.3f} |")
    md += [f'\n## {s}: image AUC / false-alarm area per condition\n', '| model | ' + ' | '.join(COND) + ' |', '|---' * (len(COND) + 1) + '|']
    for m in M:
        cells = []
        for c in COND:
            d = D[(D.set == s) & (D.model == m) & (D.cond == c)]
            auc = roc_auc_score(d.label, d.score) if d.label.nunique() == 2 else np.nan
            cells.append(f"{auc:.3f} / {d[d.label == 0].fp.mean():.4f}")
        md.append(f'| {m} | ' + ' | '.join(cells) + ' |')

md += ['\n## Paired bootstrap, IoU difference [95% CI] (significant if the CI excludes 0)\n', '| comparison | set | cond | diff | CI |', '|---|---|---|---|---|']
pairs = [tuple(x.split(':')) for x in args.pairs.split(',')]
F = D[D.label == 1].pivot_table(index=['set', 'k', 'cond'], columns='model', values='iou')
for a, b in pairs:
    if a not in F or b not in F: continue
    for s in sets:
        for c in COND:
            try: x = F.xs((s, c), level=('set', 'cond'))[[a, b]].dropna()
            except KeyError: continue
            if x.empty: continue
            mu, lo, hi = boot(x[a], x[b]); md.append(f"| {a} - {b} | {s} | {c} | {mu:+.3f} | [{lo:+.3f}, {hi:+.3f}]{' *' if lo > 0 or hi < 0 else ''} |")

G = D[D.label == 0].pivot_table(index=['set', 'k', 'cond'], columns='model', values='fp')
md += ['\n## Paired bootstrap on reals, false-alarm area difference [95% CI] (negative = fewer false alarms)\n', '| comparison | set | cond | diff | CI |', '|---|---|---|---|---|']
for a, b in pairs:
    if a not in G or b not in G: continue
    for s in sets:
        for c in COND:
            try: x = G.xs((s, c), level=('set', 'cond'))[[a, b]].dropna()
            except KeyError: continue
            if x.empty: continue
            mu, lo, hi = boot(x[a], x[b]); md.append(f"| {a} - {b} | {s} | {c} | {mu:+.4f} | [{lo:+.4f}, {hi:+.4f}]{' *' if lo > 0 or hi < 0 else ''} |")

if {'lora_b', 'lora_b_s1'} <= set(M):
    md += ['\n## Seed stability (mean IoU, two seeds)\n', '| set | cond | seed 0 | seed 1 | mean ± half-range |', '|---|---|---|---|---|']
    for s in sets:
        for c in ['clean', 'jpeg75']:
            f = D[(D.set == s) & (D.cond == c) & (D.label == 1)].groupby('model').iou.mean(); a, b = f['lora_b'], f['lora_b_s1']
            md.append(f'| {s} | {c} | {a:.3f} | {b:.3f} | {(a + b) / 2:.3f} ± {abs(a - b) / 2:.3f} |')

for name in M[1:]:
    lg = os.path.join(OUT, f'imp_{name}.json')
    if os.path.isfile(lg): j = json.load(open(lg)); md.append(f"\n{name}: best val IoU {j.get('best_val', float('nan')):.3f} at epoch {j.get('best_epoch')}")
open(os.path.join(OUT, f'PENDING_TABLES{args.tag}.md'), 'w', encoding='utf-8').write('\n'.join(md)); print('\n'.join(md))
