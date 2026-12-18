"""Cut-off (threshold) check: is lora_b_v2 just too strict at p > 0.5?

1. Validation (no test images): for each model, sweep the cut-off 0.05 ... 0.95 on the same hard val set used to
   train v2 (clean val + JPEG-75 val + VAE round-trip val reals) and pick the cut-off with the best pooled IoU.
   lora_b gets its own tuned cut-off too, so the comparison stays fair.
2. Test: same 150 + 150 images per set as pend_eval (random_state 0), conditions clean / jpeg75 / social / vae.
   Every row stores IoU (fakes) or false-alarm area (reals) at every cut-off, so any cut-off can be reported.
Rows -> OUT/thr_val.jsonl, OUT/thr_rows.jsonl (both resumable). Tables -> OUT/THRESHOLD_TABLES.md.
"""
import os, io, argparse, numpy as np, pandas as pd, torch
from PIL import Image
from imp_common import *

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=150); ap.add_argument('--sets', default='test_in,test_sdxl,test_lama,test_coco')
ap.add_argument('--models', default='lora_b,lora_b_v2'); ap.add_argument('--conds', default='clean,jpeg75,social,vae')
ap.add_argument('--boot', type=int, default=2000); ap.add_argument('--report_only', action='store_true')
args = ap.parse_args()
T = np.round(np.arange(0.05, 0.951, 0.05), 2); I50 = int(np.argmin(abs(T - 0.5)))
VF, RF = os.path.join(OUT, 'thr_val.jsonl'), os.path.join(OUT, 'thr_rows.jsonl'); COND = args.conds.split(',')
GEN = os.environ.get('GEN_DIR', ''); VD = os.environ.get('VAE_DIR', os.path.join(OUT, 'vae_cache'))


def jpeg(im, q): b = io.BytesIO(); im.save(b, 'JPEG', quality=q); b.seek(0); return Image.open(b).convert('RGB')


_vae = None
def vae_rt(im):
    global _vae
    if _vae is None:
        from diffusers import AutoencoderKL
        _vae = AutoencoderKL.from_pretrained('stable-diffusion-v1-5/stable-diffusion-inpainting', subfolder='vae', torch_dtype=torch.float32).to(DEVICE).eval()
    w, h = im.size; W, H = w // 8 * 8, h // 8 * 8; x = torch.tensor(np.asarray(im.crop((0, 0, W, H))).transpose(2, 0, 1).copy(), dtype=torch.float)[None].to(DEVICE) / 127.5 - 1
    with torch.no_grad(): y = _vae.decode(_vae.encode(x).latent_dist.mode()).sample
    out = im.copy(); out.paste(Image.fromarray(((y[0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()), (0, 0)); return out


def perturb(im, c):
    if c.startswith('jpeg'): return jpeg(im, int(c[4:]))
    if c == 'social': im = im.resize((round(im.size[0] * .75), round(im.size[1] * .75)), Image.BICUBIC); return jpeg(jpeg(im, 75), 85)
    if c == 'vae': return vae_rt(im)
    return im


def gt_for(mask, shape):
    g = load_mask(mask, shape)
    if g.shape != tuple(shape): g = np.array(Image.fromarray(g.astype(np.uint8) * 255).resize(shape[::-1], Image.NEAREST)) > 127
    return g


def counts(p, g):  # tp / fp / fn at every cut-off
    b = p[None] > T[:, None, None]; return (b & g).sum((1, 2)), (b & ~g).sum((1, 2)), (~b & g).sum((1, 2))


def sample():
    g = pd.read_csv(os.path.join(GEN, 'manifest.csv')); g = g[g.qc_ok.astype(bool)]; rows = []
    for _, r in g[g.split.str.startswith('test')].iterrows():
        rows.append(dict(set=r['split'], label=1, image=os.path.join(GEN, 'fake', r['gen'], f"{r['id']}.png"), mask=os.path.join(GEN, 'mask', f"{r['id']}.png")))
        rows.append(dict(set=r['split'], label=0, image=os.path.join(GEN, 'real', f"{r['id']}.png"), mask=''))
    for _, r in manifest().iterrows(): rows.append(dict(set='test_coco', label=int(r['label']), image=r['image'], mask=r['mask']))
    S = pd.DataFrame(rows); S = S[S.set.isin(args.sets.split(','))]
    S = pd.concat([d.sample(n=min(args.n, len(d)), random_state=0) for _, d in S.groupby(['set', 'label'])]).reset_index(drop=True)
    S['k'] = S.groupby(['set', 'label']).cumcount(); return S


def done_keys(f, key):
    if os.path.isfile(f) and os.path.getsize(f): d = pd.read_json(f, lines=True); return set(zip(*[d[c] for c in key]))
    return set()


if not args.report_only:
    trufor, _ = load_trufor(); models = {}
    for name in args.models.split(','):
        st = torch.load(os.path.join(OUT, f'imp_{name}.pt'), map_location='cpu'); d = DinoStream(st['arch'], st['lora_r']).to(DEVICE); d.load_state_dict(st['lora'], strict=False); d.eval()
        f = FusionW(d.dim, trufor.decode_head).to(DEVICE); f.load_state_dict(st['fusion'], strict=False); f.eval(); models[name] = Net(trufor, d, f)
    prob = lambda m, im: models[m].prob(to_t(im).to(DEVICE))[0].float().cpu().numpy()

    # ---- 1. validation sweep (same hard val as imp_train --hard_val)
    g = pd.read_csv(os.path.join(GEN, 'manifest.csv')); g = g[g.qc_ok.astype(bool) & (g.split == 'val')]; VAL = []
    for _, r in g.iterrows():
        fk, mk, rl = os.path.join(GEN, 'fake', r['gen'], f"{r['id']}.png"), os.path.join(GEN, 'mask', f"{r['id']}.png"), os.path.join(GEN, 'real', f"{r['id']}.png")
        VAL += [(fk, mk, 'clean'), (rl, '', 'clean'), (fk, mk, 'jpeg75'), (rl, '', 'jpeg75'), (os.path.join(VD, 'real', f"{r['id']}.png"), '', 'vae')]
    print('val images', len(VAL)); dn = done_keys(VF, ['model', 'i']); fh = open(VF, 'a')
    for i, (img, msk, mode) in enumerate(VAL):
        im = Image.open(img).convert('RGB'); im = jpeg(im, 75) if mode == 'jpeg75' else im
        for m in models:
            if (m, i) in dn: continue
            with torch.no_grad(): p = prob(m, im)
            tp, fp, fn = counts(p, gt_for(msk, p.shape))
            fh.write(pd.Series(dict(model=m, i=i, mode=mode, tp=tp.tolist(), fp=fp.tolist(), fn=fn.tolist())).to_json() + '\n')
        if i % 100 == 0: print('val', i, '/', len(VAL), flush=True); fh.flush()
    fh.close()

    # ---- 2. test sweep
    S = sample(); dn = done_keys(RF, ['set', 'label', 'k', 'model', 'cond']); fh = open(RF, 'a')
    for i, r in S.iterrows():
        im0 = None
        for c in COND:
            todo = [m for m in models if (r['set'], r['label'], r['k'], m, c) not in dn]
            if not todo: continue
            if im0 is None: im0 = Image.open(r['image']).convert('RGB')
            im = perturb(im0, c)
            for m in todo:
                with torch.no_grad(): p = prob(m, im)
                row = dict(set=r['set'], label=int(r['label']), k=int(r['k']), model=m, cond=c)
                if r['label'] == 1: tp, fp, fn = counts(p, gt_for(r['mask'], p.shape)); row['iou'] = (tp / np.maximum(tp + fp + fn, 1)).tolist()
                else: row['fp'] = [float((p > t).mean()) for t in T]
                fh.write(pd.Series(row).to_json() + '\n')
        fh.flush()
        if i % 50 == 0: print('test', i, '/', len(S), flush=True)
    fh.close()

# ---------- tables ----------
V = pd.read_json(VF, lines=True).drop_duplicates(['model', 'i'], keep='last'); M = [m for m in args.models.split(',') if m in set(V.model)]
D = pd.read_json(RF, lines=True).drop_duplicates(['set', 'label', 'k', 'model', 'cond'], keep='last'); sets = sorted(D.set.unique())
rng = np.random.default_rng(0); best = {}
md = ['# Cut-off check: tuned on validation, then applied unchanged to test\n',
      'Validation = clean val + JPEG-75 val + VAE round-trip val reals (pooled IoU, false alarms on reals count against it). '
      'Test cut-offs are fixed before looking at test images.\n',
      '\n## Validation: pooled IoU at each cut-off\n', '| model | ' + ' | '.join(f'{t:.2f}' for t in T) + ' | best |', '|---' * (len(T) + 2) + '|']
for m in M:
    v = V[V.model == m]; tp, fp, fn = (np.stack(v[c].values).sum(0) for c in ('tp', 'fp', 'fn')); iou = tp / np.maximum(tp + fp + fn, 1)
    best[m] = int(iou.argmax()); md.append(f'| {m} | ' + ' | '.join(f'{x:.3f}' for x in iou) + f' | **{T[best[m]]:.2f}** ({iou[best[m]]:.3f} vs {iou[I50]:.3f} at 0.50) |')

at = lambda col, j: col.map(lambda a: a[j])
for s in sets:
    md += [f'\n## {s}: mean IoU on fakes / false-alarm area on reals, cut-off 0.50 -> tuned\n', '| model (tuned cut-off) | ' + ' | '.join(COND) + ' |', '|---' * (len(COND) + 1) + '|']
    for m in M:
        cells = []
        for c in COND:
            d = D[(D.set == s) & (D.model == m) & (D.cond == c)]; f, r = d[d.label == 1], d[d.label == 0]
            cells.append(f"IoU {at(f.iou, I50).mean():.3f} -> {at(f.iou, best[m]).mean():.3f}; FA {at(r.fp, I50).mean():.4f} -> {at(r.fp, best[m]).mean():.4f}")
        md.append(f'| {m} ({T[best[m]]:.2f}) | ' + ' | '.join(cells) + ' |')


def boot(a, b):
    d = np.asarray(a) - np.asarray(b); i = rng.integers(0, len(d), (args.boot, len(d))); bs = d[i].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


if {'lora_b', 'lora_b_v2'} <= set(M):
    comps = [('lora_b_v2 tuned - lora_b @0.50', best['lora_b_v2'], I50), ('lora_b_v2 tuned - lora_b tuned', best['lora_b_v2'], best['lora_b'])]
    for metric, lab, title in [('iou', 1, 'IoU on fakes (positive = v2 better)'), ('fp', 0, 'false-alarm area on reals (negative = v2 better)')]:
        md += [f'\n## Paired bootstrap, {title} [95% CI]\n', '| comparison | set | cond | diff | CI |', '|---|---|---|---|---|']
        for name, ja, jb in comps:
            for s in sets:
                for c in COND:
                    d = D[(D.set == s) & (D.cond == c) & (D.label == lab)]
                    a = d[d.model == 'lora_b_v2'].set_index('k')[metric]; b = d[d.model == 'lora_b'].set_index('k')[metric]; k = a.index.intersection(b.index)
                    if not len(k): continue
                    mu, lo, hi = boot(at(a[k], ja), at(b[k], jb)); fmt = '+.3f' if metric == 'iou' else '+.4f'
                    md.append(f"| {name} | {s} | {c} | {mu:{fmt}} | [{lo:{fmt}}, {hi:{fmt}}]{' *' if lo > 0 or hi < 0 else ''} |")
open(os.path.join(OUT, 'THRESHOLD_TABLES.md'), 'w', encoding='utf-8').write('\n'.join(md)); print('\n'.join(md))
