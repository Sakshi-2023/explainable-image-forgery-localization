"""Round 2: seed ensemble + flip TTA, and stress tests that probe the shortcut and realistic sharing.

Models (all from one pass per input):
  vanilla   TruFor
  lora_b    seed 0            lora_b_s1  seed 1
  ens       mean of the two seed maps
  ens_tta   mean of the two seeds on the image and its horizontal mirror (4 maps)
  + 'disagree' = 1 - IoU of the two seeds' binary maps (a free reliability signal)
Conditions
  fakes: clean, jpeg75, social (downscale 0.75 -> JPEG 75 -> JPEG 85, GT resized),
         feather4 / feather8 (inpainted region re-blended into the real photo with a Gaussian-soft mask, sigma px),
         vae_full (the whole fake passed through the SD1.5 VAE: the paste-back seam contrast is gone)
  reals: clean, jpeg75, social, vae_rt (the real photo passed through the SD1.5 VAE, no edit)
  feather / VAE conditions use the generated sets only (they need the paired real / 512 px input).
Rows -> OUT/r2_rows.jsonl (resumable). Tables -> OUT/ROUND2_TABLES.md.
"""
import os, io, json, argparse, numpy as np, pandas as pd, torch
from PIL import Image, ImageFilter
from sklearn.metrics import roc_auc_score
from imp_common import *

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=150); ap.add_argument('--sets', default='test_in,test_sdxl,test_lama,test_coco')
ap.add_argument('--boot', type=int, default=2000); ap.add_argument('--report_only', action='store_true')
args = ap.parse_args()
RF = os.path.join(OUT, 'r2_rows.jsonl'); KEY = ['set', 'label', 'k', 'model', 'cond']
FCOND = ['clean', 'jpeg75', 'social', 'feather4', 'feather8', 'vae_full']; RCOND = ['clean', 'jpeg75', 'social', 'vae_rt']
NEED_GEN = {'feather4', 'feather8', 'vae_full', 'vae_rt'}
MODELS = ['vanilla', 'lora_b', 'lora_b_s1', 'ens', 'ens_tta']


def sample():
    GEN = os.environ['GEN_DIR']; g = pd.read_csv(os.path.join(GEN, 'manifest.csv')); g = g[g.qc_ok.astype(bool)]; rows = []
    for _, r in g[g.split.str.startswith('test')].iterrows():
        real = os.path.join(GEN, 'real', f"{r['id']}.png")
        rows.append(dict(set=r['split'], label=1, image=os.path.join(GEN, 'fake', r['gen'], f"{r['id']}.png"), mask=os.path.join(GEN, 'mask', f"{r['id']}.png"), real=real))
        rows.append(dict(set=r['split'], label=0, image=real, mask='', real=''))
    for _, r in manifest().iterrows(): rows.append(dict(set='test_coco', label=int(r['label']), image=r['image'], mask=r['mask'], real=''))
    S = pd.DataFrame(rows); S = S[S.set.isin(args.sets.split(','))]
    S = pd.concat([d.sample(n=min(args.n, len(d)), random_state=0) for _, d in S.groupby(['set', 'label'])]).reset_index(drop=True)
    S['k'] = S.groupby(['set', 'label']).cumcount(); return S


def jpeg(im, q):
    b = io.BytesIO(); im.save(b, 'JPEG', quality=q); b.seek(0); return Image.open(b).convert('RGB')


_vae = None
def vae_rt(im):
    global _vae
    if _vae is None:
        from diffusers import AutoencoderKL
        _vae = AutoencoderKL.from_pretrained('stable-diffusion-v1-5/stable-diffusion-inpainting', subfolder='vae', torch_dtype=torch.float32).to(DEVICE).eval()
    w, h = im.size; W, H = w // 8 * 8, h // 8 * 8; x = torch.tensor(np.asarray(im.crop((0, 0, W, H))).transpose(2, 0, 1).copy(), dtype=torch.float)[None].to(DEVICE) / 127.5 - 1
    with torch.no_grad(): y = _vae.decode(_vae.encode(x).latent_dist.mode()).sample
    out = ((y[0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy(); im2 = im.copy(); im2.paste(Image.fromarray(out), (0, 0)); return im2


def make(r, c):
    """-> (PIL image, GT bool mask at the image size)"""
    im = Image.open(r['image']).convert('RGB'); m = Image.open(r['mask']).convert('L') if r['label'] == 1 else Image.new('L', im.size, 0)
    if m.size != im.size: m = m.resize(im.size, Image.NEAREST)
    if c == 'jpeg75': im = jpeg(im, 75)
    elif c == 'social':
        w, h = im.size; sz = (round(w * .75), round(h * .75)); im = jpeg(jpeg(im.resize(sz, Image.BICUBIC), 75), 85); m = m.resize(sz, Image.NEAREST)
    elif c.startswith('feather'):
        real = Image.open(r['real']).convert('RGB'); a = np.asarray(m.filter(ImageFilter.GaussianBlur(int(c[7:]))), np.float32)[..., None] / 255.0
        im = Image.fromarray((np.asarray(im, np.float32) * a + np.asarray(real, np.float32) * (1 - a)).round().astype(np.uint8))
    elif c in ('vae_full', 'vae_rt'): im = vae_rt(im)
    return im, np.asarray(m) > 127


def img_score(p): q = p.ravel(); k = max(int(0.01 * q.size), 1); return float(np.partition(q, -k)[-k:].mean())


def iou(b, g): return float((b & g).sum() / max((b | g).sum(), 1))


def load_net(trufor, name):
    st = torch.load(os.path.join(OUT, f'imp_{name}.pt'), map_location='cpu'); d = DinoStream(st['arch'], st['lora_r']).to(DEVICE); d.load_state_dict(st['lora'], strict=False); d.eval()
    f = FusionW(d.dim, trufor.decode_head).to(DEVICE); f.load_state_dict(st['fusion'], strict=False); f.eval(); return Net(trufor, d, f)


if not args.report_only:
    S = sample(); print(S.groupby(['set', 'label']).size())
    trufor, _ = load_trufor(); V = Model(trufor); A = load_net(trufor, 'lora_b'); B = load_net(trufor, 'lora_b_s1')
    done = set()
    if os.path.isfile(RF) and os.path.getsize(RF): d0 = pd.read_json(RF, lines=True); done = set(zip(*[d0[c] for c in KEY]))
    fh = open(RF, 'a')
    for i, r in S.iterrows():
        for c in (FCOND if r['label'] == 1 else RCOND):
            if c in NEED_GEN and r['set'] == 'test_coco': continue
            if all((r['set'], r['label'], r['k'], m, c) in done for m in MODELS): continue
            im, gt = make(r, c); x = to_t(im).to(DEVICE); xf = torch.flip(x, [-1])
            P = lambda M, t: M.prob(t)[0].float().cpu().numpy()
            pv, pa, pb = P(V, x), P(A, x), P(B, x); paf, pbf = P(A, xf)[:, ::-1], P(B, xf)[:, ::-1]
            maps = dict(vanilla=pv, lora_b=pa, lora_b_s1=pb, ens=(pa + pb) / 2, ens_tta=(pa + pb + paf + pbf) / 4)
            dis = 1 - iou(pa > .5, pb > .5)
            for m, p in maps.items():
                b = p > 0.5; row = dict(set=r['set'], label=int(r['label']), k=int(r['k']), model=m, cond=c, score=img_score(p), gt_frac=float(gt.mean()), disagree=dis)
                if r['label'] == 1: row['iou'] = iou(b, gt)
                else: row['fp'] = float(b.mean())
                fh.write(pd.Series(row).to_json() + '\n')
        fh.flush()
        if i % 50 == 0: print(i, '/', len(S), flush=True)
    fh.close()

# ---------- tables ----------
D = pd.read_json(RF, lines=True).drop_duplicates(KEY, keep='last'); sets = sorted(D.set.unique()); rng = np.random.default_rng(0)
F_ = D[D.label == 1]; R_ = D[D.label == 0]


def boot(a, b):
    d = np.asarray(a) - np.asarray(b); bs = d[rng.integers(0, len(d), (args.boot, len(d)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5]); return f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]{' *' if lo > 0 or hi < 0 else ''}"


md = ['# Round 2: ensemble, flip TTA and stress tests\n', 'Raw p > 0.5. Fakes: mean IoU. Reals: mean false-alarm area (share of pixels flagged). AUC: fakes vs reals of the same set, top-1% score.\n']
for s in sets:
    md += [f'\n## {s}: mean IoU on fakes\n', '| model | ' + ' | '.join(FCOND) + ' |', '|---' * (len(FCOND) + 1) + '|']
    for m in MODELS:
        f = F_[(F_.set == s) & (F_.model == m)].groupby('cond').iou.mean(); md.append(f'| {m} | ' + ' | '.join(f'{f.get(c, np.nan):.3f}' for c in FCOND) + ' |')
    md += [f'\n## {s}: false-alarm area on reals / image AUC (fake cond = real cond)\n', '| model | ' + ' | '.join(RCOND) + ' |', '|---' * (len(RCOND) + 1) + '|']
    for m in MODELS:
        cells = []
        for c in RCOND:
            rr = R_[(R_.set == s) & (R_.model == m) & (R_.cond == c)]; fc = 'vae_full' if c == 'vae_rt' else c
            ff = F_[(F_.set == s) & (F_.model == m) & (F_.cond == fc)]; d = pd.concat([ff, rr])
            auc = roc_auc_score(d.label, d.score) if len(rr) and len(ff) else np.nan
            cells.append(f'{rr.fp.mean():.4f} / {auc:.3f}')
        md.append(f'| {m} | ' + ' | '.join(cells) + ' |')

piv = F_.pivot_table(index=['set', 'k', 'cond'], columns='model', values='iou')
md += ['\n## Paired bootstrap on fakes, IoU difference [95% CI] (* = CI excludes 0)\n', '| comparison | set | cond | diff [CI] |', '|---|---|---|---|']
for a, b in [('ens', 'lora_b'), ('ens_tta', 'lora_b'), ('ens_tta', 'vanilla')]:
    for s in sets:
        for c in FCOND:
            try: x = piv.xs((s, c), level=('set', 'cond'))[[a, b]].dropna()
            except KeyError: continue
            if len(x): md.append(f'| {a} - {b} | {s} | {c} | {boot(x[a], x[b])} |')

# false alarms on VAE round-trip reals: does the model flag an unedited but VAE-processed photo?
pr = R_.pivot_table(index=['set', 'k', 'cond'], columns='model', values='fp')
md += ['\n## Shortcut probe: false-alarm area, VAE round-trip reals minus clean reals [95% CI]\n', '| model | set | clean FP | VAE FP | diff [CI] |', '|---|---|---|---|---|']
for m in ['vanilla', 'lora_b', 'ens_tta']:
    for s in sets:
        try: a = pr.xs((s, 'vae_rt'), level=('set', 'cond'))[m]; b = pr.xs((s, 'clean'), level=('set', 'cond'))[m]
        except KeyError: continue
        ix = a.dropna().index.intersection(b.dropna().index)
        if not len(ix): continue
        md.append(f'| {m} | {s} | {b[ix].mean():.4f} | {a[ix].mean():.4f} | {boot(a[ix], b[ix])} |')

# edit size
F0 = F_[F_.cond == 'clean'].copy(); F0['size'] = pd.cut(F0.gt_frac, [0, .02, .10, 1], labels=['small <2%', 'medium 2-10%', 'large >10%'])
md += ['\n## Clean IoU by edit size (all sets pooled)\n', '| model | ' + ' | '.join(F0['size'].cat.categories) + ' |', '|---' * 4 + '|']
for m in MODELS:
    f = F0[F0.model == m].groupby('size', observed=False).iou.agg(['mean', 'size']); md.append(f'| {m} | ' + ' | '.join(f"{f.loc[c, 'mean']:.3f} (n={f.loc[c, 'size']})" for c in f.index) + ' |')

# disagreement as a reliability signal
E = F_[F_.model == 'ens_tta'].copy(); E['fail'] = (E.iou < 0.3).astype(int)
md += ['\n## Seed disagreement as a reliability signal (fakes, ens_tta)\n', 'AUROC of disagreement (1 - IoU of the two seeds\' maps) for predicting a miss (IoU < 0.3). 0.5 = useless, 1 = perfect.\n',
       '| cond | AUROC | miss rate | mean disagree (hit / miss) |', '|---|---|---|---|']
for c in FCOND:
    e = E[E.cond == c]
    if e.fail.nunique() == 2:
        md.append(f"| {c} | {roc_auc_score(e.fail, e.disagree):.3f} | {e.fail.mean():.3f} | {e[e.fail == 0].disagree.mean():.3f} / {e[e.fail == 1].disagree.mean():.3f} |")
open(os.path.join(OUT, 'ROUND2_TABLES.md'), 'w', encoding='utf-8').write('\n'.join(md)); print('\n'.join(md))
