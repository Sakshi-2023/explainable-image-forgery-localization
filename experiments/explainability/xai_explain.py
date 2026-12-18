"""Explainability step 2: compute explanations for vanilla TruFor and the D1 dino adapter and SCORE them.

Per fake image (paired with its authentic real), per model:
  maps   pred (localization map), gc3 / gc4 (Seg-Grad-CAM, backbone stages 3/4), occ (authentic-restoration occlusion),
         conf (TruFor reliability map, scored separately as calibration, not as an attribution).
  plausibility (agreement with GT mask): energy-in-GT, pointing hit, saliency AUC, top-|GT| IoU.
  faithfulness (agreement with the model): restoration-deletion curve -- restore the top-f fraction of pixels (by the
         map) to the authentic pixels and track the fake mass; AUC of the normalised curve (lower = more faithful),
         against random-order and GT-oracle orders.
  stability: Pearson / top-k IoU of each map between the PNG and a JPEG-75 copy of the same fake.
  calibration: AUROC of (1-conf) for predicting the model's own pixel errors (fakes and reals).
  CocoGlide only: paste-back counterfactual (real outside the mask, fake inside) -> IoU change (whole-image trace test).
Per-image rows -> OUT/xai_rows.jsonl; deletion curves -> OUT/xai_curves.csv; example panels -> OUT/figs/.
Re-running skips (set, model, k) rows already written.
"""
import os, io, argparse, numpy as np, pandas as pd, torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from xai_common import *

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=60, help='fakes per test set')
ap.add_argument('--n_real', type=int, default=30, help='reals per set for calibration')
ap.add_argument('--seed', type=int, default=0, help='adapter seed to load')
ap.add_argument('--sets', default='test_in,test_sdxl,test_lama,test_coco')
ap.add_argument('--figs', type=int, default=4, help='example panels per set')
ap.add_argument('--no_occ', action='store_true')
ap.add_argument('--models', default='vanilla,dino', help='subset to run, e.g. dino for a second seed')
ap.add_argument('--tag', default='', help='output suffix, e.g. _s1')
ap.add_argument('--imp_ckpt', default='', help='path to an imp_*.pt (e.g. imp_lora_b.pt) to explain instead of the D1 adapter')
args = ap.parse_args()
FR = [0, .01, .02, .05, .1, .2, .35, .5]
RF = os.path.join(OUT, f'xai_rows{args.tag}.jsonl'); CF = os.path.join(OUT, f'xai_curves{args.tag}.csv'); FIG = os.path.join(OUT, f'figs{args.tag}'); os.makedirs(FIG, exist_ok=True)

# ---------- sample (fixed, seed 0) ----------
rows = []; GEN = os.environ.get('GEN_DIR', '')
if GEN:
    g = pd.read_csv(os.path.join(GEN, 'manifest.csv')); g = g[g.qc_ok.astype(bool)]
    for _, r in g[g.split.str.startswith('test')].iterrows():
        rows.append(dict(set=r['split'], src=int(r['id']), fake=os.path.join(GEN, 'fake', r['gen'], f"{r['id']}.png"),
                         real=os.path.join(GEN, 'real', f"{r['id']}.png"), mask=os.path.join(GEN, 'mask', f"{r['id']}.png")))
cg = manifest(); f_ = cg[cg.label == 1].set_index('pair'); r_ = cg[cg.label == 0].set_index('pair')
for p in f_.index: rows.append(dict(set='test_coco', src=int(p), fake=f_.loc[p, 'image'], real=r_.loc[p, 'image'], mask=f_.loc[p, 'mask']))
S = pd.DataFrame(rows); S = S[S.set.isin(args.sets.split(','))]
S = pd.concat([d.sample(n=min(args.n, len(d)), random_state=0) for _, d in S.groupby('set')]).reset_index(drop=True)
S['k'] = S.groupby('set').cumcount(); print(S.groupby('set').size())

# ---------- models ----------
trufor, _ = load_trufor(); models = {'vanilla': Model(trufor)}
ck = os.path.join(OUT, f'adapter_dino_s{args.seed}.pt')
if args.imp_ckpt:  # an improved model (imp_*.pt, e.g. lora_b), reported under the name 'dino' so xai_report works unchanged
    from imp_common import DinoStream, FusionW, Net
    Net.gradcam = Model.gradcam; Net.occlusion = Model.occlusion
    st = torch.load(args.imp_ckpt, map_location='cpu'); d = DinoStream(st['arch'], st['lora_r']).to(DEVICE); d.load_state_dict(st['lora'], strict=False); d.eval()
    f = FusionW(d.dim, trufor.decode_head).to(DEVICE); f.load_state_dict(st['fusion'], strict=False); f.eval()
    models['dino'] = Net(trufor, d, f); print('loaded', args.imp_ckpt, 'as dino')
elif os.path.isfile(ck):
    fu = Fusion('dino', trufor.decode_head).to(DEVICE); fu.load_state_dict(torch.load(ck, map_location=DEVICE), strict=False); fu.eval()
    models['dino'] = Model(trufor, 'dino', fu, load_dino())
else:
    print('WARNING: no adapter at', ck, '-> vanilla only')
models = {k: v for k, v in models.items() if k in args.models.split(',')}; print('models', list(models))

done = set()
if os.path.isfile(RF):
    d0 = pd.read_json(RF, lines=True); done = set(zip(d0.set, d0.model, d0.k, d0.label))


def put(row):
    with open(RF, 'a') as fh: fh.write(pd.Series(row).to_json() + '\n')


def to_np(t): return t.detach().float().cpu().numpy()


def jpeg(rgb, q=75):
    a = (rgb[0].cpu().numpy().transpose(1, 2, 0) * 256).clip(0, 255).astype(np.uint8); b = io.BytesIO()
    Image.fromarray(a).save(b, 'JPEG', quality=q); b.seek(0)
    return torch.tensor(np.array(Image.open(b).convert('RGB')).transpose(2, 0, 1), dtype=torch.float)[None].to(DEVICE) / 256.0


def plaus(sal, gt):
    s = np.maximum(sal, 0); k = int(gt.sum()); ss = s[::4, ::4].ravel(); gg = gt[::4, ::4].ravel()
    top = np.zeros(s.size, bool); top[np.argsort(-s.ravel(), kind='stable')[:k]] = True; top = top.reshape(s.shape)
    return dict(energy=float(s[gt].sum() / max(s.sum(), 1e-12)), hit=float(gt.flat[int(np.argmax(s))]),
                sal_auc=float(roc_auc_score(gg, ss)) if 0 < gg.sum() < gg.size else np.nan,
                topk_iou=float((top & gt).sum() / max((top | gt).sum(), 1)))


def deletion(M, fake, real, order):
    """order: flat pixel indices, most important first. Returns normalised fake-mass curve over FR."""
    H, W = fake.shape[-2:]; imgs = []
    for f in FR[1:]:
        msk = torch.zeros(H * W, dtype=torch.bool, device=DEVICE); msk[torch.from_numpy(order[:int(f * H * W)]).to(DEVICE)] = True
        msk = msk.view(1, 1, H, W); imgs.append(torch.where(msk, real, fake))
    s = to_np(M.prob(torch.cat([fake] + imgs)).mean((1, 2)))
    return s / max(s[0], 1e-12), float(s[0])


_trap = getattr(np, 'trapezoid', None) or np.trapz  # np.trapz was removed in NumPy 2.x (Colab)


def auc(c): return float(_trap(c, FR) / FR[-1])


def corr(a, b):
    a = a[::4, ::4].ravel(); b = b[::4, ::4].ravel()
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan


def topk_overlap(a, b, frac=0.1):
    k = max(int(frac * a.size), 1); ta = np.argsort(-a.ravel())[:k]; tb = np.argsort(-b.ravel())[:k]
    return len(np.intersect1d(ta, tb)) / len(np.union1d(ta, tb))


def calib(conf, p, gt):
    err = ((p > 0.5) != gt).ravel()[::4]; u = (1 - conf).ravel()[::4]
    return float(roc_auc_score(err, u)) if 0 < err.sum() < err.size else np.nan


def panel(path, fake, gt, maps):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    ks = list(maps); fig, ax = plt.subplots(1, 2 + len(ks), figsize=(2.2 * (2 + len(ks)), 2.4))
    ax[0].imshow(fake[0].cpu().numpy().transpose(1, 2, 0).clip(0, 1)); ax[0].set_title('fake'); ax[1].imshow(gt, cmap='gray'); ax[1].set_title('GT')
    for a, k in zip(ax[2:], ks): a.imshow(maps[k], cmap='jet', vmin=0, vmax=1); a.set_title(k)
    for a in ax: a.axis('off')
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


rng = np.random.default_rng(0)
for _, r in S.iterrows():
    fake = load_rgb(r['fake']).to(DEVICE); real = load_rgb(r['real']).to(DEVICE); gt = load_mask(r['mask'], fake.shape[-2:])
    if real.shape != fake.shape: print('size mismatch, skip', r['fake']); continue
    H, W = gt.shape
    # baselines restore contiguous 16x16 blocks: pixel-scattered restoration is itself out-of-distribution for a
    # noise-residual model (smoke test: scattered random ~= GT oracle), which would make 'random' an unfair baseline
    bid = (np.arange(H)[:, None] // 16) * ((W + 15) // 16) + np.arange(W)[None, :] // 16; nb = bid.max() + 1
    gfrac = np.bincount(bid.ravel(), gt.ravel(), nb) / np.bincount(bid.ravel(), None, nb)
    blk = lambda rank: np.argsort(rank[bid].ravel() * (H * W) + np.arange(H * W), kind='stable')
    rnd = blk(rng.permutation(nb)); oracle = blk(np.argsort(np.argsort(-gfrac + 1e-6 * rng.random(nb))))
    for name, M in models.items():
        if (r['set'], name, r['k'], 1) in done: continue
        p = to_np(M.prob(fake)[0]); conf = to_np(M.conf(fake)[0]); gc = M.gradcam(fake)
        maps = dict(pred=p, gc3=gc[2], gc4=gc[3])
        if not args.no_occ: maps['occ'] = M.occlusion(fake, real)
        row = dict(set=r['set'], model=name, k=int(r['k']), src=int(r['src']), label=1, gt_frac=float(gt.mean()),
                   **pos_metrics(p, gt), calib_auc=calib(conf, p, gt))
        fj = jpeg(fake); pj = to_np(M.prob(fj)[0]); gj = M.gradcam(fj)
        for mk, sal in maps.items():
            for kk, vv in plaus(sal, gt).items(): row[f'{mk}_{kk}'] = vv
            c, s0 = deletion(M, fake, real, np.argsort(-sal.ravel(), kind='stable')); row[f'{mk}_del_auc'] = auc(c); row['mass0'] = s0
            pd.DataFrame([dict(set=r['set'], model=name, k=int(r['k']), method=mk, **{f'f{f}': v for f, v in zip(FR, c)})]).to_csv(CF, mode='a', header=not os.path.isfile(CF), index=False)
        for mk, o in [('random', rnd), ('oracle', oracle)]:
            c, _ = deletion(M, fake, real, o); row[f'{mk}_del_auc'] = auc(c)
            pd.DataFrame([dict(set=r['set'], model=name, k=int(r['k']), method=mk, **{f'f{f}': v for f, v in zip(FR, c)})]).to_csv(CF, mode='a', header=not os.path.isfile(CF), index=False)
        for mk, a, b in [('pred', p, pj), ('gc3', gc[2], gj[2]), ('gc4', gc[3], gj[3])]:
            row[f'{mk}_stab_r'] = corr(a, b); row[f'{mk}_stab_top10'] = topk_overlap(a, b)
        if r['set'] == 'test_coco':  # paste-back counterfactual
            m3 = torch.from_numpy(gt).to(DEVICE).view(1, 1, H, W); pb = to_np(M.prob(torch.where(m3, fake, real))[0])
            row['pasteback_iou'] = pos_metrics(pb, gt)['iou']; row['pasteback_fp_area'] = float((pb > 0.5)[~gt].mean())
        put(row)
        if r['k'] < args.figs: panel(os.path.join(FIG, f"{r['set']}_{name}_{r['k']}.png"), fake, gt, dict(**maps, unreliability=1 - conf))
    if r['k'] < args.n_real:  # calibration + false alarms on the paired real
        for name, M in models.items():
            if (r['set'], name, r['k'], 0) in done: continue
            p = to_np(M.prob(real)[0]); conf = to_np(M.conf(real)[0]); z = np.zeros_like(gt)
            put(dict(set=r['set'], model=name, k=int(r['k']), src=int(r['src']), label=0, fp_area=float((p > 0.5).mean()), calib_auc=calib(conf, p, z)))
    print(r['set'], r['k'], flush=True)
print('explain done')
