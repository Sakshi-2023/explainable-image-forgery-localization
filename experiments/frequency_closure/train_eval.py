"""Step 2: controlled variants on frozen TruFor (CocoGlide, pair-level split).

Every variant uses the same fusion: x_i' = x_i + Conv1x1_zero([x_i, b_i]) at the 4 CMX scales,
then TruFor's own frozen localization head (eval mode, gradients flow through it).
Zero-init means every variant starts exactly at vanilla TruFor.

Variants (b_i = branch features):
  none : b_i = 0                      -> capacity / in-domain adaptation control
  gray : CNN(grayscale)               -> information control (no frequency processing)
  hf   : CNN(gray - GaussBlur9x9,s=2) -> the project's HF residual branch
  dct  : CNN(8x8 block-DCT, 64 coeffs)-> the project's DCT idea
  dino : proj(frozen DINOv2-S tokens) -> foundation-model stream (direction D, early check)
"""
import os, sys, json, time, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, cv2
from common import *

ap = argparse.ArgumentParser()
ap.add_argument('--variants', default='none,gray,hf,dct,dino'); ap.add_argument('--seeds', default='0,1,2')
ap.add_argument('--epochs', type=int, default=10); ap.add_argument('--bs', type=int, default=4)
ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--limit', type=int, default=0, help='debug: steps per epoch')
args = ap.parse_args()
torch.set_num_threads(os.cpu_count()); print('device', DEVICE)

man = pd.read_csv(os.path.join(CACHE, 'manifest.csv'))
Z = np.load(os.path.join(CACHE, 'trufor_feats.npz')); FEATS = [Z[f'arr_{k}'] for k in range(4)]
VAN = np.load(os.path.join(CACHE, 'vanilla_outputs.npz'))
DINO = np.load(os.path.join(CACHE, 'dino_tokens.npy'))
CH = [64, 128, 320, 512]; BCH = [32, 64, 128, 256]

# ---------- deterministic pair-level split (saved) ----------
sp = os.path.join(OUT, 'split.json')
if not os.path.isfile(sp):
    perm = np.random.default_rng(42).permutation(512).tolist()
    json.dump(dict(train=sorted(perm[:409]), val=sorted(perm[409:460]), test=sorted(perm[460:])), open(sp, 'w'))
SPLIT = json.load(open(sp))
idx_of = lambda pairs: man.index[man.pair.isin(pairs)].to_numpy()
TR, VA, TE = idx_of(SPLIT['train']), idx_of(SPLIT['val']), idx_of(SPLIT['test'])
assert not (set(SPLIT['train']) & set(SPLIT['test'])) and not (set(SPLIT['val']) & set(SPLIT['test']))

# ---------- inputs ----------
N = len(man)
GRAY = np.zeros((N, 256, 256), np.float32); MASK = np.zeros((N, 256, 256), np.int64)
for i, r in man.iterrows():
    rgb = load_rgb(r['image'])[0].numpy()
    GRAY[i] = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    MASK[i] = load_mask(r['mask'] if r['label'] == 1 else '', (256, 256))
HF = np.stack([g - cv2.GaussianBlur(g, (9, 9), 2.0) for g in GRAY])
def block_dct(g):
    b = g.reshape(32, 8, 32, 8).transpose(0, 2, 1, 3)
    d = np.stack([[cv2.dct(b[i, j]) for j in range(32)] for i in range(32)])  # 32x32x8x8
    return np.sign(d) * np.log1p(np.abs(d * 255.0))
DCT = np.stack([block_dct(g).reshape(32, 32, 64).transpose(2, 0, 1) for g in GRAY]).astype(np.float32)
for name, a in [('gray', GRAY), ('hf', HF)]:
    print(name, 'mean/std', a.mean(), a.std())
STATS = {'gray': (GRAY.mean(), GRAY.std()), 'hf': (HF.mean(), HF.std())}


def conv(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class PixelBranch(nn.Module):  # 1x256x256 -> [32@64, 64@32, 128@16, 256@8]
    def __init__(self):
        super().__init__()
        self.s0 = nn.Sequential(conv(1, 16, 2), conv(16, 32, 2)); self.s1 = conv(32, 64, 2)
        self.s2 = conv(64, 128, 2); self.s3 = conv(128, 256, 2)
    def forward(self, x):
        a = self.s0(x); b = self.s1(a); c = self.s2(b); return [a, b, c, self.s3(c)]


class DCTBranch(nn.Module):  # 64x32x32 -> pyramid
    def __init__(self):
        super().__init__()
        self.inp = conv(64, 64); self.up = conv(64, 32); self.s2 = conv(64, 128, 2); self.s3 = conv(128, 256, 2)
    def forward(self, x):
        b = self.inp(x); a = self.up(F.interpolate(b, scale_factor=2, mode='bilinear', align_corners=False))
        c = self.s2(b); return [a, b, c, self.s3(c)]


class DinoBranch(nn.Module):  # 384x16x16 -> pyramid
    def __init__(self):
        super().__init__()
        self.red = nn.Sequential(nn.Conv2d(384, 128, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.h = nn.ModuleList([conv(128, c) for c in BCH])
    def forward(self, t):
        t = self.red(t)
        sz = [64, 32, 16, 8]
        return [h(F.interpolate(t, size=s, mode='bilinear', align_corners=False) if s != 16 else t) for h, s in zip(self.h, sz)]


class Fusion(nn.Module):
    def __init__(self, variant, head):
        super().__init__()
        self.v = variant; self.head = head
        self.branch = {'gray': PixelBranch, 'hf': PixelBranch, 'dct': DCTBranch, 'dino': DinoBranch}.get(variant, lambda: None)()
        self.fuse = nn.ModuleList([nn.Conv2d(c + b, c, 1) for c, b in zip(CH, BCH)])
        for f in self.fuse: nn.init.zeros_(f.weight); nn.init.zeros_(f.bias)
    def forward(self, xs, inp):
        bs = self.branch(inp) if self.branch is not None else [torch.zeros(xs[0].shape[0], b, *x.shape[-2:], device=x.device) for b, x in zip(BCH, xs)]
        xs = [x + f(torch.cat([x, b], 1)) for x, b, f in zip(xs, bs, self.fuse)]
        return F.interpolate(self.head(xs), size=(256, 256), mode='bilinear', align_corners=False)


def batch(ids, v):
    xs = [torch.from_numpy(f[ids].astype(np.float32)) for f in FEATS]
    if v in ('gray', 'hf'):
        a = (GRAY if v == 'gray' else HF)[ids]; m, s = STATS[v]; inp = torch.from_numpy((a - m) / s)[:, None]
    elif v == 'dct': inp = torch.from_numpy(DCT[ids] / 5.0)
    elif v == 'dino': inp = torch.from_numpy(DINO[ids].astype(np.float32))
    else: inp = None
    xs = [x.to(DEVICE) for x in xs]; inp = inp.to(DEVICE) if inp is not None else None
    return xs, inp, torch.from_numpy(MASK[ids]).to(DEVICE)


@torch.no_grad()
def predict(model, ids, v):
    model.eval(); out = []
    for k in range(0, len(ids), 8):
        xs, inp, _ = batch(ids[k:k + 8], v); out.append(F.softmax(model(xs, inp), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def pooled_iou(P, ids):
    b = P > 0.5; g = MASK[ids].astype(bool)
    return (b & g).sum() / max((b | g).sum(), 1)


model0, _ = load_trufor(); HEAD = model0.decode_head
results = {}
for seed in [int(s) for s in args.seeds.split(',')]:
    for v in args.variants.split(','):
        tag = f'{v}_s{seed}'; pf = os.path.join(OUT, f'pred_test_{tag}.npy')
        if os.path.isfile(pf): print('skip', tag); continue
        torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
        m = Fusion(v, HEAD).to(DEVICE)
        trainable = [p for n, p in m.named_parameters() if not n.startswith('head.')]
        for p in m.head.parameters(): p.requires_grad_(False)
        opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
        npar = sum(p.numel() for p in trainable); best = (-1, None, -1); t0 = time.time(); log = []
        for ep in range(args.epochs):
            m.train(); m.head.eval()  # frozen head stays in eval (BN stats, dropout) - fixes the BN-drift risk
            order = rng.permutation(TR); steps = 0; tl = 0
            for k in range(0, len(order), args.bs):
                xs, inp, y = batch(order[k:k + args.bs], v)
                loss = F.cross_entropy(m(xs, inp), y)
                opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item(); steps += 1
                if args.limit and steps >= args.limit: break
            viou = pooled_iou(predict(m, VA, v), VA); log.append(dict(epoch=ep + 1, loss=tl / steps, val_iou=float(viou)))
            print(f'{tag} ep{ep + 1} loss {tl / steps:.4f} val_pooled_iou {viou:.4f} {time.time() - t0:.0f}s', flush=True)
            if viou > best[0]: best = (viou, {k_: t.clone() for k_, t in m.state_dict().items() if not k_.startswith('head.')}, ep + 1)
        m.load_state_dict(best[1], strict=False)
        np.save(pf, predict(m, TE, v).astype(np.float16))
        json.dump(dict(variant=v, seed=seed, trainable=npar, best_epoch=best[2], best_val_iou=float(best[0]), log=log,
                       seconds=time.time() - t0), open(os.path.join(OUT, f'log_{tag}.json'), 'w'), indent=1)
print('all done')
