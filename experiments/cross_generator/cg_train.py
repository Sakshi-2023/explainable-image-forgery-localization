"""D1 step 2: train `none` (capacity control) and `dino` on SD1.5 inpainting, evaluate per image on every test set.
Per-image metrics are written as CSV (maps are not stored)."""
import os, json, time, argparse, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from common import *

ap = argparse.ArgumentParser()
ap.add_argument('--variants', default='none,dino'); ap.add_argument('--seeds', default='0,1,2')
ap.add_argument('--epochs', type=int, default=8); ap.add_argument('--bs', type=int, default=4)
ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args(); print('device', DEVICE)
TESTS = ['test_in', 'test_sd2', 'test_sdxl', 'test_lama', 'test_coco']
man = pd.read_csv(os.path.join(CACHE, 'cg_manifest.csv'))
L = lambda n: np.load(os.path.join(CACHE, n), mmap_mode='r')
SETS = [s for s in ['train', 'val'] + TESTS if os.path.isfile(os.path.join(CACHE, f'{s}.done'))]
FE = {s: [L(f'{s}_f{k}.npy') for k in range(4)] for s in SETS}
MK = {s: L(f'{s}_mask.npy') for s in SETS}; DI = {s: L(f'{s}_dino.npy') for s in SETS}
VM = {s: L(f'{s}_vmap.npy') for s in SETS}; SC = {s: np.load(os.path.join(CACHE, f'{s}_score.npy')) for s in SETS}
LAB = {s: man[man.set == s].sort_values('k').label.to_numpy() for s in SETS}
CH = [64, 128, 320, 512]; BCH = [32, 64, 128, 256]


def conv(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class DinoBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.red = nn.Sequential(nn.Conv2d(384, 128, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.h = nn.ModuleList([conv(128, c) for c in BCH])
    def forward(self, t, xs):
        t = self.red(t)
        return [h(F.interpolate(t, size=x.shape[-2:], mode='bilinear', align_corners=False)) for h, x in zip(self.h, xs)]


class Fusion(nn.Module):  # identical design to frequency_closure/train_eval.py
    def __init__(self, v, head):
        super().__init__()
        self.v = v; self.head = head; self.branch = DinoBranch() if v == 'dino' else None
        self.fuse = nn.ModuleList([nn.Conv2d(c + b, c, 1) for c, b in zip(CH, BCH)])
        for f in self.fuse: nn.init.zeros_(f.weight); nn.init.zeros_(f.bias)
    def forward(self, xs, tok, size):
        bs = self.branch(tok, xs) if self.branch is not None else [torch.zeros(x.shape[0], b, *x.shape[-2:], device=x.device) for b, x in zip(BCH, xs)]
        xs = [x + f(torch.cat([x, b], 1)) for x, b, f in zip(xs, bs, self.fuse)]
        return F.interpolate(self.head(xs), size=size, mode='bilinear', align_corners=False)


def batch(s, ids, v):
    ids = np.sort(ids)
    xs = [torch.from_numpy(np.asarray(f[ids], np.float32)).to(DEVICE) for f in FE[s]]
    tok = torch.from_numpy(np.asarray(DI[s][ids], np.float32)).to(DEVICE) if v == 'dino' else None
    return ids, xs, tok, torch.from_numpy(np.asarray(MK[s][ids], np.int64)).to(DEVICE)


def metrics_rows(s, ids, P):
    rows = []
    for j, i in enumerate(ids):
        p = P[j]; g = np.asarray(MK[s][i]).astype(bool); b = p > 0.5
        r = dict(set=s, k=int(i), label=int(LAB[s][i]), score_max=float(p.max()), tp=int((b & g).sum()), fp=int((b & ~g).sum()), fn=int((~b & g).sum()), fp_area=float(b[~g].mean()))
        if r['label'] == 1:
            fb, f5 = trufor_f1(p, g); pm = pos_metrics(p, g)
            r.update(f1_best=fb, f1_fixed=f5, f1_pos=pm['f1_pos'], iou=pm['iou'], gt_frac=float(g.mean()))
        rows.append(r)
    return rows


@torch.no_grad()
def evaluate(m, v, sets):
    rows = []
    for s in sets:
        n = len(LAB[s])
        for a in range(0, n, 8):
            ids, xs, tok, y = batch(s, np.arange(a, min(a + 8, n)), v)
            P = F.softmax(m(xs, tok, y.shape[-2:]), 1)[:, 1].float().cpu().numpy()
            rows += metrics_rows(s, ids, P)
    return pd.DataFrame(rows)


def pooled_iou(df):
    return df.tp.sum() / max(df.tp.sum() + df.fp.sum() + df.fn.sum(), 1)


# ---------- vanilla (official TruFor) ----------
vf = os.path.join(OUT, 'metrics_vanilla.csv')
if not os.path.isfile(vf):
    rows = []
    for s in [x for x in TESTS if x in SETS]:
        n = len(LAB[s])
        for a in range(0, n, 16):
            ids = np.arange(a, min(a + 16, n)); rows += metrics_rows(s, ids, np.asarray(VM[s][ids], np.float32))
    dv = pd.DataFrame(rows); dv['score_trufor'] = [float(SC[s][k]) for s, k in zip(dv.set, dv.k)]; dv.to_csv(vf, index=False)

model0, _ = load_trufor(); HEAD = model0.decode_head
NTR = len(LAB['train'])
for seed in [int(x) for x in args.seeds.split(',')]:
    for v in args.variants.split(','):
        tag = f'{v}_s{seed}'; mf = os.path.join(OUT, f'metrics_{tag}.csv')
        if os.path.isfile(mf): print('skip', tag); continue
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        m = Fusion(v, HEAD).to(DEVICE)
        for p in m.head.parameters(): p.requires_grad_(False)
        tr = [p for n_, p in m.named_parameters() if not n_.startswith('head.')]
        opt = torch.optim.AdamW(tr, lr=args.lr, weight_decay=1e-4)
        best = (-1, None, -1); t0 = time.time(); log = []
        for ep in range(args.epochs):
            m.train(); m.head.eval(); order = rng.permutation(NTR); tl = 0; st = 0
            for a in range(0, NTR, args.bs):
                _, xs, tok, y = batch('train', order[a:a + args.bs], v)
                loss = F.cross_entropy(m(xs, tok, y.shape[-2:]), y)
                opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item(); st += 1
                if args.limit and st >= args.limit: break
            m.eval(); viou = pooled_iou(evaluate(m, v, ['val'])); log.append(dict(epoch=ep + 1, loss=tl / st, val_pooled_iou=float(viou)))
            print(f'{tag} ep{ep + 1} loss {tl / st:.4f} val_pooled_iou {viou:.4f} {time.time() - t0:.0f}s', flush=True)
            if viou > best[0]: best = (viou, {k: t.detach().clone() for k, t in m.state_dict().items() if not k.startswith('head.')}, ep + 1)
        m.load_state_dict(best[1], strict=False); m.eval()
        evaluate(m, v, [x for x in TESTS if x in SETS]).to_csv(mf, index=False)
        json.dump(dict(variant=v, seed=seed, trainable=sum(p.numel() for p in tr), best_epoch=best[2], best_val=float(best[0]), log=log,
                       seconds=time.time() - t0), open(os.path.join(OUT, f'log_{tag}.json'), 'w'), indent=1)
print('all done')
