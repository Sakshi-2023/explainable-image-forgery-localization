"""Explainability step 1: re-train the D1 `dino` adapter (D1 kept no weights) and SAVE it.

Same data (SD1.5 train/val of the D0 set), same frozen features, same optimiser/epochs/selection as cg_train.py.
Writes OUT_DIR/adapter_dino_s{seed}.pt and a log with val pooled IoU (compare with D1 log_dino_s{seed}.json).
Env: GEN_DIR plus the common.py env vars.
"""
import os, json, time, argparse, numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image
from xai_common import *

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--epochs', type=int, default=8)
ap.add_argument('--bs', type=int, default=4); ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--limit', type=int, default=0, help='smoke test: images per split')
args = ap.parse_args()
GEN = os.environ['GEN_DIR']; ck = os.path.join(OUT, f'adapter_dino_s{args.seed}.pt')
if os.path.isfile(ck): print('exists', ck); raise SystemExit

g = pd.read_csv(os.path.join(GEN, 'manifest.csv')); g = g[g.qc_ok.astype(bool)]
rows = []
for s in ['train', 'val']:
    sub = g[g.split == s]
    if args.limit: sub = sub.head(args.limit)
    for _, r in sub.iterrows():
        rows.append(dict(set=s, label=1, image=os.path.join(GEN, 'fake', r['gen'], f"{r['id']}.png"), mask=os.path.join(GEN, 'mask', f"{r['id']}.png")))
        rows.append(dict(set=s, label=0, image=os.path.join(GEN, 'real', f"{r['id']}.png"), mask=''))
man = pd.DataFrame(rows); print(man.groupby(['set', 'label']).size())

trufor, _ = load_trufor(); dino = load_dino(); M = Model(trufor)
ST = [4, 8, 16, 32]; mm = lambda n, sh, dt: np.lib.format.open_memmap(os.path.join(CACHE, n), mode='w+', dtype=dt, shape=sh)
FE, DI, MK = {}, {}, {}; t0 = time.time()
for s in ['train', 'val']:
    sub = man[man.set == s]; n = len(sub); H, W = np.array(Image.open(sub.image.iloc[0])).shape[:2]
    FE[s] = [mm(f'x_{s}_f{k}.npy', (n, CH[k], H // ST[k], W // ST[k]), np.float16) for k in range(4)]
    DI[s] = mm(f'x_{s}_dino.npy', (n, 384, 37, 37), np.float16); MK[s] = mm(f'x_{s}_mask.npy', (n, H, W), np.uint8)
    for j, (_, r) in enumerate(sub.iterrows()):
        rgb = load_rgb(r['image']).to(DEVICE); xs = M.feats(rgb)
        for k in range(4): FE[s][k][j] = xs[k][0].cpu().numpy().astype(np.float16)
        DI[s][j] = dino_tokens(dino, rgb)[0].cpu().numpy(); MK[s][j] = load_mask(r['mask'] if r['label'] == 1 else '', (H, W))
    print('features', s, n, f'{time.time() - t0:.0f}s', flush=True)


def batch(s, ids):
    ids = np.sort(ids)
    xs = [torch.from_numpy(np.asarray(f[ids], np.float32)).to(DEVICE) for f in FE[s]]
    return xs, torch.from_numpy(np.asarray(DI[s][ids], np.float32)).to(DEVICE), torch.from_numpy(np.asarray(MK[s][ids], np.int64)).to(DEVICE)


@torch.no_grad()
def val_iou(m):
    tp = fp = fn = 0; n = len(MK['val'])
    for a in range(0, n, 8):
        xs, tok, y = batch('val', np.arange(a, min(a + 8, n)))
        b = F.softmax(m(xs, tok, y.shape[-2:]), 1)[:, 1] > 0.5; g = y.bool()
        tp += (b & g).sum().item(); fp += (b & ~g).sum().item(); fn += (~b & g).sum().item()
    return tp / max(tp + fp + fn, 1)


torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
m = Fusion('dino', trufor.decode_head).to(DEVICE)
for p in m.head.parameters(): p.requires_grad_(False)
tr = [p for n_, p in m.named_parameters() if not n_.startswith('head.')]
opt = torch.optim.AdamW(tr, lr=args.lr, weight_decay=1e-4); NTR = len(MK['train']); best = (-1, None, -1); log = []
for ep in range(args.epochs):
    m.train(); m.head.eval(); order = rng.permutation(NTR); tl = st = 0
    for a in range(0, NTR, args.bs):
        xs, tok, y = batch('train', order[a:a + args.bs])
        loss = F.cross_entropy(m(xs, tok, y.shape[-2:]), y); opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item(); st += 1
    m.eval(); v = val_iou(m); log.append(dict(epoch=ep + 1, loss=tl / st, val_pooled_iou=float(v)))
    print(f'ep{ep + 1} loss {tl / st:.4f} val_pooled_iou {v:.4f} {time.time() - t0:.0f}s', flush=True)
    if v > best[0]: best = (v, {k: t.detach().cpu().clone() for k, t in m.state_dict().items() if not k.startswith('head.')}, ep + 1)
torch.save(best[1], ck)
json.dump(dict(seed=args.seed, best_epoch=best[2], best_val=float(best[0]), log=log), open(ck.replace('.pt', '.json'), 'w'), indent=1)
print('saved', ck, 'best val pooled IoU', round(best[0], 4))
