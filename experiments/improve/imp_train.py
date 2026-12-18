"""Train an improved adapter ON THE FLY (features are recomputed every step, so augmentation is possible).

Variants (pass flags):
  --dino vits14 --lora 0           frozen DINOv2-S (as D1)  + augmentation + Dice   -> "aug"
  --dino vitb14_reg --lora 16      DINOv2-B (registers) with LoRA r=16 on qkv + aug + Dice  -> "lora_b"
  ... --vae_p 0.3 --hard_val       + VAE round-trip images (real ones labelled real) and selection on clean + JPEG-75
                                   + VAE-real validation images  -> "lora_b_v2" (needs vae_cache.py first)
Same data as D1 (SD1.5 paste-back train, val for checkpoint selection on clean images).
Saves OUT/imp_{name}.pt (fusion + LoRA weights) and OUT/imp_{name}.json (log). Resumes per epoch.
"""
import os, io, json, time, argparse, numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image
from imp_common import *

ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True); ap.add_argument('--dino', default='vits14'); ap.add_argument('--lora', type=int, default=0)
ap.add_argument('--epochs', type=int, default=8); ap.add_argument('--bs', type=int, default=4); ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--lr_lora', type=float, default=2e-4); ap.add_argument('--no_aug', action='store_true'); ap.add_argument('--dice', type=float, default=1.0)
ap.add_argument('--vae_p', type=float, default=0.0); ap.add_argument('--hard_val', action='store_true')
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args()
CK = os.path.join(OUT, f'imp_{args.name}.pt'); LG = os.path.join(OUT, f'imp_{args.name}.json'); TMP = os.path.join(OUT, f'imp_{args.name}_last.pt')
if os.path.isfile(LG) and json.load(open(LG)).get('finished'): print('finished already', CK); raise SystemExit

VD = os.environ.get('VAE_DIR', os.path.join(OUT, 'vae_cache'))
GEN = os.environ['GEN_DIR']; g = pd.read_csv(os.path.join(GEN, 'manifest.csv')); g = g[g.qc_ok.astype(bool)]
def items(split):
    sub = g[g.split == split]; sub = sub.head(args.limit) if args.limit else sub; out = []
    for _, r in sub.iterrows():
        out += [(os.path.join(GEN, 'fake', r['gen'], f"{r['id']}.png"), os.path.join(GEN, 'mask', f"{r['id']}.png"), os.path.join(VD, 'fake', f"{r['id']}.png")),
                (os.path.join(GEN, 'real', f"{r['id']}.png"), '', os.path.join(VD, 'real', f"{r['id']}.png"))]
    return out
TR, VA = items('train'), items('val')
if args.vae_p > 0: assert all(os.path.isfile(t[2]) for t in TR), 'run vae_cache.py first'
# validation entries: (image, mask, mode) with mode clean | jpeg75 | vae
VAL = [(a, b, 'clean') for a, b, _ in VA]
if args.hard_val: VAL += [(a, b, 'jpeg75') for a, b, _ in VA] + [(c, '', 'vae') for a, b, c in VA if b == '']
print('train', len(TR), 'val', len(VAL))

torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
trufor, _ = load_trufor(); dino = DinoStream(args.dino, args.lora).to(DEVICE)
fu = FusionW(dino.dim, trufor.decode_head).to(DEVICE)
for p in fu.head.parameters(): p.requires_grad_(False)
net = Net(trufor, dino, fu)
groups = [dict(params=[p for n, p in fu.named_parameters() if not n.startswith('head.')], lr=args.lr)]
if args.lora: groups.append(dict(params=dino.trainable(), lr=args.lr_lora))
opt = torch.optim.AdamW(groups, weight_decay=1e-4); scaler = torch.cuda.amp.GradScaler(enabled=DEVICE == 'cuda')
print('trainable params', sum(p.numel() for gr in groups for p in gr['params']))


def state(): return dict(fusion={k: v.detach().cpu() for k, v in fu.state_dict().items() if not k.startswith('head.')}, lora=dino.lora_state(), arch=args.dino, lora_r=args.lora)


log = dict(args=vars(args), epochs=[]); best = -1; ep0 = 0
if os.path.isfile(TMP):
    t = torch.load(TMP, map_location='cpu'); fu.load_state_dict(t['state']['fusion'], strict=False); dino.load_state_dict(t['state']['lora'], strict=False)
    opt.load_state_dict(t['opt']); log = t['log']; best = t['best']; ep0 = t['epoch']; rng = np.random.default_rng(args.seed + ep0); print('resumed at epoch', ep0)


def load_pair(img, msk, aug, alt=''):
    if args.vae_p > 0 and alt and rng.random() < args.vae_p: img = alt  # VAE round trip: same mask (all-zero for reals)
    im = Image.open(img).convert('RGB'); m = load_mask(msk, im.size[::-1])
    if aug: im, m = augment(im, m, rng)
    return to_t(im), torch.from_numpy(np.ascontiguousarray(m).astype(np.int64))[None]


@torch.no_grad()
def val_iou():
    fu.eval(); tp = fp = fn = 0
    for img, msk, mode in VAL:
        if mode == 'jpeg75':
            b_ = io.BytesIO(); Image.open(img).convert('RGB').save(b_, 'JPEG', quality=75); b_.seek(0); im = Image.open(b_).convert('RGB')
            x, y = to_t(im), torch.from_numpy(load_mask(msk, im.size[::-1]).astype(np.int64))[None]
        else: x, y = load_pair(img, msk, False)
        x = x.to(DEVICE); y = y.to(DEVICE).bool()
        b = net.prob(x) > 0.5; tp += (b & y).sum().item(); fp += (b & ~y).sum().item(); fn += (~b & y).sum().item()
    return tp / max(tp + fp + fn, 1)


t0 = time.time()
for ep in range(ep0, args.epochs):
    fu.train(); fu.head.eval(); order = rng.permutation(len(TR)); tl = st = 0
    for a in range(0, len(order), args.bs):
        xs_, ys_ = zip(*[load_pair(TR[i][0], TR[i][1], not args.no_aug, TR[i][2]) for i in order[a:a + args.bs]])
        x = torch.cat(xs_).to(DEVICE); y = torch.cat(ys_).to(DEVICE)
        with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=DEVICE == 'cuda'):
            feats = net.feats(x); lg = net.logits(feats, x)
        lg = lg.float(); loss = F.cross_entropy(lg, y) + args.dice * dice_loss(lg, y)
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tl += loss.item(); st += 1
        if st % 100 == 0: print(f'  ep{ep + 1} step {st} loss {tl / st:.4f} {time.time() - t0:.0f}s', flush=True)
    v = val_iou(); log['epochs'].append(dict(epoch=ep + 1, loss=tl / st, val_pooled_iou=float(v)))
    print(f'ep{ep + 1} loss {tl / st:.4f} val_pooled_iou {v:.4f} {time.time() - t0:.0f}s', flush=True)
    if v > best: best = v; torch.save(state(), CK); log['best_epoch'] = ep + 1; log['best_val'] = float(v)
    torch.save(dict(state=state(), opt=opt.state_dict(), log=log, best=best, epoch=ep + 1), TMP)
log['finished'] = True; json.dump(log, open(LG, 'w'), indent=1)
if os.path.isfile(TMP): os.remove(TMP)
print('saved', CK, 'best val', round(best, 4))
