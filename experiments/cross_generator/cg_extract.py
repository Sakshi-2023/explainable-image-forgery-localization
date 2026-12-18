"""D1 step 1: unified manifest, frozen TruFor pass (vanilla outputs + backbone features) and DINOv2 tokens,
written per test set as on-disk memmaps.  Env: GEN_DIR (D0 output), plus the common.py env vars."""
import os, time, numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image
from common import *

GEN = os.environ['GEN_DIR']
SETS = ['train', 'val', 'test_in', 'test_sd2', 'test_sdxl', 'test_lama', 'test_coco']
torch.set_num_threads(os.cpu_count())

# ---------- manifest ----------
g = pd.read_csv(os.path.join(GEN, 'manifest.csv')); g = g[g.qc_ok.astype(bool)]
rows = []
for _, r in g.iterrows():
    rows.append(dict(set=r['split'], label=1, image=os.path.join(GEN, 'fake', r['gen'], f"{r['id']}.png"), mask=os.path.join(GEN, 'mask', f"{r['id']}.png"), src=int(r['id'])))
    rows.append(dict(set=r['split'], label=0, image=os.path.join(GEN, 'real', f"{r['id']}.png"), mask='', src=int(r['id'])))
cg = manifest()  # CocoGlide 512 fakes + 512 reals, unseen generator (GLIDE)
if os.environ.get('CG_COCO_LIMIT'): cg = cg.head(int(os.environ['CG_COCO_LIMIT']))  # smoke tests only
for _, r in cg.iterrows():
    rows.append(dict(set='test_coco', label=int(r['label']), image=r['image'], mask=r['mask'], src=int(r['pair'])))
man = pd.DataFrame(rows)
man['k'] = man.groupby('set').cumcount()
assert not (set(man[man.set == 'train'].src) & set(man[man.set.str.startswith('test') & (man.set != 'test_coco')].src)), 'source overlap'
man.to_csv(os.path.join(CACHE, 'cg_manifest.csv'), index=False)
print(man.groupby(['set', 'label']).size())

# ---------- models ----------
model, ep = load_trufor(); print('TruFor epoch', ep)
feats = {}; model.backbone.register_forward_hook(lambda m, i, o: feats.__setitem__('x', o))
dino = torch.hub.load(DINO_REPO, 'dinov2_vits14', source='local', pretrained=False)
dino.load_state_dict(torch.load(DINO_W, map_location='cpu'), strict=True); dino.to(DEVICE).eval()
mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
C = [64, 128, 320, 512]; ST = [4, 8, 16, 32]; mm = lambda name, shape, dt: np.lib.format.open_memmap(os.path.join(CACHE, name), mode='w+', dtype=dt, shape=shape)

t0 = time.time()
for s in SETS:
    if os.path.isfile(os.path.join(CACHE, f'{s}.done')): print('skip', s); continue
    sub = man[man.set == s]; n = len(sub)
    if n == 0: print('empty set, skipped:', s); continue
    H, W = np.array(Image.open(sub.image.iloc[0])).shape[:2]
    Fm = [mm(f'{s}_f{k}.npy', (n, C[k], H // ST[k], W // ST[k]), np.float16) for k in range(4)]
    Vm = mm(f'{s}_vmap.npy', (n, H, W), np.float16); Mm = mm(f'{s}_mask.npy', (n, H, W), np.uint8)
    Dm = mm(f'{s}_dino.npy', (n, 384, 37, 37), np.float16); score = np.zeros(n, np.float32)
    with torch.no_grad():
        for j, (_, r) in enumerate(sub.iterrows()):
            rgb = load_rgb(r['image']).to(DEVICE); assert rgb.shape[-2:] == (H, W), (r['image'], rgb.shape)
            out, conf, det, _ = model(rgb)
            for k in range(4): Fm[k][j] = feats['x'][k][0].cpu().numpy().astype(np.float16)
            Vm[j] = F.softmax(out[0], 0)[1].cpu().numpy(); score[j] = torch.sigmoid(det).item()
            Mm[j] = load_mask(r['mask'] if r['label'] == 1 else '', (H, W))
            x = (F.interpolate(rgb * 256.0 / 255.0, size=518, mode='bilinear', align_corners=False) - mean) / std
            Dm[j] = dino.forward_features(x)['x_norm_patchtokens'][0].T.reshape(384, 37, 37).cpu().numpy()
    for a in Fm + [Vm, Mm, Dm]: a.flush()
    np.save(os.path.join(CACHE, f'{s}_score.npy'), score); open(os.path.join(CACHE, f'{s}.done'), 'w').close()
    print(s, n, f'{time.time() - t0:.0f}s', flush=True)
