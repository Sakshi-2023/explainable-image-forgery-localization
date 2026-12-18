"""Step 1: official TruFor on all 1,024 CocoGlide images (native 256x256; GPU if available).
Saves vanilla outputs (map, conf, score) and caches the frozen CMX backbone features
(the inputs of the localization head) so that controlled variants can be trained cheaply.
DINOv2 tokens are cached separately by dino_cache.py."""
import os, time, json, numpy as np, torch, torch.nn.functional as F
from common import *

torch.manual_seed(0); torch.set_num_threads(os.cpu_count())
man = manifest()
model, epoch = load_trufor(); print('TruFor epoch', epoch)

feats = {}
model.backbone.register_forward_hook(lambda m, i, o: feats.__setitem__('x', o))
N = len(man); C = [64, 128, 320, 512]; S = [64, 32, 16, 8]
F_cache = [np.zeros((N, c, s, s), np.float16) for c, s in zip(C, S)]
maps = np.zeros((N, 256, 256), np.float16); confs = np.zeros((N, 256, 256), np.float16); scores = np.zeros(N, np.float32)
t0 = time.time()
with torch.no_grad():
    for i, r in man.iterrows():
        rgb = load_rgb(r['image']).to(DEVICE); assert rgb.shape[-2:] == (256, 256)
        out, conf, det, _ = model(rgb)
        for k in range(4): F_cache[k][i] = feats['x'][k][0].cpu().numpy().astype(np.float16)
        maps[i] = F.softmax(out[0], 0)[1].cpu().numpy(); confs[i] = torch.sigmoid(conf[0, 0]).cpu().numpy(); scores[i] = torch.sigmoid(det).item()
        if i % 100 == 0: print(i, f'{time.time() - t0:.0f}s', flush=True)
np.savez(os.path.join(CACHE, 'trufor_feats.npz'), *F_cache)
np.savez_compressed(os.path.join(CACHE, 'vanilla_outputs.npz'), map=maps, conf=confs, score=scores)
man.to_csv(os.path.join(CACHE, 'manifest.csv'), index=False)
print('TruFor pass done', f'{time.time() - t0:.0f}s')

