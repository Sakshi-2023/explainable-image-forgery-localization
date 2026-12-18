"""Pre-compute SD1.5-VAE round trips (encode -> decode, no editing) of the train and val images.

real/{id}.png : the authentic photo after one VAE round trip  -> label 'real' (all-zero mask)
fake/{id}.png : the whole inpainted image after one VAE round trip -> same edit mask as the fake
Written to VAE_DIR (default OUT/vae_cache) so it survives a disconnect; existing files are skipped.
"""
import os, numpy as np, pandas as pd, torch
from PIL import Image
from diffusers import AutoencoderKL
from imp_common import OUT, DEVICE

VD = os.environ.get('VAE_DIR', os.path.join(OUT, 'vae_cache')); GEN = os.environ['GEN_DIR']
for d in ['real', 'fake']: os.makedirs(os.path.join(VD, d), exist_ok=True)
g = pd.read_csv(os.path.join(GEN, 'manifest.csv')); g = g[g.qc_ok.astype(bool) & g.split.isin(['train', 'val'])]
vae = AutoencoderKL.from_pretrained('stable-diffusion-v1-5/stable-diffusion-inpainting', subfolder='vae', torch_dtype=torch.float32).to(DEVICE).eval()


@torch.no_grad()
def rt(im):
    w, h = im.size; W, H = w // 8 * 8, h // 8 * 8
    x = torch.tensor(np.asarray(im.crop((0, 0, W, H))).transpose(2, 0, 1).copy(), dtype=torch.float)[None].to(DEVICE) / 127.5 - 1
    y = vae.decode(vae.encode(x).latent_dist.mode()).sample
    out = im.copy(); out.paste(Image.fromarray(((y[0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()), (0, 0)); return out


n = 0
for _, r in g.iterrows():
    for kind, src in [('real', os.path.join(GEN, 'real', f"{r['id']}.png")), ('fake', os.path.join(GEN, 'fake', r['gen'], f"{r['id']}.png"))]:
        dst = os.path.join(VD, kind, f"{r['id']}.png")
        if os.path.isfile(dst): continue
        rt(Image.open(src).convert('RGB')).save(dst); n += 1
        if n % 200 == 0: print(n, 'written', flush=True)
print('vae cache done:', len(os.listdir(os.path.join(VD, 'real'))), 'reals,', len(os.listdir(os.path.join(VD, 'fake'))), 'fakes in', VD)
