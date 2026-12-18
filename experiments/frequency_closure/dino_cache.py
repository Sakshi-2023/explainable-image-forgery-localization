"""Cache frozen DINOv2-ViT-S/14 patch tokens (official repo commit 7764ea0, official weights), loaded locally."""
import os, numpy as np, torch, torch.nn.functional as F
from common import *
torch.set_num_threads(os.cpu_count())
man = pd.read_csv(os.path.join(CACHE, 'manifest.csv'))
dino = torch.hub.load(DINO_REPO, 'dinov2_vits14', source='local', pretrained=False)
dino.load_state_dict(torch.load(DINO_W, map_location='cpu'), strict=True); dino.to(DEVICE).eval()
mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
tok = np.zeros((len(man), 384, 16, 16), np.float16)
with torch.no_grad():
    for i, r in man.iterrows():
        x = load_rgb(r['image']).to(DEVICE) * 256.0 / 255.0
        x = (F.interpolate(x, size=224, mode='bilinear', align_corners=False) - mean) / std
        tok[i] = dino.forward_features(x)['x_norm_patchtokens'][0].T.reshape(384, 16, 16).cpu().numpy()
np.save(os.path.join(CACHE, 'dino_tokens.npy'), tok); print('dino done', tok.shape)
