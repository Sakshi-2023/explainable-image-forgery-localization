"""Explainability phase: shared model wrappers.

- Frozen official TruFor ("vanilla") and frozen TruFor + frozen DINOv2 + trained zero-init fusion adapter ("dino"),
  the D1 design copied verbatim from cross_generator/cg_train.py so a re-trained adapter is the same model.
- Explanation methods: the localization map itself (pred), TruFor confidence map (conf), Seg-Grad-CAM on backbone
  stages 3/4, and authentic-restoration occlusion (patches of the fake replaced by the paired real pixels).
"""
import os, sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
for p in [HERE, os.path.join(HERE, '..', 'cross_generator')]:
    if p not in sys.path: sys.path.insert(0, p)
from common import *  # noqa: F401,F403  (load_trufor, load_rgb, load_mask, manifest, trufor_f1, pos_metrics, DEVICE, ...)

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


class Fusion(nn.Module):  # identical to cross_generator/cg_train.py
    def __init__(self, v, head):
        super().__init__()
        self.v = v; self.head = head; self.branch = DinoBranch() if v == 'dino' else None
        self.fuse = nn.ModuleList([nn.Conv2d(c + b, c, 1) for c, b in zip(CH, BCH)])
        for f in self.fuse: nn.init.zeros_(f.weight); nn.init.zeros_(f.bias)
    def forward(self, xs, tok, size):
        bs = self.branch(tok, xs) if self.branch is not None else [torch.zeros(x.shape[0], b, *x.shape[-2:], device=x.device) for b, x in zip(BCH, xs)]
        xs = [x + f(torch.cat([x, b], 1)) for x, b, f in zip(xs, bs, self.fuse)]
        return F.interpolate(self.head(xs), size=size, mode='bilinear', align_corners=False)


def load_dino():
    d = torch.hub.load(DINO_REPO, 'dinov2_vits14', source='local', pretrained=False)
    d.load_state_dict(torch.load(DINO_W, map_location='cpu'), strict=True); d.to(DEVICE).eval()
    for p in d.parameters(): p.requires_grad_(False)
    return d


_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); _STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@torch.no_grad()
def dino_tokens(dino, rgb):
    """Same preprocessing as cg_extract.py (518 px -> 37x37 tokens)."""
    x = (F.interpolate(rgb * 256.0 / 255.0, size=518, mode='bilinear', align_corners=False) - _MEAN.to(rgb.device)) / _STD.to(rgb.device)
    return dino.forward_features(x)['x_norm_patchtokens'].transpose(1, 2).reshape(rgb.shape[0], 384, 37, 37)


class Model:
    """Uniform interface over vanilla TruFor and the D1 dino adapter. rgb: (B,3,H,W) float in TruFor scale (/256)."""
    def __init__(self, trufor, variant='vanilla', fusion=None, dino=None):
        self.m, self.v, self.fusion, self.dino = trufor, variant, fusion, dino

    @torch.no_grad()
    def feats(self, rgb):
        m = self.m; modal = m.dncnn(rgb)
        if m.np_out_ch == 1: modal = torch.tile(modal, (3, 1, 1))
        x = m.prepro(rgb) if getattr(m, 'prepro', None) is not None else rgb
        return list(m.backbone(x, modal))

    def logits(self, xs, rgb):
        size = rgb.shape[-2:]
        if self.v == 'vanilla':
            return F.interpolate(self.m.decode_head(xs), size=size, mode='bilinear', align_corners=False)
        return self.fusion(xs, dino_tokens(self.dino, rgb), size)

    @torch.no_grad()
    def prob(self, rgb, bs=4):
        out = []
        for a in range(0, rgb.shape[0], bs):
            r = rgb[a:a + bs]; out.append(F.softmax(self.logits(self.feats(r), r), 1)[:, 1])
        return torch.cat(out)

    @torch.no_grad()
    def conf(self, rgb):
        """TruFor reliability map (sigmoid). Computed from the unfused TruFor features for both variants."""
        c = self.m.decode_head_conf(self.feats(rgb))
        return torch.sigmoid(F.interpolate(c, size=rgb.shape[-2:], mode='bilinear', align_corners=False))[:, 0]

    def gradcam(self, rgb, stages=(2, 3)):
        """Seg-Grad-CAM (Vinogradova et al. 2020): target = sum over the predicted-fake region of (logit_fake - logit_real);
        region = pixels with p>0.5, or the top 1% if none. Returns {stage: (H,W) map in [0,1]}."""
        xs = [x.detach().clone().requires_grad_(True) for x in self.feats(rgb)]
        with torch.enable_grad():
            lg = self.logits(xs, rgb); p = F.softmax(lg, 1)[0, 1].detach()
            reg = p > 0.5
            if reg.sum() == 0: reg = p >= torch.quantile(p.flatten(), 0.99)
            tgt = (lg[0, 1] - lg[0, 0])[reg].sum()
            grads = torch.autograd.grad(tgt, [xs[s] for s in stages])
        out = {}
        for s, g in zip(stages, grads):
            w = g.mean((2, 3), keepdim=True); cam = F.relu((w * xs[s].detach()).sum(1, keepdim=True))
            cam = F.interpolate(cam, size=rgb.shape[-2:], mode='bilinear', align_corners=False)[0, 0]
            out[s] = (cam / cam.max().clamp_min(1e-12)).cpu().numpy()
        return out

    def occlusion(self, fake, real, grid=8, bs=4):
        """Authentic-restoration occlusion: restore each of grid x grid patches to the paired real pixels and record
        the drop in fake mass (mean fake probability over the image). In-distribution 'deletion' (no blur/grey fill)."""
        H, W = fake.shape[-2:]; ph, pw = H // grid, W // grid
        base = self.prob(fake).mean().item(); imgs = []
        for i in range(grid):
            for j in range(grid):
                x = fake.clone(); x[..., i * ph:(i + 1) * ph, j * pw:(j + 1) * pw] = real[..., i * ph:(i + 1) * ph, j * pw:(j + 1) * pw]; imgs.append(x)
        s = self.prob(torch.cat(imgs), bs).mean((1, 2)).cpu().numpy()
        drop = np.maximum(base - s, 0).reshape(grid, grid)
        sal = np.kron(drop, np.ones((ph, pw)))
        sal = np.pad(sal, ((0, H - sal.shape[0]), (0, W - sal.shape[1])), mode='edge')
        return sal / max(sal.max(), 1e-12)
