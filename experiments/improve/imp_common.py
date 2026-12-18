"""Improvement experiments: shared pieces.

- DINO stream: any DINOv2 hub model (vits14, vitb14_reg, ...), frozen or with LoRA on every block's qkv projection
  (DinoLizer v2 / DINOv3-IML style), tokens at 518 px -> 37x37.
- Fusion: the D1 zero-init adapter, generalised to the DINO width (384 for S, 768 for B).
- Degradation augmentation (DinoLizer-style): JPEG 50-100 (sometimes double), down/up resampling (to 256 px and
  other scales), light blur / noise, horizontal flip.
"""
import os, sys, io, math, random, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image, ImageFilter
HERE = os.path.dirname(os.path.abspath(__file__))
for p in [HERE, os.path.join(HERE, '..', 'explainability'), os.path.join(HERE, '..', 'cross_generator')]:
    if p not in sys.path: sys.path.insert(0, p)
from xai_common import *  # noqa  (Model, Fusion, load_trufor, load_rgb, load_mask, manifest, metrics, DEVICE, ...)

DINO_DIM = {'vits14': 384, 'vits14_reg': 384, 'vitb14': 768, 'vitb14_reg': 768}
DINO_URL = {'vits14': 'dinov2_vits14/dinov2_vits14_pretrain.pth', 'vits14_reg': 'dinov2_vits14/dinov2_vits14_reg4_pretrain.pth',
            'vitb14': 'dinov2_vitb14/dinov2_vitb14_pretrain.pth', 'vitb14_reg': 'dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth'}


class LoRALinear(nn.Module):
    def __init__(self, base, r=16, alpha=16):
        super().__init__()
        self.base = base; self.A = nn.Linear(base.in_features, r, bias=False); self.B = nn.Linear(r, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5)); nn.init.zeros_(self.B.weight); self.s = alpha / r
    def forward(self, x): return self.base(x) + self.B(self.A(x)) * self.s


class DinoStream(nn.Module):
    def __init__(self, arch='vits14', lora_r=0, weights_dir=None):
        super().__init__()
        self.arch = arch; self.dim = DINO_DIM[arch]
        self.m = torch.hub.load(DINO_REPO, f'dinov2_{arch}', source='local', pretrained=False)
        wd = weights_dir or os.path.dirname(DINO_W); wf = os.path.join(wd, os.path.basename(DINO_URL[arch]))
        self.m.load_state_dict(torch.load(wf, map_location='cpu'), strict=True)
        for p in self.m.parameters(): p.requires_grad_(False)
        self.lora = lora_r > 0
        if self.lora:
            for b in self.m.blocks: b.attn.qkv = LoRALinear(b.attn.qkv, lora_r, lora_r)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)); self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(self, rgb):
        x = (F.interpolate(rgb * 256.0 / 255.0, size=518, mode='bilinear', align_corners=False) - self.mean) / self.std
        with torch.set_grad_enabled(self.lora and torch.is_grad_enabled()):
            t = self.m.forward_features(x)['x_norm_patchtokens']
        return t.transpose(1, 2).reshape(rgb.shape[0], self.dim, 37, 37)
    def trainable(self): return [p for n, p in self.named_parameters() if p.requires_grad]
    def lora_state(self): return {k: v.detach().cpu() for k, v in self.state_dict().items() if '.A.' in k or '.B.' in k}


class DinoBranchW(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.red = nn.Sequential(nn.Conv2d(dim, 128, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.h = nn.ModuleList([conv(128, c) for c in BCH])
    def forward(self, t, xs):
        t = self.red(t)
        return [h(F.interpolate(t, size=x.shape[-2:], mode='bilinear', align_corners=False)) for h, x in zip(self.h, xs)]


class FusionW(Fusion):
    def __init__(self, dim, head):
        super().__init__('dino', head); self.branch = DinoBranchW(dim)


class Net:
    """TruFor (frozen) + DINO stream + FusionW: same interface as xai_common.Model (prob, conf, feats, logits)."""
    def __init__(self, trufor, dino, fusion):
        self.m, self.dino, self.fusion, self.v = trufor, dino, fusion, 'dinoW'
    feats = Model.feats; conf = Model.conf
    def logits(self, xs, rgb): return self.fusion(xs, self.dino(rgb), rgb.shape[-2:])
    @torch.no_grad()
    def prob(self, rgb, bs=4):
        return torch.cat([F.softmax(self.logits(self.feats(rgb[a:a + bs]), rgb[a:a + bs]), 1)[:, 1] for a in range(0, rgb.shape[0], bs)])


def augment(im, mask, rng):
    """PIL RGB + bool mask -> augmented (geometry only via flip; masks follow)."""
    if rng.random() < 0.5: im = im.transpose(Image.FLIP_LEFT_RIGHT); mask = mask[:, ::-1].copy()
    w, h = im.size
    if rng.random() < 0.3:  # down/up resampling, including the 256 px regime of CocoGlide
        s = rng.choice([0.5, 0.5, 0.625, 0.75]); m = rng.choice([Image.BILINEAR, Image.BICUBIC, Image.LANCZOS])
        im = im.resize((round(w * s), round(h * s)), m).resize((w, h), m)
    if rng.random() < 0.1: im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.2)))
    if rng.random() < 0.1:
        a = np.asarray(im, np.float32) + rng.normal(0, rng.uniform(1, 4), (h, w, 3)); im = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    for _ in range(2 if rng.random() < 0.25 else 1):
        if rng.random() < 0.5:
            b = io.BytesIO(); im.save(b, 'JPEG', quality=int(rng.integers(50, 101))); b.seek(0); im = Image.open(b).convert('RGB')
    return im, mask


def to_t(im): return torch.tensor(np.asarray(im).transpose(2, 0, 1).copy(), dtype=torch.float)[None] / 256.0


def dice_loss(logits, y, eps=1.0):
    p = F.softmax(logits, 1)[:, 1]; y = y.float()
    return 1 - ((2 * (p * y).sum((1, 2)) + eps) / (p.sum((1, 2)) + y.sum((1, 2)) + eps)).mean()
