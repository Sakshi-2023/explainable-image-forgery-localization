"""Shared helpers: official TruFor loading, CocoGlide manifest, TruFor-paper metrics.

New experiment directory; originals are untouched.
"""
import os, sys, json, types
import numpy as np, pandas as pd, torch
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
BTP = os.path.abspath(os.path.join(ROOT, '..', '..'))
# Paths can be overridden by environment variables (used by the Colab notebook)
REPO = os.environ.get('TRUFOR_REPO', os.path.join(BTP, 'experiments', 'TruFor', 'TruFor_train_test'))
COCO = os.environ.get('COCO_DIR', os.path.join(BTP, 'experiments', 'data', 'cocoglide'))
WEIGHTS = os.environ.get('TRUFOR_WEIGHTS', os.path.join(REPO, 'pretrained_models', 'weights', 'trufor.pth.tar'))
DINO_REPO = os.environ.get('DINO_REPO', os.path.join(BTP, 'experiments', 'dinov2'))
DINO_W = os.environ.get('DINO_WEIGHTS', os.path.join(BTP, 'experiments', 'dino_w', 'dinov2_vits14_pretrain.pth'))
CACHE = os.environ.get('CACHE_DIR', os.path.join(ROOT, 'cache'))
OUT = os.environ.get('OUT_DIR', os.path.join(ROOT, 'results'))
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
os.makedirs(CACHE, exist_ok=True); os.makedirs(OUT, exist_ok=True)
if REPO not in sys.path: sys.path.insert(0, REPO)


def load_trufor():
    cwd = os.getcwd(); os.chdir(REPO)
    from lib.config import config, update_config
    from lib.utils import get_model
    update_config(config, types.SimpleNamespace(experiment='trufor_ph3', opts=['TEST.MODEL_FILE', WEIGHTS], gpu=-1))
    os.chdir(cwd)
    ck = torch.load(WEIGHTS, map_location='cpu', weights_only=False) if 'weights_only' in torch.load.__code__.co_varnames else torch.load(WEIGHTS, map_location='cpu')
    m = get_model(config); m.load_state_dict(ck['state_dict'], strict=True); m.to(DEVICE).eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m, int(ck['epoch'])


def load_rgb(path):
    # identical to TruFor dataset_test.py: RGB uint8 -> float /256
    a = np.array(Image.open(path).convert('RGB'))
    return torch.tensor(a.transpose(2, 0, 1), dtype=torch.float)[None] / 256.0


def manifest():
    t = pd.read_csv(os.path.join(COCO, 'table.csv'))
    rows = []
    for i, r in t.iterrows():
        rows.append(dict(pair=i, label=1, image=os.path.join(COCO, r['fake']), mask=os.path.join(COCO, r['mask'])))
        rows.append(dict(pair=i, label=0, image=os.path.join(COCO, r['real']), mask=''))
    return pd.DataFrame(rows)


def load_mask(p, shape=None):
    if not p:
        return np.zeros(shape, bool)
    return np.array(Image.open(p).convert('L')) > 127


# ---------- TruFor-paper localization metric (robust to single-class cases) ----------
def _extract_gts(gt):
    from metrics import extractGTs
    return extractGTs(gt)


def trufor_f1(pred, gt):
    """Boundary-filtered F1, max(F1, F1 of inverted map); returns (best-threshold, fixed 0.5).
    Equivalent to TruFor metrics.computeLocalizationMetrics but without the 1x1 confusion-matrix crash."""
    g0, g1 = _extract_gts(gt); v = (g0.astype(bool) | g1.astype(bool))
    y = gt[v].astype(bool); s = pred[v]
    o = np.argsort(-s, kind='stable'); y = y[o]; P = y.sum(); N = len(y) - P
    tp = np.concatenate([[0], np.cumsum(y)]); fp = np.concatenate([[0], np.cumsum(~y)])
    fn = P - tp; tn = N - fp
    f = lambda a, b, c: 2 * a / np.maximum(2 * a + b + c, 1e-12)
    F = np.maximum(f(tp, fp, fn), f(fn, tn, tp))  # TruFor: max(F1(map), F1(inverted map))
    k = int(np.sum(s > 0.5))
    return float(F.max()), float(F[k])


def pos_metrics(pred, gt, th=0.5):
    b = pred > th; tp = (b & gt).sum(); fp = (b & ~gt).sum(); fn = (~b & gt).sum()
    return dict(f1_pos=2 * tp / max(2 * tp + fp + fn, 1), iou=tp / max(tp + fp + fn, 1), tp=int(tp), fp=int(fp), fn=int(fn))


def paired_bootstrap(a, b, B=5000, seed=0):
    """Mean difference a-b with 95% percentile CI over paired items."""
    a, b = np.asarray(a, float), np.asarray(b, float); d = a - b
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(d), (B, len(d)))
    bs = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
