"""Builds Explainability_Colab.ipynb from the local scripts (single source of truth)."""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); CG = os.path.join(H, '..', 'cross_generator')
md = lambda s: dict(cell_type='markdown', metadata={}, source=s)
code = lambda s: dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s)
wf = lambda name, path: code(f'%%writefile /content/xai/{name}\n' + open(path, encoding='utf-8').read())
cells = [
 md("""# Explainability phase: are TruFor's (and the DINOv2 adapter's) explanations faithful? (Colab T4, about 1.5-2 h)

**Models:** frozen official TruFor (`vanilla`) and frozen TruFor + frozen DINOv2-S/14 + zero-init fusion adapter (`dino`, D1 design). D1 kept no weights, so the adapter is retrained once (seed 0, same recipe) and saved to Drive.

**Explanations per fake image:** the localization map itself (`pred`), Seg-Grad-CAM on backbone stages 3 / 4 (`gc3`, `gc4`), authentic-restoration occlusion (`occ`: an 8x8 grid of patches, each restored to the paired real pixels), and TruFor's confidence map (scored as calibration).

**Scores:**
- **Plausibility vs the GT mask:** energy-in-GT, pointing hit, saliency AUC, top-k IoU.
- **Faithfulness:** restoration-deletion AUC (restore the top-ranked pixels to authentic; lower = more faithful), compared with random and GT-oracle orders.
- **Stability:** maps on PNG vs a JPEG-75 copy.
- **Calibration:** does low confidence flag the model's own pixel errors?
- **CocoGlide paste-back counterfactual:** real pixels outside the mask, fake inside.

**Sets:** test_in (SD1.5), test_sdxl, test_lama, CocoGlide; 60 fakes each, plus 30 reals.

Results go to Drive: `xai_summary.json`, `XAI_TABLES.md`, `deletion_curves.png`, `figs/`. Every step resumes after a disconnect."""),
 code("""import torch
assert torch.cuda.is_available(), 'No CUDA GPU. Use Runtime > Change runtime type > T4 GPU, then restart.'
print('GPU:', torch.cuda.get_device_name(0))
from google.colab import drive; drive.mount('/content/drive')
import os
DRIVE_IN = '/content/drive/MyDrive/BTP'   # folder with CocoGlide.zip and TruFor_weights.zip
GEN_DRIVE = '/content/drive/MyDrive/BTP/experiments/gen_inpaint/data'
OUT_DIR = '/content/drive/MyDrive/BTP/experiments/explainability/results'; os.makedirs(OUT_DIR, exist_ok=True)
os.environ.update(TRUFOR_REPO='/content/TruFor/TruFor_train_test', COCO_DIR='/content/data/cocoglide',
                  DINO_REPO='/content/dinov2', DINO_WEIGHTS='/content/dino_w/dinov2_vits14_pretrain.pth',
                  CACHE_DIR='/content/cache', OUT_DIR=OUT_DIR, GEN_DIR='/content/gen')
os.environ['TRUFOR_WEIGHTS'] = os.environ['TRUFOR_REPO'] + '/pretrained_models/weights/trufor.pth.tar'
os.makedirs('/content/cache', exist_ok=True); os.makedirs('/content/xai', exist_ok=True)
import shutil; print(f"free disk {shutil.disk_usage('/content').free / 1e9:.0f} GB (needs about 20)")"""),
 code("""%cd /content
!test -d TruFor || git clone -q https://github.com/grip-unina/TruFor.git
!cd TruFor && git checkout -q ae54475df6f41a491d7615100feb19263dec13f7 && git rev-parse HEAD
!test -d dinov2 || git clone -q https://github.com/facebookresearch/dinov2.git
!cd dinov2 && git checkout -q 7764ea0f912e53c92e82eb78a2a1631e92725fc8 && git rev-parse HEAD
!mkdir -p dino_w && test -f dino_w/dinov2_vits14_pretrain.pth || wget -q -O dino_w/dinov2_vits14_pretrain.pth https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
!pip -q install yacs "timm==0.9.16"
!mkdir -p /content/data/cocoglide TruFor/TruFor_train_test/pretrained_models
!unzip -q -n "{DRIVE_IN}/CocoGlide.zip" -d /content/data/cocoglide
!unzip -q -n "{DRIVE_IN}/TruFor_weights.zip" -d TruFor/TruFor_train_test/pretrained_models/
print('repos, weights, CocoGlide ready')"""),
 code("""# Copy the generated dataset from Drive in parallel. Only the QC-passed files the run uses; resumable; shows progress.
# (rsync of thousands of small files over the Drive mount is very slow and can outlast Colab's idle timeout.)
import os, shutil, time, pandas as pd
from concurrent.futures import ThreadPoolExecutor
SRC, DST = GEN_DRIVE, '/content/gen'
if os.path.isfile(f'{DST}/COPY_DONE'): print('already copied')
else:
    os.makedirs(DST, exist_ok=True); shutil.copy(f'{SRC}/manifest.csv', f'{DST}/manifest.csv')
    g = pd.read_csv(f'{DST}/manifest.csv'); g = g[g.qc_ok.astype(bool)]
    files = sorted({p for _, r in g.iterrows() for p in (f"real/{r['id']}.png", f"mask/{r['id']}.png", f"fake/{r['gen']}/{r['id']}.png")})
    todo = [f for f in files if not os.path.isfile(f'{DST}/{f}')]
    print(len(files), 'files needed,', len(todo), 'to copy')
    def cp(f):
        os.makedirs(os.path.dirname(f'{DST}/{f}'), exist_ok=True); shutil.copyfile(f'{SRC}/{f}', f'{DST}/{f}.part'); os.replace(f'{DST}/{f}.part', f'{DST}/{f}')
    t0 = time.time()
    with ThreadPoolExecutor(32) as ex:
        for i, _ in enumerate(ex.map(cp, todo), 1):
            if i % 500 == 0 or i == len(todo): print(f'{i}/{len(todo)}  {time.time() - t0:.0f}s', flush=True)
    open(f'{DST}/COPY_DONE', 'w').close(); print('dataset copied')"""),
 wf('common.py', os.path.join(CG, 'common.py')),
 wf('xai_common.py', os.path.join(H, 'xai_common.py')),
 wf('xai_train.py', os.path.join(H, 'xai_train.py')),
 wf('xai_explain.py', os.path.join(H, 'xai_explain.py')),
 wf('xai_report.py', os.path.join(H, 'xai_report.py')),
 code("""# Step 1: retrain + save the D1 dino adapter (about 10-15 min; skipped if adapter_dino_s0.pt is already on Drive)
%cd /content/xai
!python -u xai_train.py --seed 0 --epochs 8 2>&1 | grep -v -i warn | tee -a "{OUT_DIR}/train.log"
import json; L = json.load(open(f'{OUT_DIR}/adapter_dino_s0.json')); print('best val pooled IoU', L['best_val'], '(epoch', L['best_epoch'], ')')"""),
 md("Sanity check: compare the best val pooled IoU with the D1 log for `dino_s0` (`cross_generator/results/log_dino_s0.json` on Drive). It should be close, though not bit-identical, because of GPU nondeterminism."),
 code("""# Step 2: explanations + scores (about 60-90 min on a T4; resumes after a disconnect)
%cd /content/xai
!python -u xai_explain.py --n 60 --n_real 30 --figs 4 2>&1 | grep -v -i warn | tail -n 5"""),
 code("""# Step 3: tables and figures
%cd /content/xai
!python -u xai_report.py
from IPython.display import Image, display; display(Image(f'{OUT_DIR}/deletion_curves.png'))
import glob
for f in sorted(glob.glob(f'{OUT_DIR}/figs/*_0.png'))[:8]: print(f); display(Image(f))"""),
 md("Send `xai_summary.json` and `XAI_TABLES.md` (in `OUT_DIR`) back for the write-up. The figures in `figs/` are ready for the thesis."),
]
nb = dict(cells=cells, metadata=dict(accelerator='GPU', colab=dict(provenance=[]), kernelspec=dict(name='python3', display_name='Python 3')), nbformat=4, nbformat_minor=5)
json.dump(nb, open(os.path.join(H, 'Explainability_Colab.ipynb'), 'w', encoding='utf-8'), indent=1)
print('notebook written,', len(cells), 'cells')

# ---------- second notebook: seed 1 + robustness sweep (reuses the setup + copy cells) ----------
setup = cells[1:4]  # GPU/Drive, repos+weights, parallel dataset copy
cells2 = [
 md("""# Seed 1 + robustness sweep (Colab T4, about 2 h in total; each step resumes after a disconnect)

1. **Train a second adapter seed** (`adapter_dino_s1.pt`, about 15 min). Skipped if it is already on Drive.
2. **Robustness sweep** (about 40 min): vanilla, dino_s0 and dino_s1 on 150 fakes + 150 reals per set, under clean, JPEG 90/75/50, resize x0.5 and blur. Output: `ROBUST_TABLES.md`.
3. **Explainability for seed 1** (dino only, about 45 min): `xai_rows_s1.jsonl` and `xai_curves_s1.csv`, to check that the seed-0 explainability findings replicate.

Everything goes to the same Drive results folder as before. Needs `adapter_dino_s0.pt` there (from the first notebook).""")] + setup + [
 wf('common.py', os.path.join(CG, 'common.py')), wf('xai_common.py', os.path.join(H, 'xai_common.py')),
 wf('xai_train.py', os.path.join(H, 'xai_train.py')), wf('xai_explain.py', os.path.join(H, 'xai_explain.py')),
 wf('xai_robust.py', os.path.join(H, 'xai_robust.py')),
 code("""# Step 1: second adapter seed (about 15 min)
%cd /content/xai
!python -u xai_train.py --seed 1 --epochs 8 2>&1 | grep -v -i warn | tail -n 12"""),
 code("""# Step 2: robustness sweep (about 40 min). Progress: !wc -l "{OUT_DIR}/robust_rows.jsonl" in the Terminal (target about 21,600)
%cd /content/xai
!python -u xai_robust.py --n 150 --seeds 0,1 2>&1 | grep -v -i warn | tail -n 60"""),
 code("""# Step 3: explainability for seed 1, dino only (about 45 min). Progress: wc -l "{OUT_DIR}/xai_rows_s1.jsonl" (target 360)
%cd /content/xai
!python -u xai_explain.py --seed 1 --models dino --tag _s1 --n 60 --n_real 30 --figs 2 2>&1 | grep -v -i warn | tail -n 3"""),
 md("Download `ROBUST_TABLES.md`, `robust_rows.jsonl`, `xai_rows_s1.jsonl`, `xai_curves_s1.csv` and `adapter_dino_s1.json` into `BTP/experiments/explainability/results/`."),
]
nb2 = dict(nb, cells=cells2)
json.dump(nb2, open(os.path.join(H, 'Seed1_Robustness_Colab.ipynb'), 'w', encoding='utf-8'), indent=1)
print('second notebook written,', len(cells2), 'cells')
