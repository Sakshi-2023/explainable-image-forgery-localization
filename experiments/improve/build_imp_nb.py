"""Builds Improve_Colab.ipynb from the local scripts (setup cells are reused from the explainability notebook)."""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); X = os.path.join(H, '..', 'explainability'); CG = os.path.join(H, '..', 'cross_generator')
md = lambda s: dict(cell_type='markdown', metadata={}, source=s)
code = lambda s: dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s)
wf = lambda name, path: code(f'%%writefile /content/xai/{name}\n' + open(path, encoding='utf-8').read())
base = json.load(open(os.path.join(X, 'Explainability_Colab.ipynb'), encoding='utf-8'))['cells']
setup = [dict(c) for c in base[1:4]]
setup[0]['source'] = setup[0]['source'].replace(
    "OUT_DIR = '/content/drive/MyDrive/BTP/experiments/explainability/results'",
    "XAI_OUT = '/content/drive/MyDrive/BTP/experiments/explainability/results'   # has adapter_dino_s0.pt\nOUT_DIR = '/content/drive/MyDrive/BTP/experiments/improve/results'") + "\nos.environ['XAI_OUT'] = XAI_OUT"
setup[1]['source'] += "\n!test -f /content/dino_w/dinov2_vitb14_reg4_pretrain.pth || wget -q -O /content/dino_w/dinov2_vitb14_reg4_pretrain.pth https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth\n!pip -q install scipy"
cells = [md("""# Improvements (Colab T4, about 3-4 h in total; every step resumes after a disconnect, so it can be split over sessions)

Baselines: vanilla TruFor and the D1 adapter `dino_s0` (loaded from the explainability results).

| Step | What | Fixes | Time |
|---|---|---|---|
| 1 | `aug`: frozen DINOv2-S adapter, retrained on the fly with JPEG 50-100 / double JPEG, down-up resizing (incl. 256 px), blur, noise and flips, + Dice loss | JPEG instability, CocoGlide resolution gap | ~45-60 min |
| 2 | `lora_b`: DINOv2-B (registers) with LoRA r=16 on every qkv + the same augmentation and loss (DinoLizer-style) | cross-generator generalisation | ~1.5-2 h |
| 3 | Evaluation of all models, each with 4 post-processing modes (raw 0.5 / val-calibrated threshold / + image gate and small-blob removal / + TruFor-confidence weighting), clean and JPEG-75 | background false alarms | ~45-60 min |

Thresholds are chosen on the clean SD1.5 **val** split only. Results go to `MyDrive/BTP/experiments/improve/results/` (`IMPROVE_TABLES.md`).""")] + setup + [
 wf('common.py', os.path.join(CG, 'common.py')), wf('xai_common.py', os.path.join(X, 'xai_common.py')),
 wf('imp_common.py', os.path.join(H, 'imp_common.py')), wf('imp_train.py', os.path.join(H, 'imp_train.py')), wf('imp_eval.py', os.path.join(H, 'imp_eval.py')),
 code("""# Step 1: aug (frozen DINOv2-S + augmentation + Dice), 8 epochs. Resumes per epoch.
%cd /content/xai
!python -u imp_train.py --name aug --dino vits14 --lora 0 --epochs 8 2>&1 | grep -v -i warn | grep -v "  ep" | tail -n 12"""),
 code("""# Step 2: lora_b (DINOv2-B registers + LoRA r=16 + augmentation + Dice), 5 epochs. Resumes per epoch.
%cd /content/xai
!python -u imp_train.py --name lora_b --dino vitb14_reg --lora 16 --epochs 5 --bs 4 2>&1 | grep -v -i warn | grep -v "  ep" | tail -n 10"""),
 code("""# Step 3: evaluation (resumable). Progress in the Terminal: wc -l /content/drive/MyDrive/BTP/experiments/improve/results/imp_rows.jsonl  (target 9,600)
%cd /content/xai
!python -u imp_eval.py --n 150 2>&1 | grep -v -i warn | tail -n 80"""),
 md("Download `IMPROVE_TABLES.md`, `imp_rows.jsonl`, `imp_calibration.json`, `imp_aug.json` and `imp_lora_b.json` into `BTP/experiments/improve/results/`."),
]
nb = dict(cells=cells, metadata=dict(accelerator='GPU', colab=dict(provenance=[]), kernelspec=dict(name='python3', display_name='Python 3')), nbformat=4, nbformat_minor=5)
json.dump(nb, open(os.path.join(H, 'Improve_Colab.ipynb'), 'w', encoding='utf-8'), indent=1); print('written', len(cells), 'cells')
