"""Builds Round2_Colab.ipynb: seed ensemble + flip TTA, stress tests, and technical explainability on lora_b."""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); X = os.path.join(H, '..', 'explainability')
src = json.load(open(os.path.join(H, 'Improve_Colab.ipynb'), encoding='utf-8'))['cells']
md = lambda s: dict(cell_type='markdown', metadata={}, source=s)
code = lambda s: dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s)
wf = lambda name, d=H: code(f'%%writefile /content/xai/{name}\n' + open(os.path.join(d, name), encoding='utf-8').read())
setup = [dict(c) for c in src[1:9]]; setup[1] = dict(setup[1]); setup[1]['source'] = setup[1]['source'] + "\n!pip -q install diffusers"
XL = '/content/drive/MyDrive/BTP/experiments/improve/results/xai_lorab'
cells = [md("""# Round 2 (Colab T4). Every step resumes after a disconnect.

Needs in `MyDrive/BTP/experiments/improve/results/`: `imp_lora_b.pt` and `imp_lora_b_s1.pt`; and the old explainability results
(`MyDrive/BTP/experiments/explainability/results/xai_rows.jsonl`, `xai_curves.csv`) so vanilla TruFor is not recomputed.

| Step | What | Time |
|---|---|---|
| 1 | Seed ensemble + flip TTA; stress tests: social-media chain, feathered seams, whole-image VAE round trip (fakes and reals); edit-size and disagreement analysis | ~1.5-2 h |
| 2 | Technical explainability (pred, Grad-CAM, occlusion; plausibility, faithfulness, stability) on `lora_b` | ~1-1.5 h |
| 3 | Tables for step 2 | 1 min |

Steps 1 and 2 can run on two Google accounts at the same time if both Drives hold the files above.""")] + setup + [
 wf('r2_eval.py'), wf('xai_explain.py', X), wf('xai_report.py', X), wf('xai_rescale.py', X),
 code("""# Step 1: ensemble, TTA and stress tests. Progress: wc -l /content/drive/MyDrive/BTP/experiments/improve/results/r2_rows.jsonl  (target about 31,500)
%cd /content/xai
!python -u r2_eval.py --n 150 2>&1 | grep -v -i warn | tail -n 150"""),
 code(f"""# Step 2: technical explainability on lora_b (vanilla rows are copied from the old run: same 60+30 images per set)
import os, pandas as pd
XL = '{XL}'; os.makedirs(XL, exist_ok=True)
if not os.path.isfile(f'{{XL}}/xai_rows.jsonl'):
    R = pd.read_json(f'{{XAI_OUT}}/xai_rows.jsonl', lines=True); R[R.model == 'vanilla'].to_json(f'{{XL}}/xai_rows.jsonl', orient='records', lines=True)
    C = pd.read_csv(f'{{XAI_OUT}}/xai_curves.csv'); C[C.model == 'vanilla'].to_csv(f'{{XL}}/xai_curves.csv', index=False)
%cd /content/xai
!OUT_DIR={XL} python -u xai_explain.py --n 60 --n_real 30 --figs 4 --imp_ckpt /content/drive/MyDrive/BTP/experiments/improve/results/imp_lora_b.pt 2>&1 | grep -v -i warn | tail -n 5"""),
 code(f"""# Step 3: tables ('dino' in these tables = lora_b)
%cd /content/xai
!OUT_DIR={XL} python -u xai_report.py | tail -n 80
!XAI_DIR={XL} python -u xai_rescale.py"""),
 md(f"Download `ROUND2_TABLES.md` and `r2_rows.jsonl` (from `improve/results/`), plus `XAI_TABLES.md`, `XAI_FAITHFULNESS_RESCALED.md` and `figs/` (from `{XL}`), into `BTP/experiments/improve/results/`."),
]
nb = dict(cells=cells, metadata=dict(accelerator='GPU', colab=dict(provenance=[]), kernelspec=dict(name='python3', display_name='Python 3')), nbformat=4, nbformat_minor=5)
json.dump(nb, open(os.path.join(H, 'Round2_Colab.ipynb'), 'w', encoding='utf-8'), indent=1); print('written', len(cells), 'cells')
