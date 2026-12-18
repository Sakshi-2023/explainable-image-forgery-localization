"""Builds Pending_Colab.ipynb: second lora_b seed, no-augmentation ablation, full robustness sweep."""
import json, os
H = os.path.dirname(os.path.abspath(__file__))
src = json.load(open(os.path.join(H, 'Improve_Colab.ipynb'), encoding='utf-8'))['cells']
md = lambda s: dict(cell_type='markdown', metadata={}, source=s)
code = lambda s: dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s)
wf = lambda name: code(f'%%writefile /content/xai/{name}\n' + open(os.path.join(H, name), encoding='utf-8').read())
setup_and_files = src[1:9]  # setup cells + common/xai_common/imp_common/imp_train/imp_eval writes
cells = [md("""# Pending experiments (Colab T4). Every step resumes after a disconnect.

| Step | What | Why | Time |
|---|---|---|---|
| 1 | `lora_b_s1`: lora_b retrained with seed 1 | shows the result is not luck | ~1.5-2 h |
| 2 | `lora_b_noaug`: lora_b without augmentation | proves augmentation fixed the shortcut | ~1.5-2 h |
| 3 | Robustness sweep: vanilla, lora_b, lora_b_s1, lora_b_noaug x 6 conditions + bootstrap | full robustness of the final model | ~1.5 h |

Steps 1 and 2 can run on **different Google accounts at the same time** (they share the Drive folder only if it is the same Drive: otherwise copy `imp_lora_b_s1.pt` / `imp_lora_b_noaug.pt` (+ `.json`) into this account's `MyDrive/BTP/experiments/improve/results/` before step 3).
`imp_lora_b.pt` must already be in that folder.""")] + setup_and_files + [
 wf('pend_eval.py'),
 code("""# Step 1: second seed (seed 1), same settings as lora_b.
%cd /content/xai
!python -u imp_train.py --name lora_b_s1 --dino vitb14_reg --lora 16 --epochs 5 --bs 4 --seed 1 2>&1 | grep -v -i warn | grep -v "  ep" | tail -n 10"""),
 code("""# Step 2: ablation without augmentation (seed 0, otherwise identical).
%cd /content/xai
!python -u imp_train.py --name lora_b_noaug --dino vitb14_reg --lora 16 --epochs 5 --bs 4 --no_aug 2>&1 | grep -v -i warn | grep -v "  ep" | tail -n 10"""),
 code("""# Step 3: robustness sweep + bootstrap. Progress: wc -l /content/drive/MyDrive/BTP/experiments/improve/results/pend_rows.jsonl  (target 28,800 with 4 models)
%cd /content/xai
!python -u pend_eval.py --n 150 2>&1 | grep -v -i warn | tail -n 120"""),
 md("Download `PENDING_TABLES.md`, `pend_rows.jsonl`, `imp_lora_b_s1.json` and `imp_lora_b_noaug.json` into `BTP/experiments/improve/results/`."),
]
nb = dict(cells=cells, metadata=dict(accelerator='GPU', colab=dict(provenance=[]), kernelspec=dict(name='python3', display_name='Python 3')), nbformat=4, nbformat_minor=5)
json.dump(nb, open(os.path.join(H, 'Pending_Colab.ipynb'), 'w', encoding='utf-8'), indent=1); print('written', len(cells), 'cells')
