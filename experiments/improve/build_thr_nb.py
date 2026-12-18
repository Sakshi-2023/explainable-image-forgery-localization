"""Builds Threshold_Colab.ipynb: tune the p > cut-off on validation for lora_b and lora_b_v2, then apply to test."""
import json, os
H = os.path.dirname(os.path.abspath(__file__))
src = json.load(open(os.path.join(H, 'Improve_Colab.ipynb'), encoding='utf-8'))['cells']
md = lambda s: dict(cell_type='markdown', metadata={}, source=s)
code = lambda s: dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s)
wf = lambda name: code(f'%%writefile /content/xai/{name}\n' + open(os.path.join(H, name), encoding='utf-8').read())
setup = [dict(c) for c in src[1:9]]; setup[1]['source'] = setup[1]['source'] + "\n!pip -q install diffusers"
R = '/content/drive/MyDrive/BTP/experiments/improve/results'
cells = [md("""# Cut-off check for lora_b_v2 (Colab T4, no training, resumes after a disconnect)

v2 almost never false-alarms but marks less of each edit. Is its 0.5 cut-off simply too strict?
The cut-off is chosen **on the validation set only** (the same hard val used to train v2), for both models, then applied unchanged to the test images.
Needs `imp_lora_b.pt`, `imp_lora_b_v2.pt` and the `vae_cache` from V2_Colab on Drive. ~1 h.""")] + setup + [
 wf('thr_eval.py'),
 code(f"""# Run. Progress: wc -l {R}/thr_rows.jsonl  (target 9,600 after the val sweep)
%cd /content/xai
!python -u thr_eval.py 2>&1 | grep -v -i warn | tail -n 120"""),
 md("Download `THRESHOLD_TABLES.md` (and `thr_rows.jsonl`, `thr_val.jsonl`) into `BTP/experiments/improve/results/` and paste the tables in chat."),
]
nb = dict(cells=cells, metadata=dict(accelerator='GPU', colab=dict(provenance=[]), kernelspec=dict(name='python3', display_name='Python 3')), nbformat=4, nbformat_minor=5)
json.dump(nb, open(os.path.join(H, 'Threshold_Colab.ipynb'), 'w', encoding='utf-8'), indent=1); print('written', len(cells), 'cells')
