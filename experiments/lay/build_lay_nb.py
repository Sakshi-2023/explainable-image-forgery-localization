"""Builds Lay_Colab.ipynb (plain-language explanation layer) from the local scripts; setup cells are reused from Improve_Colab."""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); E = os.path.join(H, '..')
md = lambda s: dict(cell_type='markdown', metadata={}, source=s)
code = lambda s: dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s)
wf = lambda name, path: code(f'%%writefile /content/xai/{name}\n' + open(path, encoding='utf-8').read())
setup = json.load(open(os.path.join(E, 'improve', 'Improve_Colab.ipynb'), encoding='utf-8'))['cells'][1:4]
cells = [md("""# Plain-language explanation layer (Colab T4, about 1-1.5 h; every step resumes after a disconnect)

Uses the best model `lora_b` (from `MyDrive/BTP/experiments/improve/results/`). For every image it writes a card a non-expert can read:
a 3-state verdict (likely edited / inconclusive / no edit found), the suspected area outlined, plain sentences filled **only from measured facts**,
and a reliability badge (JPEG re-save stability, TruFor confidence, compression, image size). Reliability rules are fitted on the SD1.5 **val** split only.

| Step | What | Time |
|---|---|---|
| 1 | Automatic evaluation: verdicts, is the badge honest, are the text's claims true, readability -> `lay/LAY_TABLES.md` | ~1 h |
| 2 | User-study material: 24 images x 3 conditions + expert view, answer key, protocol -> `lay/study_cards/`, `study_key.csv`, `STUDY_PROTOCOL.md` | ~3 min |
| 3 | (optional) Cards for your own images | seconds |""")] + [dict(c) for c in setup] + [
    wf('common.py', os.path.join(E, 'cross_generator', 'common.py')), wf('xai_common.py', os.path.join(E, 'explainability', 'xai_common.py')),
    wf('imp_common.py', os.path.join(E, 'improve', 'imp_common.py')), wf('lay_core.py', os.path.join(H, 'lay_core.py')), wf('lay_run.py', os.path.join(H, 'lay_run.py')),
    code("""# Step 1: automatic evaluation (resumable). Progress in the Terminal:
#   wc -l /content/drive/MyDrive/BTP/experiments/improve/results/lay/lay_rows.jsonl   (target 3,000)
%cd /content/xai
!python -u lay_run.py --mode validate --n 150 2>&1 | grep -v -i warn | tail -n 70"""),
    code("""# Step 2: user-study cards (24 images)
%cd /content/xai
!python -u lay_run.py --mode cards --n_study 24 2>&1 | grep -v -i warn | tail -n 3
from IPython.display import Image as I, display
display(I(f'{OUT_DIR}/lay/study_cards/img01_C3.png')); display(I(f'{OUT_DIR}/lay/study_cards/img01_expert.png'))"""),
    code("""# Step 3 (optional): cards for your own images. Upload files with the folder icon on the left into /content/my_images first.
%cd /content/xai
import glob; imgs = sorted(glob.glob('/content/my_images/*'))
if imgs:
    !python -u lay_run.py --mode explain --images {' '.join(f'"{p}"' for p in imgs)} 2>&1 | grep -v -i warn
else: print('no images in /content/my_images')"""),
    md("Download the folder `MyDrive/BTP/experiments/improve/results/lay/` into `BTP/experiments/lay/results/` (it holds `LAY_TABLES.md`, `lay_calibration.json`, `lay_rows.jsonl`, `study_key.csv`, `STUDY_PROTOCOL.md` and `study_cards/`)."),
]
nb = dict(cells=cells, metadata=dict(accelerator='GPU', colab=dict(provenance=[]), kernelspec=dict(name='python3', display_name='Python 3')), nbformat=4, nbformat_minor=5)
json.dump(nb, open(os.path.join(H, 'Lay_Colab.ipynb'), 'w', encoding='utf-8'), indent=1); print('written', len(cells), 'cells')
