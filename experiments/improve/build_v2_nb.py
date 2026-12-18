"""Builds V2_Colab.ipynb: lora_b_v2 = lora_b + VAE round-trip training images + harder model selection."""
import json, os
H = os.path.dirname(os.path.abspath(__file__))
src = json.load(open(os.path.join(H, 'Improve_Colab.ipynb'), encoding='utf-8'))['cells']
md = lambda s: dict(cell_type='markdown', metadata={}, source=s)
code = lambda s: dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s)
wf = lambda name: code(f'%%writefile /content/xai/{name}\n' + open(os.path.join(H, name), encoding='utf-8').read())
setup = [dict(c) for c in src[1:9]]; setup[1]['source'] = setup[1]['source'] + "\n!pip -q install diffusers"
R = '/content/drive/MyDrive/BTP/experiments/improve/results'
cells = [md("""# lora_b v2: remove the VAE shortcut (Colab T4). Every step resumes after a disconnect.

Round 2 showed `lora_b` flags ~15% of an unedited photo once it has passed through the Stable Diffusion VAE.
v2 = the same model and settings, plus:
- **VAE round-trip training images** (30% of the time): real photos after a VAE round trip, labelled *real*; fakes after a round trip, same edit mask. The model must find the edit, not the VAE trace.
- **Harder model selection**: the best epoch is chosen on clean + JPEG-75 val images + VAE round-trip val reals (false alarms count against it).

`imp_lora_b.pt` is **not touched**; v2 is saved as `imp_lora_b_v2.pt`.

| Step | What | Time |
|---|---|---|
| 1 | VAE round trips of train/val images (cached on Drive) | ~10-15 min |
| 2 | Train `lora_b_v2`, 5 epochs | ~2 h |
| 3 | Compare vanilla / lora_b / lora_b_v2: clean, JPEG 75/50, resize, social chain, VAE | ~1.5 h |""")] + setup + [
 wf('imp_train.py'), wf('pend_eval.py'), wf('vae_cache.py'),
 code("""# Step 1: VAE cache
%cd /content/xai
!python -u vae_cache.py 2>&1 | grep -v -i warn | tail -n 5"""),
 code("""# Step 2: train lora_b_v2 (resumes per epoch)
%cd /content/xai
!python -u imp_train.py --name lora_b_v2 --dino vitb14_reg --lora 16 --epochs 5 --bs 4 --vae_p 0.3 --hard_val 2>&1 | grep -v -i warn | grep -v "  ep" | tail -n 10"""),
 code(f"""# Step 3: compare. Progress: wc -l {R}/pend_rows_v2.jsonl  (target about 21,600)
%cd /content/xai
!python -u pend_eval.py --tag _v2 --models lora_b,lora_b_v2 --conds clean,jpeg75,jpeg50,resize0.5,social,vae --pairs lora_b_v2:lora_b,lora_b_v2:vanilla 2>&1 | grep -v -i warn | tail -n 150"""),
 md("Download `PENDING_TABLES_v2.md`, `pend_rows_v2.jsonl` and `imp_lora_b_v2.json` into `BTP/experiments/improve/results/`."),
]
nb = dict(cells=cells, metadata=dict(accelerator='GPU', colab=dict(provenance=[]), kernelspec=dict(name='python3', display_name='Python 3')), nbformat=4, nbformat_minor=5)
json.dump(nb, open(os.path.join(H, 'V2_Colab.ipynb'), 'w', encoding='utf-8'), indent=1); print('written', len(cells), 'cells')
