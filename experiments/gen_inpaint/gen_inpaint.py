"""D0: self-generated inpainting benchmark (paste-back, source-disjoint splits).

Usage: python gen_inpaint.py sources | gen <sd15|sd2|sdxl|lama> | qc
Env: GEN_OUT (output dir, on Drive), COCO_DIR (has val2017/ and annotations/), COCOGLIDE_CSV (CocoGlide table.csv)
Every step is resumable: existing files are skipped.
"""
import os, re, sys, json, numpy as np, pandas as pd, torch
from PIL import Image

GEN_OUT = os.environ['GEN_OUT']; COCO_DIR = os.environ['COCO_DIR']; COCOGLIDE_CSV = os.environ['COCOGLIDE_CSV']
SIZES = dict(train=1200, val=150, test_in=300, test_sd2=300, test_sdxl=300, test_lama=300)
GEN_OF = dict(train='sd15', val='sd15', test_in='sd15', test_sd2='sd2', test_sdxl='sdxl', test_lama='lama')
MAN = os.path.join(GEN_OUT, 'sources.csv')
for d in ['real', 'mask', 'fake/sd15', 'fake/sd2', 'fake/sdxl', 'fake/lama']:
    os.makedirs(os.path.join(GEN_OUT, d), exist_ok=True)


def crop512(img, resample):
    """Short side -> 512, then center crop 512x512 (same op for image and mask)."""
    w, h = img.size; s = 512 / min(w, h)
    img = img.resize((max(512, round(w * s)), max(512, round(h * s))), resample)
    w, h = img.size; l, t = (w - 512) // 2, (h - 512) // 2
    return img.crop((l, t, l + 512, t + 512))


def sources():
    from pycocotools.coco import COCO
    if os.path.isfile(MAN): print('sources exist'); return
    excl = {int(m) for m in re.findall(r'val2017_(\d+)', open(COCOGLIDE_CSV).read())}
    print('CocoGlide COCO ids excluded:', len(excl))
    coco = COCO(os.path.join(COCO_DIR, 'annotations', 'instances_val2017.json'))
    cats = {c['id']: c['name'] for c in coco.loadCats(coco.getCatIds())}
    ids = sorted(set(coco.getImgIds()) - excl); np.random.default_rng(0).shuffle(ids)
    need = sum(SIZES.values()); rows = []
    for iid in ids:
        info = coco.loadImgs(iid)[0]
        if min(info['width'], info['height']) < 320: continue
        anns = coco.loadAnns(coco.getAnnIds(imgIds=iid, iscrowd=False)); np.random.default_rng(iid).shuffle(anns)
        for a in anns:
            mc = np.array(crop512(Image.fromarray(coco.annToMask(a) * 255), Image.NEAREST)) > 127
            f = float(mc.mean())
            if 0.02 <= f <= 0.40:
                rows.append(dict(id=iid, file=info['file_name'], ann=a['id'], cat=cats[a['category_id']], frac=f)); break
        if len(rows) >= need: break
    assert len(rows) == need, f'only {len(rows)} eligible sources'
    df = pd.DataFrame(rows); split = []
    for s, n in SIZES.items(): split += [s] * n
    df['split'] = split; df['gen'] = df.split.map(GEN_OF); df['prompt'] = 'a photo of a ' + df.cat
    for _, r in df.iterrows():  # authentic crop + mask (the authentic counterpart of each fake)
        a = coco.loadAnns(int(r['ann']))[0]
        crop512(Image.open(os.path.join(COCO_DIR, 'val2017', r['file'])).convert('RGB'), Image.BICUBIC).save(os.path.join(GEN_OUT, 'real', f"{r['id']}.png"))
        crop512(Image.fromarray(coco.annToMask(a) * 255), Image.NEAREST).save(os.path.join(GEN_OUT, 'mask', f"{r['id']}.png"))
    assert df.id.is_unique  # one source image -> exactly one split
    df.to_csv(MAN, index=False); print(df.groupby(['split', 'gen']).size()); print(df.frac.describe())


def load_pipe(g):
    from diffusers import AutoPipelineForInpainting
    repo = {'sd15': 'stable-diffusion-v1-5/stable-diffusion-inpainting', 'sd2': 'stabilityai/stable-diffusion-2-inpainting',
            'sdxl': 'diffusers/stable-diffusion-xl-1.0-inpainting-0.1'}[g]
    try:
        p = AutoPipelineForInpainting.from_pretrained(repo, torch_dtype=torch.float16, variant='fp16')
    except Exception:
        p = AutoPipelineForInpainting.from_pretrained(repo, torch_dtype=torch.float16)
    p.set_progress_bar_config(disable=True)
    return p.to('cuda')


def gen(g, limit=None):
    df = pd.read_csv(MAN); df = df[df.gen == g]
    if limit: df = df.groupby('split', group_keys=False).head(limit)  # pilot: first N per split
    flags_f = os.path.join(GEN_OUT, f'flags_{g}.json'); flags = json.load(open(flags_f)) if os.path.isfile(flags_f) else {}
    todo = [r for _, r in df.iterrows() if not os.path.isfile(os.path.join(GEN_OUT, 'fake', g, f"{r['id']}.png"))]
    print(g, 'to generate:', len(todo), 'of', len(df))
    if not todo: return
    if g == 'lama':
        from simple_lama_inpainting import SimpleLama
        lama = SimpleLama()
    else:
        pipe = load_pipe(g)
    for n, r in enumerate(todo):
        real = Image.open(os.path.join(GEN_OUT, 'real', f"{r['id']}.png")).convert('RGB')
        mask = Image.open(os.path.join(GEN_OUT, 'mask', f"{r['id']}.png")).convert('L')
        if g == 'lama':
            out = lama(real, mask); nsfw = False
        else:
            kw = dict(prompt=r['prompt'], image=real, mask_image=mask, height=512, width=512, num_inference_steps=25,
                      guidance_scale=7.5, generator=torch.Generator('cuda').manual_seed(int(r['id'])))
            if g == 'sdxl': kw['strength'] = 0.99
            res = pipe(**kw); out = res.images[0]
            nsfw = bool((getattr(res, 'nsfw_content_detected', None) or [False])[0])
        out = out.convert('RGB')
        if out.size != (512, 512): out = out.crop((0, 0, 512, 512)) if min(out.size) >= 512 else out.resize((512, 512), Image.BICUBIC)
        m = np.array(mask) > 127
        fake = np.where(m[..., None], np.array(out), np.array(real))  # paste-back: only the masked pixels change
        Image.fromarray(fake.astype(np.uint8)).save(os.path.join(GEN_OUT, 'fake', g, f"{r['id']}.png"))
        flags[str(r['id'])] = nsfw
        if n % 50 == 0:
            json.dump(flags, open(flags_f, 'w')); print(g, n, '/', len(todo), flush=True)
    json.dump(flags, open(flags_f, 'w'))


def qc():
    df = pd.read_csv(MAN); ok, diffs = [], []
    flags = {}
    for g in GEN_OF.values():
        f = os.path.join(GEN_OUT, f'flags_{g}.json')
        if os.path.isfile(f): flags.update({(g, k): v for k, v in json.load(open(f)).items()})
    for _, r in df.iterrows():
        p = os.path.join(GEN_OUT, 'fake', r['gen'], f"{r['id']}.png")
        if not os.path.isfile(p): ok.append(False); diffs.append(np.nan); continue
        fk = np.array(Image.open(p)).astype(int); rl = np.array(Image.open(os.path.join(GEN_OUT, 'real', f"{r['id']}.png"))).astype(int)
        m = np.array(Image.open(os.path.join(GEN_OUT, 'mask', f"{r['id']}.png"))) > 127
        d = np.abs(fk - rl).max(-1)
        assert d[~m].max() == 0, f"pixels changed outside the mask: {r['id']}"
        md = float(np.abs(fk - rl)[m].mean()); diffs.append(md)
        ok.append(md >= 3.0 and fk[m].mean() > 5 and not flags.get((r['gen'], str(r['id'])), False))
    df['mean_diff_in_mask'] = diffs; df['qc_ok'] = ok
    df.to_csv(os.path.join(GEN_OUT, 'manifest.csv'), index=False)
    print(df.groupby('split').qc_ok.agg(['sum', 'count']))


if __name__ == '__main__':
    {'sources': sources, 'gen': lambda: gen(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None), 'qc': qc}[sys.argv[1]]()
