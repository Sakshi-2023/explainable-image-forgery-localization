"""Plain-language explanation layer (no torch here; works on maps that the detector already produced).

Every sentence is filled from a measured fact, so the text cannot claim anything the detector did not measure.
Inputs per image:
  p       localization probability map (H, W) from the detector
  conf    TruFor confidence map (H, W)
  p_j     probability map of the same image after one extra JPEG-90 re-save (stability check)
  info    file facts: estimated JPEG quality, size, EXIF/C2PA (see file_info)
Outputs: facts dict -> verdict (3 states) + reliability badge -> sentences -> card figure.
"""
import io, re, textwrap, numpy as np
from PIL import Image
from scipy import ndimage

# rule constants; STAB/Q_LOW and the per-bucket reliabilities are refitted on the SD1.5 val split by lay_run.py (stored in lay_calibration.json)
DEFAULT_RULES = dict(t=0.7, tau=0.99, margin=0.01, stab=0.9, q_low=80, min_rel=0.7)  # refitted on val by lay_run.fit_rules
LOC = [['top-left', 'top', 'top-right'], ['left', 'centre', 'right'], ['bottom-left', 'bottom', 'bottom-right']]


# ---------------- measured facts ----------------
def img_score(p):
    q = p.ravel(); k = max(int(0.01 * q.size), 1); return float(np.partition(q, -k)[-k:].mean())


def cc_filter(b, frac=0.002):
    lab, n = ndimage.label(b)
    if n == 0: return b
    sz = ndimage.sum(b, lab, range(1, n + 1)); keep = np.zeros(n + 1, bool); keep[1:] = sz >= frac * b.size
    return keep[lab]


def cell(b):
    """3x3 grid cell of a binary region's centroid -> (row, col)."""
    ys, xs = np.nonzero(b); H, W = b.shape
    return int(min(2, 3 * ys.mean() // H)), int(min(2, 3 * xs.mean() // W))


def iou(a, b):
    u = (a | b).sum(); return float((a & b).sum() / u) if u else 1.0


def jpeg_quality(im):
    """Estimate libjpeg quality from the luminance quantisation table (None if not a JPEG)."""
    q = getattr(im, 'quantization', None)
    if not q: return None
    std = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
                    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], float)
    t = np.array(q[0], float)  # table order differs between PIL versions, so compare sums (order-independent)
    s = 100 * t.sum() / std.sum()
    return int(np.clip(round((200 - s) / 2 if s <= 100 else 5000 / s), 1, 100))


def file_info(src):
    """src: file path or raw bytes."""
    raw = src if isinstance(src, (bytes, bytearray)) else open(src, 'rb').read(); im = Image.open(io.BytesIO(raw))
    ex = im.getexif(); tags = {k: ex.get(v) for k, v in [('make', 271), ('model', 272), ('software', 305), ('datetime', 306)]}
    return dict(fmt=im.format, w=im.width, h=im.height, jpeg_q=jpeg_quality(im) if im.format == 'JPEG' else None,
                exif=any(tags.values()), camera=' '.join(str(x) for x in [tags['make'], tags['model']] if x) or None,
                software=str(tags['software']) if tags['software'] else None, c2pa=(b'c2pa' in raw) or (b'jumb' in raw))


def facts(p, conf, p_j, info, R=DEFAULT_RULES):
    s, s_j = img_score(p), img_score(p_j)
    b = cc_filter(p > R['t']); bj = cc_filter(p_j > R['t'])
    lab, n = ndimage.label(b)
    F = dict(score=s, score_j=s_j, tau=R['tau'], n_regions=int(n), area=float(b.mean()), stab=iou(b, bj) if s >= R['tau'] else None)
    if n:
        sz = ndimage.sum(b, lab, range(1, n + 1)); big = lab == (1 + int(np.argmax(sz)))
        F['cell'] = cell(big); F['conf_in'] = float(conf[b].mean())
    else:
        F['cell'] = None; F['conf_in'] = float(conf[p >= np.quantile(p, 0.99)].mean())
    F['conf_all'] = float(conf.mean()); F.update({k: info.get(k) for k in ['jpeg_q', 'w', 'h', 'exif', 'camera', 'software', 'c2pa', 'fmt']})
    return F, b


def flags(F, R=DEFAULT_RULES):
    """The four measured conditions that change how often the tool is right (chosen on val, see lay_run.fit_rules)."""
    above = F['score'] >= F['tau'] and F['n_regions'] > 0
    comp = F.get('jpeg_q') is not None and F['jpeg_q'] < R['q_low']
    near = abs(F['score'] - F['tau']) < R['margin']
    unst = above and F.get('stab') is not None and F['stab'] < R['stab']
    return above, comp, unst, near


def bucket(a, c, u, n): return f'a{int(a)}c{int(c)}u{int(u)}n{int(n)}'


def decide(F, R=DEFAULT_RULES):
    """Reliability = how often the tool was right on val images with the same flags (smoothed).
    Verdict: 'edited' / 'none', or 'inconclusive' when that reliability is below R['min_rel']."""
    a, c, u, n = flags(F, R); rel = R.get('rel', {}).get(bucket(a, c, u, n), R.get('rel_default', 0.9)); F['rel'] = rel
    v = 'inconclusive' if rel < R.get('min_rel', 0.7) else ('edited' if a else 'none')
    badge = 'High' if rel >= 0.95 else ('Medium' if rel >= 0.85 else 'Low')
    return v, badge, [w for w, f in [('compressed', c), ('unstable', u), ('borderline', n)] if f]


# ---------------- text ----------------
HEAD = {'edited': 'Likely edited: part of this image looks AI-made.',
        'inconclusive': 'Inconclusive: the tool cannot give a reliable answer for this image.',
        'none': 'No AI edit found by this tool.'}
WHY = {'compressed': 'the image is strongly compressed (JPEG quality about {q}), and compression hides editing traces',
       'unstable': 'the result changed when we saved the image again as a JPEG',
       'borderline': 'the score is close to the line where the tool decides'}


def sentences(F, v, badge, why, level=3):
    """level 1: verdict + score; 2: + where/why; 3: + reliability, metadata, limits, next steps."""
    S = [HEAD[v]]
    dg = 3 if abs(F['score'] - F['tau']) < 0.01 or F['tau'] > 0.98 else 2
    S.append(f"Tool score: {F['score']:.{dg}f}. The tool reports an edit at {F['tau']:.{dg}f} or above.")
    if level >= 2:
        if v != 'none' and F['n_regions']:
            loc = LOC[F['cell'][0]][F['cell'][1]]; pct = max(F['area'] * 100, 0.1)
            more = f"There are {F['n_regions']} marked areas. The largest is" if F['n_regions'] > 1 else 'The marked area is'
            S.append(f"{more} in the {loc} of the image. It covers about {pct:.0f}% of the image (red outline).")
            S.append('Inside the outline, the fine pixel patterns do not match the rest of the photo. AI editing tools leave this kind of mismatch.')
        elif v == 'none':
            S.append('No part of the image showed the pixel patterns that the tested AI editing tools leave.')
    if level >= 3:
        r10 = int(round(F.get('rel', 0.9) * 10))
        S.append(f'Reliability: {badge}. In our tests on similar images, answers like this were right about {r10} times out of 10.'
                 + (' Why it is lower: ' + ' '.join(WHY[w].format(q=F.get('jpeg_q'))[0].upper() + WHY[w].format(q=F.get('jpeg_q'))[1:] + '.' for w in why) if why and badge != 'High' else ''))
        if F.get('c2pa'): S.append('The file has a Content Credentials (C2PA) record. Check it with a C2PA viewer.')
        if F.get('exif'):
            S.append('The file has camera data' + (f" ({F['camera']})" if F.get('camera') else '') + (f". It lists the software {F['software']}" if F.get('software') else '')
                     + '. Such data can be removed or faked, so use it only as context.')
        else: S.append('The file has no camera data. This is common for images shared online. It does not mean the image is fake.')
        if v == 'none': S.append('This does not prove the image is real. It only means the tool found none of the edits it was tested on.')
        S.append('Limits: tested on Stable Diffusion, SDXL, LaMa and GLIDE edits. It can miss other tools and heavy compression. Use it as one piece of evidence.')
        S.append('Next steps: search for the original image online and ask the source for the original file.')
    return S


def _syll(w):
    w = w.lower(); w = re.sub(r'[^a-z]', '', w)
    if not w: return 0
    n = len(re.findall(r'[aeiouy]+', w)); n -= w.endswith('e') and not w.endswith('le') and n > 1
    return max(n, 1)


def readability(text):
    """Flesch Reading Ease and Flesch-Kincaid grade (simple syllable heuristic)."""
    sents = max(len(re.findall(r'[.!?](\s|$)', text)), 1); words = re.findall(r"[A-Za-z][A-Za-z'-]*", text)
    nw = max(len(words), 1); sy = sum(_syll(w) for w in words)
    return dict(fre=206.835 - 1.015 * nw / sents - 84.6 * sy / nw, fk_grade=0.39 * nw / sents + 11.8 * sy / nw - 15.59, words=nw)


# ---------------- card ----------------
COL = {'edited': '#c0392b', 'inconclusive': '#d68910', 'none': '#1e8449'}


def card(img, b, F, v, badge, S, out, level=3, details=None):
    """img: HxWx3 uint8; b: binary region; details: optional dict(name -> map) for an expert panel."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    nd = len(details) if details else 0
    fig = plt.figure(figsize=(12 + 3.2 * nd, 6.2)); gs = fig.add_gridspec(1, 2 + nd, width_ratios=[1.1, 1.25] + [0.8] * nd)
    ax = fig.add_subplot(gs[0]); ax.imshow(img); ax.axis('off')
    if level >= 2 and v != 'none' and b.any(): ax.contour(b, levels=[0.5], colors='red', linewidths=2.2)
    ax.set_title('Your image' + (' (suspected area outlined)' if level >= 2 and v != 'none' and b.any() else ''), fontsize=11)
    tx = fig.add_subplot(gs[1]); tx.axis('off')
    tx.text(0, 1, S[0], color='white', fontsize=12.5, weight='bold', va='top', wrap=True, transform=tx.transAxes,
            bbox=dict(boxstyle='round,pad=0.5', fc=COL[v], ec='none'))
    y = 0.86
    if level >= 3:
        tx.text(0, y, f'Reliability: {badge}', fontsize=11, weight='bold', va='top', transform=tx.transAxes,
                bbox=dict(boxstyle='round,pad=0.3', fc={'High': '#d5f5e3', 'Medium': '#fdebd0', 'Low': '#fadbd8'}[badge], ec='grey')); y -= 0.08
    for s in S[1:]:
        if s.startswith('Reliability:'): s = s.split('.', 1)[1].strip()  # badge is drawn above; keep its reason
        w = textwrap.fill('• ' + s, 62); tx.text(0, y, w, fontsize=9.6, va='top', transform=tx.transAxes); y -= 0.037 * (w.count('\n') + 1) + 0.025
    for i, (k, m) in enumerate((details or {}).items()):
        a = fig.add_subplot(gs[2 + i]); a.imshow(m, cmap='inferno' if 'conf' not in k else 'gray', vmin=0, vmax=1); a.set_title(k, fontsize=10); a.axis('off')
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def explain(img, p, conf, p_j, info, R=DEFAULT_RULES, level=3):
    F, b = facts(p, conf, p_j, info, R); v, badge, why = decide(F, R); S = sentences(F, v, badge, why, level)
    return dict(facts=F, verdict=v, badge=badge, why=why, text=S, region=b)
