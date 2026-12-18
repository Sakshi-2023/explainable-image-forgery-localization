"""Plain-language layer on top of the best model (default lora_b). Three modes:

  validate  run the detector on the SD1.5 val split (to fit the reliability rules) and on the test sets (clean and
            JPEG-75), then score the explanation layer automatically:
              - verdict distribution (likely edited / inconclusive / none) and accuracy of the decided answers
              - is the reliability badge honest? (IoU and failure rate per badge level; AUROC of each signal)
              - are the text's claims true? (stated location vs ground-truth location, stated size vs true size)
              - readability (Flesch Reading Ease, Flesch-Kincaid grade)
            rows -> OUT/lay/lay_rows.jsonl (resumable), rules -> OUT/lay/lay_calibration.json, tables -> OUT/lay/LAY_TABLES.md
  cards     pick a user-study set (half fake, half real, about 1 in 5 cases where the tool is wrong, some JPEG-75)
            and render each image as 3 study conditions + an expert view; writes study_key.csv and STUDY_PROTOCOL.md
  explain   --images a.jpg b.png ...  ->  explanation cards for any image (demo)
"""
import os, sys, io, json, argparse, numpy as np, pandas as pd, torch
from PIL import Image
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__))
for p in [HERE, os.path.join(HERE, '..', 'improve')]:
    if p not in sys.path: sys.path.insert(0, p)
from imp_common import *  # noqa
from lay_core import *  # noqa

ap = argparse.ArgumentParser()
ap.add_argument('--mode', default='validate', choices=['validate', 'cards', 'explain'])
ap.add_argument('--model', default='lora_b'); ap.add_argument('--n', type=int, default=150); ap.add_argument('--n_val', type=int, default=150)
ap.add_argument('--sets', default='test_in,test_sdxl,test_lama,test_coco'); ap.add_argument('--n_study', type=int, default=24)
ap.add_argument('--images', nargs='*', default=[]); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--report_only', action='store_true', help='refit rules + tables from lay_rows.jsonl, no GPU')
ap.add_argument('--lay_dir', default='', help='folder with lay_rows.jsonl (default OUT/lay)')
args = ap.parse_args()
LO = args.lay_dir or os.path.join(OUT, 'lay'); os.makedirs(LO, exist_ok=True)
RF, CF = os.path.join(LO, 'lay_rows.jsonl'), os.path.join(LO, 'lay_calibration.json')
CONDS = ['clean', 'jpeg75']

# ---------- model (same loading as imp_eval.py) ----------
M = None
def load_model():
    global M
    trufor, _ = load_trufor()
    st = torch.load(os.path.join(OUT, f'imp_{args.model}.pt'), map_location='cpu')
    d = DinoStream(st['arch'], st['lora_r']).to(DEVICE); d.load_state_dict(st['lora'], strict=False); d.eval()
    f = FusionW(d.dim, trufor.decode_head).to(DEVICE); f.load_state_dict(st['fusion'], strict=False); f.eval()
    M = Net(trufor, d, f)
cal = json.load(open(os.path.join(OUT, 'imp_calibration.json')))[args.model]['p']
R = dict(DEFAULT_RULES, t=cal['t'], tau=cal['tau'])


def as_bytes(path, cond):
    if cond == 'clean': return open(path, 'rb').read()
    b = io.BytesIO(); Image.open(path).convert('RGB').save(b, 'JPEG', quality=int(cond[4:])); return b.getvalue()


def run(raw):
    """raw file bytes -> (uint8 image, p, conf, p_j, info). p_j: the same image after one more JPEG-90 save."""
    if M is None: load_model()
    im = Image.open(io.BytesIO(raw)).convert('RGB'); b = io.BytesIO(); im.save(b, 'JPEG', quality=90); b.seek(0)
    out = []
    for x in [im, Image.open(b).convert('RGB')]:
        t = to_t(x).to(DEVICE); out += [M.prob(t)[0].float().cpu().numpy(), M.conf(t)[0].float().cpu().numpy()]
    return np.asarray(im), out[0], out[1], out[2], file_info(raw)


def rows_table():
    GEN = os.environ['GEN_DIR']; g = pd.read_csv(os.path.join(GEN, 'manifest.csv')); g = g[g.qc_ok.astype(bool)]; rows = []
    for _, r in g[g.split.str.startswith('test') | (g.split == 'val')].iterrows():
        rows.append(dict(set=r['split'], label=1, image=os.path.join(GEN, 'fake', r['gen'], f"{r['id']}.png"), mask=os.path.join(GEN, 'mask', f"{r['id']}.png")))
        rows.append(dict(set=r['split'], label=0, image=os.path.join(GEN, 'real', f"{r['id']}.png"), mask=''))
    for _, r in manifest().iterrows(): rows.append(dict(set='test_coco', label=int(r['label']), image=r['image'], mask=r['mask']))
    A = pd.DataFrame(rows); A = A[A.set.isin(args.sets.split(',') + ['val'])]
    S = pd.concat([dd.sample(n=min(args.n_val if s == 'val' else args.n, len(dd)), random_state=0) for (s, _), dd in A.groupby(['set', 'label'])]).reset_index(drop=True)
    S['k'] = S.groupby(['set', 'label']).cumcount(); return S


def measure(r, cond):
    img, p, conf, p_j, info = run(as_bytes(r['image'], cond))
    F, b = facts(p, conf, p_j, info, R); s_ok = F['score'] >= R['tau']
    F['stab_raw'] = iou(b, cc_filter(p_j > R['t'])); pred = b if s_ok else np.zeros_like(b)
    row = dict(set=r['set'], label=int(r['label']), k=int(r['k']), cond=cond, **{k: v for k, v in F.items() if k != 'cell'})
    row['cell'] = list(F['cell']) if F['cell'] else None
    if r['label'] == 1:
        gt = load_mask(r['mask'], p.shape); row['gt_area'] = float(gt.mean()); row['gt_cell'] = list(cell(gt)) if gt.any() else None
        row['iou'] = iou(pred, gt); row['hit'] = bool((pred & gt).any())
    else: row['fp'] = float(pred.mean())
    return row, img, p, conf, p_j, info


def correct(D, tau):
    """The tool is right if it flags a fake AND its outline overlaps the edit well (IoU >= 0.3), or does not flag a real."""
    up = (D.score >= tau) & (D.n_regions > 0)
    return np.where(D.label == 1, up & (D.iou.fillna(0) >= 0.3), ~up)


def fit_rules(V, prior=10):
    """Everything fitted on val only:
      q_low  compression flag on only if val shows JPEG raises misses
      stab   JPEG re-save stability cut (coarse grid) that best separates right from wrong 'edited' answers
      rel    per-bucket accuracy (flags: edited?, compressed?, unstable?, borderline?), shrunk towards the accuracy
             of the same answer type with `prior` pseudo-images, so small buckets are not over-trusted
    (TruFor's confidence map was dropped as a signal: on the first run it ranked errors worse than chance, AUROC 0.42-0.45.)"""
    Rf = {k: v for k, v in R.items() if k != 'rel'}; V = V.copy(); V['ok'] = correct(V, Rf['tau'])
    miss = {c: float((V[(V.label == 1) & (V.cond == c)].score < Rf['tau']).mean()) for c in CONDS}
    Rf['val_miss'] = miss; Rf['q_low'] = 80 if miss['jpeg75'] > miss['clean'] + 0.05 else 0
    up = V[(V.score >= Rf['tau']) & (V.n_regions > 0)]; best = (-1.0, Rf['stab'])
    for t in [0.5, 0.6, 0.7, 0.8, 0.9]:
        u = up.stab_raw < t
        if u.sum() >= 10 and (~u).sum() >= 10: best = max(best, (float(up.ok[~u].mean() - up.ok[u].mean()), t))
    Rf['stab'] = best[1]; Rf['stab_gap_val'] = best[0]
    V['b'] = [bucket(*flags(dict(score=r.score, tau=Rf['tau'], n_regions=r.n_regions, jpeg_q=None if pd.isna(r.jpeg_q) else r.jpeg_q, stab=r.stab_raw), Rf)) for _, r in V.iterrows()]
    V['a'] = V.b.str[1]; side = V.groupby('a').ok.mean(); rel = {}
    for (k, a), d in V.groupby(['b', 'a']): rel[k] = float((d.ok.sum() + prior * side[a]) / (len(d) + prior))
    for k in [f'a{a}c{c}u{u}n{n}' for a in '01' for c in '01' for u in '01' for n in '01']:
        rel.setdefault(k, float(side.get(k[1], 0.9)))  # bucket never seen on val -> answer-type average
    Rf['rel'] = rel; Rf['rel_n_val'] = {k: int(v) for k, v in V.b.value_counts().items()}; return Rf


def verdicts(D, Rf):
    out = []
    for _, r in D.iterrows():
        F = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.to_dict().items()}; F['cell'] = tuple(r['cell']) if isinstance(r['cell'], list) else None
        F['stab'] = F['stab_raw'] if F['score'] >= Rf['tau'] else None; F['tau'] = Rf['tau']
        v, badge, why = decide(F, Rf); txt = ' '.join(sentences(F, v, badge, why, 3)); rd = readability(txt)
        out.append(dict(verdict=v, badge=badge, why=','.join(why), rel=F['rel'], fre=rd['fre'], grade=rd['fk_grade'], words=rd['words']))
    return pd.concat([D.reset_index(drop=True), pd.DataFrame(out)], axis=1)


def pct(x): return f'{100 * x:.0f}%'


# ======================= validate =======================
if args.mode == 'validate':
    S = pd.DataFrame() if args.report_only else rows_table(); done = set()
    if os.path.isfile(RF) and os.path.getsize(RF): d0 = pd.read_json(RF, lines=True); done = set(zip(d0.set, d0.label, d0.k, d0.cond))
    fh = open(RF, 'a')
    for i, r in S.iterrows():
        for c in CONDS:
            if (r['set'], r['label'], r['k'], c) in done: continue
            fh.write(json.dumps(measure(r, c)[0]) + '\n')
        fh.flush()
        if i % 50 == 0: print(i, '/', len(S), flush=True)
    fh.close()
    D = pd.read_json(RF, lines=True).drop_duplicates(['set', 'label', 'k', 'cond'], keep='last')
    Rf = fit_rules(D[D.set == 'val']); json.dump(Rf, open(CF, 'w'), indent=1); print('rules', Rf)
    T = verdicts(D[D.set != 'val'], Rf)
    md = ['# Plain-language layer: automatic evaluation\n', f'Model `{args.model}`. Rules fitted on the SD1.5 val split only:', '```', json.dumps(Rf, indent=1), '```',
          '\n## 1. Verdicts\n', 'Fakes should be "edited", reals "none". "Decided acc." = accuracy when the tool does not say inconclusive. "Binary acc." = plain score >= tau, for comparison.\n',
          '| set | cond | fakes: edited / inconcl. / none | reals: edited / inconcl. / none | decided acc. | coverage | binary acc. |', '|---|---|---|---|---|---|---|']
    for (s, c), d in T.groupby(['set', 'cond']):
        fk, rl = d[d.label == 1], d[d.label == 0]; dec = d[d.verdict != 'inconclusive']
        acc = ((dec.verdict == 'edited') == (dec.label == 1)).mean() if len(dec) else np.nan
        dist = lambda x: ' / '.join(pct((x.verdict == v).mean()) for v in ['edited', 'inconclusive', 'none'])
        md.append(f'| {s} | {c} | {dist(fk)} | {dist(rl)} | {acc:.3f} | {pct(len(dec) / len(d))} | {((d.score >= Rf["tau"]) == (d.label == 1)).mean():.3f} |')
    md += ['\n## 2. Is the reliability badge honest?\n', 'Honest = what the card promised matches how often the tool was actually right (right = flags a fake with IoU >= 0.3, or leaves a real unflagged).\n',
           '| cond | badge | n | promised (fitted on val) | observed (test) |', '|---|---|---|---|---|']
    T['ok'] = correct(T, Rf['tau'])
    for (c, bd), d in T.groupby(['cond', 'badge']): md.append(f'| {c} | {bd} | {len(d)} | {d.rel.mean():.2f} | {d.ok.mean():.2f} |')
    ece = sum(len(d) * abs(d.rel.mean() - d.ok.mean()) for _, d in T.groupby('rel')) / len(T)
    md.append(f'\nEvery card says "answers like this were right about N times out of 10". Calibration error (weighted mean |promised - observed| over buckets): {ece:.3f}. Inconclusive cards are included.')
    md += ['\nReals the tool calls "edited" (false alarms) per badge: ' + ', '.join(f'{b} {(T[(T.label == 0) & (T.verdict == "edited")].badge == b).sum()}' for b in ['High', 'Medium', 'Low']),
           '\n## 3. Are the text\'s claims true? (fakes called "edited")\n', '| set | cond | outline touches the real edit | stated location = true location (3x3 grid) | stated size within 2x of true size |', '|---|---|---|---|---|']
    for (s, c), d in T[(T.label == 1) & (T.verdict == 'edited') & T.cell.notna()].groupby(['set', 'cond']):
        loc = np.mean([a == b for a, b in zip(d.cell, d.gt_cell)]); sz = ((d.area / d.gt_area.clip(lower=1e-6)).between(0.5, 2)).mean()
        md.append(f'| {s} | {c} | {pct(d.hit.mean())} | {pct(loc)} | {pct(sz)} |')
    md += ['\n## 4. Readability of the full (level-3) text\n', f"Flesch Reading Ease {T.fre.mean():.0f} (60-70 = plain English), Flesch-Kincaid grade {T.grade.mean():.1f}, {T.words.mean():.0f} words on average.",
           '\nWhy the badge was lowered (share of all test images): ' + ', '.join(f'{w} {pct(T.why.str.contains(w).mean())}' for w in ['compressed', 'unstable', 'borderline'])]
    open(os.path.join(LO, 'LAY_TABLES.md'), 'w', encoding='utf-8').write('\n'.join(md)); print('\n'.join(md))

# ======================= cards =======================
elif args.mode == 'cards':
    Rf = json.load(open(CF)); D = pd.read_json(RF, lines=True).drop_duplicates(['set', 'label', 'k', 'cond'], keep='last')
    T = verdicts(D[D.set != 'val'], Rf); rng = np.random.default_rng(args.seed)
    T['wrong'] = ((T.label == 1) & ((T.verdict == 'none') | ((T.verdict == 'edited') & (T.iou < 0.1)))) | ((T.label == 0) & (T.verdict == 'edited'))
    n = args.n_study; n_wrong = max(1, round(0.2 * n)); n_jpg = round(0.3 * n); pick = []
    for lab in [1, 0]:
        P = T[T.label == lab]; half = n // 2; w = n_wrong // 2 + (lab == 1) * (n_wrong % 2); j = n_jpg // 2
        a = P[P.wrong].sample(n=min(w, int(P.wrong.sum())), random_state=args.seed)
        b = P[~P.wrong & (P.cond == 'jpeg75')]; b = b.sample(n=min(j, len(b)), random_state=args.seed)
        c = P[~P.wrong & (P.cond == 'clean')]; c = c.sample(n=max(0, min(half - len(a) - len(b), len(c))), random_state=args.seed)
        pick.append(pd.concat([a, b, c]))
    P = pd.concat(pick).sample(frac=1, random_state=args.seed).reset_index(drop=True); P['img_id'] = [f'img{i + 1:02d}' for i in range(len(P))]
    P['group_A'] = [['C1', 'C2', 'C3'][i % 3] for i in range(len(P))]; P['group_B'] = [['C2', 'C3', 'C1'][i % 3] for i in range(len(P))]; P['group_C'] = [['C3', 'C1', 'C2'][i % 3] for i in range(len(P))]
    CD = os.path.join(LO, 'study_cards'); os.makedirs(CD, exist_ok=True); S0 = rows_table().set_index(['set', 'label', 'k'])
    for _, r in P.iterrows():
        src = S0.loc[(r['set'], r['label'], r['k'])]; raw = as_bytes(src['image'], r['cond']); img, p, conf, p_j, info = run(raw)
        E = explain(img, p, conf, p_j, info, Rf, 3)
        Image.fromarray(img).save(os.path.join(CD, f"{r['img_id']}_C0_plain.png"))
        for lv in [1, 2, 3]: card(img, E['region'], E['facts'], E['verdict'], E['badge'], sentences(E['facts'], E['verdict'], E['badge'], E['why'], lv), os.path.join(CD, f"{r['img_id']}_C{lv}.png"), lv)
        card(img, E['region'], E['facts'], E['verdict'], E['badge'], E['text'], os.path.join(CD, f"{r['img_id']}_expert.png"), 3, {'edit probability': p, 'TruFor confidence': conf, 'after JPEG-90 re-save': p_j})
    P[['img_id', 'set', 'cond', 'label', 'verdict', 'badge', 'why', 'wrong', 'group_A', 'group_B', 'group_C']].to_csv(os.path.join(LO, 'study_key.csv'), index=False)
    open(os.path.join(LO, 'STUDY_PROTOCOL.md'), 'w', encoding='utf-8').write(f"""# Pilot user study: does the explanation help people judge images correctly?

Get approval from your institute's ethics committee (or your supervisor, if your institute allows that for a low-risk pilot) before you recruit anyone. Participants: 12-24 adults with no forensics training. 25-35 minutes. No personal data beyond age group and how often they check images online.

## Material ({len(P)} images in `study_cards/`, answer key in `study_key.csv` - never show the key)
- Half are AI-edited, half are real. In {int(P.wrong.sum())} of them the tool is WRONG (on purpose, to test over-reliance). {int((P.cond == 'jpeg75').sum())} are JPEG-compressed.
- Conditions (each participant sees every condition, on different images; groups A/B/C rotate which image gets which condition, see `study_key.csv`):
  - C1 `_C1.png`: verdict + score only
  - C2 `_C2.png`: + outline of the suspected area + one-line reason
  - C3 `_C3.png`: + reliability badge, metadata note, known limits, next steps
- `_expert.png` (heatmaps) is for the thesis figures, not for participants.

## Per image (e.g. one Google Forms section per image)
1. Show `imgNN_C0_plain.png` only. Ask: "Has part of this image been edited with AI?" (Yes / No) and "How sure are you?" (1-5).
2. Show the card for the participant's condition. Ask the same two questions again.
3. For C2/C3 only: "The explanation helped me decide" (1-5).

## After all images
- Trust in the tool: the 12-item Trust in Automation scale (Jian et al., 2000), 1-7.
- Explanation quality: the 10-item System Causability Scale (Holzinger et al., 2020), 1-5.
- Workload: NASA-TLX raw (6 items, 0-100).
- Comprehension check: "What does 'Reliability: Low' mean?" (multiple choice) and "Does 'No AI edit found' prove that an image is real?" (Yes / No; correct answer: No).
- Copy the exact item wording from the original papers.

## What to report (per condition; Wilcoxon signed-rank or a mixed-effects logistic model, presented as an exploratory pilot)
- Accuracy before vs after seeing the tool.
- Appropriate reliance (Schemmer et al., 2023): when the tool is right and the participant was wrong at first, how often they switch to the tool (relative AI reliance); when the tool is wrong and the participant was right at first, how often they keep their own answer (relative self-reliance).
- Over-reliance = following the tool when it is wrong; under-reliance = ignoring it when it is right.
- Change in confidence; trust, causability and workload scores.
- Debrief every participant at the end: tell them which tool answers were wrong and that the tool has known limits.
""")
    print('cards for', len(P), 'images ->', CD)

# ======================= explain =======================
else:
    Rf = json.load(open(CF)) if os.path.isfile(CF) else R; CD = os.path.join(LO, 'cards_custom'); os.makedirs(CD, exist_ok=True)
    for path in args.images:
        img, p, conf, p_j, info = run(open(path, 'rb').read()); E = explain(img, p, conf, p_j, info, Rf, 3)
        out = os.path.join(CD, os.path.splitext(os.path.basename(path))[0] + '_card.png')
        card(img, E['region'], E['facts'], E['verdict'], E['badge'], E['text'], out, 3, {'edit probability': p, 'TruFor confidence': conf})
        print(path, '->', E['verdict'], E['badge'], E['why']); print('  ' + '\n  '.join(E['text']))
