"""D2 report: held-out evaluation for runs A/B, vs vanilla TruFor and vs the D1 single-generator models
on identical images.  Pre-registered rule (written before D2 ran, applied per run):
  primary   : on CocoGlide, dino_multi IoU >= vanilla IoU  AND  dino_multi real FP area <= vanilla
  secondary : (only if none_multi was run) dino_multi - none_multi >= +0.03 IoU, Holm p < 0.05, on each held-out unseen set
  verdict   : FIXED if the primary holds in both runs, PARTIAL if in one, NOT FIXED otherwise."""
import os, json, numpy as np, pandas as pd
from common import OUT

HALF = {s: set(v) for s, v in json.load(open(os.path.join(OUT, 'd2_train_half_k.json'))).items()}
HELD = {'A': {'test_sdxl': 'all', 'test_lama': 'half', 'test_coco': 'all'},
        'B': {'test_lama': 'all', 'test_sdxl': 'half', 'test_coco': 'all'}}
MET = ['iou', 'f1_best', 'f1_fixed']
dv = pd.read_csv(os.path.join(OUT, 'metrics_vanilla.csv'))


def load(pattern_dir, v):
    fs = [os.path.join(pattern_dir, f) for f in sorted(os.listdir(pattern_dir)) if f.startswith(f'metrics_{v}_s') and f.endswith('.csv')]
    if not fs: return None, 0
    d = pd.concat([pd.read_csv(f) for f in fs]).groupby(['set', 'k', 'label'], as_index=False)[MET + ['fp_area', 'tp', 'fp', 'fn']].mean()
    return d, len(fs)


def keep(d, s, how):
    x = d[d.set == s]
    return x[~x.k.isin(HALF[s])] if how == 'half' else x


def boot(a, b, B=10000, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float); bs = d[np.random.default_rng(seed).integers(0, len(d), (B, len(d)))].mean(1)
    return float(d.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / B)


S = {'rule': __doc__.split('Pre-registered rule')[1].strip(), 'runs': {}}
single = {v: load(OUT, v)[0] for v in ['none', 'dino']}
primary_ok = []
for run, held in HELD.items():
    rd = os.path.join(OUT, f'run{run}')
    if not os.path.isdir(rd): continue
    M = {v: load(rd, v) for v in ['none', 'dino']}
    if M['dino'][0] is None: continue  # 'none' is optional (fast mode: dino only)
    R = {'seeds': {v: M[v][1] for v in M}, 'sets': {}, 'comparisons': {}}
    pv = {}
    for s, how in held.items():
        src = {'vanilla': dv, 'none_single': single['none'], 'dino_single': single['dino'], 'none_multi': M['none'][0], 'dino_multi': M['dino'][0]}
        K = {n: keep(d, s, how) for n, d in src.items() if d is not None}
        R['sets'][s] = {'images': how, **{n: dict(iou=round(float(x[x.label == 1].iou.mean()), 4), f1_best=round(float(x[x.label == 1].f1_best.mean()), 4),
                                                   real_fp=round(float(x[x.label == 0].fp_area.mean()), 4), n_fakes=int((x.label == 1).sum())) for n, x in K.items()}}
        fk = {n: x[x.label == 1].sort_values('k') for n, x in K.items()}
        for a, b in [('dino_multi', 'none_multi'), ('dino_multi', 'vanilla'), ('dino_multi', 'dino_single')]:
            if b not in fk: continue
            d, ci, p = boot(fk[a].iou.values, fk[b].iou.values)
            R['comparisons'][f'{s}:{a}-{b}:iou'] = dict(diff=round(d, 4), ci95=[round(c, 4) for c in ci], p=round(p, 4))
            if (a, b) == ('dino_multi', 'none_multi'): pv[s] = (d, p)
    order = sorted(pv, key=lambda s: pv[s][1]); run_max = 0; holm = {}
    for r, s in enumerate(order): run_max = max(run_max, min(1.0, (len(order) - r) * pv[s][1])); holm[s] = run_max
    R['secondary_dino_minus_none'] = {s: dict(diff=round(pv[s][0], 4), p_holm=round(holm[s], 4), pass_=bool(pv[s][0] >= 0.03 and holm[s] < 0.05)) for s in order}
    c = R['sets']['test_coco']
    R['primary'] = dict(coco_iou_ge_vanilla=c['dino_multi']['iou'] >= c['vanilla']['iou'], coco_fp_le_vanilla=c['dino_multi']['real_fp'] <= c['vanilla']['real_fp'])
    R['primary']['pass'] = all(R['primary'].values()); primary_ok.append(R['primary']['pass'])
    S['runs'][run] = R
n = sum(primary_ok)
S['verdict'] = ('FIXED' if n == 2 else 'PARTIAL' if n == 1 else 'NOT FIXED') + f' (primary passed in {n}/{len(primary_ok)} runs)'
json.dump(S, open(os.path.join(OUT, 'd2_summary.json'), 'w'), indent=1)
for run, R in S['runs'].items():
    print(f'=== run {run}  seeds {R["seeds"]}')
    print(pd.DataFrame({(s, k): v for s, d in R['sets'].items() for k, v in d.items() if k != 'images'}).T.to_string())
    print('secondary', R['secondary_dino_minus_none']); print('primary', R['primary'])
print('VERDICT:', S['verdict'])
