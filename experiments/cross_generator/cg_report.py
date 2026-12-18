"""D1 step 3: aggregate per test set, paired bootstrap, Holm correction, pre-registered decision -> summary.json"""
import os, glob, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from common import *

TESTS = ['test_in', 'test_sd2', 'test_sdxl', 'test_lama', 'test_coco']; UNSEEN = TESTS[1:]
dv = pd.read_csv(os.path.join(OUT, 'metrics_vanilla.csv'))
runs = {}
for f in sorted(glob.glob(os.path.join(OUT, 'metrics_*_s*.csv'))):
    v = os.path.basename(f)[8:].rsplit('_s', 1)[0]; runs.setdefault(v, []).append(pd.read_csv(f))
MET = ['f1_best', 'f1_fixed', 'f1_pos', 'iou']


def seed_mean(dfs):
    key = ['set', 'k', 'label']; cols = MET + ['score_max', 'tp', 'fp', 'fn', 'fp_area', 'gt_frac']
    return pd.concat(dfs).groupby(key, as_index=False)[cols].mean()


def summarize(d, s, trufor_score=False):
    x = d[d.set == s]; fk = x[x.label == 1]; rl = x[x.label == 0]
    out = {m: float(fk[m].mean()) for m in MET}
    out['pooled_iou'] = float(x.tp.sum() / max(x.tp.sum() + x.fp.sum() + x.fn.sum(), 1))
    out['real_fp_area'] = float(rl.fp_area.mean()); out['n_fakes'] = len(fk); out['n_reals'] = len(rl)
    out['img_auc_maxmap'] = float(roc_auc_score(x.label, x.score_max))
    if trufor_score: out['img_auc_trufor_score'] = float(roc_auc_score(x.label, x.score_trufor))
    q = fk.gt_frac.quantile([1 / 3, 2 / 3]).to_numpy()
    b = np.where(fk.gt_frac <= q[0], 'small', np.where(fk.gt_frac <= q[1], 'medium', 'large'))
    out['iou_by_size'] = fk.assign(bin=b).groupby('bin').iou.mean().round(4).to_dict()
    return out


def boot(a, b, B=10000, seed=0):
    d = np.asarray(a, float) - np.asarray(b, float); rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean()); return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), max(float(p), 1 / B)


S = {'per_set': {}, 'comparisons': {}}
AV = {v: seed_mean(dfs) for v, dfs in runs.items()}
for s in TESTS:
    if s not in set(dv.set): continue
    S['per_set'][s] = {'vanilla': summarize(dv, s, True)}
    for v, d in AV.items():
        S['per_set'][s][v] = summarize(d, s); S['per_set'][s][v]['seeds'] = len(runs[v])
        S['per_set'][s][v]['iou_seed_sd'] = float(np.std([r[(r.set == s) & (r.label == 1)].iou.mean() for r in runs[v]]))

pv = {}
for s in S['per_set']:
    fk = lambda d: d[(d.set == s) & (d.label == 1)].sort_values('k')
    pairs = [('dino', 'none'), ('dino', 'vanilla'), ('none', 'vanilla')]
    for a, b in pairs:
        A = fk(AV[a]) if a in AV else None; Bd = fk(AV[b]) if b in AV else fk(dv)
        if A is None: continue
        for m in ['iou', 'f1_fixed']:
            d, lo, hi, p = boot(A[m].values, Bd[m].values)
            S['comparisons'][f'{s}:{a}-{b}:{m}'] = dict(diff=round(d, 4), ci95=[round(lo, 4), round(hi, 4)], p=round(p, 4))
            if (a, b, m) == ('dino', 'none', 'iou') and s in UNSEEN: pv[s] = (d, p)

# Holm over the unseen sets (dino - none, IoU)
order = sorted(pv, key=lambda s: pv[s][1]); holm = {}; running = 0
for r, s in enumerate(order):
    running = max(running, min(1.0, (len(order) - r) * pv[s][1])); holm[s] = running
S['holm_dino_minus_none_iou'] = {s: dict(diff=round(pv[s][0], 4), p=round(pv[s][1], 4), p_holm=round(holm[s], 4)) for s in order}
wins = [s for s in order if pv[s][0] >= 0.03 and holm[s] < 0.05]
fp_ok = all(S['per_set'][s]['dino']['real_fp_area'] <= S['per_set'][s]['vanilla']['real_fp_area'] for s in wins) if 'dino' in AV else False
S['decision'] = dict(unseen_sets_with_significant_gain=wins, real_fp_not_above_vanilla=fp_ok,
                     verdict='SUPPORTED: continue direction D' if len(wins) >= 2 and fp_ok else 'NOT SUPPORTED: fall back to direction B')
json.dump(S, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
print(json.dumps(S['decision'], indent=1))
