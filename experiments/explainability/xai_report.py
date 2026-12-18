"""Explainability step 3: aggregate xai_rows.jsonl -> OUT/xai_summary.json + OUT/XAI_TABLES.md (+ deletion-curve figure).

Means with 95% bootstrap CIs over images; paired tests (bootstrap CI of the mean difference) for
  (a) each map's deletion AUC vs random order (faithfulness above chance), and
  (b) dino vs vanilla on the same images.
"""
import os, json, numpy as np, pandas as pd
from xai_common import OUT, paired_bootstrap

R = pd.read_json(os.path.join(OUT, 'xai_rows.jsonl'), lines=True)
C = pd.read_csv(os.path.join(OUT, 'xai_curves.csv'))
FK = R[R.label == 1]; RL = R[R.label == 0]
MAPS = [m for m in ['pred', 'gc3', 'gc4', 'occ'] if f'{m}_energy' in FK]
PL = ['energy', 'hit', 'sal_auc', 'topk_iou']


def ci(x, B=2000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0: return [np.nan] * 3
    b = np.random.default_rng(0).choice(x, (B, len(x))).mean(1)
    return [round(float(x.mean()), 4), round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]


S = dict(n_fakes=FK.groupby(['set', 'model']).size().to_dict().__repr__(), per=dict(), vs_random=dict(), dino_vs_vanilla=dict())
md = ['# Explainability results\n', 'Means with [95% bootstrap CI]. Deletion AUC: lower = more faithful (fake mass falls faster when the map\'s top pixels are restored to authentic).\n']
for s in sorted(FK.set.unique()):
    md.append(f'\n## {s}\n')
    md.append('| model | map | energy-in-GT | pointing hit | saliency AUC | top-k IoU | deletion AUC | stability r (JPEG75) |')
    md.append('|---|---|---|---|---|---|---|---|')
    for mo in sorted(FK.model.unique()):
        d = FK[(FK.set == s) & (FK.model == mo)]
        if d.empty: continue
        key = f'{s}/{mo}'; S['per'][key] = dict(iou=ci(d.iou), calib_auc_fake=ci(d.calib_auc),
                                                calib_auc_real=ci(RL[(RL.set == s) & (RL.model == mo)].calib_auc),
                                                fp_area_real=ci(RL[(RL.set == s) & (RL.model == mo)].fp_area),
                                                random_del=ci(d.random_del_auc), oracle_del=ci(d.oracle_del_auc))
        if 'pasteback_iou' in d and d.pasteback_iou.notna().any():
            S['per'][key]['pasteback_iou'] = ci(d.pasteback_iou); S['per'][key]['pasteback_minus_orig_iou'] = list(paired_bootstrap(d.pasteback_iou, d.iou))
        for m in MAPS:
            v = {k: ci(d[f'{m}_{k}']) for k in PL}; v['del_auc'] = ci(d[f'{m}_del_auc'])
            v['stab_r'] = ci(d[f'{m}_stab_r']) if f'{m}_stab_r' in d else [np.nan] * 3
            S['per'][key][m] = v
            S['vs_random'][f'{key}/{m}'] = list(paired_bootstrap(d[f'{m}_del_auc'], d.random_del_auc))
            f = lambda c: f'{c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}]' if not np.isnan(c[0]) else '-'
            md.append(f"| {mo} | {m} | {f(v['energy'])} | {f(v['hit'])} | {f(v['sal_auc'])} | {f(v['topk_iou'])} | {f(v['del_auc'])} | {f(v['stab_r'])} |")
        p = S['per'][key]
        md.append(f"| {mo} | *random / oracle order* | | | | | {p['random_del'][0]:.3f} / {p['oracle_del'][0]:.3f} | |")
    md.append('')
    for mo in sorted(FK.model.unique()):
        p = S['per'].get(f'{s}/{mo}')
        if p: md.append(f"- {mo}: IoU {p['iou'][0]:.3f}; conf-map error AUROC fakes {p['calib_auc_fake'][0]:.3f} / reals {p['calib_auc_real'][0]:.3f}; real false-alarm area {p['fp_area_real'][0]:.4f}"
                        + (f"; paste-back IoU {p['pasteback_iou'][0]:.3f} (diff {p['pasteback_minus_orig_iou'][0]:+.3f})" if 'pasteback_iou' in p else ''))
    if {'vanilla', 'dino'} <= set(FK.model):
        a = FK[(FK.set == s) & (FK.model == 'dino')].set_index('k'); b = FK[(FK.set == s) & (FK.model == 'vanilla')].set_index('k'); ix = a.index.intersection(b.index)
        for m in MAPS:
            for k in ['energy', 'del_auc']:
                S['dino_vs_vanilla'][f'{s}/{m}/{k}'] = list(paired_bootstrap(a.loc[ix, f'{m}_{k}'], b.loc[ix, f'{m}_{k}']))

json.dump(S, open(os.path.join(OUT, 'xai_summary.json'), 'w'), indent=1, default=float)
md.append('\n## Deletion AUC minus random (paired; negative CI = faithful above chance)\n')
md += [f'- {k}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]' for k, v in S['vs_random'].items()]
if S['dino_vs_vanilla']:
    md.append('\n## dino minus vanilla (paired)\n'); md += [f'- {k}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]' for k, v in S['dino_vs_vanilla'].items()]
open(os.path.join(OUT, 'XAI_TABLES.md'), 'w', encoding='utf-8').write('\n'.join(md))

try:  # mean deletion curves per set/model
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fr = [c for c in C.columns if c.startswith('f')]; x = [float(c[1:]) for c in fr]
    g = C.groupby(['set', 'model', 'method'])[fr].mean(); keys = sorted({(a, b) for a, b, _ in g.index})
    fig, ax = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3), squeeze=False)
    for a, (s, mo) in zip(ax[0], keys):
        for meth in g.loc[(s, mo)].index: a.plot(x, g.loc[(s, mo, meth)].values, marker='.', label=meth)
        a.set_title(f'{s}\n{mo}', fontsize=8); a.set_xlabel('fraction restored'); a.set_ylim(0, 1.2)
    ax[0][0].set_ylabel('fake mass / initial'); ax[0][-1].legend(fontsize=6); fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'deletion_curves.png'), dpi=120)
except Exception as e: print('plot skipped', e)
print(open(os.path.join(OUT, 'XAI_TABLES.md'), encoding='utf-8').read())
