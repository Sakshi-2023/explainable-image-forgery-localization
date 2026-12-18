"""Corrected faithfulness analysis (no GPU): rescale each restoration-deletion curve between the fake (1) and its
fully-restored state (0) and keep only images where that gap is measurable.

Why: vanilla TruFor puts much fake mass on untouched background, so restoring the whole edit lowers the fake mass
only to ~0.85-1.0 of its start (oracle ~= random), and raw deletion AUC cannot discriminate maps.

Floor = the GT-oracle curve value at f=0.5: the image is then fully authentic (paste-back data: pixels outside the
mask are identical), so the floor is the paired real's fake mass relative to the fake's. Valid only if every block
touching the mask was restored by f=0.5, so images with GT fraction > MAXGT are excluded.
Rescaled AUC: 1 = no drop over the curve, 0 = instant drop to the authentic level (lower = more faithful).
Images with gap = 1 - floor < MINGAP are excluded (no measurable range).
Writes results/XAI_FAITHFULNESS_RESCALED.md
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'cross_generator'))
from common import paired_bootstrap

TAG = sys.argv[1] if len(sys.argv) > 1 else ''
D = os.environ.get('XAI_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')); MINGAP, MAXGT = 0.2, 0.3
C = pd.read_csv(os.path.join(D, f'xai_curves{TAG}.csv')).drop_duplicates(['set', 'model', 'k', 'method'], keep='last')
R = pd.read_json(os.path.join(D, f'xai_rows{TAG}.jsonl'), lines=True); R = R[R.label == 1].drop_duplicates(['set', 'model', 'k'], keep='last')
FC = [c for c in C.columns if c.startswith('f')]; FR = np.array([float(c[1:]) for c in FC])
trap = getattr(np, 'trapezoid', None) or np.trapz
floor = C[C.method == 'oracle'].set_index(['set', 'model', 'k'])['f0.5'].rename('floor')
C = C.join(floor, on=['set', 'model', 'k']).join(R.set_index(['set', 'model', 'k'])['gt_frac'], on=['set', 'model', 'k'])
C['gap'] = 1 - C.floor
V = C[(C.gap >= MINGAP) & (C.gt_frac <= MAXGT)].copy()
Y = (V[FC].to_numpy() - V.floor.to_numpy()[:, None]) / V.gap.to_numpy()[:, None]
V['auc'] = trap(Y, FR, axis=1) / FR[-1]; V['overshoot'] = (V[FC].to_numpy() > 1.05).any(1)

md = ['# Faithfulness, rescaled deletion (lower = more faithful; 0 = instant drop to the authentic level)\n',
      f'Kept images with an authentic-vs-fake mass gap >= {MINGAP} and GT fraction <= {MAXGT}. "n" = kept / total fakes.\n']
for s in sorted(V.set.unique()):
    md += [f'\n## {s}\n', '| model | n | median gap | pred | gc3 | gc4 | occ | random | map minus random [95% CI] |', '|---|---|---|---|---|---|---|---|---|']
    for mo in sorted(V.model.unique()):
        d = V[(V.set == s) & (V.model == mo)]; tot = R[(R.set == s) & (R.model == mo)].shape[0]
        if d.empty: md.append(f'| {mo} | 0/{tot} | - | | | | | | test has no range |'); continue
        P = d.pivot(index='k', columns='method', values='auc'); ms = [m for m in ['pred', 'gc3', 'gc4', 'occ'] if m in P]
        diffs = '; '.join(f'{m} {a:+.2f} [{lo:+.2f},{hi:+.2f}]' for m in ms for a, lo, hi in [paired_bootstrap(P[m], P['random'])]) if len(P) >= 5 else 'n<5'
        md.append(f"| {mo} | {len(P)}/{tot} | {d.groupby('k').gap.first().median():.2f} | " + ' | '.join(f'{P[m].mean():.2f}' if m in P else '-' for m in ['pred', 'gc3', 'gc4', 'occ', 'random']) + f' | {diffs} |')
md.append('\n## Overshoot: share of curves rising above 1.05 (restoring patches made the image look MORE fake)\n')
o = C.assign(over=(C[FC].to_numpy() > 1.05).any(1)).groupby(['model', 'method']).over.mean().unstack().round(2)
md.append('| model | ' + ' | '.join(o.columns) + ' |'); md.append('|---' * (len(o.columns) + 1) + '|'); md += [f'| {i} | ' + ' | '.join(f'{v:.2f}' for v in r) + ' |' for i, r in o.iterrows()]
open(os.path.join(D, f'XAI_FAITHFULNESS_RESCALED{TAG}.md'), 'w', encoding='utf-8').write('\n'.join(md)); print('\n'.join(md))
