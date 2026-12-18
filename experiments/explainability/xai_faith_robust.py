"""Robust faithfulness: rescaled restoration-deletion curves clipped to [0, 2], medians and a paired sign test
(share of images where the map beats random). Use when a few curves explode (tiny initial fake mass).
XAI_DIR = folder with xai_curves.csv / xai_rows.jsonl."""
import os, numpy as np, pandas as pd
D = os.environ.get('XAI_DIR', 'results'); MINGAP, MAXGT = 0.2, 0.3; rng = np.random.default_rng(0)
C = pd.read_csv(os.path.join(D, 'xai_curves.csv')).drop_duplicates(['set', 'model', 'k', 'method'], keep='last')
R = pd.read_json(os.path.join(D, 'xai_rows.jsonl'), lines=True); R = R[R.label == 1].drop_duplicates(['set', 'model', 'k'], keep='last')
FC = [c for c in C.columns if c.startswith('f')]; FR = np.array([float(c[1:]) for c in FC]); trap = getattr(np, 'trapezoid', None) or np.trapz
fl = C[C.method == 'oracle'].set_index(['set', 'model', 'k'])['f0.5'].rename('floor')
C = C.join(fl, on=['set', 'model', 'k']).join(R.set_index(['set', 'model', 'k'])['gt_frac'], on=['set', 'model', 'k']); C['gap'] = 1 - C.floor
V = C[(C.gap >= MINGAP) & (C.gt_frac <= MAXGT)].copy()
Y = np.clip((V[FC].to_numpy() - V.floor.to_numpy()[:, None]) / V.gap.to_numpy()[:, None], 0, 2); V['auc'] = trap(Y, FR, axis=1) / FR[-1]
md = ['# Robust faithfulness (rescaled deletion, curves clipped to [0, 2])\n', 'Median AUC per map (lower = more faithful). "beats random" = share of images where the map AUC < random AUC, with 95% bootstrap CI; > 0.5 with CI above 0.5 = faithful.\n']
for s in sorted(V.set.unique()):
    md += [f'\n## {s}\n', '| model | n | pred | gc3 | gc4 | occ | random | beats random: pred / gc3 / gc4 / occ |', '|---|---|---|---|---|---|---|---|']
    for mo in sorted(V.model.unique()):
        P = V[(V.set == s) & (V.model == mo)].pivot(index='k', columns='method', values='auc')
        if len(P) < 5: continue
        cells = []
        for m in ['pred', 'gc3', 'gc4', 'occ']:
            w = (P[m] < P['random']).astype(float).to_numpy(); b = w[rng.integers(0, len(w), (2000, len(w)))].mean(1); lo, hi = np.percentile(b, [2.5, 97.5])
            cells.append(f"{w.mean():.2f} [{lo:.2f}, {hi:.2f}]{' *' if lo > .5 else ''}")
        md.append(f'| {mo} | {len(P)} | ' + ' | '.join(f'{P[m].median():.2f}' for m in ['pred', 'gc3', 'gc4', 'occ', 'random']) + ' | ' + ' / '.join(cells) + ' |')
open(os.path.join(D, 'XAI_FAITHFULNESS_ROBUST.md'), 'w', encoding='utf-8').write('\n'.join(md)); print('\n'.join(md))
