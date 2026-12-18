"""Step 3: metrics and statistics -> results/summary.json and results/RESULTS.md"""
import glob, json, numpy as np
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from common import *

man = pd.read_csv(os.path.join(CACHE, 'manifest.csv'))
V = np.load(os.path.join(CACHE, 'vanilla_outputs.npz')); VMAP = V['map'].astype(np.float32); SC = V['score']
MASKS = {i: load_mask(r['mask']) for i, r in man.iterrows() if r['label'] == 1}


def per_image(maps, ids):
    rows = []
    for k, i in enumerate(ids):
        if man.label[i] != 1: continue
        p = maps[k].astype(np.float32); g = MASKS[i]
        fb, f5 = trufor_f1(p, g); pm = pos_metrics(p, g)
        rows.append(dict(i=int(i), f1_best=fb, f1_fixed=f5, f1_pos=pm['f1_pos'], iou=pm['iou'], gt_frac=float(g.mean())))
    return pd.DataFrame(rows)


def pooled(maps, ids):
    b = maps.astype(np.float32) > 0.5
    g = np.stack([MASKS[i] if man.label[i] == 1 else np.zeros((256, 256), bool) for i in ids])
    real = np.array([man.label[i] == 0 for i in ids])
    return float((b & g).sum() / max((b | g).sum(), 1)), float(b[real].mean())


S = {}
# ---------- A1: official benchmark, all 512 fakes + 1024 for detection ----------
fk = man.index[man.label == 1].to_numpy(); allv = per_image(VMAP[fk], fk)
lab = man.label.to_numpy()
S['A1_benchmark'] = dict(
    n_fakes=len(allv), f1_best=allv.f1_best.mean(), f1_fixed=allv.f1_fixed.mean(), f1_pos=allv.f1_pos.mean(), iou=allv.iou.mean(),
    img_auc=float(roc_auc_score(lab, SC)), img_bacc=float(balanced_accuracy_score(lab, SC > 0.5)),
    img_acc=float(((SC > 0.5) == lab).mean()),
    pixel_auc=float(np.mean([roc_auc_score(MASKS[i].ravel(), VMAP[i].ravel()) for i in fk if 0 < MASKS[i].mean() < 1])),
    paper=dict(f1_best=.720, f1_fixed=.523, img_auc=.752, img_bacc=.639))
# mask-size bins
q = allv.gt_frac.quantile([1 / 3, 2 / 3]).to_numpy()
allv['bin'] = np.where(allv.gt_frac <= q[0], 'small', np.where(allv.gt_frac <= q[1], 'medium', 'large'))
S['A1_by_mask_size'] = allv.groupby('bin')[['f1_best', 'f1_fixed', 'iou']].mean().round(4).to_dict('index')

# ---------- controlled variants on the test split ----------
SPLIT = json.load(open(os.path.join(OUT, 'split.json')))
TE = man.index[man.pair.isin(SPLIT['test'])].to_numpy()
van = per_image(VMAP[TE], TE); vp = pooled(VMAP[TE], TE)
tab = {'vanilla': dict(f1_best=van.f1_best.mean(), f1_fixed=van.f1_fixed.mean(), f1_pos=van.f1_pos.mean(), iou=van.iou.mean(),
                       pooled_iou_104=vp[0], real_fp_area=vp[1], trainable=0)}
PI = {'vanilla': van.set_index('i')}
for v in ['none', 'gray', 'hf', 'dct', 'dino']:
    fs = sorted(glob.glob(os.path.join(OUT, f'pred_test_{v}_s*.npy')))
    if not fs: continue
    dfs, pools, logs = [], [], []
    for f in fs:
        P = np.load(f); dfs.append(per_image(P, TE).set_index('i')); pools.append(pooled(P, TE))
        logs.append(json.load(open(f.replace('pred_test_', 'log_').replace('.npy', '.json'))))
    mean_df = sum(dfs) / len(dfs); PI[v] = mean_df
    seed_iou = [d.iou.mean() for d in dfs]; seed_f1 = [d.f1_fixed.mean() for d in dfs]
    tab[v] = dict(f1_best=mean_df.f1_best.mean(), f1_fixed=mean_df.f1_fixed.mean(), f1_pos=mean_df.f1_pos.mean(), iou=mean_df.iou.mean(),
                  iou_seed_sd=float(np.std(seed_iou)), f1_fixed_seed_sd=float(np.std(seed_f1)),
                  pooled_iou_104=float(np.mean([p[0] for p in pools])), real_fp_area=float(np.mean([p[1] for p in pools])),
                  trainable=logs[0]['trainable'], seeds=len(fs), best_epochs=[l['best_epoch'] for l in logs],
                  val_pooled_iou=float(np.mean([l['best_val_iou'] for l in logs])))
S['variants_test'] = tab

# paired bootstrap over the 52 test fakes (per-image metric averaged over seeds)
cmp = {}
for v in [k for k in PI if k not in ('vanilla',)]:
    for ref in ['vanilla', 'none']:
        if ref == v or ref not in PI: continue
        for met in ['iou', 'f1_fixed']:
            cmp[f'{v}-{ref}:{met}'] = paired_bootstrap(PI[v][met].values, PI[ref].loc[PI[v].index][met].values)
for a, b in [('hf', 'gray'), ('dct', 'gray'), ('dino', 'gray')]:
    if a in PI and b in PI:
        for met in ['iou', 'f1_fixed']:
            cmp[f'{a}-{b}:{met}'] = paired_bootstrap(PI[a][met].values, PI[b][met].values)
S['paired_bootstrap_test'] = {k: dict(diff=round(d, 4), ci95=[round(l, 4), round(h, 4)], significant=bool(l > 0 or h < 0)) for k, (d, l, h) in cmp.items()}

json.dump(S, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1, default=float)
print(json.dumps(S, indent=1, default=lambda x: round(float(x), 4)))
