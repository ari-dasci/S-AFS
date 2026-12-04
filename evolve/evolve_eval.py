"""Evaluation of the first runs of EVOLVE (T = 96, F = 128).
Usage: python -I evolve/evolve_eval.py <data dir> <EVOLVE repo> <npz dir> <out prefix>
"""
import sys, glob, json, re, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

root, repo, rdir, out = sys.argv[1:5]
L, H, K10 = 96, 128, 10
LEADS = [1, 10, 50]; ALERT = [0.01, 0.05]; LEAD_BINS = [(1, 10), (11, 50), (51, 128)]


def load(ds):
    d = f'{root}/{ds}'
    if ds == 'PSM':
        tr = np.nan_to_num(pd.read_csv(f'{d}/train.csv').values[:, 1:]); te = np.nan_to_num(pd.read_csv(f'{d}/test.csv').values[:, 1:])
        lab = pd.read_csv(f'{d}/test_label.csv').values[:, 1].astype(int)
    else:
        tr = np.load(f'{d}/{ds}_train.npy'); te = np.load(f'{d}/{ds}_test.npy'); lab = np.load(f'{d}/{ds}_test_label.npy').astype(int)
    E = json.load(open(f'{d}/entities.json')); ents = E['test']
    if ds == 'MSL':
        def reorder(arr, lst):
            b = np.cumsum([0] + [n for _, n in lst]); segs = {nm: arr[b[k]:b[k + 1]] for k, (nm, n) in enumerate(lst)}
            order = sorted(segs); return np.concatenate([segs[k] for k in order]), [[k, len(segs[k])] for k in order]
        tr, _ = reorder(tr, E['train']); te, ents = reorder(te, ents); lab, _ = reorder(lab, E['test'])
    bounds = np.cumsum([0] + [n for _, n in ents])
    return tr, te, lab, bounds


def msl_official(tr, te, lab):
    df = pd.read_csv(f'{repo}/dataset/anomaly_detect/data/MSL.csv')
    w = df.pivot(index='date', columns='cols', values='data').sort_index()
    x, y = w['col_0'].values, w['label'].values.astype(int)
    ok_x = np.allclose(x, np.r_[tr[:, 0], te[:, 0]], atol=1e-5); ok_y = np.array_equal(y[len(tr):], lab)
    return x[:len(tr), None], x[len(tr):, None], ok_x, ok_y


def strict(lab, bounds, O, m):
    n = len(lab); ent = np.searchsorted(bounds, np.arange(n), side='right') - 1
    onset = (lab == 1) & ((np.r_[0, lab[:-1]] == 0) | np.r_[True, ent[1:] != ent[:-1]])
    on_idx = np.where(onset)[0]
    cls = np.full(len(O), -1); t_on = np.full(len(O), -1); clean = np.zeros(len(O), bool)
    for k, o in enumerate(O):
        if o + H > n or ent[o - L] != ent[o + H - 1] or lab[o - L:o].any():
            continue
        clean[k] = True
        t = on_idx[(on_idx >= o) & (on_idx < o + H)]
        if len(t) == 0:
            if not lab[o:o + H].any(): cls[k] = 0
            continue
        if t[0] >= o - 1 + m: cls[k] = 1; t_on[k] = t[0]
    return cls, t_on, clean, ent


def controls(trZ, Z, origins):
    pca = PCA(n_components=0.95, svd_solver='full').fit(trZ)
    rec = ((Z - pca.inverse_transform(pca.transform(Z))) ** 2).mean(1); zm = np.abs(Z).max(1)
    g = lambda p: np.array([p[o - K10:o].max() for o in origins])
    return {'pca_now': g(rec), 'zmax_now': g(zm)}


def metrics(s, cls, t_on, O, s_val):
    pos, neg = cls == 1, cls == 0; r = dict(n_pos=int(pos.sum()), n_neg=int(neg.sum()))
    if pos.sum() and neg.sum():
        y = np.r_[np.ones(pos.sum()), np.zeros(neg.sum())]; sc = np.r_[s[pos], s[neg]]
        r['AP'] = average_precision_score(y, sc); r['AUC'] = roc_auc_score(y, sc); r['prev'] = pos.mean() / (pos.mean() + neg.mean())
    for a in ALERT:
        thr = np.quantile(s_val, 1 - a)
        al = s > thr
        r[f'R_val{int(a*100)}'] = float(al[pos].mean()) if pos.sum() else np.nan
        r[f'FA_val{int(a*100)}'] = float(al[neg].mean()) if neg.sum() else np.nan
        leads = t_on[pos] - (O[pos] - 1)
        for lo, hi in LEAD_BINS:
            msk = (leads >= lo) & (leads <= hi)
            r[f'R_val{int(a*100)}_lead{lo}-{hi}'] = float(al[pos][msk].mean()) if msk.sum() else np.nan
        r[f'lead_med_val{int(a*100)}'] = float(np.median(leads[al[pos]])) if al[pos].sum() else np.nan
    for fa in ALERT:
        if neg.sum() and pos.sum():
            thr = np.quantile(s[neg], 1 - fa, method='higher'); r[f'R@FAtest{int(fa*100)}'] = float((s[pos] > thr).mean())
    return r


def boot(sa, sb, cls, groups, B=2000, seed=0):
    keep = cls >= 0; sa, sb, y, g = sa[keep], sb[keep], cls[keep], groups[keep]
    rng = np.random.default_rng(seed); ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}; d = []
    for _ in range(B):
        sel = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        if y[sel].min() == y[sel].max(): continue
        d.append(average_precision_score(y[sel], sa[sel]) - average_precision_score(y[sel], sb[sel]))
    d = np.array(d); return float(d.mean()), float(np.quantile(d, .025)), float(np.quantile(d, .975)), len(d)


rows, corr, boots, checks, perent = [], [], [], [], []
for ds in ['MSL', 'PSM', 'SMD']:
    files = sorted(glob.glob(f'{rdir}/evolve_{ds}_s*.npz')); files = [f for f in files if 'smoke' not in f]
    if not files: continue
    tr, te, lab, bounds = load(ds)
    if ds == 'MSL':
        tr, te, okx, oky = msl_official(tr, te, lab); checks.append(dict(ds=ds, msl_col0_equal=bool(okx), msl_label_equal=bool(oky)))
    z0 = np.load(files[0]); O = z0['origins_test']; Ov = z0['origins_val']; vstart = int(z0['val_start_in_train'])
    assert np.array_equal(z0['test_label'].astype(int), lab), 'label mismatch'
    sc = StandardScaler().fit(tr[:vstart]); trZ, teZ, vaZ = sc.transform(tr[:vstart]), sc.transform(te), sc.transform(tr[vstart:])
    ct, cv = controls(trZ, teZ, O), controls(trZ, vaZ, Ov)
    rng = np.random.default_rng(12345)
    meth = {k: (ct[k], cv[k]) for k in ct}
    meth['var_history'] = (z0['sig2_test'], z0['sig2_val']); meth['random'] = (rng.random(len(O)), rng.random(len(Ov)))
    seeds = {}
    for f in files:
        z = np.load(f); s = re.search(r'_s(\d+)\.npz', f).group(1)
        assert np.array_equal(z['origins_test'], O)
        checks.append(dict(ds=ds, seed=s, official_equal=bool(z['official_equal'])))
        for nm in ['post', 'pre']:
            for agg in ['max', 'mean']:
                fn = np.max if agg == 'max' else np.mean
                meth[f'EVOLVE_{nm}_{agg}_s{s}'] = (fn(z[f'{nm}_test'], 1), fn(z[f'{nm}_val'], 1))
        seeds[s] = z
    groups = (np.arange(len(O)) // 10) if ds == 'PSM' else (np.searchsorted(bounds, O - L, side='right') - 1)
    for m in LEADS:
        cls, t_on, clean, ent = strict(lab, bounds, O, m)
        for nm, (st, sv) in meth.items():
            rows.append(dict(ds=ds, m=m, method=nm, **metrics(st, cls, t_on, O, sv)))
        if m == 10:
            for s in seeds:
                post, pre = meth[f'EVOLVE_post_max_s{s}'][0], meth[f'EVOLVE_pre_max_s{s}'][0]
                c = clean
                corr.append(dict(ds=ds, seed=s, n=int(c.sum()),
                                 rho_post_varhist=spearmanr(post[c], meth['var_history'][0][c])[0],
                                 rho_pre_varhist=spearmanr(pre[c], meth['var_history'][0][c])[0],
                                 rho_pre_zmax=spearmanr(pre[c], meth['zmax_now'][0][c])[0],
                                 rho_post_zmax=spearmanr(post[c], meth['zmax_now'][0][c])[0],
                                 rho_pre_pca=spearmanr(pre[c], meth['pca_now'][0][c])[0]))
            causal = ['pca_now', 'zmax_now', 'var_history']
            apc = {k: metrics(meth[k][0], cls, t_on, O, meth[k][1]).get('AP', np.nan) for k in causal}
            best = max(apc, key=apc.get)
            for nm in ['post', 'pre']:
                avg = np.mean([pd.Series(meth[f'EVOLVE_{nm}_max_s{s}'][0]).rank(pct=True).values for s in seeds], 0)
                mu, lo, hi, nb = boot(avg, meth[best][0], cls, groups)
                boots.append(dict(ds=ds, evolve=nm, best_causal=best, AP_best=apc[best], dAP=mu, lo=lo, hi=hi, n_boot=nb, n_seeds=len(seeds)))
            for nm in ['EVOLVE_post_max_s' + sorted(seeds)[0], best]:
                st, sv = meth[nm]; thr = np.quantile(sv, 0.95); al = st > thr
                for g in np.unique(groups[cls >= 0]):
                    msk = groups == g
                    perent.append(dict(ds=ds, method=nm, group=int(g), n_pos=int((cls[msk] == 1).sum()), n_neg=int((cls[msk] == 0).sum()),
                                       recall=float(al[msk & (cls == 1)].mean()) if (msk & (cls == 1)).sum() else np.nan,
                                       fa=float(al[msk & (cls == 0)].mean()) if (msk & (cls == 0)).sum() else np.nan))
for nm, obj in [('table', rows), ('corr', corr), ('bootstrap', boots), ('checks', checks), ('per_group', perent)]:
    pd.DataFrame(obj).to_csv(f'{out}_{nm}.csv', index=False)
print(pd.DataFrame(checks).to_string(index=False))
