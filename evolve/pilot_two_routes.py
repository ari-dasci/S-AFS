"""Exploratory analysis carried out before AFS was designed: a state route (unsupervised detector of the present state applied to the
history) combined with the official score of EVOLVE.
Usage: python -I evolve/pilot_two_routes.py <data dir> <EVOLVE repo> <official npz dir> <out.csv>
"""
import sys, glob, numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
root, repo, rdir, out = sys.argv[1:5]
sys.path.insert(0, repo)
for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
    if _n not in np.__dict__: setattr(np, _n, _v)
from ts_benchmark.evaluation.metrics import classification_metrics_label as M
src = open(__file__.replace('pilot_two_routes.py', 'evolve_eval.py')).read().split('\ndef metrics(')[0]
sys.argv = [sys.argv[0], root, repo, rdir, '/dev/null']; ee = {}; exec(compile(src, 'evolve_eval.py', 'exec'), ee)
W, HL, RNG = 8, 16, np.random.default_rng(0)


def embed(Z):
    return np.concatenate([np.roll(Z, k, 0) for k in range(W)], 1)[W:]


def route_scores(trZ, Zs):
    E = embed(trZ); fit = E[RNG.choice(len(E), min(len(E), 50000), replace=False)]
    pca = PCA(n_components=0.95, svd_solver='full').fit(fit)
    km = MiniBatchKMeans(n_clusters=32, random_state=0, n_init=3).fit(fit)
    ifo = IsolationForest(n_estimators=200, random_state=0).fit(fit)
    res = []
    for Z in Zs:
        Ez = embed(Z.astype(np.float32)); d = {'pca': [], 'kmeans': [], 'iforest': []}
        for a in range(0, len(Ez), 50000):
            c = Ez[a:a + 50000]
            d['pca'].append(((c - pca.inverse_transform(pca.transform(c))) ** 2).mean(1))
            d['kmeans'].append(km.transform(c).min(1))
            d['iforest'].append(-ifo.score_samples(c))
        for k in d: d[k] = np.concatenate(d[k]); d[k] = np.r_[np.full(W, np.median(d[k])), d[k]]
        res.append(d)
    return res


def hist_agg(p, O, T):
    w = 0.5 ** (np.arange(T)[::-1] / HL); w /= w.sum()
    return np.array([(p[o - T:o] * w).sum() for o in O])


def official(s, y, T):
    n = s.size; e = np.full(len(y), s.min()); e[T:T + n] = s
    r = {'VUS_ROC': 100 * M.VUS_ROC(1, y, None, e), 'VUS_PR': 100 * M.VUS_PR(1, y, None, e)}
    aff = []
    for ratio in (1, 5, 10, 20, 30, 40, 50):
        p = np.zeros(len(y)); p[T:T + n] = (s > np.percentile(s, 100 - ratio)).astype(float)
        try: aff.append(100 * M.affiliation_f(ratio, y, p, e))
        except Exception: aff.append(np.nan)
    r['AFF_best7'] = np.nanmax(aff)
    return r


rows = []
for ds in ['MSL', 'PSM', 'SMD']:
    z = np.load(f'{rdir}/evolve_{ds}_s2021.npz'); T, F = int(z['T']), int(z['F']); y = z['test_label'].astype(float)
    tr, te, lab, bounds = ee['load'](ds)
    if ds == 'MSL': tr, te = tr[:, :1], te[:, :1]
    vs = int(z['val_start_in_train']); sc = StandardScaler().fit(tr[:vs])
    trZ, vaZ, Z = sc.transform(tr[:vs]), sc.transform(tr[vs:]), sc.transform(te)
    Ote = T + F * np.arange(z['post_test'].shape[0]); Ova = T + F * np.arange(z['post_val'].shape[0])
    pva, pte = route_scores(trZ, [vaZ, Z])
    ev_te = np.log(z['post_test'].reshape(-1) + 1e-12); ev_va = np.log(z['post_val'].reshape(-1) + 1e-12)
    std = lambda a, b: (a - b.mean()) / (b.std() + 1e-12)
    S = {'EVOLVE_oficial': z['post_test'].reshape(-1).astype(float), 'sig2': np.repeat(z['sig2_test'], F)}
    for k in pva:
        st_te, st_va = hist_agg(pte[k], Ote, T), hist_agg(pva[k], Ova, T)
        S[f'estado_{k}'] = np.repeat(st_te, F)
        S[f'estado_{k}+EVOLVE'] = np.repeat(std(st_te, st_va), F) + std(ev_te, ev_va)
    st = np.mean([std(hist_agg(pte[k], Ote, T), hist_agg(pva[k], Ova, T)) for k in pva], 0)
    S['estado_ens'] = np.repeat(st, F)
    stv = np.mean([std(hist_agg(pva[k], Ova, T), hist_agg(pva[k], Ova, T)) for k in pva], 0)
    S['estado_ens+EVOLVE'] = np.repeat(std(st, stv), F) + std(ev_te, ev_va)
    for k, s in S.items():
        rows.append(dict(ds=ds, score=k, **official(s, y, T)))
        print(ds, k, {a: round(float(b), 1) for a, b in rows[-1].items() if a not in ('ds', 'score')}, flush=True)
pd.DataFrame(rows).to_csv(out, index=False)
