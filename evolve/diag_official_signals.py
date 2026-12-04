"""Exploratory analysis carried out before AFS was designed: training-free causal signals scored with the official metrics of EVOLVE
on its grid (T = 96, F = 128).
Usage: python -I evolve/diag_official_signals.py <data dir> <EVOLVE repo> <official npz dir> <out.csv>
"""
import sys, glob, re, numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
root, repo, rdir, out = sys.argv[1:5]
sys.path.insert(0, repo)
for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
    if _n not in np.__dict__: setattr(np, _n, _v)
from ts_benchmark.evaluation.metrics import classification_metrics_label as M
sys.argv = [sys.argv[0], root, repo, rdir, '/dev/null']
import importlib.util
spec = importlib.util.spec_from_file_location('ee', __file__.replace('diag_official_signals.py', 'evolve_eval.py'))
src = open(spec.origin).read().split('\ndef metrics(')[0]
ee = {}; exec(compile(src, spec.origin, 'exec'), ee)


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
    f = sorted(glob.glob(f'{rdir}/evolve_{ds}_s2021.npz'))[0]
    z = np.load(f); T, F = int(z['T']), int(z['F']); y = z['test_label'].astype(float)
    tr, te, lab, bounds = ee['load'](ds)
    if ds == 'MSL': tr, te = tr[:, :1], te[:, :1]
    assert len(te) == len(y) and np.array_equal(lab.astype(float), y), ds
    sc = StandardScaler().fit(tr); trZ, Z = sc.transform(tr), sc.transform(te)
    n = z['post_test'].shape[0]; O = T + F * np.arange(n)
    pca = PCA(n_components=0.95, svd_solver='full').fit(trZ) if Z.shape[1] > 1 else None
    rec = ((Z - pca.inverse_transform(pca.transform(Z))) ** 2).mean(1) if pca is not None else np.zeros(len(Z))
    za = np.abs(Z).max(1)
    sig = {
        'EVOLVE_oficial': z['post_test'].reshape(-1).astype(float),
        'sig2': np.repeat(z['sig2_test'], F),
        'zmax_last': np.repeat([za[o - 10:o].max() for o in O], F),
        'zmax_hist': np.repeat([za[o - T:o].max() for o in O], F),
        'pca_last': np.repeat([rec[o - 10:o].mean() for o in O], F),
        'pca_hist': np.repeat([rec[o - T:o].mean() for o in O], F),
        'drift': np.repeat([np.abs(Z[o - 10:o].mean(0) - Z[o - T:o].mean(0)).mean() for o in O], F),
        'ORACULO_lab_hist': np.repeat([lab[o - T:o].mean() for o in O], F) + 1e-9 * np.random.default_rng(0).random(n * F),
    }
    for k, s in sig.items():
        if ds == 'MSL' and k.startswith('pca'): continue
        rows.append(dict(ds=ds, score=k, **official(s, y, T))); print(ds, k, {a: round(b, 1) for a, b in rows[-1].items() if a not in ('ds', 'score')}, flush=True)
pd.DataFrame(rows).to_csv(out, index=False)
