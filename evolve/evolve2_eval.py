"""Exploratory analysis carried out before AFS was designed: official metrics of alternative scores computed from the runs of
evolve_driver2.py.
Usage: python evolve/evolve2_eval.py <EVOLVE repo> <results dir> <out.csv> [pattern]
"""
import sys, glob, os, re, numpy as np, pandas as pd
repo, rdir, out = sys.argv[1:4]
pat = sys.argv[4] if len(sys.argv) > 4 else 'evolve_*_s????.npz'
sys.path.insert(0, repo)
for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
    if _n not in np.__dict__: setattr(np, _n, _v)
from ts_benchmark.evaluation.metrics import classification_metrics_label as M

LOGV = {'post', 'pre', 'sig2'}


def point(z, key, split):
    F = int(z['F'])
    if key in ('post', 'pre'): return z[f'{key}_{split}'].reshape(-1).astype(float)
    return np.repeat(z[f'{key}_{split}'].astype(float), F)


def std_score(z, key):
    te, va = point(z, key, 'test'), point(z, key, 'val')
    if key in LOGV: te, va = np.log(te + 1e-12), np.log(va + 1e-12)
    return (te - va.mean()) / (va.std() + 1e-12)


def metrics(s, z):
    T = int(z['T']); y = z['test_label'].astype(float); n = s.size
    e = np.full(len(y), s.min()); e[T:T + n] = s
    r = {'VUS_ROC': 100 * M.VUS_ROC(1, y, None, e), 'VUS_PR': 100 * M.VUS_PR(1, y, None, e)}
    aff = {}
    for ratio in range(1, 51):
        p = np.zeros(len(y)); p[T:T + n] = (s > np.percentile(s, 100 - ratio)).astype(float)
        try: aff[ratio] = 100 * M.affiliation_f(ratio, y, p, e)
        except Exception: aff[ratio] = np.nan
    r.update(AFF_r1=aff[1], AFF_r10=aff[10], AFF_r50=aff[50], AFF_best=np.nanmax(list(aff.values())))
    return r


rows = []
for f in sorted(glob.glob(os.path.join(rdir, pat))):
    m = re.search(r'evolve_(\w+?)_(official|crps)_s(\d+)', os.path.basename(f))
    if not m: continue
    ds, var, seed = m.group(1), m.group(2), int(m.group(3))
    z = np.load(f)
    assert bool(z['official_equal']), f
    S = {'post': point(z, 'post', 'test'), 'pre': point(z, 'pre', 'test'), 'pdev': point(z, 'pdev', 'test'),
         'sig2': point(z, 'sig2', 'test')}
    for a, b in [('post', 'sig2'), ('pre', 'sig2'), ('pdev', 'sig2'), ('post', 'pdev')]:
        S[f'{a}+{b}'] = std_score(z, a) + std_score(z, b)
    for k, s in S.items():
        if var == 'crps' and k == 'sig2': continue
        rows.append(dict(ds=ds, variant=var, seed=seed, score=k if k == 'sig2' else f'{var}:{k}', **metrics(s, z)))
    print(f, flush=True)
R = pd.DataFrame(rows); R.to_csv(out, index=False)
pd.set_option('display.width', 250)
print(R.groupby(['ds', 'score'])[['VUS_ROC', 'VUS_PR', 'AFF_r1', 'AFF_r10', 'AFF_best']].agg(['mean', 'std']).round(2).to_string())
