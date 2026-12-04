"""Label-free fusion rules of the components of AFS, calibrated on the validation split of each run: VUS-ROC and VUS-PR
(and affiliation F1 with --aff) on the test.
Usage: python -I evaluation/fusion_val.py <EVOLVE repo> <out.csv> [--aff] <AFS npz> [...]
"""
import sys, os, re, numpy as np, pandas as pd
repo, out = sys.argv[1], sys.argv[2]; aff = '--aff' in sys.argv
RSEL = next((x.split('=', 1)[1].split(',') for x in sys.argv if x.startswith('--rules=')), None)
files = [f for f in sys.argv[3:] if f != '--aff' and not f.startswith('--rules=')]
sys.path.insert(0, repo)
for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
    if _n not in np.__dict__: setattr(np, _n, _v)
from ts_benchmark.evaluation.metrics import classification_metrics_label as M
EDIR = os.environ.get('EDIR', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'evolve'))


def test_labels(ds, z, edir):
    if 'test_label' in z.files: return z['test_label']
    p = os.path.join(edir, f'evolve_{ds}_s2021.npz')
    if os.path.exists(p): return np.load(p)['test_label']
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(root, 'analysis')); from case_lib import labels
    return labels(os.path.join(root, 'data'), ds, z)


def tail_eq(x, v, q=99):
    m, h = np.median(v), np.percentile(v, q); return (x - m) / max(h - m, 1e-6)


def ecdf_fisher(x, v):
    vs = np.sort(v.ravel()); n = len(vs); p = np.searchsorted(vs, x, side='right') / (n + 1)
    base = -np.log(1 - p); top = x > vs[-1]; sc = max(vs[-1] - np.percentile(vs, 99), 1e-6)
    return np.where(top, -np.log(1 / (n + 1)) + (x - vs[-1]) / sc, base)


RULES = {
    'suma_z': lambda T_, V_: sum(T_),
    'suma_cola99': lambda T_, V_: sum(tail_eq(t, v) for t, v in zip(T_, V_)),
    'max_cola99': lambda T_, V_: np.maximum.reduce([tail_eq(t, v) for t, v in zip(T_, V_)]),
    'fisher': lambda T_, V_: sum(ecdf_fisher(t, v) for t, v in zip(T_, V_)),
    'estado+cola99(unc)': lambda T_, V_: tail_eq(T_[0] + T_[1], V_[0] + V_[1]) + tail_eq(T_[2], V_[2]),
}


def vus(s, y, T, ratios):
    s = s.reshape(-1).astype(float); n = s.size; e = np.full(len(y), np.nanmin(s)); e[T:T + n] = s
    r = {'VUS_ROC': 100 * M.VUS_ROC(1, y, None, e), 'VUS_PR': 100 * M.VUS_PR(1, y, None, e)}
    if ratios:
        a = []
        for q in ratios:
            p = np.zeros(len(y)); p[T:T + n] = (s > np.percentile(s, 100 - q)).astype(float)
            try: a.append(100 * M.affiliation_f(q, y, p, e))
            except Exception: a.append(np.nan)
        r['AFF_best'] = np.nanmax(a)
    return r


rows = []
for f in files:
    ds, F, seed = re.search(r'afs_([A-Za-z0-9]+)_F(\d+)_s(\d+)', os.path.basename(f)).groups()
    z = np.load(f); T = int(z['T'])
    y = test_labels(ds, z, EDIR).astype(float)
    Tc = [z['r_rec'], z['r_pca'], z['r_unc']]; Vc = [z['val_rec'], z['val_pca'], z['val_unc']]
    for k, fn in RULES.items():
        if RSEL and k not in RSEL: continue
        rows.append(dict(ds=ds, F=int(F), seed=int(seed), regla=k, **vus(fn(Tc, Vc), y, T, tuple(range(1, 51)) if aff else ())))
    print(os.path.basename(f), flush=True)
pd.DataFrame(rows).to_csv(out, index=False)
