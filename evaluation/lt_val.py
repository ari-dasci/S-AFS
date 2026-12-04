"""Future uncertainty standardised per horizon step, with the validation (lt_val) or test (lt_test) origins, from the saved
outputs of AFS.
Usage: python -I evaluation/lt_val.py <EVOLVE repo> <out.csv> <AFS npz> [comma-separated variants]
"""
import sys, os, re, numpy as np, pandas as pd
repo, out, f = sys.argv[1], sys.argv[2], sys.argv[3]
only = sys.argv[4].split(',') if len(sys.argv) > 4 else None
sys.path.insert(0, repo)
for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
    if _n not in np.__dict__: setattr(np, _n, _v)
from ts_benchmark.evaluation.metrics.vus_metrics import generate_curve
from ts_benchmark.evaluation.metrics.classification_metrics_label import get_list_anomaly
from ts_benchmark.evaluation.metrics import classification_metrics_label as M
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDIR = os.environ.get('EDIR', os.path.join(ROOT, 'results', 'evolve'))


def test_labels(ds, z):
    if 'test_label' in z.files: return z['test_label']
    p = os.path.join(EDIR, f'evolve_{ds}_s2021.npz')
    if os.path.exists(p): return np.load(p)['test_label']
    sys.path.insert(0, os.path.join(ROOT, 'analysis')); from case_lib import labels
    return labels(os.path.join(ROOT, 'data'), ds, z)


def metrics(s, y, T):
    s = s.reshape(-1).astype(float); n = s.size; e = np.full(len(y), np.nanmin(s)); e[T:T + n] = s
    *_, a, p = generate_curve(y, e, 2 * int(np.median(get_list_anomaly(y))))
    aff = []
    for q in range(1, 51):
        pr = np.zeros(len(y)); pr[T:T + n] = (s > np.percentile(s, 100 - q)).astype(float)
        try: aff.append(100 * M.affiliation_f(q, y, pr, e))
        except Exception: aff.append(np.nan)
    return {'VUS_ROC': 100 * a, 'VUS_PR': 100 * p, 'AFF_best': float(np.nanmax(aff))}


ds, F, seed = re.search(r'afs_([A-Za-z0-9]+)_F(\d+)_s(\d+)', os.path.basename(f)).groups(); F, seed = int(F), int(seed)
z = np.load(f); T = int(z['T']); y = test_labels(ds, z).astype(float)
u = z['r_unc']; base = z['r_rec'] + z['r_pca']
V = {'lt_test': lambda: base + (u - u.mean(0)) / (u.std(0) + 1e-6)}
if 'val_unc' in z.files:
    V['lt_val'] = lambda: base + (u - z['val_unc'].mean(0)) / (z['val_unc'].std(0) + 1e-6)
rows = []
for k, fn in V.items():
    if only and k not in only: continue
    rows.append(dict(ds=ds, F=F, seed=seed, variant=k, file=os.path.basename(f), **metrics(fn(), y, T)))
    print(os.path.basename(f), k, {m: round(v, 2) for m, v in rows[-1].items() if m in ('VUS_ROC', 'VUS_PR', 'AFF_best')}, flush=True)
pd.DataFrame(rows).to_csv(out, index=False)
