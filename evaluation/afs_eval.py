"""Evaluates AFS outputs with the official metrics of EVOLVE (VUS-ROC, VUS-PR and affiliation F1 per ratio) on the grid
T + kF.
Usage: python -I evaluation/afs_eval.py <EVOLVE repo> <EVOLVE npz dir> <out.csv> <AFS npz> [<AFS npz> ...]
"""
import sys, os, re, numpy as np, pandas as pd
repo, edir, out, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
sys.path.insert(0, repo)
for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
    if _n not in np.__dict__: setattr(np, _n, _v)
from ts_benchmark.evaluation.metrics import classification_metrics_label as M


def test_labels(ds, z, edir):
    if 'test_label' in z.files: return z['test_label']
    p = os.path.join(edir, f'evolve_{ds}_s2021.npz')
    if os.path.exists(p): return np.load(p)['test_label']
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(root, 'analysis')); from case_lib import labels
    return labels(os.path.join(root, 'data'), ds, z)


RATIOS = (1, 5, 10, 20, 30, 40, 50); RATIOS_FULL = tuple(range(1, 51))
PUB = {'MSL': (72.70, 70.23, 23.81), 'PSM': (73.30, 52.70, 36.12), 'SMD': (72.88, 57.77, 6.93)}


def vus(s, y, T, ratios=RATIOS):
    s = s.reshape(-1).astype(float); n = s.size; e = np.full(len(y), np.nanmin(s)); e[T:T + n] = s
    r = {'VUS_ROC': 100 * M.VUS_ROC(1, y, None, e), 'VUS_PR': 100 * M.VUS_PR(1, y, None, e)}
    for q in ratios:
        p = np.zeros(len(y)); p[T:T + n] = (s > np.percentile(s, 100 - q)).astype(float)
        try: r[f'AFF_r{q}'] = 100 * M.affiliation_f(q, y, p, e)
        except Exception: r[f'AFF_r{q}'] = np.nan
    r['AFF_best'] = np.nanmax([r[f'AFF_r{q}'] for q in ratios]); return r


rows = []
for f in files:
    ds, F, seed = re.search(r'afs_([A-Za-z0-9]+)_F(\d+)_s(\d+)', os.path.basename(f)).groups(); F = int(F); tag = os.path.basename(f)
    z = np.load(f); T = int(z['T']); y = test_labels(ds, z, edir).astype(float)
    assert z['r'].shape[0] == (len(y) - T) // F
    for k in [k for k in ('r', 'r_sum3', 'r_base', 'r_unc', 'r_pers', 'r_rec', 'r_pca') if k in z.files] + [k for k in z.files if k.startswith('estado')]:
        s = z[k] if z[k].ndim == 2 else np.repeat(z[k][:, None], F, 1)
        rows.append(dict(ds=ds, F=F, seed=int(seed), score={'r': 'AFS', 'r_sum3': 'AFS_sum3', 'r_base': 'AFS_base', 'r_unc': 'AFS_unc', 'r_pers': 'AFS_pers', 'r_rec': 'AFS_rec', 'r_pca': 'AFS_pca'}.get(k, k), file=os.path.basename(f), **vus(s, y, T, RATIOS_FULL if k == 'r' else RATIOS)))
        print(ds, F, seed, rows[-1]['score'], {m: round(rows[-1][m], 2) for m in ('VUS_ROC', 'VUS_PR', 'AFF_best')},
              'EVOLVE publ. (AFF, ROC, PR):', PUB.get(ds), flush=True)
pd.DataFrame(rows).to_csv(out, index=False)
