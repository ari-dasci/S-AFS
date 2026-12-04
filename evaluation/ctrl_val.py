"""Controls of the advantage of AFS in VUS from the saved outputs: the future uncertainty replaced by its mean profile per
step, permuted across origins or without its ramp, and the lead time alone.
Usage: python -I evaluation/ctrl_val.py <EVOLVE repo> <out.csv> <AFS npz> [comma-separated variants]
"""
import sys, os, re, numpy as np, pandas as pd
repo, out, f = sys.argv[1], sys.argv[2], sys.argv[3]
only = sys.argv[4].split(',') if len(sys.argv) > 4 else None
sys.path.insert(0, repo)
for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
    if _n not in np.__dict__: setattr(np, _n, _v)
from ts_benchmark.evaluation.metrics import classification_metrics_label as M
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDIR = os.environ.get('EDIR', os.path.join(ROOT, 'results', 'evolve'))


def test_labels(ds, z):
    if 'test_label' in z.files: return z['test_label']
    p = os.path.join(EDIR, f'evolve_{ds}_s2021.npz')
    if os.path.exists(p): return np.load(p)['test_label']
    sys.path.insert(0, os.path.join(ROOT, 'analysis')); from case_lib import labels
    return labels(os.path.join(ROOT, 'data'), ds, z)


def vus(s, y, T):
    s = s.reshape(-1).astype(float); n = s.size; e = np.full(len(y), np.nanmin(s)); e[T:T + n] = s
    return {'VUS_ROC': 100 * M.VUS_ROC(1, y, None, e), 'VUS_PR': 100 * M.VUS_PR(1, y, None, e)}


ds, F, seed = re.search(r'afs_([A-Za-z0-9]+)_F(\d+)_s(\d+)', os.path.basename(f)).groups(); F, seed = int(F), int(seed)
z = np.load(f); T = int(z['T']); y = test_labels(ds, z).astype(float)
base, u = z['r_rec'] + z['r_pca'], z['r_unc']; no = u.shape[0]
assert np.abs(base + u - z['r']).max() < 1e-4
hold = lambda v: np.repeat(np.asarray(v, float)[:, None], F, 1)
held = hold(z['estado_suma_ewm16']); ubar = np.tile(u.mean(0), (no, 1))
rng = np.random.default_rng(0)
V = {'ubar': lambda: base + ubar, 'uperm': lambda: base + u[rng.permutation(no)], 'udet': lambda: base + u - u.mean(0),
     'held_ubar': lambda: held + ubar, 'held_u': lambda: held + u,
     'held_noise': lambda: held + np.random.default_rng(1).normal(0, (z['r'] - z['r_pers']).std(), held.shape),
     'w05': lambda: base + 0.5 * u, 'w2': lambda: base + 2 * u}
if seed == 2021: V['tau'] = lambda: np.tile(np.arange(1, F + 1, dtype=float) / F, (no, 1))
if 'val_rec' in z.files:
    V.update({'held': lambda: held, 'held_pca': lambda: hold(z['estado_pca_ewm16']), 'held_rec': lambda: hold(z['estado_rec_ewm16']),
              'pers': lambda: z['r_pers'], 'base': lambda: base})
rows = []
for k, fn in V.items():
    if only and k not in only: continue
    rows.append(dict(ds=ds, F=F, seed=seed, variant=k, file=os.path.basename(f), **vus(fn(), y, T)))
    print(os.path.basename(f), k, round(rows[-1]['VUS_ROC'], 2), round(rows[-1]['VUS_PR'], 2), flush=True)
pd.DataFrame(rows).to_csv(out, index=False)
