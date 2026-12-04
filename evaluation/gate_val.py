"""AFS v9: the future uncertainty is set to its validation mean at the origins whose observed state is already anomalous
(fixed rule, threshold of 2 standard deviations). Variant not adopted.
Usage: python -I evaluation/gate_val.py <EVOLVE repo> <out.csv> <AFS npz> [...]
"""
import sys, os, re, numpy as np, pandas as pd
repo, out, files = sys.argv[1], sys.argv[2], sys.argv[3:]
sys.path.insert(0, repo)
for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
    if _n not in np.__dict__: setattr(np, _n, _v)
from ts_benchmark.evaluation.metrics import classification_metrics_label as M
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EDIR = os.environ.get('EDIR', os.path.join(ROOT, 'results', 'evolve'))
RULES = [('suma_z', None, True), ('gate_c2', 2.0, True), ('gate_c1', 1.0, False), ('gate_c3', 3.0, False)]


def test_labels(ds, z):
    if 'test_label' in z.files: return z['test_label']
    p = os.path.join(EDIR, f'evolve_{ds}_s2021.npz')
    if os.path.exists(p): return np.load(p)['test_label']
    sys.path.insert(0, os.path.join(ROOT, 'analysis')); from case_lib import labels
    return labels(os.path.join(ROOT, 'data'), ds, z)


def vus(s, y, T, aff):
    s = s.reshape(-1).astype(float); n = s.size; e = np.full(len(y), np.nanmin(s)); e[T:T + n] = s
    r = {'VUS_ROC': 100 * M.VUS_ROC(1, y, None, e), 'VUS_PR': 100 * M.VUS_PR(1, y, None, e)}
    if aff:
        a = []
        for q in range(1, 51):
            p = np.zeros(len(y)); p[T:T + n] = (s > np.percentile(s, 100 - q)).astype(float)
            try: a.append(100 * M.affiliation_f(q, y, p, e))
            except Exception: a.append(np.nan)
        r['AFF_best'] = np.nanmax(a)
    return r


rows = []
for f in files:
    ds, F, seed = re.search(r'afs_([A-Za-z0-9]+)_F(\d+)_s(\d+)', os.path.basename(f)).groups()
    z = np.load(f); T = int(z['T'])
    y = test_labels(ds, z).astype(float)
    base, u, st = z['r_rec'] + z['r_pca'], z['r_unc'], z['estado_suma_ewm16']
    assert np.abs(base + u - z['r']).max() < 1e-4 and st.shape[0] == u.shape[0]
    for k, c, aff in RULES:
        s = base + u if c is None else base + u * (st <= c)[:, None]
        rows.append(dict(ds=ds, F=int(F), seed=int(seed), regla=k, gated=float(np.mean(st > c)) if c is not None else 0.0, file=os.path.basename(f), **vus(s, y, T, aff)))
    print(os.path.basename(f), {r['regla']: round(r['VUS_ROC'], 2) for r in rows[-len(RULES):]}, flush=True)
pd.DataFrame(rows).to_csv(out, index=False)
