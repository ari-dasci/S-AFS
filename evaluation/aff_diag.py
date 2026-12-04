"""Diagnostic of the affiliation F1: affiliation precision and recall per ratio for AFS and EVOLVE, and shape of the
predictions.
Usage: python -I evaluation/aff_diag.py <EVOLVE repo> <EVOLVE npz> <AFS npz> [AFS key, r by default]
"""
import sys, numpy as np
repo, enpz, anpz = sys.argv[1:4]; key = sys.argv[4] if len(sys.argv) > 4 else 'r'
sys.path.insert(0, repo)
for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
    if _n not in np.__dict__: setattr(np, _n, _v)
from ts_benchmark.evaluation.metrics.affiliation.generics import convert_vector_to_events
from ts_benchmark.evaluation.metrics.affiliation.metrics import pr_from_events
E = np.load(enpz); A = np.load(anpz); y = E['test_label'].astype(float); T = int(A['T'])
ev = E['official_energy'].astype(float)
s = A[key].reshape(-1).astype(float); a = np.full(len(y), np.nanmin(s)); a[T:T + s.size] = s
ev_core = ev[T:T + s.size]
gt = convert_vector_to_events(y); print('eventos reales', len(gt), 'tasa', round(y.mean(), 3), 'long. mediana', int(np.median([e - b for b, e in gt])))


def pr(score, core, q):
    p = np.zeros(len(y)); thr = np.percentile(core, 100 - q); p[T:T + core.size] = (core > thr).astype(float)
    r = pr_from_events(convert_vector_to_events(p), gt, (0, len(y))); ev_p = convert_vector_to_events(p)
    P, R = r['precision'], r['recall']; return P, R, 2 * P * R / (P + R), len(ev_p), np.median([e - b for b, e in ev_p]) if ev_p else 0


for name, core in [('EVOLVE', ev_core), ('AFS', s)]:
    rows = [(q,) + pr(None, core, q) for q in (1, 5, 10, 20, 30, 40, 50)]
    best = max(rows, key=lambda r: r[3])
    print(f'{name}: mejor ratio {best[0]} P={best[1]:.3f} R={best[2]:.3f} F={best[3]:.3f} eventos predichos {best[4]} long. mediana {best[5]:.0f}')
    for r in rows: print(f'   q={r[0]:2d} P={r[1]:.3f} R={r[2]:.3f} F={r[3]:.3f} n_eventos={r[4]} long_med={r[5]:.0f}')
