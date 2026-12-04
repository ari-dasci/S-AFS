"""Check of the affiliation F1 (best ratio from 1 to 50) on uninformative scores (noise) and on AFS with added noise, against
AFS and EVOLVE.
Usage: python -I evaluation/aff_sanity.py <EVOLVE repo> <AFS npz> <EVOLVE npz> [AFS|EVOLVE|ruido|eps0.1|eps0.25|eps0.5|eps1.0|todas]
"""
import sys, numpy as np
repo, anpz = sys.argv[1:3]; enpz = sys.argv[3] if len(sys.argv) > 3 else None; V = sys.argv[4] if len(sys.argv) > 4 else 'todas'
sys.path.insert(0, repo)
for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
    if _n not in np.__dict__: setattr(np, _n, _v)
from ts_benchmark.evaluation.metrics import classification_metrics_label as M
A = np.load(anpz); T = int(A['T']); y = (A['test_label'] if 'test_label' in A.files else np.load(enpz)['test_label']).astype(float)
s0 = A['r'].reshape(-1).astype(float); n = s0.size; rng = np.random.default_rng(0)


def aff(core, ratios=range(1, 51, 3)):
    best = 0
    for q in ratios:
        p = np.zeros(len(y)); p[T:T + n] = (core > np.percentile(core, 100 - q)).astype(float)
        try: best = max(best, M.affiliation_f(q, y, p, None))
        except Exception: pass
    return 100 * best


sd = s0.std()
if V in ('AFS', 'todas'): print('AFS', round(aff(s0), 2), flush=True)
if enpz and V in ('EVOLVE', 'todas'): print('EVOLVE', round(aff(np.load(enpz)['official_energy'][T:T + n].astype(float)), 2), flush=True)
if V in ('ruido', 'todas'): print('ruido uniforme', round(aff(rng.random(n)), 2), flush=True)
for eps in (0.1, 0.25, 0.5, 1.0):
    if V in (f'eps{eps}', 'todas'):
        g = np.random.default_rng(int(eps * 100)); print(f'AFS + ruido {eps} DT', round(aff(s0 + eps * sd * g.standard_normal(n)), 2), flush=True)
