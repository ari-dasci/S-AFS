"""Official VUS (window of twice the median anomaly length) on the RFTF case study, with the same boundary mask as
rftf_eval.py. Slow: the window is about 4800 steps.
Usage: python -I rftf/rftf_vus.py <EVOLVE repo> <npz|RANDOM> <RFTF_meta.json> <F> <out.json>
"""
import sys, os, json, numpy as np
repo, src, fmeta, F, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
sys.path.insert(0, repo)
for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
    if _n not in np.__dict__: setattr(np, _n, _v)
from ts_benchmark.evaluation.metrics.vus_metrics import generate_curve
from ts_benchmark.evaluation.metrics.classification_metrics_label import get_list_anomaly
meta = json.load(open(fmeta)); B = np.array(meta['bounds']); y = None
if src == 'RANDOM':
    import os
    y = np.load(os.path.join(os.path.dirname(fmeta), 'RFTF_test_label.npy')).astype(float); T = 96
    s = np.random.default_rng(2021).random(((len(y) - T) // F, F))
else:
    z = np.load(src); T = int(z['T']); y = z['test_label'].astype(float)
    s = z['r'] if 'r' in z.files else z['post_test']
n = s.size; t = np.arange(len(y)); o = T + ((t - T) // F) * F
sq = lambda i: np.searchsorted(B, i, side='right') - 1
ok = (t >= T) & (t < T + n) & (sq(np.maximum(o - T, 0)) == sq(t))
e = np.full(len(y), np.nan); e[T:T + n] = s.reshape(-1); ym, em = y[ok], e[ok]
w = int(np.median(get_list_anomaly(ym)))
r = generate_curve(ym, em, 2 * w)
json.dump(dict(src=src if src == 'RANDOM' else os.path.basename(src), F=F, window=2 * w, VUS_ROC=100 * float(r[6]), VUS_PR=100 * float(r[7])), open(out, 'w'), indent=1)
print(open(out).read())
