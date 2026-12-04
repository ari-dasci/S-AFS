"""AFS plus the held state of an external detector, standardised with the validation states, from the saved outputs; with
the specification base it evaluates an output as it is (used for the baselines). Metrics: VUS-ROC, VUS-PR and
affiliation F1.
Usage: python -I evaluation/combo_val.py <EVOLVE repo> <out.csv> <AFS npz> <dir with ext_state *.npz> [comma-separated specifications: det, det@weight, det1+det2, base]
"""
import sys, os, re, glob, numpy as np, pandas as pd
repo, out, f, sdir = sys.argv[1:5]; dets = sys.argv[5].split(',') if len(sys.argv) > 5 else ['iforest', 'var']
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
z = np.load(f); T = int(z['T']); y = test_labels(ds, z).astype(float); r = z['r']; no = r.shape[0]
tag = os.path.basename(f).split(f'_s{seed}')[1][:-4]; pre = 'afs' if tag in ('_v6', '_v6v') else tag.strip('_')
rows = []
def zstate(det):
    p = os.path.join(sdir, f'{ds}_{det}_s{seed if det == "iforest" else 2021}.npz'); e = np.load(p)
    te, va = e[f'te_F{F}'].astype(float), e[f'va_F{F}'].astype(float); assert len(te) >= no, (len(te), no)
    return (te[:no] - va.mean()) / (va.std() + 1e-9)
for spec in dets:
    if spec in ('base', 'nounc', 'unc', 'rand'):
        rr = r if spec == 'base' else np.random.default_rng(1000 * seed + F).random(r.shape) if spec == 'rand' else z[{'nounc': 'r_base', 'unc': 'r_unc'}[spec]]
        vn = 'azar' if spec == 'rand' else pre + {'base': '', 'nounc': '_sin_u', 'unc': '_solo_u'}[spec]
        rows.append(dict(ds=ds, F=F, seed=seed, variant=vn, file=os.path.basename(f), **metrics(rr, y, T)))
        print(os.path.basename(f), spec, {k: round(v, 2) for k, v in rows[-1].items() if k in ('VUS_ROC', 'VUS_PR', 'AFF_best')}, flush=True); continue
    else: name, w = (spec.split('@') + ['1'])[:2]; zt, vname = float(w) * sum(zstate(d) for d in name.split('+')), f'{pre}+{spec}'
    rows.append(dict(ds=ds, F=F, seed=seed, variant=vname, file=os.path.basename(f), **metrics(r + zt[:, None], y, T)))
    print(os.path.basename(f), spec, {k: round(v, 2) for k, v in rows[-1].items() if k in ('VUS_ROC', 'VUS_PR', 'AFF_best')}, flush=True)
pd.DataFrame(rows).to_csv(out, index=False)
