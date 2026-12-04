"""VACE as the sixth instance of the formulation (held score plus u): same as r4c_val.py, with the held score of VACE
(baselines/vace_held.py) standardised without logarithm. Writes results/afs/r4d/.
Usage: python -I evaluation/r4d_val.py <repo root> <EVOLVE repo> <processes> <comma-separated datasets>
"""
import sys, os, numpy as np, pandas as pd
from multiprocessing import Pool
DEV = ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis']


def low_priority():
    try:
        import ctypes; k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]; k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)
    except Exception: pass


def one(args):
    root, repo, ds, F, s = args
    RR = os.path.join(root, 'results'); od = os.path.join(RR, 'afs', 'r4d'); out = os.path.join(od, f'r4d_{ds}_F{F}_s{s}.csv')
    if os.path.exists(out): return out
    fv = os.path.join(RR, 'afs', f'afs_{ds}_F{F}_s{s}_vace.npz')
    if not os.path.exists(fv): return None
    sys.path.insert(0, repo); sys.path.insert(0, os.path.join(root, 'analysis'))
    for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
        if _n not in np.__dict__: setattr(np, _n, _v)
    from ts_benchmark.evaluation.metrics.vus_metrics import generate_curve
    from ts_benchmark.evaluation.metrics.classification_metrics_label import get_list_anomaly
    from sklearn.metrics import roc_auc_score, average_precision_score
    from case_lib import labels
    z = np.load(os.path.join(RR, 'afs', f'afs_{ds}_F{F}_s{s}_' + ('v6' if ds in DEV else 'v6v') + '.npz'))
    T = int(z['T']); y = labels(os.path.join(root, 'data'), ds, z).astype(float); no = z['r'].shape[0]
    w = 2 * int(np.median(get_list_anomaly(y))); u = z['r_unc'].astype(float)
    b = np.load(fv); v = b['r'].astype(float); assert int(b['T']) == T and v.shape[1] == F and v.shape[0] >= no, (v.shape, no)
    h = v[:no, 0]; assert np.allclose(v[:no], h[:, None])
    n_ = np.arange(1, len(h) + 1); c1 = np.cumsum(h); c2 = np.cumsum(h ** 2); m_ = c1 / n_; sd_ = np.sqrt(np.maximum(c2 / n_ - m_ ** 2, 0))
    zc = np.zeros_like(h); zc[2:] = (h[2:] - m_[1:-1]) / (sd_[1:-1] + 1e-9)
    S = {'vace_h': np.repeat(h[:, None], F, 1), 'vace_cu': np.clip(zc, -10, 10)[:, None] + u}
    lo, hi = T, min(len(y), T + no * F); rows = []
    for k, vv in S.items():
        vv = np.asarray(vv, float).reshape(-1); vv = np.nan_to_num(vv, nan=float(np.nanmin(vv))); n = min(vv.size, len(y) - T); vv = vv[:n]
        e = np.full(len(y), vv.min()); e[T:T + n] = vv
        a0, a1 = lo, min(hi, T + n); yy, ee = y[a0:a1], e[a0:a1]
        row = dict(ds=ds, F=F, seed=s, method=k, n_steps=int(a1 - a0), n_pos=int(yy.sum()), n_orig=int(no), n_orig_vace=int(v.shape[0]))
        if 0 < yy.sum() < len(yy):
            row.update(AUC_ROC=100 * roc_auc_score(yy, ee), AUC_PR=100 * average_precision_score(yy, ee), base_rate=100 * yy.mean())
        *_, a, p = generate_curve(y, e, w); row.update(VUS_ROC=100 * a, VUS_PR=100 * p)
        rows.append(row)
    os.makedirs(od, exist_ok=True); pd.DataFrame(rows).to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out)
    print(os.path.basename(out), flush=True); return out


if __name__ == '__main__':
    root, repo, nproc, dss = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(','); low_priority()
    jobs = [(root, repo, ds, F, s) for ds in dss for F in (32, 64, 128, 192) for s in (2021, 2022, 2023)]
    jobs.sort(key=lambda j: j[2] in ('SMD', 'SWAT', 'SMAP', 'PUMP'), reverse=True)
    with Pool(nproc, initializer=low_priority) as pool: pool.map(one, jobs, chunksize=1)
