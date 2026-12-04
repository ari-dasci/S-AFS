"""Same as r4b_val.py with the held TSLib score standardised causally, with the mean and standard deviation of the scores
of the earlier test origins (methods *_cu). Writes results/afs/r4c/.
Usage: python -I evaluation/r4c_val.py <repo root> <EVOLVE repo> <processes> <comma-separated datasets> [novus]
"""
import sys, os, numpy as np, pandas as pd
from multiprocessing import Pool
DEV = ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis']
BASE = ['a2p', 'fcm', 'igcl', 'tap', 'pad', 'redf', 'timesnet', 'patchtst', 'dlinear', 'itransformer']
TSL = ['timesnet', 'patchtst', 'dlinear', 'itransformer']


def low_priority():
    try:
        import ctypes; k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]; k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)
    except Exception: pass


def evolve_path(RR, ds, F, s):
    for p in (f'{RR}/evolve_r2/evolve_{ds}_official_F{F}_s{s}.npz', f'{RR}/evolve_F/evolve_{ds}_official_F{F}_s{s}.npz',
              f'{RR}/evolve_tab/evolve_{ds}_official_F{F}_s{s}.npz', f'{RR}/evolve/evolve_{ds}_s{s}.npz' if F == 128 else ''):
        if p and os.path.exists(p): return p


def tiebreak(v, rng):
    u = np.unique(v); d = np.diff(u); gap = d[d > 0].min() if (d > 0).any() else 1.0
    return v + 1e-3 * gap * rng.random(v.shape)


def one(args):
    root, repo, ds, F, s, novus = args
    RR = os.path.join(root, 'results'); od = os.path.join(RR, 'afs', 'r4c'); out = os.path.join(od, f'r4c_{ds}_F{F}_s{s}.csv')
    if os.path.exists(out): return out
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
    hold = lambda a: np.repeat(a[:no, None].astype(float), F, 1)
    S = {}; Tm = {}
    for k in TSL:
        f = os.path.join(RR, 'afs', f'afs_{ds}_F{F}_s{s}_{k}.npz')
        if os.path.exists(f):
            b = np.load(f); v = b['r'].astype(float)
            if v.shape == u.shape:
                lv = np.log(np.maximum(v, 1e-12)); h = lv[:, 0]; n_ = np.arange(1, len(h) + 1)
                c1 = np.cumsum(h); c2 = np.cumsum(h ** 2); m_ = c1 / n_; sd_ = np.sqrt(np.maximum(c2 / n_ - m_ ** 2, 0))
                zc = np.zeros_like(h); zc[2:] = (h[2:] - m_[1:-1]) / (sd_[1:-1] + 1e-9)
                assert np.allclose(lv, h[:, None])
                S[k + '_cu'] = np.clip(zc, -10, 10)[:, None] + u; Tm[k + '_cu'] = int(b['T'])
    VUSK = {k + '_cu' for k in TSL}
    lo, hi = T, min(len(y), T + no * F); rows = []
    for k, v in S.items():
        v = np.asarray(v, float).reshape(-1); v = np.nan_to_num(v, nan=float(np.nanmin(v))); n = min(v.size, len(y) - Tm[k]); v = v[:n]
        e = np.full(len(y), v.min()); e[Tm[k]:Tm[k] + n] = v
        a0, a1 = max(lo, Tm[k]), min(hi, Tm[k] + n); yy, ee = y[a0:a1], e[a0:a1]
        row = dict(ds=ds, F=F, seed=s, method=k, n_steps=int(a1 - a0), n_pos=int(yy.sum()))
        if 0 < yy.sum() < len(yy):
            row.update(AUC_ROC=100 * roc_auc_score(yy, ee), AUC_PR=100 * average_precision_score(yy, ee), base_rate=100 * yy.mean())
        if k in VUSK and not novus:
            *_, a, p = generate_curve(y, e, w); row.update(VUS_ROC=100 * a, VUS_PR=100 * p)
        rows.append(row)
    os.makedirs(od, exist_ok=True); pd.DataFrame(rows).to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out)
    print(os.path.basename(out), flush=True); return out


if __name__ == '__main__':
    root, repo, nproc, dss = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(','); low_priority()
    novus = len(sys.argv) > 5 and sys.argv[5] == 'novus'
    jobs = [(root, repo, ds, F, s, novus) for ds in dss for F in (32, 64, 128, 192) for s in (2021, 2022, 2023)]
    jobs.sort(key=lambda j: j[2] in ('SMD', 'SWAT', 'SMAP', 'PUMP'), reverse=True)
    with Pool(nproc, initializer=low_priority) as pool: pool.map(one, jobs, chunksize=1)
