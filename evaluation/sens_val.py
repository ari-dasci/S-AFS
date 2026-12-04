"""Evaluation of the sensitivity study of afs/afs_sens.py (VUS-ROC, VUS-PR and affiliation F1 of each variant), together
with the learned persistence weights.
Usage: python -I evaluation/sens_val.py <repo root> <EVOLVE repo> <processes> <comma-separated datasets> [noaff]
"""
import sys, os, glob, numpy as np, pandas as pd
from multiprocessing import Pool
VAR = {'base': '_sens', 'hl8': '_sens_hl8', 'hl32': '_sens_hl32', 'var90': '_sens_var90', 'var99': '_sens_var99',
       'notanh': '_sens_notanh', 'nopers': '_sens_nopers', 'mask0.2': '_sensm2', 'mask0.6': '_sensm6'}


def low_priority():
    try:
        import ctypes; k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]; k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)
    except Exception: pass


def one(args):
    root, repo, ds, F, s, noaff = args
    RR = os.path.join(root, 'results', 'afs'); od = os.path.join(RR, 'sens_r3'); out = os.path.join(od, f'sens_{ds}_F{F}_s{s}.csv')
    avail = {k: os.path.join(RR, f'afs_{ds}_F{F}_s{s}{t}.npz') for k, t in VAR.items()}
    avail = {k: p for k, p in avail.items() if os.path.exists(p)}
    if not avail: return None
    old = pd.read_csv(out) if os.path.exists(out) else None
    if old is not None: avail = {k: p for k, p in avail.items() if k not in set(old.variant)}
    if not avail: return out
    sys.path.insert(0, repo); sys.path.insert(0, os.path.join(root, 'analysis'))
    for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
        if _n not in np.__dict__: setattr(np, _n, _v)
    from ts_benchmark.evaluation.metrics.vus_metrics import generate_curve
    from ts_benchmark.evaluation.metrics.classification_metrics_label import get_list_anomaly
    from ts_benchmark.evaluation.metrics import classification_metrics_label as M
    from case_lib import labels
    rows = []; y = w = None
    for k, p in avail.items():
        z = np.load(p); T = int(z['T'])
        if y is None: y = labels(os.path.join(root, 'data'), ds, z).astype(float); w = 2 * int(np.median(get_list_anomaly(y)))
        v = z['r'].astype(float).reshape(-1); e = np.full(len(y), v.min()); e[T:T + v.size] = v
        *_, a, pr = generate_curve(y, e, w); aff = []
        for q in ([] if noaff else range(1, 51)):
            pp = np.zeros(len(y)); pp[T:T + v.size] = (v > np.percentile(v, 100 - q)).astype(float)
            try: aff.append(100 * M.affiliation_f(q, y, pp, e))
            except Exception: aff.append(np.nan)
        al = z['alpha'] if 'alpha' in z.files else np.full((2, F), np.nan)
        rows.append(dict(ds=ds, F=F, seed=s, variant=k, VUS_ROC=100 * a, VUS_PR=100 * pr, AFF_best=float(np.nanmax(aff)) if aff else np.nan,
                         alpha_rec=float(al[0].mean()), alpha_pca=float(al[1].mean()), alpha_rec_1=float(al[0, 0]), alpha_rec_F=float(al[0, -1]),
                         alpha_pca_1=float(al[1, 0]), alpha_pca_F=float(al[1, -1]), n_pca=int(z['n_pca'])))
    D = pd.DataFrame(rows) if old is None else pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    os.makedirs(od, exist_ok=True); D.to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out)
    print(os.path.basename(out), len(rows), flush=True); return out


if __name__ == '__main__':
    root, repo, nproc, dss = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(','); low_priority()
    noaff = len(sys.argv) > 5 and sys.argv[5] == 'noaff'
    jobs = [(root, repo, ds, F, s, noaff) for ds in dss for F in (32, 64, 128, 192) for s in (2021, 2022, 2023)]
    jobs.sort(key=lambda j: j[2] in ('SMD', 'SWAT', 'SMAP', 'PUMP'), reverse=True)
    with Pool(nproc, initializer=low_priority) as pool: pool.map(one, jobs, chunksize=1)
