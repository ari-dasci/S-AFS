"""Chance levels of the protocol for two uninformative scores: a uniform value per step (iid) and a uniform value per
origin held over its horizon (block).
Usage: python -I evaluation/rand_val.py <repo root> <EVOLVE repo> <processes> <comma-separated datasets>
"""
import sys, os, glob, numpy as np, pandas as pd
from multiprocessing import Pool


def low_priority():
    try:
        import ctypes; k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]; k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)
    except Exception: pass


def one(args):
    root, repo, ds, F, s = args
    RR = os.path.join(root, 'results', 'afs'); od = os.path.join(RR, 'rand_r3'); out = os.path.join(od, f'rand_{ds}_F{F}_s{s}.csv')
    if os.path.exists(out): return out
    sys.path.insert(0, repo); sys.path.insert(0, os.path.join(root, 'analysis'))
    for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
        if _n not in np.__dict__: setattr(np, _n, _v)
    from ts_benchmark.evaluation.metrics.vus_metrics import generate_curve
    from ts_benchmark.evaluation.metrics.classification_metrics_label import get_list_anomaly
    from case_lib import labels
    fa = os.path.join(RR, f'afs_{ds}_F{F}_s{s}_v6v.npz')
    if not os.path.exists(fa): fa = os.path.join(RR, f'afs_{ds}_F{F}_s{s}_v6.npz')
    z = np.load(fa); T = int(z['T']); y = labels(os.path.join(root, 'data'), ds, z).astype(float); w = 2 * int(np.median(get_list_anomaly(y)))
    no = z['r'].shape[0]; g = np.random.default_rng(s)
    comp = {'iid': g.random((no, F)), 'block': np.repeat(g.random(no)[:, None], F, 1)}
    rows = []
    for k, v in comp.items():
        v = v.reshape(-1); e = np.full(len(y), v.min()); e[T:T + v.size] = v
        *_, a, p = generate_curve(y, e, w); rows.append(dict(ds=ds, F=F, seed=s, variant=k, VUS_ROC=100 * a, VUS_PR=100 * p))
    os.makedirs(od, exist_ok=True); pd.DataFrame(rows).to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out)
    print(os.path.basename(out), flush=True); return out


if __name__ == '__main__':
    root, repo, nproc, dss = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(','); low_priority()
    jobs = [(root, repo, ds, F, s) for ds in dss for F in (32, 64, 128, 192) for s in (2021, 2022, 2023)]
    jobs.sort(key=lambda j: j[2] in ('SMD', 'SWAT', 'SMAP', 'PUMP'), reverse=True)
    with Pool(nproc, initializer=low_priority) as pool: pool.map(one, jobs, chunksize=1)
