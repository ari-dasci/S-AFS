"""Completes the check of inverted scores of evaluation/ramp_val.py on SWaT, which ramp_val.py ran in its light mode (AFS
variants only) because of the cost of VUS with the window of 888 steps of this dataset. For each run, VUS-ROC and VUS-PR
with the window of the protocol of the score of each baseline (b_<method>) and of its opposite (neg_<method>), placed with
the T of AFS and only when the shapes agree, as in ramp_val.py, and of the score of EVOLVE and its opposite, placed from its
own history length, as in evaluation/ramp_val_evolve.py. One job per run and method, so that the work is spread over the
processes. Writes one file per run and method in results/afs/ramp_r3_swat and does not modify the existing files.
Usage: python -I evaluation/ramp_val_swat.py <repo root> <EVOLVE repo> <processes>
"""
import sys, os, numpy as np, pandas as pd
from multiprocessing import Pool
BASE = ['a2p', 'fcm', 'igcl', 'tap', 'pad', 'redf', 'timesnet', 'patchtst', 'dlinear', 'itransformer']
DS = 'SWAT'


def low_priority():
    try:
        import ctypes; k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]; k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)
    except Exception: pass


def evolve_path(RR, F, s):
    for d in ('evolve_r2', 'evolve_F', 'evolve_tab', 'evolve_hold'):
        p = f'{RR}/{d}/evolve_{DS}_official_F{F}_s{s}.npz'
        if os.path.exists(p): return p


def one(args):
    root, repo, F, s, k = args
    RR = os.path.join(root, 'results'); od = os.path.join(RR, 'afs', 'ramp_r3_swat'); out = os.path.join(od, f'ramp_{DS}_F{F}_s{s}_{k}.csv')
    if os.path.exists(out): return out
    sys.path.insert(0, repo); sys.path.insert(0, os.path.join(root, 'analysis'))
    for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
        if _n not in np.__dict__: setattr(np, _n, _v)
    from ts_benchmark.evaluation.metrics.vus_metrics import generate_curve
    from ts_benchmark.evaluation.metrics.classification_metrics_label import get_list_anomaly
    from case_lib import labels
    fa = os.path.join(RR, 'afs', f'afs_{DS}_F{F}_s{s}_v6v.npz')
    z = np.load(fa); T = int(z['T']); y = labels(os.path.join(root, 'data'), DS, z).astype(float); w = 2 * int(np.median(get_list_anomaly(y)))
    r = z['r']
    if k == 'evolve':
        fe = evolve_path(RR, F, s)
        if not fe: print(f'F{F} s{s}: no EVOLVE output', flush=True); return None
        ze = np.load(fe)
        if int(ze['F']) != F: return None
        v, T0 = ze['post_test'].astype(float).reshape(-1), int(ze['T'])
        v = np.nan_to_num(v, nan=float(np.nanmin(v))); v = v[:min(v.size, len(y) - T0)]
    else:
        fb = os.path.join(RR, 'afs', f'afs_{DS}_F{F}_s{s}_{k}.npz')
        if not os.path.exists(fb): return None
        b = np.load(fb)['r'].astype(float)
        if b.shape != r.shape: print(f'F{F} s{s} {k}: shape differs from AFS, left out', flush=True); return None
        v, T0 = np.nan_to_num(b.reshape(-1), nan=float(np.nanmin(b))), T
    rows = []
    for tag, x in (('b_' + k, v), ('neg_' + k, -v)):
        e = np.full(len(y), x.min()); e[T0:T0 + x.size] = x
        *_, a, p = generate_curve(y, e, w); rows.append(dict(ds=DS, F=F, seed=s, variant=tag, VUS_ROC=100 * a, VUS_PR=100 * p, AFF_best=np.nan))
    os.makedirs(od, exist_ok=True); pd.DataFrame(rows).to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out)
    print(os.path.basename(out), [round(q['VUS_ROC'], 2) for q in rows], flush=True); return out


if __name__ == '__main__':
    root, repo, nproc = sys.argv[1], sys.argv[2], int(sys.argv[3]); low_priority()
    jobs = [(root, repo, F, s, k) for F in (32, 64, 128, 192) for s in (2021, 2022, 2023) for k in BASE + ['evolve']]
    with Pool(nproc, initializer=low_priority) as pool: pool.map(one, jobs, chunksize=1)
