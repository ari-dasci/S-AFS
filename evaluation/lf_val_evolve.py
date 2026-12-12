"""Completes the label-free evaluation of evaluation/lf_val.py for EVOLVE: VUS with a window equal to the horizon F and
affiliation F1 at the top 1, 5 and 10 % of the scores, computed exactly as in lf_val.py, only for the runs whose per-run
file of results/afs/lf_r3 has no EVOLVE row. Writes one file per run in results/afs/lf_r3_evolve and does not modify
the existing files.
Usage: python -I evaluation/lf_val_evolve.py <repo root> <EVOLVE repo> <processes>
"""
import sys, os, glob, numpy as np, pandas as pd
from multiprocessing import Pool
DEV6 = ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis']


def low_priority():
    try:
        import ctypes; k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]; k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)
    except Exception: pass


def evolve_path(RR, ds, F, s):
    for p in (f'{RR}/evolve_r2/evolve_{ds}_official_F{F}_s{s}.npz', f'{RR}/evolve_F/evolve_{ds}_official_F{F}_s{s}.npz',
              f'{RR}/evolve_tab/evolve_{ds}_official_F{F}_s{s}.npz', f'{RR}/evolve/evolve_{ds}_s{s}.npz' if F == 128 else ''):
        if p and os.path.exists(p): return p


def one(args):
    root, repo, ds, F, s = args
    RR = os.path.join(root, 'results'); od = os.path.join(RR, 'afs', 'lf_r3_evolve'); out = os.path.join(od, f'lf_{ds}_F{F}_s{s}.csv')
    if os.path.exists(out): return out
    sys.path.insert(0, repo); sys.path.insert(0, os.path.join(root, 'analysis'))
    for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
        if _n not in np.__dict__: setattr(np, _n, _v)
    from ts_benchmark.evaluation.metrics.vus_metrics import generate_curve
    from ts_benchmark.evaluation.metrics import classification_metrics_label as M
    from case_lib import labels
    z = np.load(os.path.join(RR, 'afs', f'afs_{ds}_F{F}_s{s}_' + ('v6' if ds in DEV6 else 'v6v') + '.npz'))
    y = labels(os.path.join(root, 'data'), ds, z).astype(float)
    fe = evolve_path(RR, ds, F, s)
    if not fe: print(f'{ds} F{F} s{s}: no EVOLVE output', flush=True); return None
    ze = np.load(fe)
    if int(ze['F']) != F: print(f'{ds} F{F} s{s}: horizon mismatch in {fe}', flush=True); return None
    v, T = ze['post_test'].astype(float), int(ze['T'])
    v = np.nan_to_num(v.reshape(-1), nan=float(np.nanmin(v))); n = min(v.size, len(y) - T); v = v[:n]
    e = np.full(len(y), v.min()); e[T:T + n] = v
    *_, a, p = generate_curve(y, e, F); row = dict(ds=ds, F=F, seed=s, method='EVOLVE', VUS_ROC_F=100 * a, VUS_PR_F=100 * p)
    for q in (1, 5, 10):
        pr = np.zeros(len(y)); pr[T:T + n] = (v > np.percentile(v, 100 - q)).astype(float)
        try: row[f'AFF_{q}'] = 100 * M.affiliation_f(q, y, pr, e)
        except Exception: row[f'AFF_{q}'] = np.nan
    os.makedirs(od, exist_ok=True); pd.DataFrame([row]).to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out)
    print(os.path.basename(out), os.path.relpath(fe, RR), round(row['VUS_ROC_F'], 2), round(row['VUS_PR_F'], 2), flush=True); return out


if __name__ == '__main__':
    root, repo, nproc = sys.argv[1], sys.argv[2], int(sys.argv[3]); low_priority()
    jobs = []
    for f in sorted(glob.glob(os.path.join(root, 'results', 'afs', 'lf_r3', 'lf_*_F*_s*.csv'))):
        d = pd.read_csv(f)
        if 'EVOLVE' not in set(d.method): r = d.iloc[0]; jobs.append((root, repo, r.ds, int(r.F), int(r.seed)))
    print(len(jobs), 'runs without EVOLVE', flush=True)
    jobs.sort(key=lambda j: j[2] in ('SMD', 'SWAT', 'SMAP', 'PUMP'), reverse=True)
    with Pool(nproc, initializer=low_priority) as pool: pool.map(one, jobs, chunksize=1)
