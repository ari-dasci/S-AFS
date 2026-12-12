"""Completes the check of inverted scores of evaluation/ramp_val.py for EVOLVE: VUS-ROC and VUS-PR, with the window of the
protocol, of the score of EVOLVE (b_evolve) and of its opposite (neg_evolve), computed as in ramp_val.py, for the runs whose
file of results/afs/ramp_r3 has no EVOLVE rows. ramp_val.py did not look for the outputs of EVOLVE in results/evolve_hold
and skipped those whose number of origins differs from that of AFS; here the scores of EVOLVE are placed from its own
history length, as in evaluation/pw_evolve.py and lf_val_evolve.py. SWaT is left out, as in the check of ramp_val.py.
Writes one file per run in results/afs/ramp_r3_evolve and does not modify the existing files.
Usage: python -I evaluation/ramp_val_evolve.py <repo root> <EVOLVE repo> <processes> [ds:F:seed,... runs that already have
       EVOLVE rows, to check that both computations agree]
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
    c = [f'{RR}/{d}/evolve_{ds}_official_F{F}_s{s}.npz' for d in ('evolve_r2', 'evolve_F', 'evolve_tab')]
    c += [f'{RR}/evolve/evolve_{ds}_s{s}.npz' if F == 128 else '', f'{RR}/evolve_hold/evolve_{ds}_official_F{F}_s{s}.npz']
    for p in c:
        if p and os.path.exists(p): return p


def one(args):
    root, repo, ds, F, s, tag = args
    RR = os.path.join(root, 'results'); od = os.path.join(RR, 'afs', 'ramp_r3_evolve' + tag); out = os.path.join(od, f'ramp_{ds}_F{F}_s{s}.csv')
    if os.path.exists(out): return out
    sys.path.insert(0, repo); sys.path.insert(0, os.path.join(root, 'analysis'))
    for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
        if _n not in np.__dict__: setattr(np, _n, _v)
    from ts_benchmark.evaluation.metrics.vus_metrics import generate_curve
    from ts_benchmark.evaluation.metrics.classification_metrics_label import get_list_anomaly
    from case_lib import labels
    fa = os.path.join(RR, 'afs', f'afs_{ds}_F{F}_s{s}_v6v.npz')
    if not os.path.exists(fa): fa = os.path.join(RR, 'afs', f'afs_{ds}_F{F}_s{s}_v6.npz')
    z = np.load(fa); y = labels(os.path.join(root, 'data'), ds, z).astype(float); w = 2 * int(np.median(get_list_anomaly(y)))
    fe = evolve_path(RR, ds, F, s)
    if not fe: print(f'{ds} F{F} s{s}: no EVOLVE output', flush=True); return None
    ze = np.load(fe)
    if int(ze['F']) != F: print(f'{ds} F{F} s{s}: horizon mismatch in {fe}', flush=True); return None
    v, Te = ze['post_test'].astype(float).reshape(-1), int(ze['T'])
    v = np.nan_to_num(v, nan=float(np.nanmin(v))); n = min(v.size, len(y) - Te); v = v[:n]
    rows = []
    for k, x in (('b_evolve', v), ('neg_evolve', -v)):
        e = np.full(len(y), x.min()); e[Te:Te + n] = x
        *_, a, p = generate_curve(y, e, w); rows.append(dict(ds=ds, F=F, seed=s, variant=k, VUS_ROC=100 * a, VUS_PR=100 * p, AFF_best=np.nan))
    os.makedirs(od, exist_ok=True); pd.DataFrame(rows).to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out)
    print(os.path.basename(out), os.path.relpath(fe, RR), [round(r['VUS_ROC'], 2) for r in rows], flush=True); return out


if __name__ == '__main__':
    root, repo, nproc = sys.argv[1], sys.argv[2], int(sys.argv[3]); low_priority()
    jobs = []
    for f in sorted(glob.glob(os.path.join(root, 'results', 'afs', 'ramp_r3', 'ramp_*_F*_s*.csv'))):
        d = pd.read_csv(f); r = d.iloc[0]
        if r.ds != 'SWAT' and 'b_evolve' not in set(d.variant): jobs.append((root, repo, r.ds, int(r.F), int(r.seed), ''))
    print(len(jobs), 'runs without EVOLVE rows', flush=True)
    if len(sys.argv) > 4:
        for c in sys.argv[4].split(','):
            ds, F, s = c.split(':'); jobs.append((root, repo, ds, int(F), int(s), '_check'))
    jobs.sort(key=lambda j: j[2] in ('SMD', 'PUMP', 'CICIDS', 'Creditcard'), reverse=True)
    with Pool(nproc, initializer=low_priority) as pool: pool.map(one, jobs, chunksize=1)
