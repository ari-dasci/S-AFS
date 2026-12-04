"""Per-cell configuration selection checked on new data instead of new seeds: each test series is split in half, and
VUS-ROC and VUS-PR are computed on each half for every configuration of the grids of AFS and EVOLVE.
Usage: python -I evaluation/half_val.py <repo root> <EVOLVE repo> <processes> <comma-separated datasets>
"""
import sys, os, numpy as np, pandas as pd
from multiprocessing import Pool
DEV = ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis']
GE = ['official', 'nonorm', 'cfgM_e10', 'cfgG_e10', 'cfgM_eoff', 'cfgG_eoff']


def low_priority():
    try:
        import ctypes; k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]; k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)
    except Exception: pass


def evolve_file(RR, ds, v, F, s):
    c = [f'{RR}/{d}/evolve_{ds}_{v}_F{F}_s{s}.npz' for d in ('evolve_r2',)]
    if v == 'official':
        c += [f'{RR}/evolve_F/evolve_{ds}_official_F{F}_s{s}.npz', f'{RR}/evolve_tab/evolve_{ds}_official_F{F}_s{s}.npz',
              f'{RR}/evolve/evolve_{ds}_s{s}.npz' if F == 128 else '']
        c += [f'{RR}/evolve_hold/evolve_{ds}_official_F{F}_s{s}.npz']
    for p in c:
        if p and os.path.exists(p): return p


def one(args):
    root, repo, ds, F, s = args
    RR = os.path.join(root, 'results'); od = os.path.join(RR, 'afs', 'half_r4'); out = os.path.join(od, f'half_{ds}_F{F}_s{s}.csv')
    if os.path.exists(out): return out
    sys.path.insert(0, repo); sys.path.insert(0, os.path.join(root, 'analysis'))
    for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
        if _n not in np.__dict__: setattr(np, _n, _v)
    from ts_benchmark.evaluation.metrics.vus_metrics import generate_curve
    from ts_benchmark.evaluation.metrics.classification_metrics_label import get_list_anomaly
    from case_lib import labels
    z = np.load(os.path.join(RR, 'afs', f'afs_{ds}_F{F}_s{s}_' + ('v6' if ds in DEV else 'v6v') + '.npz'))
    T = int(z['T']); y = labels(os.path.join(root, 'data'), ds, z).astype(float); no = z['r'].shape[0]
    w = 2 * int(np.median(get_list_anomaly(y))); m = len(y) // 2
    st = np.load(os.path.join(RR, 'ext_state', f'{ds}_var_s2021.npz')); te, va = st[f'te_F{F}'].astype(float), st[f'va_F{F}'].astype(float)
    zv = ((te[:no] - va.mean()) / (va.std() + 1e-9))[:, None]
    v12 = np.load(os.path.join(RR, 'afs', f'afs_{ds}_F{F}_s{s}_v12var.npz'))['r'].astype(float)
    S = {('AFS', 'AFS'): (z['r'], T), ('AFS', 'AFS_sin_u'): (z['r_base'], T), ('AFS', 'afs+var'): (z['r'] + zv, T),
         ('AFS', 'v12_var'): (v12, T), ('AFS', 'v12var+var'): (v12 + zv, T)}
    if s == 2021:
        for v in GE:
            f = evolve_file(RR, ds, v, F, s)
            if f:
                ze = np.load(f)
                if int(ze['F']) == F: S[('EVOLVE', v)] = (ze['post_test'].astype(float), int(ze['T']))
    rows = []
    for (meth, v), (r, Tm) in S.items():
        r = np.asarray(r, float).reshape(-1); r = np.nan_to_num(r, nan=float(np.nanmin(r))); n = min(r.size, len(y) - Tm); r = r[:n]
        e = np.full(len(y), r.min()); e[Tm:Tm + n] = r
        row = dict(ds=ds, F=F, seed=s, method=meth, variant=v)
        for h, sl in (('h1', slice(0, m)), ('h2', slice(m, len(y)))):
            yy = y[sl]; row[f'{h}_pos'] = int(yy.sum())
            if 0 < yy.sum() < len(yy):
                *_, a, p = generate_curve(yy, e[sl], w); row[f'{h}_VUS_ROC'] = 100 * a; row[f'{h}_VUS_PR'] = 100 * p
        rows.append(row)
    os.makedirs(od, exist_ok=True); pd.DataFrame(rows).to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out)
    print(os.path.basename(out), flush=True); return out


if __name__ == '__main__':
    root, repo, nproc, dss = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(','); low_priority()
    jobs = [(root, repo, ds, F, s) for ds in dss for F in (32, 64, 128, 192) for s in (2021, 2022, 2023)]
    jobs.sort(key=lambda j: (j[2] in ('SMD', 'SMAP', 'PUMP'), j[4] == 2021), reverse=True)
    with Pool(nproc, initializer=low_priority) as pool: pool.map(one, jobs, chunksize=1)
