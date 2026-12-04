"""Evaluation without labels in the choice of the parameters of the metrics: VUS with a window equal to the horizon F,
and affiliation F1 with thresholds that flag the top 1, 5 and 10 % of the scores, for AFS (v6) and the ten baselines.
Usage: python -I evaluation/lf_val.py <repo root> <EVOLVE repo> <processes> <comma-separated datasets>
"""
import sys, os, numpy as np, pandas as pd
from multiprocessing import Pool
DEV6 = ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis']
BASE = ['a2p', 'fcm', 'igcl', 'tap', 'pad', 'redf', 'timesnet', 'patchtst', 'dlinear', 'itransformer']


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
    root, repo, ds, F, s, rnd = args
    RR = os.path.join(root, 'results'); od = os.path.join(RR, 'afs', 'lfr_r3' if rnd else 'lf_r3'); out = os.path.join(od, f'lf_{ds}_F{F}_s{s}.csv')
    if os.path.exists(out): return out
    sys.path.insert(0, repo); sys.path.insert(0, os.path.join(root, 'analysis'))
    for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
        if _n not in np.__dict__: setattr(np, _n, _v)
    from ts_benchmark.evaluation.metrics.vus_metrics import generate_curve
    from ts_benchmark.evaluation.metrics import classification_metrics_label as M
    from case_lib import labels
    z = np.load(os.path.join(RR, 'afs', f'afs_{ds}_F{F}_s{s}_' + ('v6' if ds in DEV6 else 'v6v') + '.npz'))
    y = labels(os.path.join(root, 'data'), ds, z).astype(float)
    comp = {'AFS': (z['r'].astype(float), int(z['T']))}
    if rnd:
        g = np.random.default_rng(s); no = z['r'].shape[0]
        comp = {'Random': (g.random((no, F)), int(z['T'])), 'Random_block': (np.repeat(g.random(no)[:, None], F, 1), int(z['T']))}
    for k in ([] if rnd else BASE):
        f = os.path.join(RR, 'afs', f'afs_{ds}_F{F}_s{s}_{k}.npz')
        if os.path.exists(f): b = np.load(f); comp[k] = (b['r'].astype(float), int(b['T']))
    fe = None if rnd else evolve_path(RR, ds, F, s)
    if fe:
        ze = np.load(fe)
        if int(ze['F']) == F: comp['EVOLVE'] = (ze['post_test'].astype(float), int(ze['T']))
    rows = []
    for k, (v, T) in comp.items():
        v = np.nan_to_num(v.reshape(-1), nan=float(np.nanmin(v))); n = min(v.size, len(y) - T); v = v[:n]
        e = np.full(len(y), v.min()); e[T:T + n] = v
        *_, a, p = generate_curve(y, e, F); row = dict(ds=ds, F=F, seed=s, method=k, VUS_ROC_F=100 * a, VUS_PR_F=100 * p)
        for q in (1, 5, 10):
            pr = np.zeros(len(y)); pr[T:T + n] = (v > np.percentile(v, 100 - q)).astype(float)
            try: row[f'AFF_{q}'] = 100 * M.affiliation_f(q, y, pr, e)
            except Exception: row[f'AFF_{q}'] = np.nan
        rows.append(row)
    os.makedirs(od, exist_ok=True); pd.DataFrame(rows).to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out)
    print(os.path.basename(out), flush=True); return out


if __name__ == '__main__':
    root, repo, nproc, dss = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(','); low_priority()
    rnd = len(sys.argv) > 5 and sys.argv[5] == 'random'
    jobs = [(root, repo, ds, F, s, rnd) for ds in dss for F in (32, 64, 128, 192) for s in (2021, 2022, 2023)]
    jobs.sort(key=lambda j: j[2] in ('SMD', 'SWAT', 'SMAP', 'PUMP'), reverse=True)
    with Pool(nproc, initializer=low_priority) as pool: pool.map(one, jobs, chunksize=1)
