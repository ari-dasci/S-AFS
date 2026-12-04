"""Controls of the horizon ramp from the saved outputs: a score equal to the lead time, and the future uncertainty
standardised per horizon step on the validation split.
Usage: python -I evaluation/ramp_val.py <repo root> <EVOLVE repo> <processes> <comma-separated datasets> [light]
"""
import sys, os, glob, numpy as np, pandas as pd
from multiprocessing import Pool
MET = ['VUS_ROC', 'VUS_PR', 'AFF_best']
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
    root, repo, ds, F, s, light = args
    RR = os.path.join(root, 'results'); od = os.path.join(RR, 'afs', 'ramp_r3'); out = os.path.join(od, f'ramp_{ds}_F{F}_s{s}.csv')
    if os.path.exists(out): return out
    sys.path.insert(0, repo); sys.path.insert(0, os.path.join(root, 'analysis'))
    for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
        if _n not in np.__dict__: setattr(np, _n, _v)
    from ts_benchmark.evaluation.metrics.vus_metrics import generate_curve
    from ts_benchmark.evaluation.metrics.classification_metrics_label import get_list_anomaly
    from ts_benchmark.evaluation.metrics import classification_metrics_label as M
    from case_lib import labels
    fa = os.path.join(RR, 'afs', f'afs_{ds}_F{F}_s{s}_v6v.npz')
    if not os.path.exists(fa): fa = os.path.join(RR, 'afs', f'afs_{ds}_F{F}_s{s}_v6.npz')
    z = np.load(fa); T = int(z['T']); y = labels(os.path.join(root, 'data'), ds, z).astype(float); w = 2 * int(np.median(get_list_anomaly(y)))
    r = z['r'].astype(float); no = r.shape[0]; u = z['r_unc'].astype(float)
    comp = {'afs': (r, True), 'unc': (u, True), 'ramp': (np.tile(np.arange(1, F + 1, dtype=float), (no, 1)), True)}
    if 'val_unc' in z.files:
        vu = z['val_unc'].astype(float); ud = (u - vu.mean(0)) / (vu.std(0) + 1e-8)
        comp['unc_deramp'] = (ud, True); comp['afs_deramp'] = (z['r_rec'].astype(float) + z['r_pca'].astype(float) + ud, True)
    for k in ([] if light else BASE):
        fb = os.path.join(RR, 'afs', f'afs_{ds}_F{F}_s{s}_{k}.npz')
        if os.path.exists(fb):
            b = np.load(fb)['r'].astype(float)
            if b.shape == r.shape: comp['b_' + k] = (b, False); comp['neg_' + k] = (-b, False)
    fe = None if light else evolve_path(RR, ds, F, s)
    if fe:
        ze = np.load(fe); pe = ze['post_test'].astype(float)
        if int(ze['F']) == F and int(ze['T']) == T and pe.size == r.size:
            pe = pe.reshape(r.shape); comp['b_evolve'] = (pe, False); comp['neg_evolve'] = (-pe, False)
    rows = []
    for k, (v, with_aff) in comp.items():
        v = np.nan_to_num(v.reshape(-1).astype(float), nan=float(np.nanmin(v))); e = np.full(len(y), v.min()); e[T:T + v.size] = v
        *_, a, p = generate_curve(y, e, w); best = np.nan
        if with_aff:
            aff = []
            for q in range(1, 51):
                pr = np.zeros(len(y)); pr[T:T + v.size] = (v > np.percentile(v, 100 - q)).astype(float)
                try: aff.append(100 * M.affiliation_f(q, y, pr, e))
                except Exception: aff.append(np.nan)
            best = float(np.nanmax(aff)) if np.isfinite(aff).any() else np.nan
        rows.append(dict(ds=ds, F=F, seed=s, variant=k, VUS_ROC=100 * a, VUS_PR=100 * p, AFF_best=best))
    os.makedirs(od, exist_ok=True); pd.DataFrame(rows).to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out)
    print(os.path.basename(out), flush=True); return out


if __name__ == '__main__':
    root, repo, nproc, dss = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(','); low_priority()
    light = len(sys.argv) > 5 and sys.argv[5] == 'light'
    jobs = [(root, repo, ds, F, s, light) for ds in dss for F in (32, 64, 128, 192) for s in (2021, 2022, 2023)]
    jobs.sort(key=lambda j: j[2] in ('SMD', 'SWAT', 'SMAP', 'PUMP'), reverse=True)
    with Pool(nproc, initializer=low_priority) as pool: pool.map(one, jobs, chunksize=1)
    A = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(root, 'results', 'afs', 'ramp_r3', 'ramp_*.csv')))], ignore_index=True)
    G = A.groupby(['variant', 'ds'])[MET].mean(); pd.set_option('display.width', 250)
    for m in MET: print(f'\n== {m}\n', G[m].unstack().round(1).to_string())
