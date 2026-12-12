"""Affiliation F1 at the top 1, 5 and 10 % of the scores, as in evaluation/lf_val.py, but flagging every step whose score
reaches the threshold (score >= percentile). With the strict inequality of lf_val.py, a score that is constant over each
horizon flags no step when the percentile falls on a tie, and the affiliation F1 is undefined; with >= the tied steps are
flagged. For scores without ties both rules flag the same steps. Evaluates AFS (v6), the ten baselines, EVOLVE and the
two random references of lf_val.py (same generator and order). Writes one file per run in results/afs/lf_aff_r4 and does
not modify the existing files.
EVOLVE is taken from the official runs; with the option skip_legacy, runs whose only output is in results/evolve (older runs
of the official configuration at F=128) are left out, and with evolve_only only EVOLVE is evaluated, for those runs, in
results/afs/lf_aff_r4_evolve.
Usage: python -I evaluation/lf_aff_ties.py <repo root> <EVOLVE repo> <processes> <comma-separated datasets> [skip_legacy|evolve_only]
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
    c = [f'{RR}/{d}/evolve_{ds}_official_F{F}_s{s}.npz' for d in ('evolve_r2', 'evolve_F', 'evolve_tab', 'evolve_hold')]
    c += [f'{RR}/evolve/evolve_{ds}_s{s}.npz' if F == 128 else '']
    for p in c:
        if p and os.path.exists(p): return p


def one(args):
    root, repo, ds, F, s, mode = args
    RR = os.path.join(root, 'results'); od = os.path.join(RR, 'afs', 'lf_aff_r4_evolve' if mode == 'evolve_only' else 'lf_aff_r4')
    out = os.path.join(od, f'lf_{ds}_F{F}_s{s}.csv')
    if os.path.exists(out): return out
    sys.path.insert(0, repo); sys.path.insert(0, os.path.join(root, 'analysis'))
    for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
        if _n not in np.__dict__: setattr(np, _n, _v)
    from ts_benchmark.evaluation.metrics import classification_metrics_label as M
    from case_lib import labels
    z = np.load(os.path.join(RR, 'afs', f'afs_{ds}_F{F}_s{s}_' + ('v6' if ds in DEV6 else 'v6v') + '.npz'))
    y = labels(os.path.join(root, 'data'), ds, z).astype(float); T0, no = int(z['T']), z['r'].shape[0]
    comp = {}
    fe = evolve_path(RR, ds, F, s); legacy = bool(fe) and os.sep + 'evolve' + os.sep in os.path.normpath(fe)
    if mode == 'evolve_only':
        if not fe or legacy: print(f'{ds} F{F} s{s}: no official EVOLVE output', flush=True); return None
    else:
        comp['AFS'] = (z['r'].astype(float), T0)
        for k in BASE:
            f = os.path.join(RR, 'afs', f'afs_{ds}_F{F}_s{s}_{k}.npz')
            if os.path.exists(f): b = np.load(f); comp[k] = (b['r'].astype(float), int(b['T']))
        g = np.random.default_rng(s)
        comp['Random'] = (g.random((no, F)), T0); comp['Random_block'] = (np.repeat(g.random(no)[:, None], F, 1), T0)
    if fe and not (legacy and mode == 'skip_legacy'):
        ze = np.load(fe)
        if int(ze['F']) == F: comp['EVOLVE'] = (ze['post_test'].astype(float), int(ze['T']))
    rows = []
    for k, (v, T) in comp.items():
        v = np.nan_to_num(v.reshape(-1), nan=float(np.nanmin(v))); n = min(v.size, len(y) - T); v = v[:n]
        e = np.full(len(y), v.min()); e[T:T + n] = v; row = dict(ds=ds, F=F, seed=s, method=k)
        for q in (1, 5, 10):
            pr = np.zeros(len(y)); pr[T:T + n] = (v >= np.percentile(v, 100 - q)).astype(float)
            try: row[f'AFF_{q}'] = 100 * M.affiliation_f(q, y, pr, e)
            except Exception: row[f'AFF_{q}'] = np.nan
            row[f'flag_{q}'] = float(pr[T:T + n].mean())
        if k == 'EVOLVE': row['file'] = os.path.relpath(fe, RR)
        rows.append(row)
    os.makedirs(od, exist_ok=True); pd.DataFrame(rows).to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out)
    print(os.path.basename(out), flush=True); return out


if __name__ == '__main__':
    root, repo, nproc, dss = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(','); low_priority()
    mode = sys.argv[5] if len(sys.argv) > 5 else ''
    Fs = (128,) if mode == 'evolve_only' else (32, 64, 128, 192)
    jobs = [(root, repo, ds, F, s, mode) for ds in dss for F in Fs for s in (2021, 2022, 2023)]
    jobs.sort(key=lambda j: j[2] in ('SMD', 'SWAT', 'SMAP', 'PUMP'), reverse=True)
    with Pool(nproc, initializer=low_priority) as pool: pool.map(one, jobs, chunksize=1)
