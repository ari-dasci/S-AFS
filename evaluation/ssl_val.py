"""Official metrics of the self-supervised variants of AFS (afs/afs_ssl.py and afs/afs_ssl2.py) against AFS (v6), run by
run, plus the AUC per (origin, step) cell.
Usage: python -I evaluation/ssl_val.py <repo root> <EVOLVE repo> <processes> <comma-separated datasets> [seeds] [tag]
"""
import sys, os, glob, numpy as np, pandas as pd
from multiprocessing import Pool
DEV6 = ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis']; MET = ['AUC', 'VUS_ROC', 'VUS_PR', 'AFF_best']


def low_priority():
    try:
        import ctypes; k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]; k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)
    except Exception: pass


def one(args):
    root, repo, ds, F, s, tag = args
    od = os.path.join(root, 'results', 'afs', 'v7_r3'); out = os.path.join(od, f'{tag}_{ds}_F{F}_s{s}.csv')
    fn = os.path.join(root, 'results', 'afs', f'afs_{ds}_F{F}_s{s}_{tag}.npz')
    if os.path.exists(out) or not os.path.exists(fn): return out
    sys.path.insert(0, repo); sys.path.insert(0, os.path.join(root, 'analysis'))
    for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
        if _n not in np.__dict__: setattr(np, _n, _v)
    from sklearn.metrics import roc_auc_score
    from ts_benchmark.evaluation.metrics.vus_metrics import generate_curve
    from ts_benchmark.evaluation.metrics.classification_metrics_label import get_list_anomaly
    from ts_benchmark.evaluation.metrics import classification_metrics_label as M
    from case_lib import labels
    z = np.load(fn); z6 = np.load(os.path.join(root, 'results', 'afs', f'afs_{ds}_F{F}_s{s}_' + ('v6' if ds in DEV6 else 'v6v') + '.npz'))
    T = int(z['T']); y = labels(os.path.join(root, 'data'), ds, z).astype(float); w = 2 * int(np.median(get_list_anomaly(y)))
    comp = ({tag + '99': z['r_p99'].astype(float), tag + '95': z['r_p95'].astype(float)} if 'r_p99' in z else {tag: z['r_mask'].astype(float), tag + '+v6': z['r'].astype(float) + z['r_mask'].astype(float)} if 'r_mask' in z else {tag: z['r'].astype(float)}); u = os.path.join(root, 'results', 'afs', 'union_r3', f'union_{ds}_F{F}_s{s}.csv'); rows = []
    r6 = z6['r'].astype(float).reshape(-1); auc6 = 100 * roc_auc_score(y[T:T + r6.size], r6) if 0 < y[T:T + r6.size].sum() < r6.size else np.nan
    if os.path.exists(u):
        q6 = pd.read_csv(u); q6 = q6[q6.variant == 'afs'].iloc[0]
        rows.append(dict(ds=ds, F=F, seed=s, variant='v6', AUC=auc6, VUS_ROC=q6.VUS_ROC, VUS_PR=q6.VUS_PR, AFF_best=q6.AFF_best))
    else: comp['v6'] = z6['r'].astype(float)
    for k, v in comp.items():
        v = v.reshape(-1).astype(float); e = np.full(len(y), np.nanmin(v)); e[T:T + v.size] = v
        yy = y[T:T + v.size]; auc = 100 * roc_auc_score(yy, v) if 0 < yy.sum() < v.size else np.nan
        *_, a, p = generate_curve(y, e, w); aff = []
        for q in range(1, 51):
            pr = np.zeros(len(y)); pr[T:T + v.size] = (v > np.percentile(v, 100 - q)).astype(float)
            try: aff.append(100 * M.affiliation_f(q, y, pr, e))
            except Exception: aff.append(np.nan)
        rows.append(dict(ds=ds, F=F, seed=s, variant=k, AUC=auc, VUS_ROC=100 * a, VUS_PR=100 * p, AFF_best=float(np.nanmax(aff)), gate=float(z['gate'].mean()) if 'gate' in z else np.nan))
    os.makedirs(od, exist_ok=True); pd.DataFrame(rows).to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out)
    print(os.path.basename(out), flush=True); return out


if __name__ == '__main__':
    root, repo, nproc, dss = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(','); low_priority()
    seeds = [int(x) for x in sys.argv[5].split(',')] if len(sys.argv) > 5 else [2021, 2022, 2023]; tag = sys.argv[6] if len(sys.argv) > 6 else 'ssl'
    jobs = [(root, repo, ds, F, s, tag) for ds in dss for F in (32, 64, 128, 192) for s in seeds]
    jobs.sort(key=lambda j: j[2] in ('SMD', 'SWAT', 'SMAP', 'PUMP'), reverse=True)
    with Pool(nproc, initializer=low_priority) as pool: pool.map(one, jobs, chunksize=1)
    fs = sorted(glob.glob(os.path.join(root, 'results', 'afs', 'v7_r3', f'{tag}_*.csv')))
    if not fs: sys.exit('sin salidas')
    A = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True); pd.set_option('display.width', 250)
    print(A.groupby(['ds', 'variant']).size().unstack().to_string())
    G = A.groupby(['variant', 'ds'])[MET].mean()
    for m in MET: print(f'\n== {m}\n', G[m].unstack().round(2).to_string())
    for v in [x for x in G.index.get_level_values(0).unique() if x != 'v6']:
        d = G.loc[v] - G.loc['v6']; print(f'\n{v} - v6\n', d.round(2).to_string(), '\nmedia', d.mean().round(2).to_dict())
