"""AFS (v6-E): combination of the three streams of AFS with a causal empirical CDF of each stream and Stouffer's method,
from the saved outputs.
Usage: python -I evaluation/comb2_val.py <repo root> <EVOLVE repo> <processes> <comma-separated datasets>
"""
import sys, os, glob, numpy as np, pandas as pd
from multiprocessing import Pool
DEV6 = ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis']; MET = ['VUS_ROC', 'VUS_PR', 'AFF_best']; VAR = ['afs', 'ecdf_causal']


def low_priority():
    try:
        import ctypes; k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]; k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)
    except Exception: pass


def one(args):
    root, repo, ds, F, s = args
    od = os.path.join(root, 'results', 'afs', 'comb2_r3'); out = os.path.join(od, f'comb2_{ds}_F{F}_s{s}.csv')
    if os.path.exists(out): return out
    os.makedirs(od, exist_ok=True)
    try: os.close(os.open(out + '.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError: return out
    sys.path.insert(0, repo); sys.path.insert(0, os.path.join(root, 'analysis'))
    for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
        if _n not in np.__dict__: setattr(np, _n, _v)
    from scipy.stats import rankdata
    from ts_benchmark.evaluation.metrics.vus_metrics import generate_curve
    from ts_benchmark.evaluation.metrics.classification_metrics_label import get_list_anomaly
    from ts_benchmark.evaluation.metrics import classification_metrics_label as M
    from case_lib import labels
    z = np.load(os.path.join(root, 'results', 'afs', f'afs_{ds}_F{F}_s{s}_v6v.npz'))
    T = int(z['T']); y = labels(os.path.join(root, 'data'), ds, z).astype(float); w = 2 * int(np.median(get_list_anomaly(y)))
    from scipy.stats import norm
    K = ['rec', 'pca', 'unc']; S = {k: z['r_' + k].astype(float) for k in K}; V = {k: z['val_' + k].astype(float).ravel() for k in K}
    def causal(x, v, nb=200):
        out = np.empty_like(x); cuts = np.linspace(0, len(x), min(nb, len(x)) + 1).astype(int)
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            if c1 <= c0: continue
            ref = np.sort(np.concatenate([v, x[:c0].ravel()])); blk = x[c0:c1]
            out[c0:c1] = (1 + len(ref) - np.searchsorted(ref, blk.ravel(), side='left')).reshape(blk.shape) / (len(ref) + 1)
        return out
    comp = {'afs': z['r'].astype(float), 'ecdf_causal': sum(norm.isf(causal(S[k], V[k])) for k in K)}
    rows = []
    for k, v in comp.items():
        v = v.reshape(-1).astype(float); e = np.full(len(y), np.nanmin(v)); e[T:T + v.size] = v
        *_, a, p = generate_curve(y, e, w); aff = []
        for q in range(1, 51):
            pr = np.zeros(len(y)); pr[T:T + v.size] = (v > np.percentile(v, 100 - q)).astype(float)
            try: aff.append(100 * M.affiliation_f(q, y, pr, e))
            except Exception: aff.append(np.nan)
        rows.append(dict(ds=ds, F=F, seed=s, variant=k, VUS_ROC=100 * a, VUS_PR=100 * p, AFF_best=float(np.nanmax(aff))))
    pd.DataFrame(rows).to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out); os.remove(out + '.lock')
    print(os.path.basename(out), flush=True); return out


if __name__ == '__main__':
    root, repo, nproc, dss = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(','); low_priority()
    jobs = [(root, repo, ds, F, s) for ds in dss for F in (32, 64, 128, 192) for s in (2021, 2022, 2023)]
    jobs.sort(key=lambda j: j[2] in ('SMD', 'SWAT', 'SMAP', 'PUMP'), reverse=True)
    with Pool(nproc, initializer=low_priority) as pool: pool.map(one, jobs, chunksize=1)
    A = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(root, 'results', 'afs', 'comb2_r3', 'comb2_*.csv')))], ignore_index=True)
    n = A.groupby(['ds', 'variant']).size().unstack(); done = [d for d in n.index if (n.loc[d] == 12).all()]; A = A[A.ds.isin(done)]
    G = A.groupby(['variant', 'ds'])[MET].mean(); pd.set_option('display.width', 250)
    for m in MET: print(f'\n== {m}\n', G[m].unstack().reindex(VAR).round(2).to_string())
    for v in VAR[1:]:
        d = G.loc[v] - G.loc['afs']; wins = int((d > 0).sum().sum())
        print(f'\n{v}: gana a AFS en {wins} de {d.size} celdas (conjunto x métrica); diferencia media por métrica: ' + ', '.join(f'{m} {d[m].mean():+.2f}' for m in MET))
        print(d.round(2).to_string())
