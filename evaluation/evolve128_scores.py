"""Score-level metrics of EVOLVE for the official runs with F = 128 on MSL, PSM and SMD that were repeated saving their
scores (lists/evolve_r9.txt), so that every analysis of these runs uses the same outputs as the protocol metrics. For each
run: VUS-ROC and VUS-PR with a window equal to F and the affiliation F1 at the top 1, 5 and 10 % of the scores flagging
the steps that reach the threshold (as evaluation/lf_aff_ties.py), and VUS-ROC and VUS-PR with the window of the protocol
of the score and of its opposite (as evaluation/ramp_val_evolve.py). Writes one file per run in results/afs/evolve128_r5.
Usage: python -I evaluation/evolve128_scores.py <repo root> <EVOLVE repo> <processes>
"""
import sys, os, numpy as np, pandas as pd
from multiprocessing import Pool


def low_priority():
    try:
        import ctypes; k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]; k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)
    except Exception: pass


def one(args):
    root, repo, ds, s = args; F = 128
    RR = os.path.join(root, 'results'); od = os.path.join(RR, 'afs', 'evolve128_r5'); out = os.path.join(od, f'evolve_{ds}_F{F}_s{s}.csv')
    if os.path.exists(out): return out
    fe = os.path.join(RR, 'evolve_r2', f'evolve_{ds}_official_F{F}_s{s}.npz')
    if not os.path.exists(fe): print(f'{ds} s{s}: no output', flush=True); return None
    sys.path.insert(0, repo); sys.path.insert(0, os.path.join(root, 'analysis'))
    for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
        if _n not in np.__dict__: setattr(np, _n, _v)
    from ts_benchmark.evaluation.metrics.vus_metrics import generate_curve
    from ts_benchmark.evaluation.metrics.classification_metrics_label import get_list_anomaly
    from ts_benchmark.evaluation.metrics import classification_metrics_label as M
    from case_lib import labels
    z = np.load(os.path.join(RR, 'afs', f'afs_{ds}_F{F}_s{s}_v6.npz'))
    y = labels(os.path.join(root, 'data'), ds, z).astype(float); w = 2 * int(np.median(get_list_anomaly(y)))
    ze = np.load(fe); assert int(ze['F']) == F
    v, T = ze['post_test'].astype(float).reshape(-1), int(ze['T'])
    v = np.nan_to_num(v, nan=float(np.nanmin(v))); n = min(v.size, len(y) - T); v = v[:n]
    e = np.full(len(y), v.min()); e[T:T + n] = v
    *_, a, p = generate_curve(y, e, F); row = dict(ds=ds, F=F, seed=s, VUS_ROC_F=100 * a, VUS_PR_F=100 * p)
    for q in (1, 5, 10):
        pr = np.zeros(len(y)); pr[T:T + n] = (v >= np.percentile(v, 100 - q)).astype(float)
        try: row[f'AFF_{q}'] = 100 * M.affiliation_f(q, y, pr, e)
        except Exception: row[f'AFF_{q}'] = np.nan
    *_, a, p = generate_curve(y, e, w); row.update(b_VUS_ROC=100 * a, b_VUS_PR=100 * p)
    en = np.full(len(y), (-v).min()); en[T:T + n] = -v
    *_, a, p = generate_curve(y, en, w); row.update(neg_VUS_ROC=100 * a, neg_VUS_PR=100 * p)
    os.makedirs(od, exist_ok=True); pd.DataFrame([row]).to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out)
    print(os.path.basename(out), {k: round(x, 2) for k, x in row.items() if k.startswith(('VUS', 'b_', 'neg_'))}, flush=True); return out


if __name__ == '__main__':
    root, repo, nproc = sys.argv[1], sys.argv[2], int(sys.argv[3]); low_priority()
    jobs = [(root, repo, ds, s) for ds in ('SMD', 'PSM', 'MSL') for s in (2021, 2022, 2023)]
    with Pool(nproc, initializer=low_priority) as pool: pool.map(one, jobs, chunksize=1)
