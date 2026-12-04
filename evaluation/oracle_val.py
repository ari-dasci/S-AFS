"""Diagnostic signals on the grid of origins of the protocol, on the fifteen datasets and four horizons: the fraction of
anomalous labels in the history window (oracle, past labels only) and the variance of the history relative to the
training data (hvar, label-free).
Usage: python -I evaluation/oracle_val.py <repo root> <EVOLVE repo> <processes> <comma-separated datasets>
"""
import sys, os, json, numpy as np, pandas as pd
from multiprocessing import Pool
T = 96
VS = {'MSL': 46653, 'PSM': 105984, 'SMD': 566724}
TABLEN = {'GECCO': 69260, 'SWAN': 60000, 'Genesis': 3604, 'CalIt2': 2520, 'NYC': 13104, 'PUMP': 76901, 'CICIDS': 85115, 'Creditcard': 142403,
          'ECG': 56104, 'DLR': 11565, 'SMAP': 135183, 'SWAT': 495000}


def low_priority():
    try:
        import ctypes; k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]; k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)
    except Exception: pass


def load(root, ds):
    if ds in TABLEN:
        df = pd.read_csv(f'{root}/{ds}.csv')
        if not pd.api.types.is_numeric_dtype(df['date']): df['date'] = pd.to_datetime(df['date'])
        w = df.pivot(index='date', columns='cols', values='data').sort_index(); y = w.pop('label').values.astype(float); n = TABLEN[ds]
        return np.nan_to_num(w.values[:n].astype(float)), np.nan_to_num(w.values[n:].astype(float)), y[n:], int(n * 0.8)
    d = f'{root}/{ds}'
    if ds == 'PSM':
        tr = np.nan_to_num(pd.read_csv(f'{d}/train.csv').values[:, 1:]); te = np.nan_to_num(pd.read_csv(f'{d}/test.csv').values[:, 1:])
        y = pd.read_csv(f'{d}/test_label.csv').values[:, 1].astype(float)
    else:
        tr = np.load(f'{d}/{ds}_train.npy'); te = np.load(f'{d}/{ds}_test.npy'); y = np.load(f'{d}/{ds}_test_label.npy').astype(float)
    if ds == 'MSL':
        E = json.load(open(f'{d}/entities.json'))
        def reorder(arr, lst):
            b = np.cumsum([0] + [n for _, n in lst]); segs = {nm: arr[b[k]:b[k + 1]] for k, (nm, n) in enumerate(lst)}
            return np.concatenate([segs[k] for k in sorted(segs)])
        tr, te, y = reorder(tr, E['train'])[:, :1], reorder(te, E['test'])[:, :1], reorder(y, E['test'])
    return tr.astype(float), te.astype(float), y, VS[ds]


def one(args):
    root, repo, ds, F = args
    od = os.path.join(root, 'results', 'afs', 'oracle_r3'); out = os.path.join(od, f'oracle_{ds}_F{F}.csv')
    if os.path.exists(out): return out
    sys.path.insert(0, repo)
    for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
        if _n not in np.__dict__: setattr(np, _n, _v)
    from ts_benchmark.evaluation.metrics.vus_metrics import generate_curve
    from ts_benchmark.evaluation.metrics.classification_metrics_label import get_list_anomaly
    tr, te, y, vs = load(os.path.join(root, 'data'), ds); w = 2 * int(np.median(get_list_anomaly(y)))
    sd2 = tr[:vs].var(0); sd2 = np.where(sd2 < 1e-12, 1.0, sd2)
    o = T + F * np.arange((len(te) - T) // F); cy = np.r_[0, np.cumsum(y)]
    orc = (cy[o] - cy[o - T]) / T
    c1, c2 = np.r_[np.zeros((1, te.shape[1])), np.cumsum(te, 0)], np.r_[np.zeros((1, te.shape[1])), np.cumsum(te ** 2, 0)]
    m = (c1[o] - c1[o - T]) / T; hv = (((c2[o] - c2[o - T]) / T - m ** 2) / sd2).mean(1)
    rows = []
    for k, s in (('oracle', orc), ('hvar', hv)):
        v = np.repeat(s[:, None], F, 1).reshape(-1); e = np.full(len(y), v.min()); e[T:T + v.size] = v
        *_, a, p = generate_curve(y, e, w); rows.append(dict(ds=ds, F=F, signal=k, VUS_ROC=100 * a, VUS_PR=100 * p))
    os.makedirs(od, exist_ok=True); pd.DataFrame(rows).to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out)
    print(os.path.basename(out), flush=True); return out


if __name__ == '__main__':
    root, repo, nproc, dss = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(','); low_priority()
    jobs = [(root, repo, ds, F) for ds in dss for F in (32, 64, 128, 192)]
    jobs.sort(key=lambda j: j[2] in ('SMD', 'SWAT', 'SMAP', 'PUMP'), reverse=True)
    with Pool(nproc, initializer=low_priority) as pool: pool.map(one, jobs, chunksize=1)
