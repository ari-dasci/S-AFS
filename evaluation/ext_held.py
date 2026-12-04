"""External held-score references: a detector fitted on the training split scores each step, and at each origin the
exponentially weighted mean (half-life 16) of the history score is held over the horizon. Same protocol and metrics as
AFS.
Usage: python -I evaluation/ext_held.py <EVOLVE repo> <data root> <dataset> <F> <detector> <seed> <out.csv>
"""
import sys, os, json, time, numpy as np, pandas as pd
repo, droot, ds, F, det, seed, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], int(sys.argv[6]), sys.argv[7]
sys.path.insert(0, repo)
for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
    if _n not in np.__dict__: setattr(np, _n, _v)
from ts_benchmark.evaluation.metrics import classification_metrics_label as M
T, HL = 96, 16
VS = {'MSL': 46653, 'PSM': 105984, 'SMD': 566724}
TABLEN = {'GECCO': 69260, 'SWAN': 60000, 'Genesis': 3604, 'CalIt2': 2520, 'NYC': 13104, 'PUMP': 76901, 'CICIDS': 85115, 'Creditcard': 142403, 'ECG': 56104, 'DLR': 11565, 'SMAP': 135183, 'SWAT': 495000}


def load(root, ds):
    if ds in TABLEN:
        df = pd.read_csv(f'{root}/{ds}.csv')
        if not pd.api.types.is_numeric_dtype(df['date']): df['date'] = pd.to_datetime(df['date'])
        w = df.pivot(index='date', columns='cols', values='data').sort_index()
        y = w.pop('label').values.astype(float); n = TABLEN[ds]
        return np.nan_to_num(w.values[:n].astype(float)), np.nan_to_num(w.values[n:].astype(float)), int(n * 0.8), y[n:]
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
    return tr.astype(float), te.astype(float), VS[ds], y


t0 = time.time()
tr, te, vs, y = load(droot, ds)
mu, sd = tr[:vs].mean(0), tr[:vs].std(0); sd = np.where(sd < 1e-8, 1.0, sd)
Ztr, Zte = (tr[:vs] - mu) / sd, (te - mu) / sd
rng = np.random.default_rng(seed)
if det == 'pca':
    if Ztr.shape[1] == 1: p = np.log(Zte[:, 0] ** 2 + 1e-6)
    else:
        S = Ztr[rng.choice(len(Ztr), min(len(Ztr), 200000), replace=False)]; m = S.mean(0)
        lam, U = np.linalg.eigh(np.cov(S - m, rowvar=False)); lam, U = lam[::-1], U[:, ::-1]
        k = int(np.searchsorted(np.cumsum(lam) / lam.sum(), 0.95) + 1); Uk = U[:, :k]
        R = (Zte - m) - (Zte - m) @ Uk @ Uk.T; p = np.log((R ** 2).sum(1) + 1e-6)
elif det == 'iforest':
    from sklearn.ensemble import IsolationForest
    S = Ztr[rng.choice(len(Ztr), min(len(Ztr), 200000), replace=False)]
    p = -IsolationForest(n_estimators=100, max_samples=256, random_state=seed).fit(S).score_samples(Zte)
elif det != 'var': raise ValueError(det)
n_o = (len(te) - T) // F; O = T + F * np.arange(n_o)
w = 0.5 ** (np.arange(T)[::-1] / HL); w = w / w.sum()
if det == 'var': st = np.array([Zte[o - T:o].var(0).mean() for o in O])
else: st = np.array([p[o - T:o] @ w for o in O])
s = np.repeat(st, F); e = np.full(len(y), s.min()); e[T:T + s.size] = s
r = dict(ds=ds, F=F, seed=seed, detector=det, VUS_ROC=100 * M.VUS_ROC(1, y, None, e), VUS_PR=100 * M.VUS_PR(1, y, None, e))
a = []
for q in range(1, 51):
    pr = np.zeros(len(y)); pr[T:T + s.size] = (s > np.percentile(s, 100 - q)).astype(float)
    try: a.append(100 * M.affiliation_f(q, y, pr, e))
    except Exception: a.append(np.nan)
r['AFF_best'] = float(np.nanmax(a)); r['secs'] = round(time.time() - t0)
pd.DataFrame([r]).to_csv(out, index=False); print(r, flush=True)
