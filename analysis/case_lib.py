"""Data and score loading for the success and failure cases (F = 64, seed 2021), with the same preprocessing as
afs/afs_v6v.py.
"""
import json, numpy as np, pandas as pd
from scipy.stats import rankdata

F, SEED = 64, 2021
EVSUB = {'MSL': 'evolve_F', 'PSM': 'evolve_F', 'SMD': 'evolve_F', 'SWAN': 'evolve_tab', 'GECCO': 'evolve_tab', 'Genesis': 'evolve_tab'}
VS = {'MSL': 46653, 'PSM': 105984, 'SMD': 566724}
TABLEN = {'GECCO': 69260, 'SWAN': 60000, 'Genesis': 3604}


def load(root, ds):
    if ds in TABLEN:
        df = pd.read_csv(f'{root}/{ds}.csv')
        if not pd.api.types.is_numeric_dtype(df['date']): df['date'] = pd.to_datetime(df['date'])
        w = df.pivot(index='date', columns='cols', values='data').sort_index(); w.pop('label'); n = TABLEN[ds]
        return np.nan_to_num(w.values[:n].astype(float)), np.nan_to_num(w.values[n:].astype(float)), int(n * 0.8), [str(c) for c in w.columns]
    d = f'{root}/{ds}'
    if ds == 'PSM':
        a, b = pd.read_csv(f'{d}/train.csv'), pd.read_csv(f'{d}/test.csv')
        return np.nan_to_num(a.values[:, 1:].astype(float)), np.nan_to_num(b.values[:, 1:].astype(float)), VS[ds], list(a.columns[1:])
    tr, te = np.load(f'{d}/{ds}_train.npy'), np.load(f'{d}/{ds}_test.npy')
    if ds == 'MSL':
        E = json.load(open(f'{d}/entities.json'))
        def reorder(arr, lst):
            b = np.cumsum([0] + [n for _, n in lst]); segs = {nm: arr[b[k]:b[k + 1]] for k, (nm, n) in enumerate(lst)}
            return np.concatenate([segs[k] for k in sorted(segs)])
        tr, te = reorder(tr, E['train'])[:, :1], reorder(te, E['test'])[:, :1]
    return tr.astype(float), te.astype(float), VS[ds], [f'ch{c}' for c in range(tr.shape[1])]


def labels(root, ds, z):
    if 'test_label' in z.files: return z['test_label'].astype(int)
    if ds == 'PSM': return pd.read_csv(f'{root}/PSM/test_label.csv').values[:, 1].astype(int)
    y = np.load(f'{root}/{ds}/{ds}_test_label.npy').astype(int)
    if ds == 'MSL':
        E = json.load(open(f'{root}/MSL/entities.json')); b = np.cumsum([0] + [n for _, n in E['test']])
        segs = {nm: y[b[k]:b[k + 1]] for k, (nm, n) in enumerate(E['test'])}; y = np.concatenate([segs[k] for k in sorted(segs)])
    return y


def full(s, n, T):
    e = np.full(n, np.nan); v = s.reshape(-1); e[T:T + v.size] = v; return e


def prank(e):
    r = np.full(e.size, np.nan); m = ~np.isnan(e); r[m] = (rankdata(e[m]) - 1) / (m.sum() - 1); return r


def scores(rr, root, ds):
    z = np.load(f'{rr}/afs/afs_{ds}_F{F}_s{SEED}_v6.npz'); T = int(z['T'])
    ze = np.load(f'{rr}/{EVSUB[ds]}/evolve_{ds}_official_F{F}_s{SEED}.npz')
    y = labels(root, ds, z); n = y.size
    raw = {k: full(z[k], n, T) for k in ('r', 'r_rec', 'r_pca', 'r_unc', 'r_pers')}
    raw['evolve'] = full(ze['post_test'], n, int(ze['T']))
    return y, T, raw, {k: prank(v) for k, v in raw.items()}
