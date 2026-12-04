"""Shared utilities of the baselines: data loader (the same as AFS), split of the training data (last 20 % for
validation), forecast origins o_k = T + kF, subsampling of training windows and .npz output (r: origins x F), which
evaluation/combo_val.py evaluates.
"""
import os, json, random, numpy as np, pandas as pd

T = 96
FS = (32, 64, 128, 192)
TABLEN = {'GECCO': 69260, 'SWAN': 60000, 'Genesis': 3604, 'CalIt2': 2520, 'NYC': 13104, 'PUMP': 76901, 'CICIDS': 85115, 'Creditcard': 142403, 'ECG': 56104, 'DLR': 11565, 'SMAP': 135183, 'SWAT': 495000}


def load(root, ds):
    if ds in TABLEN:
        df = pd.read_csv(f'{root}/{ds}.csv')
        if not pd.api.types.is_numeric_dtype(df['date']): df['date'] = pd.to_datetime(df['date'])
        w = df.pivot(index='date', columns='cols', values='data').sort_index()
        y = w.pop('label').values.astype(float); n = TABLEN[ds]
        return np.nan_to_num(w.values[:n].astype(float)), np.nan_to_num(w.values[n:].astype(float)), y[n:]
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
    return tr.astype(float), te.astype(float), y


def split(tr, frac=0.8):
    n = int(len(tr) * frac); return tr[:n], tr[n:]


def origins(n_test, F):
    return T + F * np.arange((n_test - T) // F)


def seed_all(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def subsample(idx, max_windows, rng):
    return idx if len(idx) <= max_windows else np.sort(rng.choice(idx, max_windows, replace=False))


def out_path(out, ds, F, seed, tag):
    return os.path.join(out, f'afs_{ds}_F{F}_s{seed}{tag}.npz')


def save(out, ds, F, seed, tag, r, y, method, **extra):
    os.makedirs(out, exist_ok=True); fn = out_path(out, ds, F, seed, tag)
    np.savez_compressed(fn, r=np.asarray(r, np.float32), T=T, F=F, test_label=np.asarray(y).astype(np.int8), method=method, seed=seed, **extra)
    print('guardado', fn, flush=True); return fn


def hold(s, F):
    return np.repeat(np.asarray(s, np.float32)[:, None], F, axis=1)
