"""TSAD models of the TSLib library included in TAB and EVOLVE (TimesNet, PatchTST, DLinear, iTransformer) as held-score
baselines: each model is trained with the detection adapter of TAB and, at each origin, the score of the history window
is held over the horizon. One run gives the four horizons.
Usage: python baselines/tslib_hold_driver.py --repo ext/evolve_git --data data --ds MSL --model TimesNet --seed 2021 --out results/afs
"""
import argparse, os, sys, json, time, numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--repo', required=True); ap.add_argument('--data', required=True); ap.add_argument('--ds', required=True)
ap.add_argument('--model', required=True, choices=['TimesNet', 'PatchTST', 'DLinear', 'iTransformer'])
ap.add_argument('--seed', type=int, default=2021); ap.add_argument('--out', required=True)
ap.add_argument('--epochs', type=int, default=10); ap.add_argument('--max_windows', type=int, default=60000)
a = ap.parse_args()
T, HL, FS = 96, 16, (32, 64, 128, 192)
tag = '_' + a.model.lower()
outs = {F: os.path.join(a.out, f'afs_{a.ds}_F{F}_s{a.seed}{tag}.npz') for F in FS}
if all(os.path.exists(p) for p in outs.values()): print('ya existe'); sys.exit(0)
VS = {'MSL': 46653, 'PSM': 105984, 'SMD': 566724}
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


t0 = time.time()
tr, te, y = load(a.data, a.ds); C = tr.shape[1]
sys.path.insert(0, os.path.abspath(a.repo))
for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
    if _n not in np.__dict__: setattr(np, _n, _v)
import torch, random
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
import ts_benchmark.baselines.time_series_library as TL
from ts_benchmark.baselines.time_series_library.adapters_for_transformers import transformer_adapter
import ts_benchmark.baselines.time_series_library.adapters_for_transformers as AD
_prov = AD.anomaly_detection_data_provider
def _provider(data, batch_size, win_size, step, mode):
    dl = _prov(data, batch_size=batch_size, win_size=win_size, step=step, mode=mode)
    if mode == 'train' and len(dl.dataset) > a.max_windows:
        idx = torch.randperm(len(dl.dataset), generator=torch.Generator().manual_seed(a.seed))[:a.max_windows]
        dl = torch.utils.data.DataLoader(torch.utils.data.Subset(dl.dataset, idx.tolist()), batch_size=batch_size, shuffle=True, drop_last=False)
    return dl
AD.anomaly_detection_data_provider = _provider
cls = getattr(TL, a.model)
fac = transformer_adapter(cls)['model_factory']
model = fac(seq_len=T, horizon=0 if a.model == 'TimesNet' else T, norm=True, num_epochs=a.epochs, batch_size=16,
            d_model=64 if a.model == 'TimesNet' else 128, d_ff=64 if a.model == 'TimesNet' else 256)
cols = [f'c{i}' for i in range(C)]
dtr = pd.DataFrame(tr, columns=cols); dte = pd.DataFrame(te, columns=cols)
model.detect_fit(dtr, dte)
t1 = time.time()
net = model.model; net.load_state_dict(model.early_stopping.check_point); net.eval(); dev = model.device
Z = model.scaler.transform(te).astype(np.float32)
w = 0.5 ** (np.arange(T)[::-1] / HL); w = w / w.sum()


@torch.no_grad()
def window_scores(ends):
    out = []
    for i0 in range(0, len(ends), 256):
        xb = torch.tensor(np.stack([Z[o - T + 1:o + 1] for o in ends[i0:i0 + 256]]), device=dev)
        rec = net(xb, None, None, None)[:, -T:, :]
        err = ((xb - rec) ** 2).mean(-1).cpu().numpy()
        out.append(err @ w)
    return np.concatenate(out)


os.makedirs(a.out, exist_ok=True)
for F in FS:
    no = (len(te) - T) // F; O = T + F * np.arange(no)
    s = window_scores(O - 1)
    r = np.repeat(s[:, None], F, axis=1).astype(np.float32)
    np.savez_compressed(outs[F], r=r, T=T, F=F, test_label=y.astype(np.int8), method=a.model + ' (detectar y mantener)', seed=a.seed, fit_seconds=t1 - t0)
print(f'{a.ds} {a.model} s{a.seed}: entrenamiento {t1 - t0:.0f} s, total {time.time() - t0:.0f} s', flush=True)
