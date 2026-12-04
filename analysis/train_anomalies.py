"""Percentage of anomalous steps of the training and test parts of the datasets in the TAB format, with the same loader
and split as AFS (afs/afs_v6t.py). No method uses the training labels; MSL, PSM and SMD are distributed without them.
Writes results/stats/train_anomalies.csv.
Usage: python -I analysis/train_anomalies.py <repo root>
"""
import sys, os, numpy as np, pandas as pd

root = sys.argv[1]; data = os.path.join(root, 'data')
TABLEN = {'GECCO': 69260, 'SWAN': 60000, 'Genesis': 3604, 'CalIt2': 2520, 'NYC': 13104, 'PUMP': 76901, 'CICIDS': 85115,
          'Creditcard': 142403, 'ECG': 56104, 'DLR': 11565, 'SMAP': 135183, 'SWAT': 495000}
rows = []
for ds, n in TABLEN.items():
    parts = [ch[ch['cols'] == 'label'][['date', 'data']]
             for ch in pd.read_csv(os.path.join(data, f'{ds}.csv'), usecols=['date', 'data', 'cols'], chunksize=2000000)]
    L = pd.concat(parts)
    if not pd.api.types.is_numeric_dtype(L['date']): L['date'] = pd.to_datetime(L['date'])
    y = L.set_index('date').sort_index()['data'].values.astype(float) > 0; tr, te = y[:n], y[n:]
    ev = int((np.diff(np.concatenate([[0], tr.astype(int)])) == 1).sum())
    rows.append(dict(ds=ds, n_train=n, train_anom=int(tr.sum()), train_anom_pct=round(100 * tr.mean(), 2), train_events=ev,
                     n_test=len(te), test_anom_pct=round(100 * te.mean(), 2)))
    print(rows[-1], flush=True)
od = os.path.join(root, 'results', 'stats'); os.makedirs(od, exist_ok=True)
pd.DataFrame(rows).to_csv(os.path.join(od, 'train_anomalies.csv'), index=False)
