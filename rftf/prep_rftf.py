"""Prepares the accelerator case study from the SNS RF Test Facility data (Radaideh et al., Data in Brief 2023; Mendeley
Data 9zxrt6pf2k, CC BY 4.0): each pulse is reduced to L samples per channel by block averaging, and the pulses are
concatenated into a multichannel pulse-stream series.
Usage: python -I rftf/prep_rftf.py <raw RFTF dir> <out data root> [L, 32 by default] [name, RFTF by default]
"""
import sys, os, json, numpy as np, pandas as pd
raw, out = sys.argv[1], sys.argv[2]; L = int(sys.argv[3]) if len(sys.argv) > 3 else 32; NAME = sys.argv[4] if len(sys.argv) > 4 else 'RFTF'
od = os.path.join(out, NAME); os.makedirs(od, exist_ok=True)
FEAT = ['A+IGBT-I', 'A+*IGBT-I', 'B+IGBT-I', 'B+*IGBT-I', 'C+IGBT-I', 'C+*IGBT-I', 'MOD-I', 'A-FLUX', 'B-FLUX', 'C-FLUX', 'MOD-V', 'CB-V']


def reduce(X):
    n, S, C = X.shape; B = S // L; out = np.empty((n, L, C), np.float32)
    for i in range(0, n, 250):
        out[i:i + 250] = np.asarray(X[i:i + 250, :L * B, :], dtype=np.float64).reshape(-1, L, B, C).mean(2)
    return out


Xn = np.load(os.path.join(raw, 'train', 'normal.npy'), mmap_mode='r'); print('normal', Xn.shape, Xn.dtype, flush=True)
Rn = reduce(Xn)
summ = Rn.mean(1); summ = (summ - summ.mean(0)) / (summ.std(0) + 1e-12)
lag1 = float(np.mean([np.corrcoef(summ[:-1, c], summ[1:, c])[0, 1] for c in range(summ.shape[1])]))
rng = np.random.default_rng(0); pr = rng.permutation(len(summ))
rnd = float(np.mean([np.corrcoef(summ[pr[:-1], c], summ[pr[1:], c])[0, 1] for c in range(summ.shape[1])]))
print('corr. media de resumen entre pulsos consecutivos', round(lag1, 3), 'al azar', round(rnd, 3), flush=True)

lab = pd.read_csv(os.path.join(raw, 'test', 'tests_labels.csv'))
te, yl, bounds, info = [], [], [0], []
for k in range(1, 22):
    X = np.load(os.path.join(raw, 'test', f'test{k}.npy'), mmap_mode='r'); y = lab[f'test{k}'].dropna().values
    assert len(y) == X.shape[0], (k, X.shape, len(y))
    a = (y == 0).astype(np.float32)
    te.append(reduce(X).reshape(-1, X.shape[2])); yl.append(np.repeat(a, L)); bounds.append(bounds[-1] + X.shape[0] * L)
    on = int(np.argmax(a)) if a.any() else -1
    info.append(dict(test=k, pulses=int(X.shape[0]), normal=int((a == 0).sum()), precursor=int(a.sum()), onset_pulse=on,
                     onset_s=float(lab['time(s)'].values[on]) if on >= 0 else None, normal_only_before_onset=bool(a[:on].sum() == 0 and a[on:].min() == 1)))
    print(info[-1], flush=True)
tr = Rn.reshape(-1, Rn.shape[2]); te = np.concatenate(te); yl = np.concatenate(yl)
np.save(os.path.join(od, f'{NAME}_train.npy'), tr.astype(np.float64)); np.save(os.path.join(od, f'{NAME}_test.npy'), te.astype(np.float64))
np.save(os.path.join(od, f'{NAME}_test_label.npy'), yl.astype(np.float64))
meta = dict(source='SNS RFTF HVCM, Mendeley 9zxrt6pf2k (Radaideh et al., Data in Brief 2023)', L=L, samples_per_block=int(Xn.shape[1] // L),
            raw_samples=int(Xn.shape[1]), channels=FEAT[:Xn.shape[2]], train_pulses=int(Xn.shape[0]), train_len=int(len(tr)),
            test_len=int(len(te)), test_anomaly_rate=float(yl.mean()), bounds=bounds, tests=info, pulse_period_s=float(np.median(np.diff(lab['time(s)'].values))),
            train_consecutive_corr=lag1, train_random_corr=rnd)
json.dump(meta, open(os.path.join(od, f'{NAME}_meta.json'), 'w'), indent=1)
print('train', tr.shape, 'test', te.shape, 'tasa', round(float(yl.mean()), 4), flush=True)
