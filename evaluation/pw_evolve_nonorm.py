"""Point-wise AUC-ROC and AUC-PR of EVOLVE without per-window normalisation on its 180 runs (fifteen datasets, four
horizons, three seeds), from results/evolve_r2. Writes results/afs/r4_pw_evolve_nonorm.csv.
Usage: python -I evaluation/pw_evolve_nonorm.py <repo root>
"""
import sys, os, glob, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
root = sys.argv[1]; RR = os.path.join(root, 'results'); sys.path.insert(0, os.path.join(root, 'analysis')); from case_lib import labels
DEV = ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis']; ADD = ['CalIt2', 'NYC', 'ECG', 'PUMP', 'CICIDS', 'Creditcard', 'DLR', 'SMAP', 'SWAT']
IDX = {}
for d in ('evolve_r2',):
    for p in glob.glob(os.path.join(RR, d, '**', 'evolve_*_nonorm_F*_s*.npz'), recursive=True): IDX.setdefault(os.path.basename(p), p)
rows = []; miss = []
for ds in DEV + ADD:
    for F in (32, 64, 128, 192):
        for s in (2021, 2022, 2023):
            z = np.load(os.path.join(RR, 'afs', f'afs_{ds}_F{F}_s{s}_' + ('v6' if ds in DEV else 'v6v') + '.npz'))
            T = int(z['T']); y = labels(os.path.join(root, 'data'), ds, z).astype(float); no = z['r'].shape[0]; lo, hi = T, min(len(y), T + no * F)
            fe = IDX.get(f'evolve_{ds}_nonorm_F{F}_s{s}.npz')
            if not fe: miss.append((ds, F, s)); continue
            ze = np.load(fe)
            if int(ze['F']) != F: miss.append((ds, F, s, 'F')); continue
            v = ze['post_test'].astype(float).reshape(-1); v = np.nan_to_num(v, nan=float(np.nanmin(v))); Te = int(ze['T']); n = min(v.size, len(y) - Te); v = v[:n]
            e = np.full(len(y), v.min()); e[Te:Te + n] = v; a0, a1 = max(lo, Te), min(hi, Te + n); yy, ee = y[a0:a1], e[a0:a1]
            if 0 < yy.sum() < len(yy):
                rows.append(dict(ds=ds, F=F, seed=s, method='EVOLVE_nonorm', n_steps=int(a1 - a0), n_pos=int(yy.sum()), AUC_ROC=100 * roc_auc_score(yy, ee),
                                 AUC_PR=100 * average_precision_score(yy, ee), base_rate=100 * yy.mean(), file=os.path.basename(fe)))
D = pd.DataFrame(rows); D.to_csv(os.path.join(RR, 'afs', 'r4_pw_evolve_nonorm.csv'), index=False)
print('faltan', miss); print(D.groupby('ds').size().to_dict()); print(D.groupby('ds')[['AUC_ROC', 'AUC_PR']].mean().round(2).to_string())
