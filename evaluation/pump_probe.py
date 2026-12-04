"""Diagnostic of SS-AFS on PUMP: AUC per (origin, step) cell of the injection-mask head for each kind of injection,
against AFS (v6).
Usage: python -I evaluation/pump_probe.py <repo root> <dataset> <comma-separated tags>
"""
import sys, os, numpy as np
root, ds, tags = sys.argv[1], sys.argv[2], sys.argv[3].split(','); sys.path.insert(0, os.path.join(root, 'analysis'))
from sklearn.metrics import roc_auc_score
from case_lib import labels
for F in (32, 128):
    z6 = np.load(os.path.join(root, 'results', 'afs', f'afs_{ds}_F{F}_s2021_v6v.npz')); T = int(z6['T']); y = labels(os.path.join(root, 'data'), ds, z6).astype(float)
    yy = y[T:T + z6['r'].size]; print(f'{ds} F{F}  AFS (v6) {100 * roc_auc_score(yy, z6["r"].ravel()):.1f}', flush=True)
    for t in tags:
        fn = os.path.join(root, 'results', 'afs', f'afs_{ds}_F{F}_s2021_{t}.npz')
        if not os.path.exists(fn): print(f'  {t}: falta'); continue
        z = np.load(fn); m = z['r_mask'].ravel()
        print(f'  {t:10s} r_mask {100 * roc_auc_score(yy, m):5.1f}   v6+r_mask {100 * roc_auc_score(yy, z["r"].ravel() + m):5.1f}   BCE {float(z["mask_bce"]):.3f} / base {float(z["mask_ref"]):.3f}', flush=True)
