"""Point-wise AUC-ROC of the case events split into onset (anomalous steps of the horizon that contains the start of their
event) and persistence (later anomalous steps), F = 64, seed 2021.
Usage: python -I analysis/case_decomp.py <data root> <results root> <out.csv>
"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from case_lib import scores, F
DR, RR, OUT = sys.argv[1:4]
rows = []
for ds in ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis']:
    y, T, raw, rk = scores(RR, DR, ds); m = ~np.isnan(raw['r'])
    part = np.zeros(y.size, int)
    idx = np.where(m)[0]; i0, i1 = idx[0], idx[-1] + 1
    d = np.diff(np.r_[0, y[i0:i1], 0]); st, en = np.where(d == 1)[0] + i0, np.where(d == -1)[0] + i0
    for a, b in zip(st, en):
        oa = T + ((a - T) // F) * F; part[a:min(b, oa + F)] = 1; part[min(b, oa + F):b] = 2
    part[~m] = -1
    r = dict(ds=ds, n_events=len(st), share_onset=(part == 1).sum() / (part > 0).sum())
    for k in ('r', 'evolve', 'r_pers', 'r_rec', 'r_pca', 'r_unc'):
        s = raw[k]; nor = np.sort(s[part == 0])
        def auc(p):
            v = s[part == p]; lo = np.searchsorted(nor, v, 'left'); hi = np.searchsorted(nor, v, 'right')
            return 100 * float(((lo + hi) / 2 / nor.size).mean())
        r[f'{k}_all'] = 100 * float(np.mean([((np.searchsorted(nor, v, 'left') + np.searchsorted(nor, v, 'right')) / 2 / nor.size) for v in [s[part > 0]]][0]))
        r[f'{k}_on'], r[f'{k}_pe'] = auc(1), auc(2)
    rows.append(r)
df = pd.DataFrame(rows); df.to_csv(OUT, index=False)
pd.set_option('display.width', 250); print(df.round(1).to_string())
