"""Selection criterion of the third state stream (AFS v12) on the development datasets (MSL, PSM and SMD): strict wins of
each candidate over AFS (v6) in the dataset x metric cells.
Usage: python analysis/dev_criterion.py <repo root>
"""
import sys, os, glob, pandas as pd
root = sys.argv[1]; RA = os.path.join(root, 'results', 'afs'); DEV = ['MSL', 'PSM', 'SMD']; MET = ['VUS_ROC', 'VUS_PR', 'AFF_best']
CAND = {'a': 'v12_var', 'b': 'afs+var', 'c': 'v12var+var'}
rows = []
for f in glob.glob(os.path.join(RA, 'eval_*_v6.csv')):
    e = pd.read_csv(f); rows += e[e.ds.isin(DEV) & (e.score == 'AFS')].rename(columns={'score': 'variant'})[['ds', 'F', 'seed', 'variant'] + MET].to_dict('records')
for f in glob.glob(os.path.join(RA, 'combo_r2', '*.csv')) + glob.glob(os.path.join(RA, 'v12_r2', '*.csv')):
    e = pd.read_csv(f); rows += e[e.ds.isin(DEV) & e.variant.isin(CAND.values())][['ds', 'F', 'seed', 'variant'] + MET].to_dict('records')
A = pd.DataFrame(rows); n = A.groupby(['variant', 'ds']).size().unstack(); print(n.to_string())
M = A.groupby(['variant', 'ds'])[MET].mean()
res = []
for k, v in CAND.items():
    d = M.loc[v] - M.loc['AFS']; w = int((d.values > 0).sum())
    print(f'\n({k}) {v}: victorias {w}/9; AFF medio {M.loc[v].AFF_best.mean():.3f}\n', d.round(3).to_string())
    res.append((w, M.loc[v].AFF_best.mean(), k, v))
best = max(res); print(f'\nelegido: ({best[2]}) {best[3]}  [{best[0]}/9, AFF medio {best[1]:.3f}]')
