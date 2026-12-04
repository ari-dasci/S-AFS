"""Comparison of AFS v6, AFS v7 and our runs of EVOLVE on six additional datasets.
"""
import os, pandas as pd, glob, json, re, numpy as np
from scipy.stats import wilcoxon
MET = ['VUS_ROC', 'VUS_PR', 'AFF_best']; DS = ['CalIt2', 'NYC', 'ECG', 'PUMP', 'CICIDS', 'Creditcard']
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = os.path.join(ROOT, 'results', 'hold')
A = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(H, 'afs_*.csv'))])
A['metodo'] = A.regla.map({'suma_z': 'AFS_v6', 'fisher': 'AFS_v7'})
ev = []
for f in glob.glob(os.path.join(H, 'evolve_*.json')):
    e = json.load(open(f)); o = e['official']; F = int(re.search(r'_F(\d+)_', f).group(1))
    ev.append(dict(ds=e['ds'], F=F, seed=e['seed'], metodo='EVOLVE_repr', VUS_ROC=100 * o['VUS_ROC'], VUS_PR=100 * o['VUS_PR'],
                   AFF_best=100 * max(v for v in o['AFF_F1'].values() if v is not None)))
R = pd.concat([A[['ds', 'F', 'seed', 'metodo'] + MET], pd.DataFrame(ev)])
print('ejecuciones:\n', R.groupby(['ds', 'metodo']).size().unstack().to_string())
key = ['ds', 'F', 'seed']; full = R.groupby(key).metodo.nunique(); full = full[full == 3].index
R = R.set_index(key).loc[full].reset_index()
pd.set_option('display.width', 250)
for m in MET:
    P = R.groupby(['metodo', 'ds'])[m].mean().unstack()[DS]; P['media'] = P.mean(1); print(f'\n{m}\n', P.round(2).to_string())
C = R.groupby(['metodo', 'ds', 'F'])[MET].mean()
for v in ['AFS_v6', 'AFS_v7']:
    for m in MET:
        d = C.loc[v][m] - C.loc['EVOLVE_repr'][m]; d = d.dropna()
        print(f'{v} vs EVOLVE {m}: gana {int((d > 0).sum())}/{len(d)} celdas, mediana {d.median():+.2f}, p={wilcoxon(d).pvalue:.4f}')
R.to_csv(os.path.join(H, 'HOLD_por_ejecucion.csv'), index=False)
