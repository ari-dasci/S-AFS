"""Aggregates results/afs/ramp_r3 (one CSV per run) into the rows of the ramp controls of the ablation and a sign table.
"""
import sys, glob, pandas as pd, numpy as np
pd.set_option('display.width', 250)
A = pd.concat([pd.read_csv(f) for f in glob.glob(sys.argv[1] + '/ramp_*.csv')], ignore_index=True)
DEV = ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis']; ADD = ['CalIt2', 'NYC', 'ECG', 'PUMP', 'CICIDS', 'Creditcard', 'DLR', 'SMAP', 'SWAT']
runs = A[A.variant == 'afs'].groupby('ds').size(); print('ejecuciones por conjunto:', runs.to_dict())
V = ['afs', 'afs_deramp', 'unc', 'unc_deramp', 'ramp']
for m in ['VUS_ROC', 'VUS_PR', 'AFF_best']:
    P = A[A.variant.isin(V)].groupby(['ds', 'variant'])[m].mean().unstack()[V]
    print(f'\n== {m}\n', P.round(1).to_string())
    print(pd.DataFrame({g: P.loc[[d for d in l if d in P.index]].mean() for g, l in [('Bench', DEV), ('Add', ADD), ('All', DEV + ADD)]}).round(1).to_string())
B = ['fcm', 'igcl', 'tap', 'pad', 'redf', 'evolve', 'timesnet', 'patchtst', 'dlinear', 'itransformer']
for m in ['VUS_ROC', 'VUS_PR']:
    P = A.groupby(['ds', 'variant'])[m].mean().unstack()
    D = pd.DataFrame({k: P['b_' + k] - P['neg_' + k] for k in B if 'b_' + k in P}).dropna(how='all')
    print(f'\n== signo {m}: puntuación menos su opuesta (negativo = invertida)\n', D.round(1).to_string())
    print('conjuntos invertidos (dif < 0):', (D < 0).sum().to_dict(), ' de', D.notna().sum().to_dict())
    print('media b:', P[['b_' + k for k in B if 'b_' + k in P]].loc[D.index].mean().round(1).to_dict())
    print('media neg:', P[['neg_' + k for k in B if 'neg_' + k in P]].loc[D.index].mean().round(1).to_dict())
    print('métodos invertidos por conjunto:', (D < 0).sum(1).to_dict())
