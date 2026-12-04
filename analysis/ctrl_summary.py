"""Summary of the controls of evaluation/ctrl_val.py and evaluation/ext_held.py: means per dataset over horizons and seeds
and exact two-sided Wilcoxon tests.
Usage: python analysis/ctrl_summary.py <ctrl_r2 dir> <ext_held dir> <runs_all.csv> <dir with eval_*_v6.csv> <out.csv>
"""
import sys, glob, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon
cdir, edir, runs, evdir, out = sys.argv[1:6]
DEV = ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis']; HO = ['CalIt2', 'NYC', 'ECG', 'PUMP', 'CICIDS', 'Creditcard']
C = pd.concat([pd.read_csv(f) for f in glob.glob(f'{cdir}/*.csv')], ignore_index=True)
E = pd.concat([pd.read_csv(f) for f in glob.glob(f'{edir}/*.csv')], ignore_index=True)
R = pd.read_csv(runs)
V = pd.concat([pd.read_csv(f) for f in glob.glob(f'{evdir}/eval_*_v6.csv')], ignore_index=True)
rows = []
for _, r in R[R.metodo.isin(['AFS', 'EVOLVE', 'AFS_base', 'AFS_pers'])].iterrows():
    rows.append(dict(ds=r.ds, F=r.F, seed=r.seed, variant={'AFS': 'AFS', 'EVOLVE': 'EVOLVE', 'AFS_base': 'base', 'AFS_pers': 'pers'}[r.metodo], VUS_ROC=r.VUS_ROC, VUS_PR=r.VUS_PR))
m = {'estado_suma_ewm16': 'held', 'estado_pca_ewm16': 'held_pca', 'estado_rec_ewm16': 'held_rec'}
for _, r in V[V.score.isin(list(m))].iterrows():
    rows.append(dict(ds=r.ds, F=r.F, seed=r.seed, variant=m[r.score], VUS_ROC=r.VUS_ROC, VUS_PR=r.VUS_PR))
A = pd.DataFrame(rows)
C2 = C[~((C.ds.isin(HO)) & C.variant.isin(['base', 'pers']))]
A = pd.concat([A, C2[['ds', 'F', 'seed', 'variant', 'VUS_ROC', 'VUS_PR']]], ignore_index=True)
A = A.drop_duplicates(['ds', 'F', 'seed', 'variant'], keep='first')
E['variant'] = 'ext_' + E.detector
A = pd.concat([A, E[['ds', 'F', 'seed', 'variant', 'VUS_ROC', 'VUS_PR']]], ignore_index=True)
if 'AFF_best' in E: pass
n = A.groupby(['ds', 'variant']).size().unstack()
M = {k: A.groupby(['ds', 'variant'])[k].mean().unstack() for k in ('VUS_ROC', 'VUS_PR')}
order = ['AFS', 'base', 'ubar', 'uperm', 'udet', 'w05', 'w2', 'tau', 'held', 'held_ubar', 'held_u', 'held_noise', 'held_pca', 'held_rec', 'pers',
         'ext_pca', 'ext_iforest', 'ext_var', 'EVOLVE']
for k in M:
    T = M[k].reindex(index=DEV + HO, columns=[c for c in order if c in M[k].columns])
    T.loc['mean benchmarks'] = T.loc[DEV].mean(); T.loc['mean additional'] = T.loc[HO].mean(); T.loc['mean 12'] = T.loc[DEV + HO].mean()
    print(f'\n===== {k} (media por conjunto)'); print(T.round(1).to_string())
    T.round(3).to_csv(out.replace('.csv', f'_{k}.csv'))
print('\nrecuento de ejecuciones por celda (min, max):', int(n.min().min()), int(n.max().max()))
print('\n===== contrastes (12 conjuntos; Wilcoxon exacto bilateral; d = media de diferencias)')
pairs = [('AFS', 'held'), ('AFS', 'held_noise'), ('AFS', 'ubar'), ('AFS', 'uperm'), ('AFS', 'udet'), ('AFS', 'base'), ('udet', 'base'),
         ('held_ubar', 'held'), ('held_u', 'held_ubar'), ('held_noise', 'held'), ('held_u', 'held'), ('AFS', 'held_ubar'),
         ('held', 'ext_pca'), ('held', 'ext_iforest'), ('AFS', 'ext_iforest'), ('held', 'pers')]
res = []
for k in M:
    for a, b in pairs:
        if a not in M[k] or b not in M[k]: continue
        for grp, dss in (('12', DEV + HO), ('bench', DEV), ('add', HO)):
            d = (M[k].loc[dss, a] - M[k].loc[dss, b]).dropna()
            p = wilcoxon(d, method='exact').pvalue if len(d) >= 5 and (d != 0).any() else np.nan
            res.append(dict(metric=k, a=a, b=b, group=grp, n=len(d), mean_diff=round(d.mean(), 2), wins=int((d > 0).sum()), p=round(p, 4) if p == p else p))
res = pd.DataFrame(res); print(res.to_string(index=False)); res.to_csv(out.replace('.csv', '_tests.csv'), index=False)
