"""Summary of our runs of EVOLVE on the fifteen datasets: official configuration, without per-window normalisation
(nonorm) and the grid of configurations (hyperparameters of MSL or GECCO, with 10 epochs or those of the official
code). Writes results/evolve_r2_runs.csv.
Usage: python analysis/evolve_r2_summary.py <repo root> [out.csv]
"""
import sys, os, glob, json, re, numpy as np, pandas as pd
root = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, 'results', 'evolve_r2_runs.csv')
DS = ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis', 'CalIt2', 'NYC', 'ECG', 'PUMP', 'CICIDS', 'Creditcard', 'DLR', 'SMAP', 'SWAT']; MET = ['VUS_ROC', 'VUS_PR', 'AFF_best']
rows = []
for d in ('evolve_all', 'evolve_hold_all', 'evolve_r2'):
    for f in glob.glob(os.path.join(root, 'results', d, '*.json')):
        m = re.match(r'evolve_([A-Za-z0-9]+)_(.+?)(?:_F(\d+))?_s(\d+)\.json$', os.path.basename(f))
        if not m: continue
        e = json.load(open(f)); o = e['official']; aff = [v for v in o['AFF_F1'].values() if v is not None]
        F = int(m.group(3)) if m.group(3) else int(e.get('hp', {}).get('pre_len', 128))
        rows.append(dict(ds=m.group(1), variant=m.group(2), F=F, seed=int(m.group(4)), src=d, VUS_ROC=100 * o['VUS_ROC'],
                         VUS_PR=100 * o['VUS_PR'], AFF_best=100 * max(aff) if aff else np.nan, val_mse=e.get('val_mse_best', np.nan)))
A = pd.DataFrame(rows); A = A[A.ds.isin(DS)]; A.to_csv(out, index=False)
print('ejecuciones (variante x conjunto):\n', A.groupby(['variant', 'ds']).size().unstack(fill_value=0)[[d for d in DS if d in A.ds.unique()]].to_string())
g = A[A.variant.str.startswith('cfg') & A.val_mse.notna()]
sel = g.loc[g.groupby(['ds', 'F']).val_mse.idxmin()][['ds', 'F', 'variant']].rename(columns={'variant': 'E2'})
print('\nconfiguración elegida por E2 (menor MSE de validación):\n', sel.pivot(index='ds', columns='F', values='E2').reindex(DS).to_string())
S = {}
S['oficial (3 sem.)'] = A[A.variant == 'official'].groupby(['ds', 'F'])[MET].mean()
S['oficial s2021'] = A[(A.variant == 'official') & (A.seed == 2021)].groupby(['ds', 'F'])[MET].mean()
S['E1 nonorm s2021'] = A[(A.variant == 'nonorm') & (A.seed == 2021)].groupby(['ds', 'F'])[MET].mean()
S['E2 elegida s2021'] = A.merge(sel, on=['ds', 'F']).query('variant == E2 and seed == 2021').groupby(['ds', 'F'])[MET].mean()
S['oráculo rejilla s2021'] = g[g.seed == 2021].groupby(['ds', 'F'])[MET].max()
pd.set_option('display.width', 250)
for m in MET:
    T = pd.DataFrame({k: v[m].groupby(level=0).mean() for k, v in S.items()}).T.reindex(columns=DS)
    T['media'] = T.mean(axis=1); print(f'\n{m} (media de horizontes)\n', T.round(2).to_string())
cov = {k: v.groupby(level=0).size().reindex(DS).fillna(0).astype(int).to_dict() for k, v in S.items()}
print('\nhorizontes cubiertos por conjunto:', cov)
