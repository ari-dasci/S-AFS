"""A candidate method against the published results of EVOLVE (six benchmarks, four horizons) and against our runs of
EVOLVE with its official configuration: means per dataset, wins per cell and Wilcoxon signed-rank test.
Usage: python analysis/win_table.py <repo root> <variant> [<variant> ...]
"""
import sys, os, glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon
root, cands = sys.argv[1], sys.argv[2:]
RA = os.path.join(root, 'results', 'afs'); DEV = ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis']
MET = {'VUS_ROC': 'VROC', 'VUS_PR': 'VPR', 'AFF_best': 'AFF'}
rows = []
for f in glob.glob(os.path.join(RA, 'eval_*_v6.csv')):
    e = pd.read_csv(f); rows += e[e.score.isin(['AFS', 'AFS_base'])].rename(columns={'score': 'variant'})[['ds', 'F', 'seed', 'variant'] + list(MET)].to_dict('records')
for f in glob.glob(os.path.join(RA, 'combo_r2', '*.csv')) + glob.glob(os.path.join(RA, 'v12_r2', '*.csv')):
    rows += pd.read_csv(f)[['ds', 'F', 'seed', 'variant'] + list(MET)].to_dict('records')
A = pd.DataFrame(rows); ALL = A.copy(); A = A[A.ds.isin(DEV)]
C = A.groupby(['variant', 'ds', 'F'])[list(MET)].mean()
P = pd.read_csv(os.path.join(root, 'results', 'stats', 'evolve_published_tableVI.csv')); P = P[P.method == 'EVOLVE']
pub = pd.DataFrame([dict(ds=d, F=int(r.F), **{m: r[f'{d}_{k}'] for m, k in MET.items()}) for _, r in P.iterrows() for d in DEV]).set_index(['ds', 'F'])
for v in cands:
    if v not in C.index.get_level_values(0): print(f'{v}: sin resultados'); continue
    X = C.loc[v]; cells = X.index.intersection(pub.index); n = A[A.variant == v].groupby('ds').size()
    print(f'\n=== {v}  (celdas {len(cells)}/24; ejecuciones por conjunto: {dict(n)})')
    for m in MET:
        d = (X.loc[cells, m] - pub.loc[cells, m]).values
        mx = X.loc[cells, m].groupby(level=0).mean(); mp = pub.loc[cells, m].groupby(level=0).mean()
        per = ' '.join(f'{ds}:{mx[ds]:.1f}/{mp[ds]:.1f}' for ds in DEV if ds in mx.index)
        p = wilcoxon(d).pvalue if len(d) > 5 and np.any(d != 0) else np.nan
        print(f'  {m:8s} media {mx.mean():6.2f} vs {mp.mean():6.2f}  victorias {int((d > 0).sum())}/{len(d)}  Wilcoxon p={p:.4f}   [{per}]')

EV = os.path.join(root, 'results', 'evolve_r2_runs.csv')
if os.path.exists(EV):
    E = pd.read_csv(EV); E = E[E.variant == 'official'].groupby(['ds', 'F'])[list(MET)].mean()
    B = ALL.copy(); B.loc[(B.variant == 'afs') & ~B.ds.isin(DEV), 'variant'] = 'AFS'
    C2 = B.groupby(['variant', 'ds', 'F'])[list(MET)].mean()
    for v in cands:
        if v not in C2.index.get_level_values(0): continue
        X = C2.loc[v]; cells = X.index.intersection(E.index); dss = sorted(set(c[0] for c in cells))
        print(f'\n=== {v} frente a EVOLVE nuestro (oficial, 3 semillas): {len(cells)} celdas, {len(dss)} conjuntos')
        for m in MET:
            d = (X.loc[cells, m] - E.loc[cells, m]).values
            mx = X.loc[cells, m].groupby(level=0).mean(); me = E.loc[cells, m].groupby(level=0).mean(); dd = (mx - me).values
            p = wilcoxon(d).pvalue if len(d) > 5 else np.nan; p2 = wilcoxon(dd).pvalue if len(dd) > 5 else np.nan
            print(f'  {m:8s} media {mx.mean():6.2f} vs {me.mean():6.2f}  celdas {int((d > 0).sum())}/{len(d)} p={p:.4f}  conjuntos {int((dd > 0).sum())}/{len(dd)} p={p2:.4f}')
