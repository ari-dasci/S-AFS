"""Same as tab_protocol.py with the selection rule on VUS-ROC and VUS-PR, without the affiliation F1 (the version in the
paper). Writes results/afs/tab_protocol_{afs,evolve}_sel.csv and paper_afs/tables/tab_selection.tex.
Usage: python analysis/tab_protocol_r4.py <repo root>
"""
import sys, os, glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon
root = sys.argv[1]; RA = os.path.join(root, 'results', 'afs'); MET = ['VUS_ROC', 'VUS_PR']
DEV = ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis']; ADD = ['CalIt2', 'NYC', 'ECG', 'PUMP', 'CICIDS', 'Creditcard']
NEW = ['DLR', 'SMAP', 'SWAT']
ALLD = DEV + ADD + NEW
GA = ['AFS', 'AFS_sin_u', 'afs+var', 'v12_var', 'v12var+var']; GE = ['official', 'nonorm', 'cfgM_e10', 'cfgG_e10', 'cfgM_eoff', 'cfgG_eoff']
rows = []
for f in glob.glob(os.path.join(RA, 'eval_*_v6.csv')):
    e = pd.read_csv(f); e = e[e.score.isin(['AFS', 'AFS_base'])].replace({'score': {'AFS_base': 'AFS_sin_u'}})
    rows += e.rename(columns={'score': 'variant'})[['ds', 'F', 'seed', 'variant'] + MET].to_dict('records')
for f in glob.glob(os.path.join(RA, 'combo_r2', '*.csv')) + glob.glob(os.path.join(RA, 'v12_r2', '*.csv')):
    e = pd.read_csv(f); e = e.replace({'variant': {'afs': 'AFS', 'afs_sin_u': 'AFS_sin_u'}})
    e = e[e.variant.isin(GA) & ~((e.variant.isin(['AFS', 'AFS_sin_u'])) & e.ds.isin(DEV))]
    rows += e[['ds', 'F', 'seed', 'variant'] + MET].to_dict('records')
A = pd.DataFrame(rows).drop_duplicates(['ds', 'F', 'seed', 'variant']); A = A[A.ds.isin(ALLD)]
E = pd.read_csv(os.path.join(root, 'results', 'evolve_r2_runs.csv')); E = E[E.ds.isin(ALLD)]
print('ejecuciones de AFS por variante y conjunto:\n', A.groupby(['variant', 'ds']).size().unstack(fill_value=0)[ALLD].to_string())

def select(M, grid):
    M = M[M.variant.isin(grid)].copy(); g = M.groupby(['ds', 'F'])
    M['rk'] = sum(g[m].rank(ascending=False) for m in MET) / len(MET)
    M = M.sort_values(['ds', 'F', 'rk', 'VUS_PR'], ascending=[True, True, True, False])
    return M.groupby(['ds', 'F']).head(1).set_index(['ds', 'F'])

MA = A.groupby(['ds', 'F', 'variant'])[MET].mean().reset_index()
SA = select(MA, GA)
SE = select(E[E.seed == 2021].groupby(['ds', 'F', 'variant'])[MET].mean().reset_index(), GE)
OE = E[E.variant == 'official'].groupby(['ds', 'F'])[MET].mean()
FA = MA[MA.variant == 'AFS'].set_index(['ds', 'F'])[MET]
M21 = A[A.seed == 2021].groupby(['ds', 'F', 'variant'])[MET].mean().reset_index(); S21 = select(M21, GA)
M23 = A[A.seed != 2021].groupby(['ds', 'F', 'variant'])[MET].mean()
R23 = pd.DataFrame([M23.loc[(d, F, v)] for (d, F), v in S21.variant.items() if (d, F, v) in M23.index],
                   index=pd.MultiIndex.from_tuples([(d, F) for (d, F), v in S21.variant.items() if (d, F, v) in M23.index], names=['ds', 'F']))
print('\nconfiguración elegida por AFS (veces):', SA.variant.value_counts().to_dict())
print('configuración elegida por EVOLVE (veces):', SE.variant.value_counts().to_dict())
print('elegida por AFS con la semilla 2021 (veces):', S21.variant.value_counts().to_dict())
P = pd.read_csv(os.path.join(root, 'results', 'stats', 'evolve_published_tableVI.csv')); P = P[P.method == 'EVOLVE']
K = {'VUS_ROC': 'VROC', 'VUS_PR': 'VPR', 'AFF_best': 'AFF'}
PUB = pd.DataFrame([dict(ds=d, F=int(r.F), **{m: r[f'{d}_{K[m]}'] for m in MET}) for _, r in P.iterrows() for d in DEV]).set_index(['ds', 'F'])

RES = {}
def compare(X, Y, nx, ny):
    cells = X.index.intersection(Y.index); print(f'\n--- {nx} frente a {ny}: {len(cells)} celdas'); RES[nx, ny] = {}
    for m in MET:
        d = (X.loc[cells, m] - Y.loc[cells, m]).values
        mx = X.loc[cells, m].groupby(level=0).mean(); my = Y.loc[cells, m].groupby(level=0).mean(); dd = (mx - my).values
        p = wilcoxon(d, method='exact').pvalue if len(d) > 5 and np.any(d) else np.nan; p2 = wilcoxon(dd, method='exact').pvalue if len(dd) > 5 and np.any(dd) else np.nan
        per = ' '.join(f'{k}:{mx[k]:.1f}/{my[k]:.1f}' for k in ALLD if k in mx.index)
        print(f'  {m:8s} {mx.mean():6.2f} vs {my.mean():6.2f} | celdas {int((d > 0).sum())}/{len(d)} p={p:.4f} | conjuntos {int((dd > 0).sum())}/{len(dd)} p={p2:.4f}\n      [{per}]')
        RES[nx, ny][m] = dict(x=mx.mean(), y=my.mean(), cw=int((d > 0).sum()), cn=len(d), cp=p, dw=int((dd > 0).sum()), dn=len(dd), dp=p2)

def report(S, R, seeds):
    rows = []
    for (d, F), v in S.variant.items():
        X = R[(R.ds == d) & (R.F == F) & (R.variant == v) & R.seed.isin(seeds)]
        if len(X) == len(seeds): rows.append(dict(ds=d, F=F, **X[MET].mean().to_dict()))
    return pd.DataFrame(rows).set_index(['ds', 'F']) if rows else None
AR = A.copy()
SE21 = SE
for nm, seeds in [('3 semillas', [2021, 2022, 2023]), ('2022-23', [2022, 2023])]:
    XA, XE = report(S21, AR, seeds), report(SE21, E, seeds)
    if XA is not None and XE is not None:
        compare(XA[MET], XE[MET], f'AFS (elige con 2021, informa {nm})', f'EVOLVE nuestro (elige con 2021, informa {nm}; {len(XE)} celdas completas)')

compare(SA[MET], PUB, 'AFS (protocolo TAB)', 'EVOLVE publicado')
compare(R23[MET], PUB, 'AFS (elige con 2021, informa 2022-23)', 'EVOLVE publicado')
compare(SA[MET], SE[MET], 'AFS (protocolo TAB)', 'EVOLVE nuestro (protocolo TAB, s2021)')
compare(FA, PUB, 'AFS v6 (configuración fija)', 'EVOLVE publicado')
compare(FA, OE, 'AFS v6 (configuración fija)', 'EVOLVE nuestro oficial (3 semillas)')
SA.to_csv(os.path.join(root, 'results', 'afs', 'tab_protocol_afs_sel_r4.csv')); SE.to_csv(os.path.join(root, 'results', 'afs', 'tab_protocol_evolve_sel_r4.csv'))

def fmtp(p): return '$<10^{-4}$' if p < 1e-4 else ('$<10^{-3}$' if p < 1e-3 else (f'{p:.3f}' if p < 0.1 else f'{p:.2f}'))
MN = {'VUS_ROC': 'VUS-ROC', 'VUS_PR': 'VUS-PR', 'AFF_best': 'AFF-F1'}; nd = len(ALLD)
NUM = {6: 'six', 12: 'twelve', 13: 'thirteen', 14: 'fourteen', 15: 'fifteen'}
L = ['\\begin{tabular}{lcccccc}', '\\toprule', 'Metric & \\afs & EVOLVE & Cells won & $p$ & Datasets won & $p$ \\\\', '\\midrule']
blocks = [(f'EVOLVE$^{{\\dagger}}$, six benchmarks', ('AFS (protocolo TAB)', 'EVOLVE publicado')),
          (f'EVOLVE$^{{\\dagger}}$, robustness check', ('AFS (elige con 2021, informa 2022-23)', 'EVOLVE publicado'))]
for k in RES:
    if k[0].startswith('AFS (elige con 2021, informa 3 semillas)'): blocks.append((f'EVOLVE (ours), {NUM.get(nd, nd)} datasets', k))
for k in RES:
    if k[0].startswith('AFS (elige con 2021, informa 2022-23)') and k[1].startswith('EVOLVE nuestro'): blocks.append(('EVOLVE (ours), robustness check', k))
for title, k in blocks:
    L.append(f'\\multicolumn{{7}}{{l}}{{\\emph{{{title}}}}} \\\\')
    for m in MET:
        r = RES[k][m]; xs, ys = f"{r['x']:.1f}", f"{r['y']:.1f}"
        xs, ys = (f'\\textbf{{{xs}}}', ys) if r['x'] > r['y'] else (xs, f'\\textbf{{{ys}}}')
        L.append(f"{MN[m]} & {xs} & {ys} & {r['cw']}/{r['cn']} & {fmtp(r['cp'])} & {r['dw']}/{r['dn']} & {fmtp(r['dp'])} \\\\")
L += ['\\bottomrule', '\\end{tabular}', f'% elegidas por AFS (media de 3 semillas): {SA.variant.value_counts().to_dict()}; por EVOLVE (semilla 2021): {SE.variant.value_counts().to_dict()}']
od = os.path.join(root, 'paper_afs', 'tables'); os.makedirs(od, exist_ok=True)
open(os.path.join(od, 'tab_selection_r4.tex'), 'w', encoding='utf-8', newline='\n').write('\n'.join(L) + '\n'); print('\n'.join(L))
