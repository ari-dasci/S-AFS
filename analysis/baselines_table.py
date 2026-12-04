"""Comparison of AFS with the anomaly predictors and held-score baselines run by us on the fifteen datasets, with the
random score as reference: means per dataset and statistical tests. Writes results/afs/baselines_summary.csv,
results/afs/baselines_tests.csv and paper_afs/tables/tab_baselines.tex.
Usage: python analysis/baselines_table.py <repo root>
"""
import sys, os, glob, numpy as np, pandas as pd
from scipy.stats import rankdata, norm, chi2, f as fdist, wilcoxon
root = sys.argv[1]; RA = os.path.join(root, 'results', 'afs'); MET = ['VUS_ROC', 'VUS_PR', 'AFF_best']
MN = {'VUS_ROC': 'VUS-ROC', 'VUS_PR': 'VUS-PR', 'AFF_best': 'AFF-F1'}
DEV = ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis']; ADD = ['CalIt2', 'NYC', 'ECG', 'PUMP', 'CICIDS', 'Creditcard', 'DLR', 'SMAP', 'SWAT']
ALLD = DEV + ADD
BASE = {'a2p': 'A2P', 'fcm': 'FCM', 'igcl': 'IGCL$^*$', 'tap': 'TAP$^*$', 'pad': 'PAD$^*$', 'redf': 'RED-F$^*$', 'timesnet': 'TimesNet$^h$', 'patchtst': 'PatchTST$^h$',
        'dlinear': 'DLinear$^h$', 'itransformer': 'iTransformer$^h$'}
rows = []
for f in glob.glob(os.path.join(RA, 'eval_*_v6.csv')):
    e = pd.read_csv(f); e = e[(e.score == 'AFS') & e.ds.isin(DEV)]
    rows += e.assign(method='AFS')[['ds', 'F', 'seed', 'method'] + MET].to_dict('records')
for f in glob.glob(os.path.join(RA, 'combo_r2', '*.csv')):
    e = pd.read_csv(f)
    e = e[((e.variant == 'afs') & e.ds.isin(ADD)) | e.variant.isin(list(BASE) + ['azar'])]
    rows += e.assign(method=e.variant.replace({'afs': 'AFS', 'azar': 'Random', **BASE}))[['ds', 'F', 'seed', 'method'] + MET].to_dict('records')
E = pd.read_csv(os.path.join(root, 'results', 'evolve_r2_runs.csv')); E = E[E.variant == 'official']
rows += E.assign(method='EVOLVE (ours)')[['ds', 'F', 'seed', 'method'] + MET].to_dict('records')
A = pd.DataFrame(rows).drop_duplicates(['ds', 'F', 'seed', 'method'])
n = A.groupby(['method', 'ds']).size().unstack(fill_value=0).reindex(columns=ALLD, fill_value=0)
print('ejecuciones (método x conjunto; completo = 12 = 4 horizontes x 3 semillas):\n', n.to_string())
RANKED = ['AFS', 'EVOLVE (ours)'] + list(BASE.values())
RANKED = [m for m in RANKED if m in n.index and (n.loc[m] >= 12).sum() >= 2]; REF = [m for m in ['Random'] if m in n.index]
full = [d for d in ALLD if all(n.loc[m, d] >= 12 for m in RANKED)]
print('conjuntos completos para todos los métodos ordenados:', full)
D = A[A.ds.isin(full)].groupby(['method', 'ds', 'F'])[MET].mean().groupby(['method', 'ds']).mean().reset_index()
D.to_csv(os.path.join(RA, 'baselines_summary.csv'), index=False)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o): run = max(run, (m - i) * p[j]); adj[j] = min(1, run)
    return adj


def friedman_block(X, control='AFS'):
    N, k = X.shape; Rk = np.apply_along_axis(lambda r: rankdata(-r), 1, X.values); avg = pd.Series(Rk.mean(0), index=X.columns)
    c2 = 12 * N / (k * (k + 1)) * (np.sum(avg ** 2) - k * (k + 1) ** 2 / 4); pc = 1 - chi2.cdf(c2, k - 1)
    den = N * (k - 1) - c2; pff = 0.0 if den <= 0 else 1 - fdist.cdf((N - 1) * c2 / den, k - 1, (k - 1) * (N - 1))
    se = np.sqrt(k * (k + 1) / (6 * N)); others = [c for c in X.columns if c != control]
    pu = [2 * (1 - norm.cdf(abs((avg[c] - avg[control]) / se))) for c in others]
    return avg, pc, pff, pd.Series(holm(pu), index=others)


def fmtp(p): return '$<10^{-4}$' if p < 1e-4 else ('$<10^{-3}$' if p < 1e-3 else (f'{p:.3f}' if p < 0.1 else f'{p:.2f}'))


if len(full) < 2: print('faltan conjuntos completos; no se escribe la tabla'); sys.exit(0)
T, rowsT = {}, []
for m in MET:
    X = D[D.method.isin(RANKED)].pivot(index='ds', columns='method', values=m)[RANKED]
    avg, pc, pff, ph = friedman_block(X)
    W = {c: wilcoxon(X['AFS'] - X[c]).pvalue for c in RANKED if c != 'AFS'}; Wh = dict(zip(W, holm(list(W.values()))))
    T[m] = dict(mean=D.pivot(index='ds', columns='method', values=m).mean(), avg=avg, ph=ph, pc=pc, pff=pff)
    for c in RANKED: rowsT.append(dict(metric=m, method=c, mean=T[m]['mean'][c], rank=avg[c], p_holm=ph.get(c, np.nan),
                                        wins=int((X['AFS'] > X[c]).sum()) if c != 'AFS' else np.nan, p_wilcoxon_holm=Wh.get(c, np.nan)))
    print(f'\n{MN[m]}: Friedman p={pc:.2g}, Iman-Davenport p={pff:.2g}\n',
          pd.DataFrame({'media': T[m]['mean'].reindex(RANKED + REF), 'rango': avg.reindex(RANKED + REF), 'p_Holm': ph.reindex(RANKED + REF),
                        'p_Wilcoxon_Holm': pd.Series(Wh).reindex(RANKED + REF)}).round(3).to_string())
pd.DataFrame(rowsT).to_csv(os.path.join(RA, 'baselines_tests.csv'), index=False)
best = {m: max(RANKED, key=lambda c: T[m]['mean'][c]) for m in MET}
L = ['\\begin{tabular}{lccccccccc}', '\\toprule',
     ' & \\multicolumn{3}{c}{VUS-ROC} & \\multicolumn{3}{c}{VUS-PR} & \\multicolumn{3}{c}{AFF-F1} \\\\',
     '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}', 'Method & Mean & Rank & $p_{\\mathrm{Holm}}$ & Mean & Rank & $p_{\\mathrm{Holm}}$ & Mean & Rank & $p_{\\mathrm{Holm}}$ \\\\', '\\midrule']
HOLD = [c for c in RANKED if c.endswith('$^h$')]; AP = [c for c in RANKED if c != 'AFS' and c not in HOLD]
GROUPS = [(None, ['AFS']), ('Anomaly prediction', AP), ('Detect-and-hold (TSLib)', HOLD), ('Chance level', REF)]
for g, rows_g in GROUPS:
  if g: L.append(f'\\multicolumn{{10}}{{l}}{{\\emph{{{g}}}}} \\\\')
  for c in rows_g:
    cells = []
    for m in MET:
        v = T[m]['mean'][c]; s = f'{v:.1f}'; s = f'\\textbf{{{s}}}' if c == best[m] else s
        if c in RANKED:
            r = T[m]['avg'][c]; rs = f'{r:.2f}'; rs = f'\\textbf{{{rs}}}' if r == T[m]['avg'].min() else rs
            cells += [s, rs, '--' if c == 'AFS' else fmtp(T[m]['ph'][c])]
        else: cells += [s, '--', '--']
    L.append(('\\afs' if c == 'AFS' else c.replace('$^h$', '')) + ' & ' + ' & '.join(cells) + ' \\\\')
L += ['\\midrule', 'Friedman $p$ & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{fmtp(T[m]["pc"])}}}' for m in MET) + ' \\\\',
      'Iman--Davenport $p$ & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{fmtp(T[m]["pff"])}}}' for m in MET) + ' \\\\', '\\bottomrule', '\\end{tabular}',
      f'% conjuntos: {len(full)} ({", ".join(full)})']
od = os.path.join(root, 'paper_afs', 'tables'); os.makedirs(od, exist_ok=True)
open(os.path.join(od, 'tab_baselines.tex'), 'w', encoding='utf-8', newline='\n').write('\n'.join(L) + '\n')
print('\nescrito', os.path.join(od, 'tab_baselines.tex'))
