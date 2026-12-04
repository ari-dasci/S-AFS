"""LaTeX tables and per-horizon figure from the saved results, on the six benchmarks (first version of the tables).
Usage: python analysis/make_tables.py [paper dir]   (paper_afs/ at the repository root by default)
"""
import sys, glob, json, re, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AFS_DEV = os.path.join(ROOT, 'results', 'afs', 'eval_*_v6.csv')
EVO_DEV = os.path.join(ROOT, 'results', 'evolve_all', '*.json')
HOLD = os.path.join(ROOT, 'results', 'hold', 'HOLD_por_ejecucion.csv')
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'paper_afs')
os.makedirs(f'{OUT}/tables', exist_ok=True); os.makedirs(f'{OUT}/figures', exist_ok=True)
MET = ['VUS_ROC', 'VUS_PR', 'AFF_best']; MNAME = {'VUS_ROC': 'VUS-ROC', 'VUS_PR': 'VUS-PR', 'AFF_best': 'AFF-F1'}
DEV = ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis']; HO = ['CalIt2', 'NYC', 'ECG', 'PUMP', 'CICIDS', 'Creditcard']
PUB = {'MSL': (70.23, 23.81, 72.70), 'PSM': (52.70, 36.12, 73.30), 'SMD': (57.77, 6.93, 72.88),
       'SWAN': (42.47, 37.81, 65.08), 'GECCO': (65.56, 3.98, 65.81), 'Genesis': (72.00, 2.08, 76.94)}
META = {
    'MSL': (1, 58317, 73729, 5.88), 'PSM': (25, 132481, 87841, 11.07), 'SMD': (38, 708405, 708420, 2.08),
    'SWAN': (38, 60000, 60000, 23.80), 'GECCO': (9, 69260, 69261, 1.25), 'Genesis': (18, 3604, 12616, 0.31),
    'CalIt2': (2, 2520, 2520, 4.09), 'NYC': (3, 13104, 4416, 0.57), 'ECG': (32, 56104, 56105, 16.27),
    'PUMP': (44, 76901, 143401, 6.54), 'CICIDS': (72, 85115, 85116, 1.28), 'Creditcard': (29, 142403, 142404, 0.17)}

A = pd.concat([pd.read_csv(f) for f in glob.glob(AFS_DEV)])
A = A[A.score.isin(['AFS', 'AFS_base', 'AFS_unc', 'AFS_pers', 'AFS_rec', 'AFS_pca'])].rename(columns={'score': 'metodo'})
A['metodo'] = A.metodo.replace({'AFS': 'AFS'})
ev = []
for f in glob.glob(EVO_DEV):
    e = json.load(open(f)); o = e['official']; m = re.search(r'_F(\d+)_', f); F = int(m.group(1)) if m else 128
    ev.append(dict(ds=e['ds'], F=F, seed=e['seed'], metodo='EVOLVE', VUS_ROC=100 * o['VUS_ROC'], VUS_PR=100 * o['VUS_PR'],
                   AFF_best=100 * max(v for v in o['AFF_F1'].values() if v is not None), fit=e.get('fit_seconds')))
H = pd.read_csv(HOLD).replace({'metodo': {'AFS_v6': 'AFS', 'EVOLVE_repr': 'EVOLVE'}})
R = pd.concat([A[['ds', 'F', 'seed', 'metodo'] + MET], pd.DataFrame(ev)[['ds', 'F', 'seed', 'metodo'] + MET], H[H.metodo.isin(['AFS', 'EVOLVE', 'AFS_v7'])]])
R.to_csv(f'{OUT}/tables/runs_all.csv', index=False)


def summ(ds, met, m):
    x = R[(R.ds == ds) & (R.metodo == met)].groupby('seed')[m].mean(); return x.mean(), x.std(ddof=1)


def fmt(v, sd=None, bold=False, d=1):
    s = f'{v:.{d}f}' + (f'\\,{{\\scriptsize$\\pm${sd:.{d}f}}}' if sd is not None and np.isfinite(sd) else '')
    return f'\\textbf{{{s}}}' if bold else s


L = ['\\begin{tabular}{llrrrr}', '\\toprule', 'Group & Dataset & Channels & Train & Test & Anomalies (\\%) \\\\', '\\midrule']
for g, lst in [('Benchmark', DEV), ('Additional', HO)]:
    for i, d in enumerate(lst):
        c, tr, te, ar = META[d]
        L.append(f"{g if i == 0 else ''} & {d} & {c} & {tr:,} & {te:,} & {ar:.2f} \\\\".replace(',', '{,}'))
    if g == 'Benchmark': L.append('\\midrule')
L += ['\\bottomrule', '\\end{tabular}']
open(f'{OUT}/tables/tab_datasets.tex', 'w').write('\n'.join(L) + '\n')


def main_table(lst, with_pub, fname):
    cols = (['EVOLVE$^{\\dagger}$'] if with_pub else []) + ['EVOLVE', 'AFS']
    L = ['\\begin{tabular}{l' + ('c' * len(cols)) * 3 + '}', '\\toprule',
         ' & ' + ' & '.join(f'\\multicolumn{{{len(cols)}}}{{c}}{{{MNAME[m]}}}' for m in MET) + ' \\\\']
    L.append(''.join(f'\\cmidrule(lr){{{2 + i * len(cols)}-{1 + (i + 1) * len(cols)}}}' for i in range(3)))
    L.append('Dataset & ' + ' & '.join(cols * 3) + ' \\\\'); L.append('\\midrule')
    avg = {c: {m: [] for m in MET} for c in cols}
    for d in lst:
        cells = []
        for j, m in enumerate(MET):
            vals = {}
            if with_pub: vals['EVOLVE$^{\\dagger}$'] = (PUB[d][j], None)
            vals['EVOLVE'] = summ(d, 'EVOLVE', m); vals['AFS'] = summ(d, 'AFS', m)
            best = max(v[0] for v in vals.values())
            for c in cols:
                v, sd = vals[c]; avg[c][m].append(v)
                cells.append(fmt(v, sd if c != 'EVOLVE$^{\\dagger}$' else None, bold=abs(v - best) < 1e-9, d=2 if m == 'VUS_PR' and v < 10 else 1))
        L.append(f'{d} & ' + ' & '.join(cells) + ' \\\\')
    L.append('\\midrule')
    cells = []
    for m in MET:
        best = max(np.mean(avg[c][m]) for c in cols)
        cells += [fmt(np.mean(avg[c][m]), bold=abs(np.mean(avg[c][m]) - best) < 1e-9) for c in cols]
    L.append('Average & ' + ' & '.join(cells) + ' \\\\')
    L += ['\\bottomrule', '\\end{tabular}']
    open(f'{OUT}/tables/{fname}', 'w').write('\n'.join(L) + '\n')


main_table(DEV, True, 'tab_main.tex'); main_table(HO, False, 'tab_holdout.tex')

C = R[R.metodo.isin(['AFS', 'EVOLVE'])].groupby(['metodo', 'ds', 'F'])[MET].mean()
L = ['\\begin{tabular}{llrrrr}', '\\toprule', 'Datasets & Metric & Cells & AFS wins & Median $\\Delta$ & $p$ (Wilcoxon) \\\\', '\\midrule']
for name, lst in [('Benchmark (6)', DEV), ('Additional (6)', HO), ('All (12)', DEV + HO)]:
    for i, m in enumerate(MET):
        d = (C.loc['AFS'][m] - C.loc['EVOLVE'][m]).loc[lst].dropna(); p = wilcoxon(d).pvalue
        ps = f'{p:.2f}' if p >= 0.01 else ('$<10^{-4}$' if p < 1e-4 else f'{p:.4f}')
        L.append(f"{name if i == 0 else ''} & {MNAME[m]} & {len(d)} & {int((d > 0).sum())} & {d.median():+.2f} & {ps} \\\\")
    if name != 'All (12)': L.append('\\midrule')
L += ['\\bottomrule', '\\end{tabular}']
open(f'{OUT}/tables/tab_tests.tex', 'w').write('\n'.join(L) + '\n')

ABL = [('AFS (full)', 'AFS'), ('w/o future uncertainty', 'AFS_base'), ('future uncertainty only', 'AFS_unc'),
       ('persistence only (no correction, no uncertainty)', 'AFS_pers'), ('reconstruction stream only', 'AFS_rec'), ('cross-channel stream only', 'AFS_pca')]
L = ['\\begin{tabular}{l' + 'c' * (len(DEV) + 1) + '}', '\\toprule', 'Variant & ' + ' & '.join(DEV) + ' & Average \\\\', '\\midrule']
for m in ['VUS_ROC', 'VUS_PR']:
    L.append(f'\\multicolumn{{{len(DEV) + 2}}}{{l}}{{\\emph{{{MNAME[m]}}}}} \\\\')
    tab = {k: [summ(d, v, m)[0] for d in DEV] for k, v in ABL}
    best = [max(tab[k][i] for k, _ in ABL) for i in range(len(DEV))]; bavg = max(np.mean(t) for t in tab.values())
    for k, _ in ABL:
        L.append(k + ' & ' + ' & '.join(fmt(x, bold=abs(x - best[i]) < 1e-9, d=2 if m == 'VUS_PR' and x < 10 else 1) for i, x in enumerate(tab[k]))
                 + ' & ' + fmt(np.mean(tab[k]), bold=abs(np.mean(tab[k]) - bavg) < 1e-9) + ' \\\\')
L += ['\\bottomrule', '\\end{tabular}']
open(f'{OUT}/tables/tab_ablation.tex', 'w').write('\n'.join(L) + '\n')

fig, ax = plt.subplots(1, 3, figsize=(10, 2.7))
for j, m in enumerate(MET):
    for met, col, mk in [('AFS', '#7A4FA0', 'o'), ('EVOLVE', '#5B6270', 's')]:
        y = [R[(R.metodo == met) & (R.F == F) & R.ds.isin(DEV + HO)].groupby('ds')[m].mean().mean() for F in (32, 64, 128, 192)]
        ax[j].plot([32, 64, 128, 192], y, marker=mk, color=col, label=met, lw=1.6, ms=4)
    ax[j].set_xticks([32, 64, 128, 192]); ax[j].set_xlabel('horizon $F$'); ax[j].set_title(MNAME[m] + ' (mean of 12 datasets)', fontsize=9)
    ax[j].grid(alpha=0.3, lw=0.5); ax[j].spines[['top', 'right']].set_visible(False)
ax[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f'{OUT}/figures/fig_horizon_wide.pdf'); fig.savefig(f'{OUT}/figures/fig_horizon_wide.png', dpi=130)

S = {}
for name, lst in [('dev', DEV), ('hold', HO), ('all', DEV + HO)]:
    for met in ['AFS', 'EVOLVE']:
        for m in MET: S[f'{name}_{met}_{m}'] = round(float(np.mean([summ(d, met, m)[0] for d in lst])), 2)
json.dump(S, open(f'{OUT}/tables/summary.json', 'w'), indent=1); print(json.dumps(S, indent=1))
