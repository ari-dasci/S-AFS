"""Main tables of the paper on the fifteen datasets: datasets, the six benchmarks, the nine additional datasets and paired
tests with bootstrap intervals and exact Wilcoxon tests. Writes tab_datasets.tex, tab_main.tex, tab_holdout.tex,
tab_tests.tex and summary_r3.json in paper_afs/tables/.
Usage: python analysis/paper_tables_r3.py <repo root>
"""
import sys, os, glob, json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
root = sys.argv[1]; RA = os.path.join(root, 'results', 'afs'); OUT = os.path.join(root, 'paper_afs', 'tables'); os.makedirs(OUT, exist_ok=True)
MET = ['VUS_ROC', 'VUS_PR', 'AFF_best']; MN = {'VUS_ROC': 'VUS-ROC', 'VUS_PR': 'VUS-PR', 'AFF_best': 'AFF-F1'}
DEV = ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis']; ADD = ['CalIt2', 'NYC', 'ECG', 'PUMP', 'CICIDS', 'Creditcard', 'DLR', 'SMAP', 'SWAT']
NAME = {'SWAT': 'SWaT'}
PUB = {'MSL': (70.23, 23.81, 72.70), 'PSM': (52.70, 36.12, 73.30), 'SMD': (57.77, 6.93, 72.88),
       'SWAN': (42.47, 37.81, 65.08), 'GECCO': (65.56, 3.98, 65.81), 'Genesis': (72.00, 2.08, 76.94)}
META = {
    'MSL': (1, 58317, 73729, 10.53, 36, 121), 'PSM': (25, 132481, 87841, 27.76, 72, 5), 'SMD': (38, 708405, 708420, 4.16, 327, 11),
    'SWAN': (38, 60000, 60000, 32.60, 6139, 1), 'GECCO': (9, 69260, 69261, 1.05, 22, 23), 'Genesis': (18, 3604, 12616, 0.40, 3, 22),
    'CalIt2': (2, 2520, 2520, 2.94, 13, 4), 'NYC': (3, 13104, 4416, 2.24, 1, 99), 'ECG': (32, 56104, 56105, 15.17, 4788, 1),
    'PUMP': (44, 76901, 143401, 10.05, 6, 1129), 'CICIDS': (72, 85115, 85116, 0.09, 70, 1), 'Creditcard': (29, 142403, 142404, 0.16, 204, 1),
    'DLR': (9, 11565, 11565, 0.93, 1, 108), 'SMAP': (25, 135183, 427617, 12.79, 67, 131), 'SWAT': (51, 495000, 449919, 12.14, 35, 444)}

rows = []
for f in glob.glob(os.path.join(RA, 'eval_*_v6.csv')):
    e = pd.read_csv(f); e = e[(e.score == 'AFS') & e.ds.isin(DEV)]
    rows += e.assign(method='AFS')[['ds', 'F', 'seed', 'method'] + MET].to_dict('records')
for f in glob.glob(os.path.join(RA, 'combo_r2', '*.csv')):
    e = pd.read_csv(f); e = e[((e.variant == 'afs') & e.ds.isin(ADD)) | (e.variant == 'azar')]
    rows += e.assign(method=e.variant.replace({'afs': 'AFS', 'azar': 'Random'}))[['ds', 'F', 'seed', 'method'] + MET].to_dict('records')
E = pd.read_csv(os.path.join(root, 'results', 'evolve_r2_runs.csv')); E = E[E.variant == 'official']
rows += E.assign(method='EVOLVE')[['ds', 'F', 'seed', 'method'] + MET].to_dict('records')
R = pd.DataFrame(rows).drop_duplicates(['ds', 'F', 'seed', 'method']); R = R[R.ds.isin(DEV + ADD)]
n = R.groupby(['method', 'ds']).size().unstack(fill_value=0)[DEV + ADD]
print('ejecuciones (método x conjunto):\n', n.to_string())
assert (n.loc[['AFS', 'EVOLVE']] == 12).all().all(), 'faltan ejecuciones de AFS o EVOLVE'


def summ(ds, met, m):
    x = R[(R.ds == ds) & (R.method == met)].groupby('seed')[m].mean(); return x.mean(), (x.std(ddof=1) if len(x) > 1 else np.nan)


def fmt(v, sd=None, bold=False, d=1, grey=False):
    s = f'{v:.{d}f}' + (f'\\,{{\\scriptsize$\\pm${sd:.{d}f}}}' if sd is not None and np.isfinite(sd) else '')
    return f'\\textcolor{{gray}}{{{s}}}' if grey else (f'\\textbf{{{s}}}' if bold else s)


def dig(m, v): return 2 if m == 'VUS_PR' and v < 10 else 1


def write(name, L):
    open(os.path.join(OUT, name), 'w', encoding='utf-8', newline='\n').write('\n'.join(L) + '\n'); print('escrito', name)


L = ['\\begin{tabular}{llrrrrrr}', '\\toprule', 'Group & Dataset & Channels & Train & Test & Anomalies (\\%) & Events & Median length \\\\', '\\midrule']
for g, lst in [('Benchmark', DEV), ('Additional', ADD)]:
    for i, d in enumerate(lst):
        c, tr, te, ar, ev, ml = META[d]
        L.append(f"{g if i == 0 else ''} & {NAME.get(d, d)} & {c} & {tr:,} & {te:,} & {ar:.2f} & {ev:,} & {ml} \\\\".replace(',', '{,}'))
    if g == 'Benchmark': L.append('\\midrule')
write('tab_datasets.tex', L + ['\\bottomrule', '\\end{tabular}'])


def main_table(lst, with_pub, fname):
    cols = ['Rand.'] + (['EVOLVE$^{\\dagger}$'] if with_pub else []) + ['EVOLVE', 'AFS']; k = len(cols)
    L = ['\\begin{tabular}{l' + ('c' * k) * 3 + '}', '\\toprule', ' & ' + ' & '.join(f'\\multicolumn{{{k}}}{{c}}{{{MN[m]}}}' for m in MET) + ' \\\\',
         ''.join(f'\\cmidrule(lr){{{2 + i * k}-{1 + (i + 1) * k}}}' for i in range(3)), 'Dataset & ' + ' & '.join(cols * 3) + ' \\\\', '\\midrule']
    avg = {c: {m: [] for m in MET} for c in cols}
    for d in lst:
        cells = []
        for j, m in enumerate(MET):
            vals = {'Rand.': (summ(d, 'Random', m)[0], None)}
            if with_pub: vals['EVOLVE$^{\\dagger}$'] = (PUB[d][j], None)
            vals['EVOLVE'] = summ(d, 'EVOLVE', m); vals['AFS'] = summ(d, 'AFS', m)
            best = max(round(v[0], dig(m, v[0])) for c, v in vals.items() if c != 'Rand.')
            for c in cols:
                v, sd = vals[c]; avg[c][m].append(v); dd = dig(m, v)
                cells.append(fmt(v, None if c in ('Rand.', 'EVOLVE$^{\\dagger}$') else sd, bold=c != 'Rand.' and round(v, dd) == best, d=dd, grey=c == 'Rand.'))
        L.append(f'{NAME.get(d, d)} & ' + ' & '.join(cells) + ' \\\\')
    L.append('\\midrule'); cells = []
    for m in MET:
        mv = {c: np.mean(avg[c][m]) for c in cols}; best = max(round(v, 1) for c, v in mv.items() if c != 'Rand.')
        cells += [fmt(mv[c], bold=c != 'Rand.' and round(mv[c], 1) == best, grey=c == 'Rand.') for c in cols]
    L += ['Average & ' + ' & '.join(cells) + ' \\\\', '\\bottomrule', '\\end{tabular}']
    write(fname, L)


main_table(DEV, True, 'tab_main.tex'); main_table(ADD, False, 'tab_holdout.tex')

D = R[R.method.isin(['AFS', 'EVOLVE'])].groupby(['method', 'ds', 'F'])[MET].mean()
DS = D.groupby(level=['method', 'ds']).mean()
rng = np.random.default_rng(0); B = 10000


def fmtp(p): return '$<10^{-4}$' if p < 1e-4 else ('$<10^{-3}$' if p < 1e-3 else (f'{p:.3f}' if p < 0.1 else f'{p:.2f}'))


L = ['\\begin{tabular}{llcccc}', '\\toprule', 'Datasets & Metric & Wins & Mean $\\Delta$ [95\\,\\% CI] & $p$ & Cells won \\\\', '\\midrule']
S = {}
groups = [(f'Benchmark ({len(DEV)})', DEV), (f'Additional ({len(ADD)})', ADD), (f'All ({len(DEV + ADD)})', DEV + ADD)]
for gi, (name, lst) in enumerate(groups):
    for i, m in enumerate(MET):
        d = (DS.loc['AFS'][m] - DS.loc['EVOLVE'][m]).loc[lst].values
        bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1); lo, hi = np.percentile(bs, [2.5, 97.5])
        p = wilcoxon(d, method='exact').pvalue
        dc = (D.loc['AFS'][m] - D.loc['EVOLVE'][m]).loc[lst]
        L.append(f"{name if i == 0 else ''} & {MN[m]} & {int((d > 0).sum())}/{len(d)} & ${d.mean():+.2f}$ [${lo:+.1f}$, ${hi:+.1f}$] & {fmtp(p)} & {int((dc > 0).sum())}/{len(dc)} \\\\")
        S[f'{name}_{m}'] = dict(wins=int((d > 0).sum()), n=len(d), mean=float(d.mean()), ci=[float(lo), float(hi)], p=float(p), cells=int((dc > 0).sum()), ncells=len(dc))
    if gi < len(groups) - 1: L.append('\\midrule')
write('tab_tests.tex', L + ['\\bottomrule', '\\end{tabular}'])

for gname, lst in [('dev', DEV), ('add', ADD), ('all', DEV + ADD), ('all12', DEV + ADD[:6])]:
    for met in ['AFS', 'EVOLVE', 'Random']:
        for m in MET: S[f'{gname}_{met}_{m}'] = round(float(np.mean([summ(d, met, m)[0] for d in lst])), 2)
for F in (32, 64, 128, 192):
    for met in ['AFS', 'EVOLVE']:
        for m in MET: S[f'F{F}_{met}_{m}'] = round(float(R[(R.method == met) & (R.F == F)].groupby('ds')[m].mean().mean()), 2)
S['per_dataset'] = {NAME.get(d, d): {met: [round(summ(d, met, m)[0], 2) for m in MET] for met in ['AFS', 'EVOLVE', 'Random']} for d in DEV + ADD}
json.dump(S, open(os.path.join(OUT, 'summary_r3.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in S.items() if k != 'per_dataset'}, indent=0))
