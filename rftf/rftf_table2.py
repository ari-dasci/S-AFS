"""Table of the RFTF case study in the supplementary material (tab:rftf), from the outputs of rftf_eval2.py (uniform random
scores, EVOLVE, EVOLVE without per-window normalisation and the z-score) and of rftf_eval3.py (AFS, its persistence term alone
and the held state of its two detectors, with their validation thresholds).
Per run (method, F, seed): AUC-ROC and AUC-PR; false warnings pooled over the experiments; number of experiments warned after
the onset; mean coverage; median delay, counting the rest of the experiment after the onset when there is no warning. Each
seed averages the four horizons, and the table gives the mean and standard deviation over the three seeds.
Usage: python rftf/rftf_table2.py <rftf_eval2 prefix> <rftf_eval3 prefix> <RFTF_meta.json> <out .tex>
Example: python rftf/rftf_table2.py results/rftf/r4 results/rftf/v6vr data/RFTF/RFTF_meta.json tab_rftf.tex
"""
import sys, json, numpy as np, pandas as pd
pb, pa, fmeta, out = sys.argv[1:5]
M = json.load(open(fmeta)); B, L, PER = M['bounds'], M['L'], M['pulse_period_s']
rest = {k + 1: ((B[k + 1] - B[k]) / L - t['onset_pulse']) * PER for k, t in enumerate(M['tests'])}   # s from onset to end
P = pd.concat([pd.read_csv(f'{pb}_protocol.csv'), pd.read_csv(f'{pa}_protocol.csv')])
W = pd.concat([pd.read_csv(f'{pb}_warnings.csv'), pd.read_csv(f'{pa}_warnings.csv')])
P = P.drop_duplicates(['method', 'F', 'seed'], keep='last'); W = W.drop_duplicates(['method', 'F', 'seed', 'test'], keep='last')
for t in ('', '5'):
    W['detected' + t] = W['detected' + t].astype(str).str.lower().eq('true') & W['false_warn' + t].notna()
    W['fn' + t] = W['false_warn' + t] * W.n_pre
    W['delay' + t] = W['delay_s' + t].where(W['detected' + t], W.test.map(rest)).where(W['false_warn' + t].notna())
run = W.groupby(['method', 'F', 'seed']).agg(fn=('fn', 'sum'), npre=('n_pre', 'sum'), nval=('false_warn', 'count'),
                                             warned=('detected', 'sum'), coverage=('coverage', 'mean'), delay=('delay', 'median'),
                                             warned5=('detected5', 'sum'), coverage5=('coverage5', 'mean'), delay5=('delay5', 'median')).reset_index()
run['false_warn'] = 100 * run.fn / run.npre; run['coverage'] *= 100; run['coverage5'] *= 100
for c in ('false_warn', 'warned', 'coverage', 'delay'): run.loc[run.nval == 0, c] = np.nan   # no validation threshold
R = P.merge(run, on=['method', 'F', 'seed'])
COLS = [('AUC_ROC', 1, True), ('AUC_PR', 1, True), ('false_warn', 1, False), ('warned', 1, True), ('coverage', 1, True),
        ('delay', 0, False), ('warned5', 1, True), ('coverage5', 1, True), ('delay5', 0, False)]
S = R.groupby(['method', 'seed'])[[c for c, _, _ in COLS]].mean()
mu, sd = S.groupby('method').mean(), S.groupby('method').std(ddof=1)
NAME = {'RANDOM': 'Uniform random scores', 'EVOLVE': 'EVOLVE (official code)', 'EVOLVE_NONORM': 'EVOLVE without per-window normalisation',
        'ZSCORE': 'Z-score of the last pulse, held', 'AFS': '\\afs', 'PERS': '\\quad persistence only', 'HELD': '\\quad held state, no risk head'}
L = ['\\begin{tabular}{lccccccccc}', '\\toprule',
     ' & \\multicolumn{2}{c}{Scores} & \\multicolumn{4}{c}{Threshold from normal validation pulses} & \\multicolumn{3}{c}{5\\,\\% false warnings} \\\\',
     '\\cmidrule(lr){2-3}\\cmidrule(lr){4-7}\\cmidrule(lr){8-10}',
     'Method & AUC-ROC & AUC-PR & False w. (\\%) & Warned & Coverage (\\%) & Delay (s) & Warned & Coverage (\\%) & Delay (s) \\\\', '\\midrule']
for m in NAME:
    if m not in mu.index: continue
    cells = []
    for c, d, hi in COLS:
        v, s = mu.loc[m, c], sd.loc[m, c]
        if not np.isfinite(v): cells.append('--'); continue
        a, b = (mu.loc[k, c] if k in mu.index else np.nan for k in ('EVOLVE', 'AFS'))   # best of EVOLVE and AFS in bold
        best = m in ('EVOLVE', 'AFS') and np.isfinite(a) and np.isfinite(b) and round(v, d) == round(max(a, b) if hi else min(a, b), d)
        txt = f'{v:.{d}f}\\,{{\\scriptsize$\\pm${s:.{d}f}}}'
        cells.append(f'\\textbf{{{txt}}}' if best else txt)
    L.append(f'{NAME[m]} & ' + ' & '.join(cells) + ' \\\\')
L += ['\\bottomrule', '\\end{tabular}']
open(out, 'w', encoding='utf-8').write('\n'.join(L) + '\n'); print('\n'.join(L))
print(R.groupby(['method', 'F'])[[c for c, _, _ in COLS]].mean().round(1).to_string())
