"""Sensitivity table of the RFTF case study to the resolution per pulse (AFS; L = 16, 32 and 64 points per pulse).
Usage: python rftf/rftf_sens_table.py <eval dir> <paper dir>
"""
import sys, numpy as np, pandas as pd
de, dp = sys.argv[1:3]
rows = []
for L, pre in ((16, 'sens16'), (32, 'final'), (64, 'sens64')):
    P = pd.read_csv(f'{de}/{pre}_protocol.csv'); W = pd.read_csv(f'{de}/{pre}_warnings.csv'); W['fn'] = W.false_warn * W.n_pre
    for m in ('AFS', 'RANDOM'):
        w = W[W.method == m].groupby(['F', 'seed']).agg(fn=('fn', 'sum'), npre=('n_pre', 'sum'), cov=('coverage', 'mean'), warned=('detected', 'sum'),
                                                       delay=('delay_s', 'median'), cov5=('coverage5', 'mean'), delay5=('delay_s5', 'median'))
        w['fw'] = 100 * w.fn / w.npre; w['cov'] *= 100; w['cov5'] *= 100
        p = P[P.method == m].set_index(['F', 'seed'])[['AUC_ROC', 'AUC_PR']]
        x = p.join(w).groupby('seed').mean()
        rows.append(dict(L=L, method=m, **{k: x[k].mean() for k in x.columns}, **{k + '_sd': x[k].std(ddof=1) for k in x.columns}))
R = pd.DataFrame(rows); R.to_csv(f'{dp}/tables/rftf_sens.csv', index=False)
print(R[['L', 'method', 'AUC_ROC', 'AUC_PR', 'fw', 'cov', 'warned', 'delay', 'cov5', 'delay5']].round(2).to_string())
f = lambda v, s: f'{v:.1f}\\,{{\\scriptsize$\\pm${s:.1f}}}'
Lt = ['\\begin{tabular}{rcccccccc}', '\\toprule',
      'Points per pulse & History (pulses) & AUC-ROC & AUC-PR & False w. (\\%) & Coverage (\\%) & Warned (of 21) & Delay (s) & Delay at 5\\,\\% (s) \\\\', '\\midrule']
for _, r in R[R.method == 'AFS'].iterrows():
    Lt.append(f"{int(r.L)} & {96 / r.L:g} & " + ' & '.join(f(r[k], r[k + '_sd']) for k in ('AUC_ROC', 'AUC_PR', 'fw', 'cov', 'warned', 'delay', 'delay5')) + ' \\\\')
Lt += ['\\bottomrule', '\\end{tabular}']
open(f'{dp}/tables/tab_rftf_sens.tex', 'w').write('\n'.join(Lt) + '\n'); print('\n'.join(Lt))
