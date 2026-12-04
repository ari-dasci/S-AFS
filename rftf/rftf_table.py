"""Table and macros of the RFTF case study from rftf_eval.py (and rftf_vus.py for the VUS reference).
Usage: python rftf/rftf_table.py <eval prefix> <VUS json dir> <paper dir>
"""
import sys, os, json, glob, numpy as np, pandas as pd
pre, dv, dp = sys.argv[1:4]
P = pd.read_csv(f'{pre}_protocol.csv'); W = pd.read_csv(f'{pre}_warnings.csv')
for t in ('', '5'): W['fn' + t] = W['false_warn' + t] * W.n_pre
run = W.groupby(['method', 'F', 'seed']).agg(fn=('fn', 'sum'), npre=('n_pre', 'sum'), coverage=('coverage', 'mean'), warned=('detected', 'sum'),
                                             delay=('delay_s', 'median'), coverage5=('coverage5', 'mean'), warned5=('detected5', 'sum'), delay5=('delay_s5', 'median')).reset_index()
run['false_warn'] = 100 * run.fn / run.npre; run['coverage'] *= 100; run['coverage5'] *= 100
R = P.merge(run, on=['method', 'F', 'seed'])
COLS = [('AUC_ROC', 'AUC-ROC', True), ('AUC_PR', 'AUC-PR', True), ('AFF_best', 'AFF-F1', True), ('false_warn', 'False w. (\\%)', False),
        ('coverage', 'Coverage (\\%)', True), ('delay', 'Delay (s)', False), ('coverage5', 'Coverage (\\%)', True), ('delay5', 'Delay (s)', False)]
S = R.groupby(['method', 'seed'])[[c for c, _, _ in COLS]].mean()
mu, sd = S.groupby('method').mean(), S.groupby('method').std(ddof=1)
NAME = {'RANDOM': 'Uniform random scores', 'EVOLVE': 'EVOLVE (official code)', 'AFS': '\\afs'}
L = ['\\begin{tabular}{l' + 'c' * len(COLS) + '}', '\\toprule',
     ' & \\multicolumn{3}{c}{Scores} & \\multicolumn{3}{c}{Threshold from normal validation pulses} & \\multicolumn{2}{c}{5\\,\\% false warnings} \\\\',
     '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}',
     'Method & ' + ' & '.join(n for _, n, _ in COLS) + ' \\\\', '\\midrule']
for m in ['RANDOM', 'EVOLVE', 'AFS']:
    if m not in mu.index: continue
    cells = []
    for c, _, hi in COLS:
        v, s = mu.loc[m, c], sd.loc[m, c]
        cand = [mu.loc[k, c] for k in ('EVOLVE', 'AFS') if k in mu.index]
        best = m != 'RANDOM' and c != 'false_warn' and len(cand) == 2 and abs(v - (max(cand) if hi else min(cand))) < 1e-9
        txt = f'{v:.1f}' + (f'\\,{{\\scriptsize$\\pm${s:.1f}}}' if np.isfinite(s) else '')
        cells.append(f'\\textbf{{{txt}}}' if best else txt)
    L.append(f'{NAME[m]} & ' + ' & '.join(cells) + ' \\\\')
L += ['\\bottomrule', '\\end{tabular}']
open(f'{dp}/tables/tab_rftf.tex', 'w').write('\n'.join(L) + '\n')
H = R.groupby(['method', 'F'])[[c for c, _, _ in COLS]].mean().round(2)
H.to_csv(f'{dp}/tables/rftf_by_horizon.csv'); print(H)
vr = [json.load(open(f)) for f in glob.glob(f'{dv}/vus_random_*.json')]
mac = {'rftfmasked': f"{100 * P.masked_frac.mean():.1f}\\,\\%", 'rftffigF': '32',
       'rftfrandvus': (f"{vr[0]['VUS_ROC']:.1f} (VUS-PR {vr[0]['VUS_PR']:.1f})" if vr else '\\todo{VUS aleatorio}')}
open(f'{dp}/tables/rftf_macros.tex', 'w').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in mac.items()))
json.dump({'mean': mu.round(3).to_dict(), 'sd': sd.round(3).to_dict(), 'vus': vr}, open(f'{dp}/tables/rftf_summary.json', 'w'), indent=1)
print(mu.round(2)); print(sd.round(2)); print(mac)
