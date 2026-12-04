"""Table of the six cases (F = 64, seed 2021): mean percentile rank of AFS, its variants and EVOLVE on the anomalous steps
of each event and on the F normal steps after it.
Usage: python -I analysis/case_table.py <cases.csv> <out.tex>
"""
import sys, pandas as pd
d = pd.read_csv(sys.argv[1])
V = [('r', '\\afs'), ('r_base', 'w/o unc.'), ('r_pers', 'Pers.'), ('r_unc', 'Unc.'), ('evolve', 'EVOLVE')]
L = ['\\begin{tabular}{llr' + 'c' * len(V) + 'cc}', '\\toprule',
     ' & & & \\multicolumn{' + str(len(V)) + '}{c}{Anomalous steps of the event} & \\multicolumn{2}{c}{Next $F$ normal steps} \\\\',
     f'\\cmidrule(lr){{4-{3 + len(V)}}}\\cmidrule(lr){{{4 + len(V)}-{5 + len(V)}}}',
     'Case & Dataset & Length & ' + ' & '.join(l for _, l in V) + ' & \\afs & EVOLVE \\\\', '\\midrule']
for i, r in d.iterrows():
    if i == 3: L.append('\\midrule')
    vals = [round(r[f'{k}_ev'], 2) for k, _ in V]; b = max(vals)
    cells = [f'\\textbf{{{v:.2f}}}' if v == b else f'{v:.2f}' for v in vals]
    L.append(f'({r["case"]}) & {r["ds"]} & {int(r["L"])} & ' + ' & '.join(cells) + f' & {r["r_tail"]:.2f} & {r["evolve_tail"]:.2f} \\\\')
L += ['\\bottomrule', '\\end{tabular}']
open(sys.argv[2], 'w', encoding='utf-8').write('\n'.join(L) + '\n'); print('\n'.join(L))
