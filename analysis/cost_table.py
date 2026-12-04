"""Cost of AFS and EVOLVE measured one run at a time on the same GPU (launchers/local/run_cost_local.ps1), from
results/cost/cost_runs.csv and the run logs. Writes paper_afs/tables/tab_cost.tex and results/cost/cost_summary.csv.
Usage: python analysis/cost_table.py <repo root>
"""
import sys, os, re, glob, json, pandas as pd
root = sys.argv[1]; C = os.path.join(root, 'results', 'cost'); OUT = os.path.join(root, 'paper_afs', 'tables'); os.makedirs(OUT, exist_ok=True)
NAME = {'SWAT': 'SWaT'}
R = pd.read_csv(os.path.join(C, 'cost_runs.csv')); R = R[(R.exit_code == 0) | (R.method == 'EVOLVE')]
rows = []
for _, r in R.iterrows():
    d = dict(ds=r.ds, method=r.method, F=r.F, seed=r.seed, wall_s=r.wall_s, gpu=r.gpu)
    if r.method == 'AFS':
        t = open(os.path.join(C, 'logs', f'AFS_{r.ds}_F{r.F}_s{r.seed}.log'), encoding='utf-8', errors='replace').read()
        d['C'] = int(re.search(r' C (\d+) train', t).group(1)); d['n_train'] = int(re.search(r' train (\d+) val (\d+)', t).group(1)) + int(re.search(r' train (\d+) val (\d+)', t).group(2))
        d['stage1_s'] = float(re.search(r'etapa1 (\d+) s', t).group(1)); d['features_s'] = float(re.search(r'rasgos: .*?, (\d+) s', t).group(1))
        d['total_internal_s'] = float(re.search(r'total (\d+) s', t).group(1))
    else:
        t = open(os.path.join(C, 'logs', f'EVOLVE_{r.ds}_F{r.F}_s{r.seed}.log'), encoding='utf-8', errors='replace').read()
        m = re.search(r'test (\d+)s; hasta aqu\S* (\d+)s', t)
        if not m: print('sin tiempos en el registro:', r.ds); continue
        d['fit_s'] = float(re.search(r'^fit (\d+)s', t, re.M).group(1)); d['score_s'] = float(m.group(1)); d['pipe_s'] = float(m.group(2))
    rows.append(d)
S = pd.DataFrame(rows); S.to_csv(os.path.join(C, 'cost_summary.csv'), index=False); print(S.to_string())
A = S[S.method == 'AFS'].set_index('ds'); E = S[S.method == 'EVOLVE'].set_index('ds')
order = [d for d in ['Genesis', 'MSL', 'GECCO', 'SWAN', 'PSM', 'SMD', 'CalIt2', 'NYC', 'ECG', 'PUMP', 'CICIDS', 'Creditcard', 'DLR', 'SMAP', 'SWAT'] if d in A.index and d in E.index]
f = lambda v: f'{v:,.0f}'.replace(',', '{,}')
L = ['\\begin{tabular}{lrrrrrrr}', '\\toprule', ' & & & \\multicolumn{2}{c}{\\afs} & \\multicolumn{2}{c}{EVOLVE} & \\\\',
     '\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}', 'Dataset & Channels & Train steps & Stage 1 & Total & Training & Total & Ratio \\\\', '\\midrule']
for d in order:
    a, e = A.loc[d], E.loc[d]
    L.append(f"{NAME.get(d, d)} & {int(a.C)} & {f(a.n_train)} & {f(a.stage1_s)} & {f(a.wall_s)} & {f(e.fit_s)} & {f(e.pipe_s)} & {a.wall_s / e.pipe_s:.2f} \\\\")
L.append('\\midrule')
L.append(f"Total & & & {f(A.loc[order].stage1_s.sum())} & {f(A.loc[order].wall_s.sum())} & {f(E.loc[order].fit_s.sum())} & {f(E.loc[order].pipe_s.sum())} & {A.loc[order].wall_s.sum() / E.loc[order].pipe_s.sum():.2f} \\\\")
L += ['\\bottomrule', '\\end{tabular}', f'% GPU: {S.gpu.iloc[0]}; horizonte {int(S.F.iloc[0])}, semilla {int(S.seed.iloc[0])}; una ejecución cada vez']
open(os.path.join(OUT, 'tab_cost.tex'), 'w', encoding='utf-8', newline='\n').write('\n'.join(L) + '\n'); print('\n'.join(L))
