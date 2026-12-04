"""Non-parametric tests for comparing the anomaly prediction methods (Demsar, 2006; Garcia and Herrera, 2008) on the six
benchmarks and on the 24 dataset-horizon cells: Friedman and Iman-Davenport tests, average ranks, Holm post-hoc test
with AFS as control, Nemenyi and Wilcoxon tests.
Usage: python analysis/stat_tests.py <runs_all.csv> <evolve_published_tableVI.csv> <v8_runs.csv> <paper dir> <out dir>
"""
import sys, json, numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, rankdata, norm, f as fdist, wilcoxon
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fr, fp, fv8, dp, do = sys.argv[1:6]
DEV = ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis']; MET = {'VUS_ROC': 'VROC', 'VUS_PR': 'VPR', 'AFF_best': 'AFF'}
MNAME = {'VUS_ROC': 'VUS-ROC', 'VUS_PR': 'VUS-PR', 'AFF_best': 'AFF-F1'}
R = pd.read_csv(fr); P = pd.read_csv(fp)
QNEM = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def cells(metric):
    rows = []
    for _, r in P.iterrows():
        for d in DEV: rows.append(dict(ds=d, F=int(r.F), method={'EVOLVE': 'EVOLVE$^\\dagger$'}.get(r.method, r.method), v=r[f'{d}_{MET[metric]}']))
    own = R[R.ds.isin(DEV) & R.metodo.isin(['AFS', 'EVOLVE'])].groupby(['metodo', 'ds', 'F'])[metric].mean().reset_index()
    for _, r in own.iterrows(): rows.append(dict(ds=r.ds, F=int(r.F), method={'AFS': 'AFS', 'EVOLVE': 'EVOLVE (ours)'}[r.metodo], v=r[metric]))
    return pd.DataFrame(rows).pivot_table(index=['ds', 'F'], columns='method', values='v')


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o): run = max(run, (m - i) * p[j]); adj[j] = min(1, run)
    return adj


def friedman_block(X, control='AFS'):
    N, k = X.shape; Rk = np.apply_along_axis(lambda r: rankdata(-r), 1, X.values); avg = pd.Series(Rk.mean(0), index=X.columns)
    chi = 12 * N / (k * (k + 1)) * (np.sum(avg ** 2) - k * (k + 1) ** 2 / 4); pchi = 1 - __import__('scipy').stats.chi2.cdf(chi, k - 1)
    FF = (N - 1) * chi / (N * (k - 1) - chi); pff = 1 - fdist.cdf(FF, k - 1, (k - 1) * (N - 1))
    se = np.sqrt(k * (k + 1) / (6 * N)); others = [c for c in X.columns if c != control]
    z = [(avg[c] - avg[control]) / se for c in others]; pu = [2 * (1 - norm.cdf(abs(v))) for v in z]
    cd = QNEM[k] * se
    return dict(N=N, k=k, avg=avg.sort_values(), chi2=chi, p_chi2=pchi, FF=FF, p_FF=pff, cd=cd,
                holm=pd.DataFrame({'z': z, 'p': pu, 'p_holm': holm(pu)}, index=others).sort_values('p'))


def wilcoxon_vs(X, control='AFS'):
    others = [c for c in X.columns if c != control]; w = []
    for c in others:
        d = (X[control] - X[c]).values; w.append((c, int((d > 0).sum()), len(d), float(np.median(d)), wilcoxon(d).pvalue))
    W = pd.DataFrame(w, columns=['method', 'wins', 'n', 'median_diff', 'p']).set_index('method'); W['p_holm'] = holm(W.p.values); return W


def cd_diagram(ax, avg, cd, title):
    k = len(avg); lo, hi = 1, k; ax.set_xlim(lo - 0.3, hi + 0.3); ax.set_ylim(0, 1); ax.axis('off')
    ax.hlines(0.8, lo, hi, color='k', lw=0.8)
    for t in range(lo, hi + 1): ax.vlines(t, 0.78, 0.82, color='k', lw=0.8); ax.text(t, 0.86, str(t), ha='center', fontsize=7)
    ax.hlines(0.95, lo, lo + cd, color='k', lw=1.4); ax.vlines([lo, lo + cd], 0.93, 0.97, color='k', lw=1); ax.text(lo + cd / 2, 0.99, f'CD = {cd:.2f}', ha='center', fontsize=7)
    names = list(avg.index); vals = list(avg.values); half = (k + 1) // 2
    for i, (n, v) in enumerate(zip(names, vals)):
        left = i < half; y = 0.56 - 0.1 * (i if left else (k - 1 - i)); x = lo - 0.25 if left else hi + 0.25
        ax.plot([v, v, x], [0.8, y, y], color='#7A4FA0' if n == 'AFS' else '0.35', lw=0.8)
        ax.text(x + (-0.05 if left else 0.05), y, f'{n.replace("$^\\dagger$", "†")} ({v:.2f})', ha='right' if left else 'left', va='center', fontsize=7,
                fontweight='bold' if n == 'AFS' else 'normal')
    groups = []
    for i in range(k):
        j = max([jj for jj in range(i, k) if vals[jj] - vals[i] <= cd])
        if j > i and not any(a <= i and j <= b for a, b in groups): groups.append((i, j))
    for g, (a, b) in enumerate(groups): ax.hlines(0.765 - 0.04 * g, vals[a] - 0.04, vals[b] + 0.04, color='k', lw=1.6)
    ax.set_title(title, fontsize=8)


out = {}; tex = []
fig, axs = plt.subplots(3, 1, figsize=(7.2, 6.3))
for j, m in enumerate(MET):
    X = cells(m); Xd = X.groupby(level='ds').mean()
    rc, rd = friedman_block(X), friedman_block(Xd); W = wilcoxon_vs(X)
    out[m] = dict(cells=dict(N=rc['N'], k=rc['k'], chi2=rc['chi2'], p_chi2=rc['p_chi2'], FF=rc['FF'], p_FF=rc['p_FF'], cd=rc['cd'], avg_rank=rc['avg'].round(3).to_dict(),
                             holm=rc['holm'].round(5).to_dict('index')),
                  datasets=dict(N=rd['N'], k=rd['k'], chi2=rd['chi2'], p_chi2=rd['p_chi2'], FF=rd['FF'], p_FF=rd['p_FF'], cd=rd['cd'], avg_rank=rd['avg'].round(3).to_dict(),
                                holm=rd['holm'].round(5).to_dict('index')),
                  wilcoxon_cells=W.round(5).to_dict('index'))
    print(f'\n=== {m}: celdas N={rc["N"]}, k={rc["k"]}: Friedman chi2={rc["chi2"]:.2f} p={rc["p_chi2"]:.2e}; Iman-Davenport F={rc["FF"]:.2f} p={rc["p_FF"]:.2e}; CD={rc["cd"]:.2f}')
    print(rc['avg'].round(2).to_string()); print(rc['holm'].round(4).to_string()); print(W.round(4).to_string())
    print(f'--- conjuntos N={rd["N"]}: Friedman p={rd["p_chi2"]:.2e}, ID p={rd["p_FF"]:.2e}, CD={rd["cd"]:.2f}'); print(rd['avg'].round(2).to_string()); print(rd['holm'].round(4).to_string())
    pf = 'p < 1e-4' if rc['p_chi2'] < 1e-4 else f'p = {rc["p_chi2"]:.3f}'
    cd_diagram(axs[j], rc['avg'], rc['cd'], f'{MNAME[m]}: average ranks over 24 dataset-horizon cells (Friedman {pf})')
    out[m]['mean'] = X.mean().round(3).to_dict()
fig.tight_layout(); fig.savefig(f'{dp}/figures/fig_cd_wide.pdf', bbox_inches='tight'); fig.savefig(f'{dp}/figures/fig_cd_wide.png', dpi=150, bbox_inches='tight')

order = list(out['VUS_ROC']['cells']['avg_rank'].keys())
def fmtp(p): return '$<10^{-4}$' if p < 1e-4 else ('$<10^{-3}$' if p < 1e-3 else (f'{p:.3f}' if p < 0.05 else f'{p:.2f}'))
L = ['\\begin{tabular}{l' + 'ccc' * 3 + '}', '\\toprule', ' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{MNAME[m]}}}' for m in MET) + ' \\\\',
     ''.join(f'\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}' for i in range(3)), 'Method & ' + ' & '.join(['Mean', 'Rank', '$p_{\\mathrm{Holm}}$'] * 3) + ' \\\\', '\\midrule']
for meth in order:
    cx = []
    for m in MET:
        c = out[m]['cells']; mv = out[m]['mean']; bm = max(mv.values()); br = min(c['avg_rank'].values())
        v = f"{mv[meth]:.1f}"; r = f"{c['avg_rank'][meth]:.2f}"
        cx += [f'\\textbf{{{v}}}' if abs(mv[meth] - bm) < 1e-9 else v, f'\\textbf{{{r}}}' if abs(c['avg_rank'][meth] - br) < 1e-9 else r,
               '--' if meth == 'AFS' else fmtp(c['holm'][meth]['p_holm'])]
    L.append(('\\afs' if meth == 'AFS' else meth) + ' & ' + ' & '.join(cx) + ' \\\\')
L.append('\\midrule')
L.append('Friedman $p$ & ' + ' & '.join(f"\\multicolumn{{3}}{{c}}{{{fmtp(out[m]['cells']['p_chi2'])}}}" for m in MET) + ' \\\\')
L.append('Iman--Davenport $p$ & ' + ' & '.join(f"\\multicolumn{{3}}{{c}}{{{fmtp(out[m]['cells']['p_FF'])}}}" for m in MET) + ' \\\\')
L += ['\\bottomrule', '\\end{tabular}']
open(f'{dp}/tables/tab_stats.tex', 'w').write('\n'.join(L) + '\n')

ABL = {'AFS': 'full', 'AFS_base': 'w/o uncertainty', 'AFS_unc': 'uncertainty only', 'AFS_pers': 'persistence only', 'AFS_rec': 'reconstruction only', 'AFS_pca': 'cross-channel only'}
out['ablation'] = {}
for m in ('VUS_ROC', 'VUS_PR'):
    A = R[R.ds.isin(DEV) & R.metodo.isin(list(ABL))].groupby(['ds', 'F', 'metodo'])[m].mean().unstack('metodo').rename(columns=ABL)
    if A.shape[1] < 2: continue
    ra = friedman_block(A, control='full'); Wa = wilcoxon_vs(A, control='full')
    out['ablation'][m] = dict(avg_rank=ra['avg'].round(3).to_dict(), p_chi2=ra['p_chi2'], wilcoxon=Wa.round(5).to_dict('index'))
    print(f'\n=== ablación {m}: Friedman p={ra["p_chi2"]:.2e}'); print(ra['avg'].round(2).to_string()); print(Wa.round(4).to_string())

V8 = pd.read_csv(fv8).groupby(['ds', 'F'])[list(MET)].mean(); V6 = R[R.metodo == 'AFS'].groupby(['ds', 'F'])[list(MET)].mean()
J = V6.join(V8, lsuffix='_v6', rsuffix='_v8').dropna(); out['v8_vs_v6'] = {}
for m in MET:
    d = J[f'{m}_v8'] - J[f'{m}_v6']; p = wilcoxon(d).pvalue
    out['v8_vs_v6'][m] = dict(n=len(d), v8_wins=int((d > 0).sum()), median_diff=float(d.median()), p=float(p))
print('\n=== v8 frente a v6:', json.dumps(out['v8_vs_v6'], indent=0))
json.dump(out, open(f'{do}/stats_summary.json', 'w'), indent=1, default=float)
print('\n'.join(L))

L2 = ['\\begin{tabular}{l' + 'ccc' * 3 + '}', '\\toprule', ' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{MNAME[m]}}}' for m in MET) + ' \\\\',
      ''.join(f'\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}' for i in range(3)), 'AFS vs. & ' + ' & '.join(['Wins', 'Med.\\ $\\Delta$', '$p_{\\mathrm{Holm}}$'] * 3) + ' \\\\', '\\midrule']
for meth in [o for o in order if o != 'AFS']:
    cx = []
    for m in MET:
        w = out[m]['wilcoxon_cells'][meth]; cx += [f"{w['wins']}/{w['n']}", f"{w['median_diff']:+.2f}", fmtp(w['p_holm'])]
    L2.append(meth + ' & ' + ' & '.join(cx) + ' \\\\')
L2 += ['\\bottomrule', '\\end{tabular}']
open(f'{dp}/tables/tab_wilcoxon_pub.tex', 'w').write('\n'.join(L2) + '\n'); print('\n'.join(L2))
