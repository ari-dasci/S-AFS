"""Figure of the paper: VUS-ROC and point-wise AUC-ROC per horizon (mean over the fifteen datasets and three seeds).
Usage: python analysis/fig_horizon_main.py <results dir> <out.pdf>
"""
import sys, pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R, OUT = sys.argv[1], sys.argv[2]
V = pd.read_csv(f'{R}/afs/runs_all_r3.csv'); E = pd.read_csv(f'{R}/evolve_r2_runs.csv')
V = pd.concat([V[V.method != 'EVOLVE_nonorm'], E[E.variant == 'nonorm'].assign(method='EVOLVE_nonorm')[['ds', 'F', 'seed', 'method', 'VUS_ROC']]])
X = pd.read_csv(f'{R}/afs/r4_all.csv'); X = pd.concat([X[X.method != 'EVOLVE'], pd.read_csv(f'{R}/afs/r4_pw_evolve.csv').assign(method='EVOLVE_official'), pd.read_csv(f'{R}/afs/r4_pw_evolve_nonorm.csv')])
V.loc[V.method == 'Random', 'method'] = 'rand_iid'
def byF(D, col):
    g = D.groupby(['method', 'F', 'ds'])[col].mean(); n = g.groupby(['method', 'F']).size(); assert (n.loc[['AFS']] == 15).all()
    return g.groupby(['method', 'F']).mean().unstack()
A, B = byF(V, 'VUS_ROC'), byF(X, 'AUC_ROC'); H = ['timesnet', 'patchtst', 'dlinear', 'itransformer']
for T in (A, B): T.loc['held'] = T.loc[H].mean()
S = [('AFS', 'AFS', '#c0392b', '-', 'o', 1.8), ('held', 'Held-score baselines (mean of four)', '#2e86c1', '-', 's', 1.1), ('EVOLVE_nonorm', 'EVOLVE, no window normalisation', '#7d3c98', '--', '^', 1.1),
     ('EVOLVE_official', 'EVOLVE', '#7d3c98', '-', '^', 1.1), ('redf', 'RED-F', '#239b56', '-', 'D', 1.0), ('fcm', 'FCM', '#b7950b', '-', 'v', 1.0), ('rand_iid', 'Random', '#7f8c8d', ':', None, 1.0)]
plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'axes.linewidth': 0.5, 'pdf.fonttype': 42})
fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.95), sharex=True); Fs = [32, 64, 128, 192]
for a, T, t in ((ax[0], A, 'VUS-ROC'), (ax[1], B, 'Point-wise AUC-ROC')):
    for k, lab, c, ls, mk, lw in S: a.plot(range(4), T.loc[k, Fs].values, color=c, ls=ls, marker=mk, ms=2.6, lw=lw, label=lab)
    a.set_xticks(range(4)); a.set_xticklabels(Fs); a.set_xlabel('Horizon $F$', labelpad=1); a.set_title(t, fontsize=7, pad=2); a.grid(alpha=0.25, lw=0.3); a.tick_params(length=2, width=0.4, pad=1.5)
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=2, frameon=False, fontsize=6, handlelength=2.2, columnspacing=1.0, labelspacing=0.25, bbox_to_anchor=(0.5, -0.01))
fig.subplots_adjust(left=0.085, right=0.995, top=0.93, bottom=0.42, wspace=0.22); fig.savefig(OUT); fig.savefig(OUT.replace('.pdf', '.png'), dpi=200)
print(A.loc[[s[0] for s in S], Fs].round(1).to_string()); print(B.loc[[s[0] for s in S], Fs].round(1).to_string())
