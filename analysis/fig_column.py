"""Column-width figures for the IEEEtran template: critical difference diagrams and metrics per horizon.
Usage: python -I analysis/fig_column.py <stats_summary.json> <runs_all.csv> <paper dir>
"""
import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt

ST, RUNS, DP = sys.argv[1:4]
MNAME = {'VUS_ROC': 'VUS-ROC', 'VUS_PR': 'VUS-PR', 'AFF_best': 'AFF-F1'}
DEV = ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis']; HO = ['CalIt2', 'NYC', 'ECG', 'PUMP', 'CICIDS', 'Creditcard']
plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
                     'xtick.major.size': 2, 'ytick.major.size': 2})


def cd_diagram(ax, avg, cd, title):
    names, vals = list(avg), [avg[n] for n in avg]; k = len(vals); lo, hi = 1, k
    ax.set_xlim(lo - 4.35, hi + 3.0); ax.set_ylim(0, 1.04); ax.axis('off')
    ax.hlines(0.8, lo, hi, color='k', lw=0.7)
    for t in range(lo, hi + 1): ax.vlines(t, 0.78, 0.82, color='k', lw=0.7); ax.text(t, 0.85, str(t), ha='center', fontsize=6)
    ax.hlines(1.0, lo, lo + cd, color='k', lw=1.2); ax.vlines([lo, lo + cd], 0.98, 1.02, color='k', lw=0.8)
    ax.text(lo + cd + 0.15, 1.0, f'CD = {cd:.2f}', ha='left', va='center', fontsize=6)
    half = (k + 1) // 2
    for i, (n, v) in enumerate(zip(names, vals)):
        left = i < half; y = 0.6 - 0.12 * (i if left else (k - 1 - i)); x = lo - 0.25 if left else hi + 0.25
        afs = n == 'AFS'
        ax.plot([v, v, x], [0.8, y, y], color='#7A4FA0' if afs else '0.35', lw=0.7)
        ax.text(x + (-0.08 if left else 0.08), y, f'{n.replace("$^\\dagger$", "†")} ({v:.2f})', ha='right' if left else 'left', va='center',
                fontsize=6, fontweight='bold' if afs else 'normal')
    groups = []
    for i in range(k):
        j = max(jj for jj in range(i, k) if vals[jj] - vals[i] <= cd)
        if j > i and not any(a <= i and j <= b for a, b in groups): groups.append((i, j))
    for g, (a, b) in enumerate(groups): ax.hlines(0.755 - 0.045 * g, vals[a] - 0.05, vals[b] + 0.05, color='k', lw=1.4)
    ax.set_title(title, fontsize=7, pad=1)


S = json.load(open(ST))
fig, axs = plt.subplots(3, 1, figsize=(3.5, 4.1))
for ax, m in zip(axs, MNAME):
    c = S[m]['cells']; avg = dict(sorted(c['avg_rank'].items(), key=lambda kv: kv[1]))
    pf = 'p < 1e-4' if c['p_chi2'] < 1e-4 else f'p = {c["p_chi2"]:.3f}'
    cd_diagram(ax, avg, c['cd'], f'{MNAME[m]} (Friedman {pf})')
fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.01, hspace=0.25)
fig.savefig(f'{DP}/figures/fig_cd.pdf'); fig.savefig(f'{DP}/figures/fig_cd.png', dpi=200)

R = pd.read_csv(RUNS)
fig, ax = plt.subplots(1, 3, figsize=(3.5, 1.5))
for j, m in enumerate(MNAME):
    for met, col, mk in [('AFS', '#7A4FA0', 'o'), ('EVOLVE', '#5B6270', 's')]:
        y = [R[(R.metodo == met) & (R.F == F) & R.ds.isin(DEV + HO)].groupby('ds')[m].mean().mean() for F in (32, 64, 128, 192)]
        ax[j].plot([32, 64, 128, 192], y, marker=mk, color=col, label=met, lw=1.0, ms=2.5)
    ax[j].set_xticks([32, 64, 128, 192]); ax[j].tick_params(axis='x', labelsize=5.5); ax[j].tick_params(axis='y', labelsize=6)
    ax[j].set_xlabel('horizon $F$', labelpad=1); ax[j].set_title(MNAME[m], fontsize=7, pad=2)
    ax[j].grid(alpha=0.3, lw=0.4); ax[j].spines[['top', 'right']].set_visible(False)
ax[2].legend(frameon=False, fontsize=6, handlelength=1.2, loc='lower left')
fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.25, wspace=0.42)
fig.savefig(f'{DP}/figures/fig_horizon.pdf'); fig.savefig(f'{DP}/figures/fig_horizon.png', dpi=200)
print('ok')
