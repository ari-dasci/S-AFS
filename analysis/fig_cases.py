"""Figure and table of success and failure cases at the level of channels (F = 64, seed 2021). Row 1: most deviating
channels (z-score against the training data); row 2: components of AFS; row 3: percentile rank of the scores of AFS
and EVOLVE. Shading: labelled anomaly; vertical lines: forecast origins.
Usage: python -I analysis/fig_cases.py <data root> <results root> <paper dir> <out.csv>
"""
import sys, os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from case_lib import load, scores, prank, F

DR, RR, PAPER, OUT = sys.argv[1:5]
CASES = [
    ('PSM', 7062, 192, 512, 'sustained level shift'),
    ('SMD', 459547, 192, 448, 'multi-channel jump'),
    ('MSL', 2554, 192, 256, 'change before the onset'),
    ('SMD', 98846, 192, 192, 'short burst'),
    ('PSM', 44757, 192, 448, 'subtle offset'),
    ('SMD', 408134, 192, 448, 'intermittent spikes'),
]
COL = dict(rec='#2E6FAD', pca='#3C8D5A', unc='#C0662B', afs='#7A4FA0', evolve='#5B6270', anom='#C8343A')
CH = ['#1E2230', '#8C6D1F', '#39B4E6']
plt.rcParams.update({'font.size': 7, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
                     'xtick.major.size': 2, 'ytick.major.size': 2, 'legend.fontsize': 6, 'font.family': 'serif'})
cache, rows = {}, []
fig = plt.figure(figsize=(7.16, 6.9))
outer = fig.add_gridspec(2, 3, hspace=0.30, wspace=0.26, left=0.06, right=0.99, top=0.945, bottom=0.06); rowtop = {}
for j, (ds, a, before, after, title) in enumerate(CASES):
    if ds not in cache:
        tr, te, vs, names = load(DR, ds); mu, sd = tr[:vs].mean(0), tr[:vs].std(0); sd = np.where(sd < 1e-8, 1, sd)
        y, T, raw, rk = scores(RR, DR, ds)
        raw['r_base'] = raw['r_rec'] + raw['r_pca']; rk['r_base'] = prank(raw['r_base'])
        cache[ds] = ((te - mu) / sd, names, y, T, raw, rk)
    Z, names, y, T, raw, rk = cache[ds]
    b = a
    while b < y.size and y[b]: b += 1
    i0, i1 = a - before, min(y.size, a + after); t = np.arange(i0, i1) - a
    pre = np.abs(Z[max(0, a - 96):a]).mean(0); ev = np.abs(Z[a:min(b, a + 4 * F)]).mean(0)
    top = [k for k in np.argsort(-(ev - pre))[:3] if ev[k] - pre[k] > 0.05] or [int(np.argmax(ev))]
    tail = np.arange(b, min(y.size, b + F)); tail = tail[y[tail] == 0]
    r = dict(case=chr(97 + j), ds=ds, a=a, L=b - a, C=Z.shape[1], channels=' '.join(names[k] for k in top))
    for k in ('r', 'r_base', 'r_pers', 'r_unc', 'r_rec', 'r_pca', 'evolve'):
        r[f'{k}_ev'] = float(np.nanmean(rk[k][a:b])); r[f'{k}_tail'] = float(np.nanmean(rk[k][tail])) if tail.size else np.nan
    rows.append(r)
    inner = outer[j // 3, j % 3].subgridspec(3, 1, height_ratios=[1, 0.85, 0.85], hspace=0.08)
    ax = [fig.add_subplot(inner[k]) for k in range(3)]
    for c, k in enumerate(top):
        lab = names[k].replace('feature_', 'f').replace('ch', 'c') if ds != 'MSL' else 'channel 0'
        ax[0].plot(t, np.clip(Z[i0:i1, k], -12, 12), lw=0.6, color=CH[c], label=lab)
    ax[0].legend(loc='upper left', frameon=False, ncol=3, handlelength=1, columnspacing=0.8, borderaxespad=0.1)
    lo, hi = np.nanmin(np.clip(Z[i0:i1, top], -12, 12)), np.nanmax(np.clip(Z[i0:i1, top], -12, 12)); pad = 0.12 * (hi - lo + 1e-9)
    ax[0].set_ylim(lo - pad, hi + 0.45 * (hi - lo) + pad)
    for k, lab in [('r_rec', r'$r^{\mathrm{rec}}$'), ('r_pca', r'$r^{\mathrm{pca}}$'), ('r_unc', '$u$')]:
        ax[1].plot(t, raw[k][i0:i1], lw=0.6, color=COL[k[2:]], label=lab)
    ax[1].legend(loc='upper left', frameon=False, ncol=3, handlelength=1, columnspacing=0.8, borderaxespad=0.1)
    v = np.concatenate([raw[k][i0:i1] for k in ('r_rec', 'r_pca', 'r_unc')]); lo, hi = np.nanpercentile(v, 0.5), np.nanmax(v)
    ax[1].set_ylim(lo - 0.1 * (hi - lo), hi + 0.45 * (hi - lo))
    ax[2].plot(t, rk['r'][i0:i1], lw=0.8, color=COL['afs'], label='AFS')
    ax[2].plot(t, rk['evolve'][i0:i1], lw=0.6, color=COL['evolve'], label='EVOLVE')
    ax[2].set_ylim(-0.02, 1.3); ax[2].set_yticks([0, 0.5, 1])
    ax[2].legend(loc='upper left', frameon=False, ncol=2, handlelength=1, columnspacing=0.8, borderaxespad=0.1)
    for x in ax:
        x.fill_between(t, 0, 1, where=y[i0:i1] > 0, color=COL['anom'], alpha=0.13, lw=0, transform=x.get_xaxis_transform(), step='mid')
        for o in range(T + ((i0 - T) // F + 1) * F, i1, F): x.axvline(o - a, color='0.8', lw=0.4, zorder=0)
        x.set_xlim(t[0], t[-1])
    for x in ax[:2]: x.tick_params(labelbottom=False)
    ax[2].set_xlabel('steps from the labelled onset', labelpad=1)
    if j % 3 == 0:
        ax[0].set_ylabel('z-score', labelpad=1); ax[1].set_ylabel('component', labelpad=1); ax[2].set_ylabel('rank', labelpad=1)
    ax[0].set_title(f'({chr(97 + j)}) {ds}: {title}', fontsize=7, loc='left', pad=2)
    rowtop.setdefault(j // 3, ax[0].get_position().y1)
fig.text(0.005, rowtop[0] + 0.032, 'Successes', fontsize=8, fontweight='bold', va='center')
fig.text(0.005, rowtop[1] + 0.032, 'Failures', fontsize=8, fontweight='bold', va='center')
os.makedirs(f'{PAPER}/figures', exist_ok=True)
fig.savefig(f'{PAPER}/figures/fig_cases.pdf'); fig.savefig(f'{PAPER}/figures/fig_cases.png', dpi=200)
df = pd.DataFrame(rows); df.to_csv(OUT, index=False)
pd.set_option('display.width', 250); print(df.round(2).to_string())
