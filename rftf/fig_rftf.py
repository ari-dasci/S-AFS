"""Figure of the RFTF case study: for three experiments, the deviation of each channel from the first 26 pulses (top) and
the warning value of AFS and EVOLVE at each origin, rescaled with their validation scores (bottom).
Usage: python rftf/fig_rftf.py <AFS dir> <EVOLVE dir> <RFTF data dir> <out prefix> [F=32] [seed=2021] [tests=1,8,19] [tag=_v6v]
"""
import sys, json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
dafs, devo, dd, out = sys.argv[1:5]; F = int(sys.argv[5]) if len(sys.argv) > 5 else 32; seed = int(sys.argv[6]) if len(sys.argv) > 6 else 2021
tests = [int(t) for t in (sys.argv[7] if len(sys.argv) > 7 else '1,8,19').split(',')]
TAG = sys.argv[8] if len(sys.argv) > 8 else '_v6v'
m = json.load(open(f'{dd}/RFTF_meta.json')); X = np.load(f'{dd}/RFTF_test.npy'); L = m['L']; B = m['bounds']; PER = m['pulse_period_s']
A = np.load(f'{dafs}/afs_RFTF_F{F}_s{seed}{TAG}.npz'); E = np.load(f'{devo}/evolve_RFTF_official_F{F}_s{seed}.npz'); T = int(A['T'])
W = {}
for name, s, v in [('AFS', A['r'], A['val_rec'] + A['val_pca'] + A['val_unc']), ('EVOLVE', E['post_test'], E['post_val'])]:
    w, vv = s.mean(1), v.mean(1); med, q = np.median(vv), np.percentile(vv, 99); W[name] = ((w - med) / (q - med), 1.0)
o = T + F * np.arange(len(W['AFS'][0]))
plt.rcParams.update({'font.size': 8})
fig = plt.figure(figsize=(10, 4.2)); gs = fig.add_gridspec(2, len(tests) + 1, height_ratios=[1, 1.1], width_ratios=[1] * len(tests) + [0.035], wspace=0.25, hspace=0.12)
ax = np.array([[fig.add_subplot(gs[r, j]) for j in range(len(tests))] for r in range(2)]); cax = fig.add_subplot(gs[0, -1])
for j in range(len(tests)): ax[0, j].sharex(ax[1, j]); ax[0, j].tick_params(labelbottom=False)
for j, k in enumerate(tests):
    a, b = B[k - 1], B[k]; P = X[a:b].reshape(-1, L, X.shape[1]); n = len(P); on = m['tests'][k - 1]['onset_pulse']
    ref = P[:on]; d = np.sqrt(((P - ref.mean(0)) ** 2).mean(1)) / (ref.std(0).mean(0) + 1e-9)
    im = ax[0, j].imshow(np.maximum(d.T, 0.3), aspect='auto', cmap='magma', norm=LogNorm(0.3, 300), extent=(0, n * PER, 11.5, -0.5), interpolation='nearest')
    ax[0, j].set_yticks(range(12)); ax[0, j].set_yticklabels(m['channels'] if j == 0 else [], fontsize=5.5)
    ax[0, j].axvline(on * PER, color='#39b4e6', lw=1, ls='--'); ax[0, j].set_title(f'Experiment {k}', fontsize=8)
    inside = (o - T >= a) & (o + F <= b)
    for name, col, mk in [('AFS', '#7A4FA0', 'o'), ('EVOLVE', '#5B6270', 's')]:
        w, thr = W[name]; t = (o[inside] - a) / L * PER
        ax[1, j].plot(t, w[inside], marker=mk, ms=2.5, lw=1, color=col, label=name)
    ax[1, j].axhline(1, color='k', lw=0.6, ls=':'); ax[1, j].axvline(on * PER, color='#39b4e6', lw=1, ls='--')
    ax[1, j].set_yscale('symlog', linthresh=1); ax[1, j].set_xlabel('time in the experiment (s)'); ax[1, j].grid(alpha=0.3, lw=0.4)
    ax[1, j].spines[['top', 'right']].set_visible(False); ax[1, j].set_ylim(-1.5, None); ax[1, j].set_xlim(0, n * PER)
ax[1, 0].set_ylabel('warning (1 = threshold)'); ax[1, -1].legend(frameon=False, fontsize=7, loc='lower right', ncol=2)
cb = fig.colorbar(im, cax=cax); cb.set_label('channel deviation', fontsize=7)
fig.savefig(f'{out}.pdf', bbox_inches='tight'); fig.savefig(f'{out}.png', dpi=150, bbox_inches='tight'); print('ok', out)
