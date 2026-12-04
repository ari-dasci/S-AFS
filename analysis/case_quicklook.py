"""Quick plots of candidate events.
Usage: python -I analysis/case_quicklook.py <data root> <results root> <out dir> DS:a [DS:a ...]
"""
import sys, os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from case_lib import load, scores, F

DR, RR, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True)
cache = {}
for spec in sys.argv[4:]:
    ds, a = spec.split(':'); a = int(a)
    if ds not in cache:
        tr, te, vs, names = load(DR, ds); mu, sd = tr[:vs].mean(0), tr[:vs].std(0); sd = np.where(sd < 1e-8, 1, sd)
        cache[ds] = ((te - mu) / sd, names, *scores(RR, DR, ds))
    Z, names, y, T, raw, rk = cache[ds]
    b = a
    while b < y.size and y[b]: b += 1
    L = b - a; i0 = max(T, a - 3 * F); i1 = min(y.size, b + 3 * F) if L < 6 * F else min(y.size, a + 6 * F)
    pre = np.abs(Z[max(0, a - 96):a]).mean(0); ev = np.abs(Z[a:min(b, a + 4 * F)]).mean(0)
    top = np.argsort(-(ev - pre))[:3]
    fig, ax = plt.subplots(3, 1, figsize=(9, 6), sharex=True)
    t = np.arange(i0, i1)
    for k in top: ax[0].plot(t, np.clip(Z[i0:i1, k], -15, 15), lw=.8, label=f'{names[k]} Δ={ev[k]-pre[k]:.1f}')
    ax[0].legend(fontsize=6)
    for k, c in [('r_rec', 'C0'), ('r_pca', 'C2'), ('r_unc', 'C1')]: ax[1].plot(t, raw[k][i0:i1], c, lw=.8, label=k)
    ax[1].legend(fontsize=6)
    ax[2].plot(t, rk['r'][i0:i1], 'C4', lw=1, label='AFS rank'); ax[2].plot(t, rk['evolve'][i0:i1], 'k', lw=.8, label='EVOLVE rank'); ax[2].legend(fontsize=6)
    for x in ax:
        x.fill_between(t, 0, 1, where=y[i0:i1] > 0, color='r', alpha=.12, transform=x.get_xaxis_transform(), step='mid')
        for o in range(T + ((i0 - T) // F) * F, i1, F): x.axvline(o, color='0.85', lw=.5, zorder=0)
    ax[0].set_title(f'{ds} a={a} L={L} C={Z.shape[1]}')
    fig.tight_layout(); fig.savefig(f'{OUT}/{ds}_{a}.png', dpi=80); plt.close(fig)
    print(spec, 'L', L, 'top', [names[k] for k in top])
