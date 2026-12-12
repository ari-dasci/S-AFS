"""Summary of the half-split check of the per-cell configuration selection (supplementary material). It reads the outputs
of evaluation/half_val.py, keeps the datasets with events in both halves of the test series and compares, on the second
half, the default configuration, the configuration chosen on the first half and the configuration chosen on the second
half itself. AFS uses the mean of its three seeds and EVOLVE seed 2021. The choice rule is that of the selection:
best mean rank in VUS-ROC and VUS-PR within the grid, ties broken by VUS-PR. Datasets are compared with the Wilcoxon test.
Usage: python -I analysis/half_summary.py <repo root>
"""
import sys, os, glob, warnings, pandas as pd
from scipy.stats import wilcoxon
warnings.filterwarnings('ignore')
root = sys.argv[1]; MET = ['VUS_ROC', 'VUS_PR']; COLS = [f'{h}_{m}' for h in ('h1', 'h2') for m in MET]
H = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(root, 'results', 'afs', 'half_r4', 'half_*.csv')))],
              ignore_index=True)
both = H.groupby('ds').apply(lambda g: (g.h1_pos > 0).all() and (g.h2_pos > 0).all())
D = sorted(both[both].index); print('datasets with events in both halves:', len(D), D, '| excluded:', sorted(both[~both].index))
X = H[H.ds.isin(D)].groupby(['method', 'ds', 'F', 'variant'])[COLS].mean().reset_index()


def choose(G, h):
    G = G.copy(); G['rk'] = sum(G[f'{h}_{m}'].rank(ascending=False) for m in MET) / 2
    return G.sort_values(['rk', f'{h}_VUS_PR'], ascending=[True, False]).iloc[0]


R = []
for (meth, ds, F), G in X.groupby(['method', 'ds', 'F']):
    G = G.dropna(subset=COLS); d = G[G.variant == ('AFS' if meth == 'AFS' else 'official')]
    if d.empty: continue
    d, c1, c2 = d.iloc[0], choose(G, 'h1'), choose(G, 'h2')
    R.append(dict(method=meth, ds=ds, F=F, **{f'{k}_{m}': r[f'h2_{m}'] for k, r in (('def', d), ('c1', c1), ('c2', c2)) for m in MET}))
R = pd.DataFrame(R)
for meth in ('EVOLVE', 'AFS'):
    r = R[R.method == meth]
    print(f'{meth}: gain over the default configuration on the second half, choosing on the second half '
          f'{(r.c2_VUS_ROC - r.def_VUS_ROC).mean():.1f} VUS-ROC and {(r.c2_VUS_PR - r.def_VUS_PR).mean():.1f} VUS-PR; '
          f'choosing on the first half {(r.c1_VUS_ROC - r.def_VUS_ROC).mean():.1f} and {(r.c1_VUS_PR - r.def_VUS_PR).mean():.1f}')
P = R.pivot_table(index=['ds', 'F'], columns='method', values=[f'{k}_{m}' for k in ('c1', 'c2') for m in MET]).dropna()
P = P.groupby(level=0).mean()
for k, lab in (('c1', 'chosen on the first half'), ('c2', 'chosen on the second half')):
    for m in MET:
        a, e = P[(f'{k}_{m}', 'AFS')], P[(f'{k}_{m}', 'EVOLVE')]
        print(f'{lab}, {m}: AFS {a.mean():.1f} against EVOLVE {e.mean():.1f}, AFS better on {(a > e).sum()}/{len(a)} datasets, '
              f'p={wilcoxon(a, e).pvalue:.3f}')
