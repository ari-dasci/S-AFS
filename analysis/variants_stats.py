"""Multiple statistical comparison of AFS (v6) against the alternative designs evaluated on the fifteen datasets and three
seeds, from the per-run evaluations.
Usage: python -I analysis/variants_stats.py <repo root> [out.csv]
"""
import sys, os, glob, numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, rankdata
root = sys.argv[1]; R = os.path.join(root, 'results', 'afs')
NAME = {'afs': 'AFS (v6)', 'zval': 'AFS (v6-Z)', 'rank_val': 'AFS (v6-RV)', 'rank_test': 'AFS (v6-RT)', 'ecdf_causal': 'AFS (v6-E)', 'v6x2b': 'AFS (v6-X2)'}
EXTRA = {'v6xb': ('v6xb', 'AFS (v6-X)'), 'v6s': ('v6s', 'AFS (v6-S)'), 'v6fbolt': ('v6fbolt', 'AFS (v6-F)'), 'v6p': ('v6p99', 'AFS (v6-P)'),
         'ssl': ('ssl', 'AFS (SSL)'), 'ssl2': ('ssl2+v6', 'SS-AFS')}
rd = lambda pat: pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(R, pat))], ignore_index=True)
A = rd('comb_r3/comb_*.csv'); B = rd('comb2_r3/comb2_*.csv'); C = rd('v7_r3/v6x2b_*.csv')
B = B[B.variant == 'ecdf_causal']; C = C[C.variant == 'v6x2b']
parts = [A, B, C]
for tag, (var, nm) in EXTRA.items():
    fs = glob.glob(os.path.join(R, 'v7_r3', f'{tag}_*.csv'))
    E = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame(columns=['variant'])
    E = E[E.variant == var].drop_duplicates(['ds', 'F', 'seed'])
    if len(E) == 180: parts.append(E.assign(variant=tag)); NAME[tag] = nm
    else: print(f'{nm}: {len(E)} de 180 ejecuciones evaluadas, no entra todavía')
D = pd.concat(parts, ignore_index=True)
cnt = D.groupby('variant').size(); print('ejecuciones por variante:', cnt.to_dict()); assert (cnt == 180).all(), 'faltan ejecuciones'
QA = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268}
rows = []
for m in ['VUS_ROC', 'VUS_PR', 'AFF_best']:
    P = D.groupby(['ds', 'variant'])[m].mean().unstack()[list(NAME)].dropna()
    k, N = P.shape[1], P.shape[0]; rk = np.vstack([rankdata(-r) for r in P.values]).mean(0)
    fr = friedmanchisquare(*[P[c].values for c in P.columns]).pvalue; cd = QA[k] * np.sqrt(k * (k + 1) / (6 * N))
    ps = {c: wilcoxon(P['afs'], P[c]).pvalue for c in P.columns if c != 'afs'}
    order = sorted(ps, key=ps.get); holm, run = {}, 0.0
    for i, c in enumerate(order): run = max(run, min(1.0, (len(order) - i) * ps[c])); holm[c] = run
    print(f'\n== {m}: {N} conjuntos, Friedman p = {fr:.3g}, diferencia crítica de Nemenyi = {cd:.2f}')
    for j, c in enumerate(P.columns):
        w = int((P['afs'] > P[c]).sum()) if c != 'afs' else None
        print(f'  {NAME[c]:13s} media {P[c].mean():6.2f}  rango medio {rk[j]:.2f}' + ('' if c == 'afs' else
              f'  AFS (v6) gana en {w}/{N}  Wilcoxon p {ps[c]:.3g}  Holm {holm[c]:.3g}  dif. rango {rk[j] - rk[0]:+.2f}'))
        rows.append(dict(metric=m, variant=NAME[c], n_ds=N, mean=P[c].mean(), avg_rank=rk[j], friedman_p=fr, nemenyi_cd=cd,
                         v6_wins=w, wilcoxon_p=ps.get(c), holm_p=holm.get(c)))
if len(sys.argv) > 2: pd.DataFrame(rows).to_csv(sys.argv[2], index=False); print('\nguardado', sys.argv[2])
