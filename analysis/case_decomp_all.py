"""Point-wise AUC-ROC split into onset and persistence for every available run of AFS (v6) and EVOLVE.
Usage: python -I analysis/case_decomp_all.py <data root> <results root> <out runs.csv> <out.tex>
"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from case_lib import labels, full
DR, RR, OUT, TEX = sys.argv[1:5]
DSS = ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis']
KEYS = [('r', 'AFS'), ('r_base', 'w/o unc.'), ('r_pers', 'persistence'), ('r_unc', 'unc. only'), ('r_rec', 'rec. only'), ('r_pca', 'cross-ch. only'), ('evolve', 'EVOLVE')]


def evolve_path(ds, F, s):
    for p in (f'{RR}/evolve_F/evolve_{ds}_official_F{F}_s{s}.npz', f'{RR}/evolve_tab/evolve_{ds}_official_F{F}_s{s}.npz',
              f'{RR}/evolve/evolve_{ds}_s{s}.npz' if F == 128 else ''):
        if p and os.path.exists(p): return p


rows = []
for ds in DSS:
    for F in (32, 64, 128, 192):
        for s in (2021, 2022, 2023):
            fa, fe = f'{RR}/afs/afs_{ds}_F{F}_s{s}_v6.npz', evolve_path(ds, F, s)
            if not os.path.exists(fa): continue
            z = np.load(fa); T = int(z['T']); y = labels(DR, ds, z); n = y.size
            sc = {k: full(z[k], n, T) for k in ('r', 'r_rec', 'r_pca', 'r_unc', 'r_pers')}; sc['r_base'] = sc['r_rec'] + sc['r_pca']
            if fe:
                ze = np.load(fe); assert int(ze['F']) == F and ze['test_label'].size == n
                sc['evolve'] = full(ze['post_test'], n, int(ze['T']))
            m = ~np.isnan(sc['r']); idx = np.where(m)[0]; i0, i1 = idx[0], idx[-1] + 1
            part = np.full(n, -1); part[i0:i1] = 0
            d = np.diff(np.r_[0, y[i0:i1], 0]); st, en = np.where(d == 1)[0] + i0, np.where(d == -1)[0] + i0
            for a, b in zip(st, en):
                oa = T + ((a - T) // F) * F; part[a:min(b, oa + F)] = 1; part[min(b, oa + F):b] = 2
            r = dict(ds=ds, F=F, seed=s, has_evolve=fe is not None, share_onset=(part == 1).sum() / (part > 0).sum())
            for k, _ in KEYS:
                if k not in sc: continue
                v = sc[k]; nor = np.sort(v[part == 0])
                au = lambda w: 100 * float(((np.searchsorted(nor, w, 'left') + np.searchsorted(nor, w, 'right')) / 2 / nor.size).mean())
                r[f'{k}_all'], r[f'{k}_on'], r[f'{k}_pe'] = au(v[part > 0]), au(v[part == 1]), au(v[part == 2])
            rows.append(r); print(ds, F, s, 'evolve' if fe else '-', {k: round(r.get(f'{k}_all', np.nan), 1) for k, _ in KEYS}, flush=True)
df = pd.DataFrame(rows); df.to_csv(OUT, index=False)
g = df.groupby('ds', sort=False).mean(numeric_only=True).reindex(DSS); ne = df.groupby('ds').has_evolve.sum().reindex(DSS)
avg = g.mean()
pd.set_option('display.width', 250); print(g.round(1).to_string()); print(ne.to_string())
m = df[df.has_evolve]; gm = m.groupby('ds').mean(numeric_only=True).reindex(DSS); gm.loc['Average'] = gm.mean()
nrun = m.groupby('ds').size().reindex(DSS)
VAR = [('r', '\\afs'), ('r_base', 'w/o future uncertainty'), ('r_pers', 'persistence only'), ('r_unc', 'future uncertainty only'), ('evolve', 'EVOLVE (ours)')]
C = DSS + ['Average']
L = ['\\begin{tabular}{l' + 'c' * len(C) + '}', '\\toprule', 'Part / variant & ' + ' & '.join(C) + ' \\\\', '\\midrule',
     'Runs & ' + ' & '.join([str(int(nrun[d])) for d in DSS] + [str(int(nrun.sum()))]) + ' \\\\',
     'Onset steps (\\%) & ' + ' & '.join(f'{100 * gm.loc[c, "share_onset"]:.0f}' for c in C) + ' \\\\']
for part, lab in (('on', 'Onset'), ('pe', 'Persistence')):
    L.append('\\midrule'); L.append(f'\\multicolumn{{{len(C) + 1}}}{{l}}{{\\emph{{{lab}}}}} \\\\')
    best = {c: max(gm.loc[c, f'{k}_{part}'] for k, _ in VAR) for c in C}
    for k, lab2 in VAR:
        cells = []
        for c in C:
            v = gm.loc[c, f'{k}_{part}']; t = f'{v:.1f}'
            cells.append(f'\\textbf{{{t}}}' if abs(v - best[c]) < 1e-9 else t)
        L.append(f'{lab2} & ' + ' & '.join(cells) + ' \\\\')
L += ['\\bottomrule', '\\end{tabular}']
open(TEX, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
gm.round(2).to_csv(OUT.replace('.csv', '_matched_means.csv'))
