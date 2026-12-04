"""Point-wise AUC and AUC stratified by lead time (onset and persistence) of the control variants on the 72 runs of AFS on
the benchmarks.
Usage: python analysis/strat_ctrl.py <repo root with data/ and results/afs/> <out.csv>
"""
import sys, os, numpy as np, pandas as pd
root, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(root, 'analysis'))
from case_lib import labels, full
DR, RR = os.path.join(root, 'data'), os.path.join(root, 'results')
DSS = ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis']
def auc(pos, neg):
    if pos.size == 0 or neg.size == 0: return np.nan
    nor = np.sort(neg); return 100 * float(((np.searchsorted(nor, pos, 'left') + np.searchsorted(nor, pos, 'right')) / 2 / nor.size).mean())
def strat(v, part, g, bins):
    acc, w = 0.0, 0
    for b in range(8):
        pg, pn = (part == g) & (bins == b), (part == 0) & (bins == b)
        if pg.sum() and pn.sum(): acc += auc(v[pg], v[pn]) * pg.sum(); w += pg.sum()
    return acc / w if w else np.nan
rows = []
for ds in DSS:
    for F in (32, 64, 128, 192):
        for s in (2021, 2022, 2023):
            z = np.load(f'{RR}/afs/afs_{ds}_F{F}_s{s}_v6.npz'); T = int(z['T']); y = labels(DR, ds, z); n = y.size
            base, u = z['r_rec'] + z['r_pca'], z['r_unc']; no = u.shape[0]
            held = np.repeat(z['estado_suma_ewm16'][:, None], F, 1); ubar = np.tile(u.mean(0), (no, 1))
            comp = {'AFS': z['r'], 'base': base, 'ubar': base + ubar, 'uperm': base + u[np.random.default_rng(0).permutation(no)],
                    'udet': base + u - u.mean(0), 'held': held, 'held_ubar': held + ubar, 'held_u': held + u,
                    'held_noise': held + np.random.default_rng(1).normal(0, (z['r'] - z['r_pers']).std(), held.shape), 'pers': z['r_pers']}
            sc = {k: full(v, n, T) for k, v in comp.items()}
            tpos = full(np.tile(np.arange(1, F + 1), (no, 1)), n, T)
            m = ~np.isnan(sc['AFS']); idx = np.where(m)[0]; i0, i1 = idx[0], idx[-1] + 1
            part = np.full(n, -1); part[i0:i1] = 0
            d = np.diff(np.r_[0, y[i0:i1], 0]); st, en = np.where(d == 1)[0] + i0, np.where(d == -1)[0] + i0
            for a, b in zip(st, en):
                oa = T + ((a - T) // F) * F; part[a:min(b, oa + F)] = 1; part[min(b, oa + F):b] = 2
            bins = np.minimum((np.nan_to_num(tpos, nan=1) - 1) * 8 // F, 7).astype(int)
            r = dict(ds=ds, F=F, seed=s)
            for k, v in sc.items():
                r[f'{k}_on_s'], r[f'{k}_pe_s'] = strat(v, part, 1, bins), strat(v, part, 2, bins)
                mm = part >= 0; yy = (part[mm] > 0).astype(int); r[f'{k}_auc'] = auc(v[mm][yy == 1], v[mm][yy == 0])
            rows.append(r); print(ds, F, s, flush=True)
df = pd.DataFrame(rows); df.to_csv(out, index=False)
g = df.groupby('ds').mean(numeric_only=True).drop(columns=['F', 'seed'])
for suf, name in (('_auc', 'AUC puntual'), ('_on_s', 'inicio (estratificado)'), ('_pe_s', 'persistencia (estratificado)')):
    t = g[[c for c in g.columns if c.endswith(suf)]]; t.columns = [c[:-len(suf)] for c in t.columns]
    t.loc['media'] = t.mean(); print(f'\n== {name}'); print(t.round(1).to_string())
