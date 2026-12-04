"""Variants of the validity gate of AFS v10 from the saved outputs, without retraining: point-wise AUC and AUC
stratified by lead time.
Usage: python analysis/gate_variants.py <repo root> <out.csv>
"""
import sys, os, numpy as np, pandas as pd
root, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(root, 'analysis'))
from case_lib import labels, full
DR, RR = os.path.join(root, 'data'), os.path.join(root, 'results')
DEV = ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis']; HO = ['CalIt2', 'NYC', 'ECG', 'PUMP', 'CICIDS', 'Creditcard']
def auc(pos, neg):
    if pos.size == 0 or neg.size == 0: return np.nan
    nor = np.sort(neg); return 100 * float(((np.searchsorted(nor, pos, 'left') + np.searchsorted(nor, pos, 'right')) / 2 / nor.size).mean())
def strat(v, part, g, bins):
    acc, w = 0.0, 0
    for b in range(8):
        pg, pn = (part == g) & (bins == b), (part == 0) & (bins == b)
        if pg.sum() and pn.sum(): acc += auc(v[pg], v[pn]) * pg.sum(); w += pg.sum()
    return acc / w if w else np.nan
def pval(x, ref): ref = np.sort(ref); return (1 + len(ref) - np.searchsorted(ref, x, 'left')) / (1 + len(ref))
rows = []
for ds in DEV + HO:
    for F in (32, 64, 128, 192):
        for s in (2021, 2022, 2023):
            z = np.load(f'{RR}/afs/afs_{ds}_F{F}_s{s}_v10.npz'); z6 = np.load(f'{RR}/afs/afs_{ds}_F{F}_s{s}_v6v.npz')
            T = int(z['T']); y = labels(DR, ds, z6); n = y.size; no = z['r'].shape[0]
            st = z['estado_suma_ewm16'].astype(float); ref = z['state_ref_va'].astype(float)
            g = {'g_val': z['gate_te'].astype(float), 'g_test': pval(st, st),
                 'g_causal': np.array([pval(st[i:i + 1], np.r_[ref, st[:i]])[0] for i in range(no)])}
            g['g_half'] = (1 + g['g_val']) / 2
            pers, corr = z['r_pers'], z['r_corr']
            comp = {'v6': z6['r']}
            for k, gk in g.items():
                comp[f'{k}+u'] = pers + gk[:, None] * corr + z['r_unc']; comp[f'{k}+lt'] = pers + gk[:, None] * corr + z['r_unc_lt']
            sc = {k: full(v, n, T) for k, v in comp.items()}
            tpos = full(np.tile(np.arange(1, F + 1), (no, 1)), n, T)
            m = ~np.isnan(sc['v6']); idx = np.where(m)[0]; i0, i1 = idx[0], idx[-1] + 1
            part = np.full(n, -1); part[i0:i1] = 0
            d = np.diff(np.r_[0, y[i0:i1], 0]); a_, b_ = np.where(d == 1)[0] + i0, np.where(d == -1)[0] + i0
            for a, b in zip(a_, b_):
                oa = T + ((a - T) // F) * F; part[a:min(b, oa + F)] = 1; part[min(b, oa + F):b] = 2
            bins = np.minimum((np.nan_to_num(tpos, nan=1) - 1) * 8 // F, 7).astype(int)
            r = dict(ds=ds, F=F, seed=s, gtest_med=float(np.median(g['g_test'])), gcaus_med=float(np.median(g['g_causal'])))
            for k, v in sc.items():
                r[f'{k}_on'], r[f'{k}_pe'] = strat(v, part, 1, bins), strat(v, part, 2, bins)
                mm = part >= 0; yy = (part[mm] > 0).astype(int); r[f'{k}_auc'] = auc(v[mm][yy == 1], v[mm][yy == 0])
            rows.append(r)
df = pd.DataFrame(rows); df.to_csv(out, index=False)
g = df.groupby('ds').mean(numeric_only=True).reindex(DEV + HO)
pd.set_option('display.width', 250)
for suf, name in (('_auc', 'AUC puntual'), ('_on', 'inicio'), ('_pe', 'persistencia')):
    t = g[[c for c in g.columns if c.endswith(suf)]]; t.columns = [c[:-len(suf)] for c in t.columns]
    t.loc['dev MSL-PSM-SMD'] = t.loc[['MSL', 'PSM', 'SMD']].mean(); t.loc['media bench'] = t.loc[DEV].mean(); t.loc['media adic'] = t.loc[HO].mean(); t.loc['media 12'] = t.loc[DEV + HO].mean()
    print(f'\n== {name}'); print(t.round(1).to_string())
print(g[['gtest_med', 'gcaus_med']].round(2).to_string())
