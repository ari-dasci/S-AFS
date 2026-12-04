"""Per-event analysis of AFS and EVOLVE on the six benchmarks (F = 64, seed 2021), used to choose the success and failure
cases: percentile rank of each score on the onset and persistence steps of each event.
Usage: python -I analysis/case_events.py <data root> <results root> <out.csv>
"""
import sys, os, json, numpy as np, pandas as pd
from scipy.stats import rankdata

DR, RR, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
F, SEED = 64, 2021
EV = {'MSL': 'evolve_F', 'PSM': 'evolve_F', 'SMD': 'evolve_F', 'SWAN': 'evolve_tab', 'GECCO': 'evolve_tab', 'Genesis': 'evolve_tab'}


def labels(ds, z):
    if 'test_label' in z.files: return z['test_label'].astype(int)
    if ds == 'PSM': return pd.read_csv(f'{DR}/PSM/test_label.csv').values[:, 1].astype(int)
    y = np.load(f'{DR}/{ds}/{ds}_test_label.npy').astype(int)
    if ds == 'MSL':
        E = json.load(open(f'{DR}/MSL/entities.json')); b = np.cumsum([0] + [n for _, n in E['test']])
        segs = {nm: y[b[k]:b[k + 1]] for k, (nm, n) in enumerate(E['test'])}; y = np.concatenate([segs[k] for k in sorted(segs)])
    return y


def full(s, n, T):
    e = np.full(n, np.nan); v = s.reshape(-1); e[T:T + v.size] = v; return e


def prank(e):
    r = np.full(e.size, np.nan); m = ~np.isnan(e); r[m] = (rankdata(e[m]) - 1) / (m.sum() - 1); return r


def mean(a, i, j):
    i, j = max(i, 0), min(j, a.size); v = a[i:j]; v = v[~np.isnan(v)]; return float(v.mean()) if v.size else np.nan


rows = []
for ds, sub in EV.items():
    z = np.load(f'{RR}/afs/afs_{ds}_F{F}_s{SEED}_v6.npz'); T = int(z['T'])
    ze = np.load(f'{RR}/{sub}/evolve_{ds}_official_F{F}_s{SEED}.npz')
    y = labels(ds, z); n = y.size; ye = ze['test_label'].astype(int)
    assert ye.size == n and (ye == y).all(), (ds, ye.size, n, (ye != y).sum())
    sc = {k: prank(full(z[k], n, T)) for k in ('r', 'r_rec', 'r_pca', 'r_unc', 'r_pers')}
    sc['evolve'] = prank(full(ze['post_test'], n, int(ze['T'])))
    end = T + z['r'].size
    d = np.diff(np.r_[0, y[T:end], 0]); st, en = np.where(d == 1)[0] + T, np.where(d == -1)[0] + T
    for a, b in zip(st, en):
        oa = T + ((a - T) // F) * F; on_end = min(b, oa + F)
        r = dict(ds=ds, a=int(a), b=int(b), L=int(b - a), off=int(a - oa), n_ev=len(st))
        for k, v in sc.items():
            r[f'{k}_on'] = mean(v, a, on_end); r[f'{k}_pe'] = mean(v, oa + F, b) if b > oa + F else np.nan
            r[f'{k}_pre'] = mean(v, a - F, a); r[f'{k}_tail'] = mean(v, b, b + F)
            r[f'{k}_ev'] = mean(v, a, b)
        rows.append(r)
df = pd.DataFrame(rows); df.to_csv(OUT, index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 400)
for ds, g in df.groupby('ds', sort=False):
    print(f'\n== {ds}: {len(g)} eventos, longitud mediana {g.L.median():.0f}')
    print(g[['a', 'L', 'off', 'r_on', 'r_pe', 'r_pre', 'r_tail', 'r_rec_ev', 'r_pca_ev', 'r_unc_on', 'evolve_on', 'evolve_pe', 'evolve_ev']].round(2).sort_values('L', ascending=False).head(25).to_string())
