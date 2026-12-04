"""Exploratory analysis carried out before AFS was designed: evaluation of the self-supervised risk head of f2_head.py with the official
metrics.
Usage: python -I evolve/f2_eval.py <EVOLVE repo> <f2_head output dir> <out prefix> [MSL,PSM,SMD]
"""
import sys, glob, os, re, numpy as np, pandas as pd
repo, hdir, out = sys.argv[1:4]
DSL = sys.argv[4].split(',') if len(sys.argv) > 4 else ['MSL', 'PSM', 'SMD']
sys.path.insert(0, repo)
for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
    if _n not in np.__dict__: setattr(np, _n, _v)
from ts_benchmark.evaluation.metrics import classification_metrics_label as M
T, F, RATIOS = 96, 128, (1, 5, 10, 20, 30, 40, 50)


def vus(s, y):
    s = s.reshape(-1).astype(float); n = s.size; e = np.full(len(y), np.nanmin(s)); e[T:T + n] = s
    r = {'VUS_ROC': 100 * M.VUS_ROC(1, y, None, e), 'VUS_PR': 100 * M.VUS_PR(1, y, None, e)}
    for q in RATIOS:
        p = np.zeros(len(y)); p[T:T + n] = (s > np.percentile(s, 100 - q)).astype(float)
        try: r[f'AFF_r{q}'] = 100 * M.affiliation_f(q, y, p, e)
        except Exception: r[f'AFF_r{q}'] = np.nan
    r['AFF_best'] = np.nanmax([r[f'AFF_r{q}'] for q in RATIOS]); return r


rows = []
for ds in DSL:
    done_sig = False
    for f in sorted(glob.glob(f'{hdir}/{ds}_v?_s????.npz')):
        ver, seed = re.search(r'_(v\d)_s(\d+)\.npz', f).groups(); z = np.load(f); y = z['test_label'].astype(float)
        rows.append(dict(ds=ds, metodo=f'cabeza_{ver.upper()}', seed=int(seed), **vus(z['prob'], y)))
        if ver == 'v1':
            rows.append(dict(ds=ds, metodo='EVOLVE_oficial', seed=int(seed), **vus(z['evolve'], y)))
            rows.append(dict(ds=ds, metodo='suma_fija', seed=int(seed), **vus(z['fixed'], y)))
            if not done_sig:
                rows.append(dict(ds=ds, metodo='var_historia', seed=0, **vus(np.repeat(z['sig2_evolve'][:, None], F, 1), y))); done_sig = True
        print(ds, ver, seed, flush=True)
R = pd.DataFrame(rows); R.to_csv(f'{out}_por_semilla.csv', index=False)
G = R.groupby(['ds', 'metodo'])[['VUS_ROC', 'VUS_PR', 'AFF_r1', 'AFF_r10', 'AFF_best']].agg(['mean', 'std'])
G.to_csv(f'{out}_resumen.csv'); pd.set_option('display.width', 250); print(G.round(1).to_string())

print('\nCRITERIO (supera a EVOLVE oficial y a var_historia, en VUS-ROC y VUS-PR; media de conjuntos y >=2/3 con diferencia > 1 DT entre semillas)')
for ver in ('cabeza_V1', 'cabeza_V2'):
    ok_all = True
    for met in ('VUS_ROC', 'VUS_PR'):
        for ref in ('EVOLVE_oficial', 'var_historia'):
            diffs, wins = [], 0
            for ds in DSL:
                a = R[(R.ds == ds) & (R.metodo == ver)][met]; b = R[(R.ds == ds) & (R.metodo == ref)][met]
                if a.empty or b.empty: continue
                d = a.mean() - b.mean(); sd = max(a.std(ddof=1), b.std(ddof=1) if len(b) > 1 else 0.0)
                diffs.append(d); wins += int(d > sd)
            m_ok = len(diffs) > 0 and np.mean(diffs) > 0; w_ok = wins >= 2
            ok_all &= m_ok and w_ok
            print(f'  {ver} vs {ref} {met}: dif. por conjunto {np.round(diffs, 2).tolist()}, media {np.mean(diffs):+.2f} ({"ok" if m_ok else "NO"}), '
                  f'gana > 1 DT en {wins}/{len(diffs)} ({"ok" if w_ok else "NO"})')
    print(f'  ==> {ver}: {"SUPERA" if ok_all else "NO SUPERA"}')
