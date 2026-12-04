"""Exploratory analysis carried out before AFS was designed: merges the per-seed tables of f2_eval.py.
Usage: python evolve/f2_merge.py <out prefix> <per-seed 1.csv> [<per-seed 2.csv> ...]
"""
import sys, numpy as np, pandas as pd
out, files = sys.argv[1], sys.argv[2:]
R = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
R = R.drop_duplicates(subset=['ds', 'metodo', 'seed'], keep='first')
R.to_csv(f'{out}_por_semilla.csv', index=False)
DSL = [d for d in ['MSL', 'PSM', 'SMD'] if d in set(R.ds)]
G = R.groupby(['ds', 'metodo'])[['VUS_ROC', 'VUS_PR', 'AFF_r1', 'AFF_r10', 'AFF_best']].agg(['mean', 'std'])
G.to_csv(f'{out}_resumen.csv'); pd.set_option('display.width', 250); print(G.round(1).to_string())
print('\nSemillas por (ds, método):', R.groupby(['ds', 'metodo']).seed.nunique().to_dict())
print('\nCRITERIO (supera a EVOLVE oficial y a var_historia, en VUS-ROC y VUS-PR; media de conjuntos y >=2/3 con diferencia > 1 DT entre semillas)')
for ver in ('cabeza_V1', 'cabeza_V2', 'suma_fija'):
    ok_all = True
    for met in ('VUS_ROC', 'VUS_PR'):
        for ref in ('EVOLVE_oficial', 'var_historia'):
            diffs, wins = [], 0
            for ds in DSL:
                a = R[(R.ds == ds) & (R.metodo == ver)][met]; b = R[(R.ds == ds) & (R.metodo == ref)][met]
                d = a.mean() - b.mean(); sd = max(a.std(ddof=1), b.std(ddof=1) if len(b) > 1 else 0.0)
                diffs.append(d); wins += int(d > sd)
            m_ok, w_ok = np.mean(diffs) > 0, wins >= 2; ok_all &= m_ok and w_ok
            print(f'  {ver} vs {ref} {met}: dif. {np.round(diffs, 2).tolist()}, media {np.mean(diffs):+.2f} ({"ok" if m_ok else "NO"}), '
                  f'gana > 1 DT en {wins}/{len(diffs)} ({"ok" if w_ok else "NO"})')
    print(f'  ==> {ver}: {"SUPERA" if ok_all else "NO SUPERA"}' + ('   [ablation, not proposed as a method]' if ver == 'suma_fija' else ''))
