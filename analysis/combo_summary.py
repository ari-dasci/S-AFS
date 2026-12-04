"""Summary of AFS plus the held state of an external detector and of AFS v12 against AFS (v6) and EVOLVE (published
results and our runs): means over four horizons and three seeds per dataset.
Usage: python analysis/combo_summary.py <repo root> [comma-separated datasets]
"""
import sys, os, glob, json, re, numpy as np, pandas as pd
root = sys.argv[1]; DS = sys.argv[2].split(',') if len(sys.argv) > 2 else ['MSL', 'PSM', 'SMD']
RA = os.path.join(root, 'results', 'afs'); MET = ['VUS_ROC', 'VUS_PR', 'AFF_best']
PUB = {'MSL': (70.22, 23.81, 72.70), 'PSM': (52.70, 36.12, 73.30), 'SMD': (57.77, 6.93, 72.88),
       'SWAN': (42.47, 37.81, 65.08), 'GECCO': (65.56, 3.98, 65.81), 'Genesis': (72.00, 2.08, 76.94)}
rows = []
for f in glob.glob(os.path.join(RA, 'eval_*_v6.csv')):
    e = pd.read_csv(f); e = e[e.ds.isin(DS) & e.score.isin(['AFS', 'AFS_base', 'AFS_unc'])]
    rows += [dict(ds=r.ds, F=r.F, seed=r.seed, variant=r.score, **{m: getattr(r, m) for m in MET}) for r in e.itertuples()]
for f in glob.glob(os.path.join(RA, 'combo_r2', '*.csv')) + glob.glob(os.path.join(RA, 'v12_r2', '*.csv')):
    e = pd.read_csv(f); rows += e[e.ds.isin(DS)][['ds', 'F', 'seed', 'variant'] + MET].to_dict('records')
for f in glob.glob(os.path.join(root, 'results', 'evolve_r2', '*.json')):
    e = json.load(open(f)); m = re.search(r'evolve_([A-Za-z0-9]+)_(.+)_F(\d+)_s(\d+)\.json', os.path.basename(f))
    if not m or m.group(1) not in DS: continue
    o = e['official']; rows.append(dict(ds=m.group(1), F=int(m.group(3)), seed=int(m.group(4)), variant='EVOLVE_' + m.group(2),
        VUS_ROC=100 * o['VUS_ROC'], VUS_PR=100 * o['VUS_PR'], AFF_best=100 * max(v for v in o['AFF_F1'].values() if v is not None)))
A = pd.DataFrame(rows)
cnt = A.groupby(['variant', 'ds']).size().unstack(fill_value=0); print('ejecuciones:\n', cnt.to_string())
S = A.groupby(['variant', 'ds'])[MET].mean()
pd.set_option('display.width', 250)
for m in MET:
    P = S[m].unstack()[[d for d in DS if d in S[m].unstack().columns]]
    for d in P.columns:
        if d in PUB: P.loc['EVOLVE_publicado', d] = PUB[d][MET.index(m)]
    P['media'] = P.mean(axis=1); print(f'\n{m}\n', P.round(2).to_string())
