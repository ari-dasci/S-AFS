"""Table of AFS against EVOLVE (published results and our runs), means over four horizons and three seeds.
"""
import os, pandas as pd, glob, json, re, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
U = os.path.join(ROOT, 'results', 'afs')
PUB = {'MSL': (70.23, 23.81, 72.70), 'PSM': (52.70, 36.12, 73.30), 'SMD': (57.77, 6.93, 72.88),
       'SWAN': (42.47, 37.81, 65.08), 'GECCO': (65.56, 3.98, 65.81), 'Genesis': (72.00, 2.08, 76.94)}
DS = list(PUB); MET = ['VUS_ROC', 'VUS_PR', 'AFF_best']
R = pd.concat([pd.read_csv(f) for f in glob.glob(f'{U}/eval_*_v6.csv')])
R = R[R.score.isin(['AFS', 'AFS_base', 'AFS_unc'])]
ev = []
for f in glob.glob(os.path.join(ROOT, 'results', 'evolve_all', '*.json')):
    e = json.load(open(f)); o = e['official']; m = re.search(r'_F(\d+)_', f); F = int(m.group(1)) if m else 128
    ev.append(dict(ds=e['ds'], F=F, seed=e['seed'], score='EVOLVE_repr', VUS_ROC=100 * o['VUS_ROC'], VUS_PR=100 * o['VUS_PR'],
                   AFF_best=100 * max(v for v in o['AFF_F1'].values() if v is not None)))
A = pd.concat([R[['ds', 'F', 'seed', 'score'] + MET], pd.DataFrame(ev)])
cnt = A.groupby(['ds', 'score']).size().unstack(); print('ejecuciones por (conjunto, método):\n', cnt.to_string())
S = A.groupby(['ds', 'score', 'seed'])[MET].mean().groupby(['ds', 'score']).agg(['mean', 'std'])
rows = []
for ds in DS:
    for sc in ['EVOLVE_repr', 'AFS_base', 'AFS_unc', 'AFS']:
        rows.append(dict(ds=ds, metodo=sc, **{f'{m}': S.loc[(ds, sc), (m, 'mean')] for m in MET}, **{f'{m}_dt': S.loc[(ds, sc), (m, 'std')] for m in MET}))
    rows.append(dict(ds=ds, metodo='EVOLVE_publicado', **dict(zip(MET, PUB[ds]))))
T = pd.DataFrame(rows); T.to_csv(os.path.join(U, 'TABLA_final_v6.csv'), index=False)
pd.set_option('display.width', 250)
for m in MET:
    P = T.pivot(index='metodo', columns='ds', values=m)[DS]; P['media'] = P.mean(1); print(f'\n{m}\n', P.round(2).to_string())
