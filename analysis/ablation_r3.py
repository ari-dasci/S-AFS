"""Ablation of AFS on the fifteen datasets from the saved outputs, without training: the full model, without future
uncertainty, the uncertainty alone, the persistence term alone, each stream alone and the held states without risk head.
Writes results/afs/ablation_r3.csv and paper_afs/tables/tab_ablation.tex.
Usage: python -I analysis/ablation_r3.py <repo root> <EVOLVE repo> [processes] [comma-separated datasets]
"""
import sys, os, glob, numpy as np, pandas as pd
from multiprocessing import Pool
DEV = ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis']; ADD = ['CalIt2', 'NYC', 'ECG', 'PUMP', 'CICIDS', 'Creditcard', 'DLR', 'SMAP', 'SWAT']
VAR = [('AFS', 'AFS (full)'), ('base', 'w/o future uncertainty'), ('unc', 'future uncertainty only'), ('pers', 'persistence only'),
       ('rec', 'reconstruction stream only'), ('pca', 'cross-channel stream only'), ('held', 'held state, no risk head'),
       ('held_rec', 'held reconstruction state'), ('held_pca', 'held cross-channel state')]


def one(args):
    root, repo, ds, F, s = args
    od = os.path.join(root, 'results', 'afs', 'abl_r3'); out = os.path.join(od, f'abl_{ds}_F{F}_s{s}.csv')
    if os.path.exists(out): return out
    sys.path.insert(0, repo); sys.path.insert(0, os.path.join(root, 'analysis'))
    for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
        if _n not in np.__dict__: setattr(np, _n, _v)
    from ts_benchmark.evaluation.metrics.vus_metrics import generate_curve
    from ts_benchmark.evaluation.metrics.classification_metrics_label import get_list_anomaly
    from case_lib import labels
    z = np.load(os.path.join(root, 'results', 'afs', f'afs_{ds}_F{F}_s{s}_' + ('v6' if ds in DEV else 'v6v') + '.npz'))
    T = int(z['T']); y = labels(os.path.join(root, 'data'), ds, z).astype(float); no = z['r'].shape[0]; w = 2 * int(np.median(get_list_anomaly(y)))
    hold = lambda k: np.repeat(z[k][:no, None], F, 1)
    comp = {'AFS': z['r'], 'base': z['r_rec'] + z['r_pca'], 'unc': z['r_unc'], 'pers': z['r_pers'], 'rec': z['r_rec'], 'pca': z['r_pca'],
            'held': hold('estado_suma_ewm16'), 'held_rec': hold('estado_rec_ewm16'), 'held_pca': hold('estado_pca_ewm16')}
    rows = []
    for k, v in comp.items():
        v = v.reshape(-1).astype(float); e = np.full(len(y), np.nanmin(v)); e[T:T + v.size] = v
        *_, a, p = generate_curve(y, e, w)
        rows.append(dict(ds=ds, F=F, seed=s, variant=k, VUS_ROC=100 * a, VUS_PR=100 * p))
    os.makedirs(od, exist_ok=True); pd.DataFrame(rows).to_csv(out + '.tmp', index=False); os.replace(out + '.tmp', out)
    print(os.path.basename(out), flush=True); return out


if __name__ == '__main__':
    root, repo = sys.argv[1], sys.argv[2]; nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    only = sys.argv[4].split(',') if len(sys.argv) > 4 else DEV + ADD
    jobs = [(root, repo, ds, F, s) for ds in DEV + ADD if ds in only for F in (32, 64, 128, 192) for s in (2021, 2022, 2023)]
    jobs.sort(key=lambda j: j[2] in ('SMD', 'SWAT', 'SMAP', 'PUMP'), reverse=True)
    with Pool(nproc) as pool:
        files = pool.map(one, jobs, chunksize=1)
    files = sorted(glob.glob(os.path.join(root, 'results', 'afs', 'abl_r3', 'abl_*.csv')))
    if len(files) < 12 * len(DEV + ADD): print(f'{len(files)} de {12 * len(DEV + ADD)} salidas; sin tabla todavía'); sys.exit(0)
    A = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    n = A.groupby(['variant', 'ds']).size().unstack(); assert (n == 12).all().all(), n
    G = A.groupby(['variant', 'ds'])[['VUS_ROC', 'VUS_PR']].mean(); G.to_csv(os.path.join(root, 'results', 'afs', 'ablation_r3.csv'))
    grp = [('Bench.', DEV), ('Add.', ADD), ('All', DEV + ADD)]
    L = ['\\begin{tabular}{lcccccc}', '\\toprule', ' & \\multicolumn{3}{c}{VUS-ROC} & \\multicolumn{3}{c}{VUS-PR} \\\\',
         '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}', 'Variant & ' + ' & '.join(g for g, _ in grp) + ' & ' + ' & '.join(g for g, _ in grp) + ' \\\\', '\\midrule']
    val = {(k, m, g): float(G.loc[k][m].reindex(lst).mean()) for k, _ in VAR for m in ('VUS_ROC', 'VUS_PR') for g, lst in grp}
    best = {(m, g): max(round(val[(k, m, g)], 1) for k, _ in VAR) for m in ('VUS_ROC', 'VUS_PR') for g, _ in grp}
    for k, lab in VAR:
        cells = [(f'\\textbf{{{val[(k, m, g)]:.1f}}}' if round(val[(k, m, g)], 1) == best[(m, g)] else f'{val[(k, m, g)]:.1f}') for m in ('VUS_ROC', 'VUS_PR') for g, _ in grp]
        L.append(f'{lab} & ' + ' & '.join(cells) + ' \\\\')
    L += ['\\bottomrule', '\\end{tabular}']
    od = os.path.join(root, 'paper_afs', 'tables'); os.makedirs(od, exist_ok=True)
    open(os.path.join(od, 'tab_ablation.tex'), 'w', encoding='utf-8', newline='\n').write('\n'.join(L) + '\n'); print('\n'.join(L))
    pd.set_option('display.width', 250)
    for m in ('VUS_ROC', 'VUS_PR'): print(f'\n== {m}\n', G[m].unstack().reindex(columns=DEV + ADD).round(1).to_string())
