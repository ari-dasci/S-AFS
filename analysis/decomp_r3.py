"""Point-wise AUC-ROC stratified by lead time and split into onsets and persistence, for AFS and its variants, EVOLVE and
the ten baselines on the fifteen datasets (four horizons, three seeds). Needs the per-run .npz outputs. Writes
results/afs/decomp_r3_runs.csv, results/afs/decomp_r3_ds.csv and paper_afs/tables/tab_decomp.tex.
Usage: python analysis/decomp_r3.py <repo root>
"""
import sys, os, numpy as np, pandas as pd
root = sys.argv[1]
sys.path.insert(0, os.path.join(root, 'analysis'))
from case_lib import labels, full
DR, RR = os.path.join(root, 'data'), os.path.join(root, 'results')
DEV = ['MSL', 'PSM', 'SMD', 'SWAN', 'GECCO', 'Genesis']; ADD = ['CalIt2', 'NYC', 'ECG', 'PUMP', 'CICIDS', 'Creditcard', 'DLR', 'SMAP', 'SWAT']
AFSV = [('AFS', '\\afs'), ('AFS_base', 'w/o future uncertainty'), ('AFS_pers', 'persistence only'), ('AFS_unc', 'future uncertainty only'),
        ('held', 'held state, no risk head')]
AP = [('EVOLVE', 'EVOLVE (ours)'), ('a2p', 'A2P'), ('fcm', 'FCM'), ('igcl', 'IGCL$^*$'), ('tap', 'TAP$^*$'), ('pad', 'PAD$^*$'), ('redf', 'RED-F$^*$')]
HOLD = [('timesnet', 'TimesNet'), ('patchtst', 'PatchTST'), ('dlinear', 'DLinear'), ('itransformer', 'iTransformer')]
OUT = os.path.join(root, 'paper_afs', 'tables'); os.makedirs(OUT, exist_ok=True)


def auc(pos, neg):
    if pos.size == 0 or neg.size == 0: return np.nan
    nor = np.sort(neg); return 100 * float(((np.searchsorted(nor, pos, 'left') + np.searchsorted(nor, pos, 'right')) / 2 / nor.size).mean())


def strat(v, part, g, bins, neg=None):
    acc, w = 0.0, 0; ok = ~np.isnan(v); inn = np.isin(part, g); neg = (part == 0) if neg is None else neg
    for b in range(8):
        pg, pn = inn & (bins == b) & ok, neg & (bins == b) & ok
        if pg.sum() and pn.sum(): acc += auc(v[pg], v[pn]) * pg.sum(); w += pg.sum()
    return acc / w if w else np.nan


def evolve_path(ds, F, s):
    for p in (f'{RR}/evolve_r2/evolve_{ds}_official_F{F}_s{s}.npz', f'{RR}/evolve_F/evolve_{ds}_official_F{F}_s{s}.npz',
              f'{RR}/evolve_tab/evolve_{ds}_official_F{F}_s{s}.npz', f'{RR}/evolve/evolve_{ds}_s{s}.npz' if F == 128 else ''):
        if p and os.path.exists(p): return p


rows = []
for ds in DEV + ADD:
    for F in (32, 64, 128, 192):
        for s in (2021, 2022, 2023):
            fa = f'{RR}/afs/afs_{ds}_F{F}_s{s}_' + ('v6' if ds in DEV else 'v6v') + '.npz'
            if not os.path.exists(fa): print('falta', fa); continue
            z = np.load(fa); T = int(z['T']); y = labels(DR, ds, z).astype(int); n = y.size; no = z['r'].shape[0]
            comp = {'AFS': z['r'], 'AFS_base': z['r_rec'] + z['r_pca'], 'AFS_pers': z['r_pers'], 'AFS_unc': z['r_unc'],
                    'held': np.repeat(z['estado_suma_ewm16'][:no, None], F, 1)}
            sc = {k: full(v, n, T) for k, v in comp.items()}
            fe = evolve_path(ds, F, s)
            if fe:
                ze = np.load(fe); assert int(ze['F']) == F and ze['test_label'].size == n, fe
                sc['EVOLVE'] = full(ze['post_test'], n, int(ze['T']))
            for k, _ in AP[1:] + HOLD:
                fb = f'{RR}/afs/afs_{ds}_F{F}_s{s}_{k}.npz'
                if os.path.exists(fb):
                    zb = np.load(fb); assert int(zb['F']) == F, fb
                    if 'test_label' in zb.files: assert zb['test_label'].size == n, fb
                    sc[k] = full(zb['r'].astype(float), n, int(zb['T']))
            tpos = full(np.tile(np.arange(1, F + 1), (no, 1)), n, T)
            idx = np.where(~np.isnan(sc['AFS']))[0]; i0, i1 = idx[0], idx[-1] + 1
            part = np.full(n, -1); part[i0:i1] = 0
            d = np.diff(np.r_[0, y[i0:i1], 0]); st, en = np.where(d == 1)[0] + i0, np.where(d == -1)[0] + i0
            ncl = 0
            for a, b in zip(st, en):
                oa = T + ((a - T) // F) * F; clean = not y[max(0, oa - T):oa].any(); ncl += clean
                part[a:min(b, oa + F)] = 1 if clean else 3; part[min(b, oa + F):b] = 2
            bins = np.minimum((np.nan_to_num(tpos, nan=1) - 1) * 8 // F, 7).astype(int)
            cs = np.r_[0, np.cumsum(y)]; ok_ = T + F * np.arange(no)
            ha = (cs[ok_] - cs[np.maximum(0, ok_ - T)]) > 0
            kt = np.clip((np.arange(n) - T) // F, 0, no - 1); hist_anom = ha[kt]
            cneg = (part == 0) & ~hist_anom
            r = dict(ds=ds, F=F, seed=s, events=len(st), clean_events=ncl, onset_share=np.isin(part, (1, 3)).sum() / max((part > 0).sum(), 1),
                     clean_share=(part == 1).sum() / max((part > 0).sum(), 1))
            r['clean_neg_share'] = cneg.sum() / max((part == 0).sum(), 1)
            for k, v in sc.items():
                r[f'{k}_on'], r[f'{k}_cl'], r[f'{k}_ra'], r[f'{k}_pe'] = (strat(v, part, (1, 3), bins), strat(v, part, (1,), bins),
                                                                          strat(v, part, (3,), bins), strat(v, part, (2,), bins))
                r[f'{k}_cn'] = strat(v, part, (1,), bins, cneg)
                mm = (part >= 0) & ~np.isnan(v); yy = part[mm] > 0; r[f'{k}_auc'] = auc(v[mm][yy], v[mm][~yy])
            rows.append(r); print(ds, F, s, 'EVOLVE' if fe else '-', round(r['AFS_on'], 1), round(r['AFS_pe'], 1), flush=True)
df = pd.DataFrame(rows); df.to_csv(os.path.join(RR, 'afs', 'decomp_r3_runs.csv'), index=False)
M = AFSV + AP + HOLD
G = df.groupby('ds').mean(numeric_only=True).reindex(DEV + ADD)
cnt = pd.DataFrame({k: df.groupby('ds')[f'{k}_on'].apply(lambda x: int(x.notna().sum())) for k, _ in M}).reindex(DEV + ADD)
cntc = df.groupby('ds')['AFS_cl'].apply(lambda x: int(x.notna().sum())).reindex(DEV + ADD)
G.to_csv(os.path.join(RR, 'afs', 'decomp_r3_ds.csv')); pd.set_option('display.width', 250)
print(G[['events', 'clean_events', 'onset_share', 'clean_share', 'clean_neg_share']].round(2).to_string())
for part in ('cn', 'on', 'cl', 'ra', 'pe', 'auc'):
    t = G[[f'{k}_{part}' for k, _ in M]]; t.columns = [k for k, _ in M]; print(f'\n== {part}\n', t.round(1).to_string())
print('\nejecuciones por método y conjunto (inicio):\n', cnt.to_string())

R10 = [d for d in DEV + ADD if G.loc[d, 'clean_events'] >= 10]; print('conjuntos con >= 10 anomalías nuevas:', R10)
grp = [('Bench.', DEV), ('Add.', ADD), ('All', DEV + ADD)]
COLS = [('cn', g, lst) for g, lst in grp + [('$\\ge$10', R10)]] + [(p_, g, lst) for p_ in ('on', 'pe') for g, lst in grp]
L = ['\\begin{tabular}{l' + 'c' * len(COLS) + '}', '\\toprule',
     ' & \\multicolumn{4}{c}{New anomalies} & \\multicolumn{3}{c}{All onsets} & \\multicolumn{3}{c}{Persistence} \\\\',
     '\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}', 'Method & ' + ' & '.join(g for _, g, _ in COLS) + ' \\\\', '\\midrule']
val = {(k, p_, g): float(np.nanmean(G.loc[lst, f'{k}_{p_}'])) for k, _ in M for p_, g, lst in COLS}
best = {(p_, g): max(round(val[(k, p_, g)], 1) for k, _ in M) for p_, g, _ in COLS}
for title, lst in [(None, AFSV), ('Anomaly prediction', AP), ('Detect-and-hold (TSLib)', HOLD)]:
    if title: L.append(f'\\multicolumn{{{1 + len(COLS)}}}{{l}}{{\\emph{{{title}}}}} \\\\')
    for k, lab in lst:
        cells = []
        for p_, g, _ in COLS:
            v = val[(k, p_, g)]; t = f'{v:.1f}'; cells.append(f'\\textbf{{{t}}}' if round(v, 1) == best[(p_, g)] else t)
        L.append(f'{lab} & ' + ' & '.join(cells) + ' \\\\')
L.append('\\midrule')
L.append('Share of steps (\\%) & ' + ' & '.join(f'{100 * np.nanmean(G.loc[lst, "clean_share" if p_ == "cn" else "onset_share"]):.0f}' for p_, g, lst in COLS if p_ != 'pe') + ' & & & \\\\')
L.append('Datasets & ' + ' & '.join(str(len(lst)) for _, _, lst in COLS) + ' \\\\')
ev = cnt['EVOLVE']; L += ['\\bottomrule', '\\end{tabular}',
      f'% EVOLVE: ejecuciones con puntuaciones por paso {int(ev.sum())} de {12 * len(DEV + ADD)}; conjuntos sin ninguna: {", ".join(d for d in DEV + ADD if ev[d] == 0) or "ninguno"}']
open(os.path.join(OUT, 'tab_decomp.tex'), 'w', encoding='utf-8', newline='\n').write('\n'.join(L) + '\n'); print('\n'.join(L))
