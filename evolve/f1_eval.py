"""Exploratory analysis carried out before AFS was designed: evaluation of state detectors selected on validation data with injected
anomalies, against EVOLVE.
Usage: python -I evolve/f1_eval.py <EVOLVE repo> <EVOLVE npz dir> <f1 dir> <out prefix>
"""
import sys, glob, json, os, numpy as np, pandas as pd
repo, edir, fdir, out = sys.argv[1:5]
DSL = sys.argv[5].split(',') if len(sys.argv) > 5 else ['MSL', 'PSM', 'SMD']
sys.path.insert(0, repo)
for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
    if _n not in np.__dict__: setattr(np, _n, _v)
from ts_benchmark.evaluation.metrics import classification_metrics_label as M
HL, DETS = 16, ['pca', 'kmeans', 'cnn', 'lstmad', 'usad', 'omni']
RATIOS = (1, 5, 10, 20, 30, 40, 50)


def hist_agg(p, O, T):
    w = 0.5 ** (np.arange(T)[::-1] / HL); r = []
    for o in O:
        h = p[o - T:o]; ok = ~np.isnan(h)
        r.append((h[ok] * w[ok]).sum() / w[ok].sum() if ok.any() else np.nan)
    return np.array(r)


def vus(s, y, T, aff=True):
    n = s.size; e = np.full(len(y), np.nanmin(s)); e[T:T + n] = s
    r = {'VUS_ROC': 100 * M.VUS_ROC(1, y, None, e), 'VUS_PR': 100 * M.VUS_PR(1, y, None, e)}
    if aff:
        for ratio in RATIOS:
            p = np.zeros(len(y)); p[T:T + n] = (s > np.percentile(s, 100 - ratio)).astype(float)
            try: r[f'AFF_r{ratio}'] = 100 * M.affiliation_f(ratio, y, p, e)
            except Exception: r[f'AFF_r{ratio}'] = np.nan
        r['AFF_best'] = np.nanmax([r[f'AFF_r{q}'] for q in RATIOS])
    return r


sel_rows, test_rows = [], []
for ds in DSL:
    z = np.load(f'{edir}/evolve_{ds}_s2021.npz'); T, F = int(z['T']), int(z['F']); y = z['test_label'].astype(float)
    nte, nva = z['post_test'].shape[0], z['post_val'].shape[0]
    Ote, Ova = T + F * np.arange(nte), T + F * np.arange(nva)
    injs = [np.load(f) for f in sorted(glob.glob(f'{fdir}/{ds}_inj_*.npz'))]; inj = injs[0]
    seeds = sorted(int(k[4:]) for k in inj.files if k.startswith('mask'))
    assert all(np.array_equal(i[f'mask{s}'], inj[f'mask{s}']) for i in injs for s in seeds), 'máscaras de inyección distintas entre tareas'
    avail = [d for d in DETS if os.path.exists(f'{fdir}/{ds}_{d}.npz')]
    selscore = {}
    for d in avail:
        P = np.load(f'{fdir}/{ds}_{d}.npz'); vals = []
        for s in seeds:
            st = hist_agg(P[f'p_val{s}'].astype(float), Ova, T); st = np.where(np.isnan(st), np.nanmedian(st), st)
            r = vus(np.repeat(st, F), inj[f'mask{s}'].astype(float), T, aff=False); vals.append(r['VUS_PR'])
            sel_rows.append(dict(ds=ds, det=d, inj_seed=s, **r))
        selscore[d] = np.mean(vals)
    best = max(selscore, key=selscore.get)
    print(ds, 'selección (VUS-PR val. inyectada):', {k: round(v, 1) for k, v in selscore.items()}, '->', best, flush=True)
    for d in avail:
        P = np.load(f'{fdir}/{ds}_{d}.npz')
        stv = np.concatenate([hist_agg(P[f'p_val{s}'].astype(float), Ova, T) for s in seeds])
        st = hist_agg(P['p_test'].astype(float), Ote, T); st = np.where(np.isnan(st), np.nanmedian(stv), st)
        test_rows.append(dict(ds=ds, score=f'estado_{d}', seleccionado=(d == best), sel_vuspr=selscore[d], **vus(np.repeat(st, F), y, T)))
        print(ds, d, {k: round(v, 1) for k, v in test_rows[-1].items() if k.startswith(('VUS', 'AFF_best'))}, flush=True)
    test_rows.append(dict(ds=ds, score='var_historia', seleccionado=False, sel_vuspr=np.nan, **vus(np.repeat(z['sig2_test'].astype(float), F), y, T)))
    ev = [json.load(open(f)) for f in sorted(glob.glob(f'{edir}/evolve_{ds}_s20??.json'))]
    test_rows.append(dict(ds=ds, score=f'EVOLVE_oficial_media{len(ev)}', seleccionado=False, sel_vuspr=np.nan,
                          VUS_ROC=100 * np.mean([e['official']['VUS_ROC'] for e in ev]), VUS_PR=100 * np.mean([e['official']['VUS_PR'] for e in ev]),
                          AFF_best=100 * np.mean([max(v for v in e['official']['AFF_F1'].values() if v is not None) for e in ev])))
pd.DataFrame(sel_rows).to_csv(f'{out}_seleccion.csv', index=False)
R = pd.DataFrame(test_rows); R.to_csv(f'{out}_test.csv', index=False)
pd.set_option('display.width', 250)
print(R[['ds', 'score', 'seleccionado', 'sel_vuspr', 'VUS_ROC', 'VUS_PR', 'AFF_r1', 'AFF_r10', 'AFF_best']].round(1).to_string(index=False))
