"""Same as rftf_eval.py with the additional runs of EVOLVE and the data of the case study.
Usage: python -I rftf/rftf_eval2.py <EVOLVE repo> <AFS dir> <EVOLVE dir> <RFTF_meta.json> <out prefix> <EVOLVE r2 dir> <RFTF data dir>
"""
import sys, os, json, glob, re, numpy as np, pandas as pd
repo, dafs, devo, fmeta, out, dev2, ddat = sys.argv[1:8]
sys.path.insert(0, repo)
for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
    if _n not in np.__dict__: setattr(np, _n, _v)
from ts_benchmark.evaluation.metrics import classification_metrics_label as M
meta = json.load(open(fmeta)); L = meta['L']; B = np.array(meta['bounds']); PER = meta['pulse_period_s']
DS = os.path.basename(fmeta).replace('_meta.json', '')
QV = 99
VUS = os.environ.get('RFTF_VUS') == '1'


def seq_of(idx): return np.searchsorted(B, idx, side='right') - 1


TRN = np.load(f'{ddat}/{DS}_train.npy').astype(float); TST = np.load(f'{ddat}/{DS}_test.npy').astype(float)
VSPL = int(len(TRN) * 0.8); MU, SD = TRN[:VSPL].mean(0), TRN[:VSPL].std(0); SD = np.where(SD < 1e-8, 1.0, SD)
zs = lambda X: (((X - MU) / SD) ** 2).mean(1)


def held_z(x, T, F, n_o):
    s = zs(x); o = T + F * np.arange(n_o); st = np.array([s[k - 32:k].mean() for k in o]); return np.repeat(st[:, None], F, 1)


def load(kind, F, seed):
    if kind == 'ZSCORE':
        d = load('AFS', F, seed)
        if d is None: return None
        va = TRN[VSPL:]; nv = len(range(d['T'], len(va) - F + 1, F))
        return dict(T=d['T'], s=held_z(TST, d['T'], F, d['s'].shape[0]), v=held_z(va, d['T'], F, nv), y=d['y'])
    if kind == 'HELD':
        f = f'{dafs}/afs_{DS}_F{F}_s{seed}_v6v.npz'
        if not os.path.exists(f): return None
        z = np.load(f); return dict(T=int(z['T']), s=np.repeat(z['estado_suma_ewm16'].astype(float)[:, None], F, 1), v=None, y=z['test_label'].astype(float))
    if kind == 'EVOLVE_NONORM':
        f = f'{dev2}/evolve_{DS}_nonorm_F{F}_s{seed}.npz'
        if not os.path.exists(f): return None
        z = np.load(f); return dict(T=int(z['T']), s=z['post_test'].astype(float), v=z['post_val'].astype(float), y=z['test_label'].astype(float))
    if kind == 'AFS':
        f = f'{dafs}/afs_{DS}_F{F}_s{seed}_v6v.npz'
        if not os.path.exists(f): return None
        z = np.load(f); return dict(T=int(z['T']), s=z['r'].astype(float), v=(z['val_rec'] + z['val_pca'] + z['val_unc']).astype(float), y=z['test_label'].astype(float))
    f = f'{devo}/evolve_{DS}_official_F{F}_s{seed}.npz'
    if not os.path.exists(f): return None
    z = np.load(f); return dict(T=int(z['T']), s=z['post_test'].astype(float), v=z['post_val'].astype(float), y=z['test_label'].astype(float))


def protocol(d, F):
    T, s, y = d['T'], d['s'], d['y']; n = s.size; t = np.arange(len(y))
    o = T + ((t - T) // F) * F; ok = (t >= T) & (t < T + n)
    ok &= seq_of(np.maximum(o - T, 0)) == seq_of(t)
    e = np.full(len(y), np.nan); e[T:T + n] = s.reshape(-1); ym, em = y[ok], e[ok]
    r = {'AUC_ROC': 100 * M.auc_roc(1, ym, None, em), 'AUC_PR': 100 * M.auc_pr(1, ym, None, em), 'masked_frac': 1 - ok[T:T + n].mean()}
    if VUS: r.update(VUS_ROC=100 * M.VUS_ROC(1, ym, None, em), VUS_PR=100 * M.VUS_PR(1, ym, None, em))
    aff = []
    for q in range(1, 51):
        p = (em > np.percentile(em, 100 - q)).astype(float)
        try: aff.append(100 * M.affiliation_f(q, ym, p, em))
        except Exception: aff.append(np.nan)
    r['AFF_best'] = np.nanmax(aff); r['AFF_ratio'] = int(np.nanargmax(aff) + 1); return r


def warnings(d, F):
    T, s = d['T'], d['s']; w = s.mean(1); thr = np.percentile(d['v'].mean(1), QV) if d['v'] is not None else np.nan; o = T + F * np.arange(len(w)); rows = []
    seg = []
    for k in range(len(B) - 1):
        a, b = B[k], B[k + 1]; on = a + meta['tests'][k]['onset_pulse'] * L
        inside = (o - T >= a) & (o + F <= b)
        seg.append((inside & (o + F <= on), inside & (o >= on), on))
    thr5 = np.percentile(np.concatenate([w[p] for p, _, _ in seg]), 95)
    for k, (pre, post, on) in enumerate(seg):
        r = dict(test=k + 1, n_pre=int(pre.sum()), n_post=int(post.sum()))
        for tag, th in (('', thr), ('5', thr5)):
            if not np.isfinite(th):
                r.update({'false_warn' + tag: np.nan, 'coverage' + tag: np.nan, 'detected' + tag: np.nan, 'delay_s' + tag: np.nan}); continue
            hit = np.where(post & (w > th))[0]
            r['false_warn' + tag] = float((w[pre] > th).mean()) if pre.any() else np.nan
            r['coverage' + tag] = float((w[post] > th).mean()) if post.any() else np.nan
            r['detected' + tag] = bool(hit.size); r['delay_s' + tag] = (o[hit[0]] - on) / L * PER if hit.size else np.nan
        rows.append(r)
    return rows, thr


P, W = [], []
for F in (32, 64, 128, 192):
    for seed in (2021, 2022, 2023):
        ref = None
        for kind in ('AFS', 'EVOLVE', 'EVOLVE_NONORM', 'HELD', 'ZSCORE', 'RANDOM'):
            if kind == 'RANDOM':
                if ref is None: continue
                g = np.random.default_rng(seed); d = dict(T=ref['T'], s=g.random(ref['s'].shape), v=g.random(ref['v'].shape), y=ref['y'])
            else:
                d = load(kind, F, seed)
                if d is None: continue
                if kind == 'AFS': ref = d
            P.append(dict(method=kind, F=F, seed=seed, **protocol(d, F)))
            rows, thr = warnings(d, F)
            for r in rows: W.append(dict(method=kind, F=F, seed=seed, thr=thr, **r))
            print(kind, F, seed, {k: round(float(v), 2) for k, v in P[-1].items() if k in ('VUS_ROC', 'VUS_PR', 'AUC_ROC', 'AUC_PR', 'AFF_best')},
                  'avisos falsos (5 %%) %.3f detectadas %d/21' % (np.nanmean([r['false_warn5'] for r in rows]), sum(bool(r['detected5']) for r in rows)), flush=True)
P, W = pd.DataFrame(P), pd.DataFrame(W)
P.to_csv(f'{out}_protocol.csv', index=False); W.to_csv(f'{out}_warnings.csv', index=False)
K = [k for k in ['VUS_ROC', 'VUS_PR', 'AUC_ROC', 'AUC_PR', 'AFF_best'] if k in P.columns]
print(P.groupby(['method', 'F'])[K].mean().round(2))
print(P.groupby(['method', 'seed'])[K].mean().groupby('method').agg(['mean', 'std']).round(2))
g = W.groupby(['method', 'F', 'seed']).agg(false_warn=('false_warn', 'mean'), coverage=('coverage', 'mean'), detected=('detected', 'sum'), delay_med=('delay_s', 'median'))
print(g.groupby(['method', 'F']).mean().round(3))
print(W.groupby('method').agg(false_warn=('false_warn', 'mean'), delay_med=('delay_s', 'median')).round(3))
