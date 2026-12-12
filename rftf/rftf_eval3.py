"""Evaluates, as rftf_eval2.py, the runs of AFS on the case study that also save the validation outputs of its variants
(afs/afs_v6r.py with the tag _v6vr): AFS, its persistence term alone (PERS) and the held state of its two detectors without the
risk head (HELD), each with the label-free threshold from the normal validation pulses and with the threshold at 5 % false
warnings. Only the runs present are evaluated; for outputs without these validation keys (the tag _v6v) the variants get
only the threshold at 5 % false warnings.
Usage: python -I rftf/rftf_eval3.py <EVOLVE repo> <AFS dir> <RFTF_meta.json> <out prefix> <RFTF data dir> [tag, default _v6vr]
"""
import sys, os, json, numpy as np, pandas as pd
repo, dafs, fmeta, out, ddat = sys.argv[1:6]; TAG = sys.argv[6] if len(sys.argv) > 6 else '_v6vr'
sys.path.insert(0, repo)
for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
    if _n not in np.__dict__: setattr(np, _n, _v)
from ts_benchmark.evaluation.metrics import classification_metrics_label as M
meta = json.load(open(fmeta)); L = meta['L']; B = np.array(meta['bounds']); PER = meta['pulse_period_s']
DS = os.path.basename(fmeta).replace('_meta.json', '')
QV = 99
VUS = os.environ.get('RFTF_VUS') == '1'


def seq_of(idx): return np.searchsorted(B, idx, side='right') - 1


def load(kind, F, seed):
    f = f'{dafs}/afs_{DS}_F{F}_s{seed}{TAG}.npz'
    if not os.path.exists(f): return None
    z = np.load(f); T, y = int(z['T']), z['test_label'].astype(float)
    if kind == 'AFS': return dict(T=T, s=z['r'].astype(float), v=(z['val_rec'] + z['val_pca'] + z['val_unc']).astype(float), y=y)
    if kind == 'PERS': return dict(T=T, s=z['r_pers'].astype(float), v=z['val_pers'].astype(float) if 'val_pers' in z.files else None, y=y)
    vh = np.repeat(z['val_estado_suma_ewm16'].astype(float)[:, None], F, 1) if 'val_estado_suma_ewm16' in z.files else None
    return dict(T=T, s=np.repeat(z['estado_suma_ewm16'].astype(float)[:, None], F, 1), v=vh, y=y)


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
        for kind in ('AFS', 'PERS', 'HELD'):
            d = load(kind, F, seed)
            if d is None: continue
            P.append(dict(method=kind, F=F, seed=seed, **protocol(d, F)))
            rows, thr = warnings(d, F)
            for r in rows: W.append(dict(method=kind, F=F, seed=seed, thr=thr, **r))
            print(kind, F, seed, {k: round(float(v), 2) for k, v in P[-1].items() if k in ('AUC_ROC', 'AUC_PR', 'AFF_best')}, flush=True)
P, W = pd.DataFrame(P), pd.DataFrame(W)
P.to_csv(f'{out}_protocol.csv', index=False); W.to_csv(f'{out}_warnings.csv', index=False)
