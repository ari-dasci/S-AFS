"""Held states of external detectors (iforest, or the variance of the history) for the test and validation origins, to
combine them with AFS.
Usage: python -I evaluation/ext_state.py <data root> <dataset> <detector> <seed> <out.npz>
"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
droot, ds, det, seed, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ext_held.py'), encoding='utf-8').read()
exec(src[src.index('T, HL = 96, 16'):src.index('t0 = time.time()')])
import pandas as pd
tr, te, vs, y = load(droot, ds)
mu, sd = tr[:vs].mean(0), tr[:vs].std(0); sd = np.where(sd < 1e-8, 1.0, sd)
Ztr, Zva, Zte = (tr[:vs] - mu) / sd, (tr[vs:] - mu) / sd, (te - mu) / sd
w = 0.5 ** (np.arange(T)[::-1] / HL); w = w / w.sum()
if det == 'iforest':
    from sklearn.ensemble import IsolationForest
    rng = np.random.default_rng(seed); S = Ztr[rng.choice(len(Ztr), min(len(Ztr), 200000), replace=False)]
    m = IsolationForest(n_estimators=100, max_samples=256, random_state=seed).fit(S)
    pva, pte = -m.score_samples(Zva), -m.score_samples(Zte)
    held = lambda p, Z, O: np.array([p[o - T:o] @ w for o in O])
elif det == 'var':
    pva = pte = None
    held = lambda p, Z, O: np.array([Z[o - T:o].var(0).mean() for o in O])
else: raise ValueError(det)
res = {}
for F in (32, 64, 128, 192):
    Ote = T + F * np.arange((len(Zte) - T) // F); Ova = np.arange(T, len(Zva) + 1, 8)
    res[f'te_F{F}'] = held(pte, Zte, Ote).astype(np.float32); res[f'va_F{F}'] = held(pva, Zva, Ova).astype(np.float32)
np.savez_compressed(out, **res, ds=ds, det=det, seed=seed); print(ds, det, seed, {k: v.shape for k, v in res.items()}, flush=True)
