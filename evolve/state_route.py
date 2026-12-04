"""Exploratory analysis carried out before AFS was designed: state detectors of TSB-AD fitted on the training data and scored causally
per point on the test and on validation data with injected anomalies.
Usage: python evolve/state_route.py --tsbad <dir containing TSB_AD> --data <data dir> --npz <evolve_{ds}_s2021.npz> --ds MSL --dets pca,kmeans,cnn,lstmad,usad,omni --out <dir> [--seed 2021]
"""
import argparse, json, math, os, sys, time, types
import numpy as np, pandas as pd
for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
    if _n not in np.__dict__: setattr(np, _n, _v)

ap = argparse.ArgumentParser()
ap.add_argument('--tsbad', required=True); ap.add_argument('--data', required=True); ap.add_argument('--npz', required=True)
ap.add_argument('--ds', required=True); ap.add_argument('--dets', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--seed', type=int, default=2021)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
INJ_SEEDS = (0, 1, 2)


def load(root, ds):
    d = f'{root}/{ds}'
    if ds == 'PSM':
        tr = np.nan_to_num(pd.read_csv(f'{d}/train.csv').values[:, 1:]); te = np.nan_to_num(pd.read_csv(f'{d}/test.csv').values[:, 1:])
        lab = pd.read_csv(f'{d}/test_label.csv').values[:, 1].astype(int)
    else:
        tr = np.load(f'{d}/{ds}_train.npy'); te = np.load(f'{d}/{ds}_test.npy'); lab = np.load(f'{d}/{ds}_test_label.npy').astype(int)
    if ds == 'MSL':
        E = json.load(open(f'{d}/entities.json'))
        def reorder(arr, lst):
            b = np.cumsum([0] + [n for _, n in lst]); segs = {nm: arr[b[k]:b[k + 1]] for k, (nm, n) in enumerate(lst)}
            return np.concatenate([segs[k] for k in sorted(segs)])
        tr, te, lab = reorder(tr, E['train']), reorder(te, E['test']), reorder(lab, E['test'])
        tr, te = tr[:, :1], te[:, :1]
    return tr.astype(np.float64), te.astype(np.float64), lab


tr, te, lab = load(a.data, a.ds)
z = np.load(a.npz)
assert len(te) == len(z['test_label']) and np.array_equal(lab.astype(float), z['test_label'].astype(float)), 'etiquetas distintas a las de EVOLVE'
vs = int(z['val_start_in_train'])
mu, sd = tr[:vs].mean(0), tr[:vs].std(0); sd = np.where(sd < 1e-8, 1.0, sd)
Ztr, Zva, Zte = (tr[:vs] - mu) / sd, (tr[vs:] - mu) / sd, (te - mu) / sd
print(f'{a.ds}: train {Ztr.shape} val {Zva.shape} test {Zte.shape}', flush=True)


def inject(Z0, rng):
    Z = Z0.copy(); n, C = Z.shape; mask = np.zeros(n, bool); covered = 0; tries = 0
    while covered < 0.10 * n and tries < 100000:
        tries += 1
        L = int(round(np.exp(rng.uniform(np.log(10), np.log(400)))))
        if L >= n // 4: continue
        s = int(rng.integers(1, n - L))
        if mask[max(0, s - 10):s + L + 10].any(): continue
        typ = int(rng.integers(6)); k = max(1, int(round(rng.uniform(0.1, 0.5) * C))); ch = rng.choice(C, k, replace=False)
        sign = rng.choice([-1.0, 1.0], size=k); seg = slice(s, s + L)
        if typ == 0: Z[seg, ch] += sign * rng.uniform(2, 5, size=k)
        elif typ == 1: Z[seg, ch] += np.outer(np.linspace(0, 1, L), sign * rng.uniform(2, 5, size=k))
        elif typ == 2:
            m = Z[seg][:, ch].mean(0); Z[seg, ch] = m + (Z[seg][:, ch] - m) * rng.uniform(3, 6, size=k) + rng.normal(0, 1, (L, k))
        elif typ == 3: Z[seg, ch] = Z[s - 1, ch]
        elif typ == 4:
            idx = s + rng.choice(L, min(int(rng.integers(1, 6)), L), replace=False)
            Z[np.ix_(idx, ch)] += sign * rng.uniform(4, 8, size=(len(idx), k))
            mask[idx] = True; covered += len(idx); continue
        else:
            s2 = int(rng.integers(0, n - L)); Z[seg, ch] = Z0[s2:s2 + L, ch][::-1]
        mask[seg] = True; covered += L
    return Z, mask


VAL = [inject(Zva, np.random.default_rng(s)) for s in INJ_SEEDS]
np.savez_compressed(f'{a.out}/{a.ds}_inj_{a.dets.replace(",", "-")}.npz',
                     **{f'mask{s}': m for s, (_, m) in zip(INJ_SEEDS, VAL)}, val_start=vs)
print('inyección: fracción', [round(float(m.mean()), 3) for _, m in VAL], flush=True)


def det_pca(Ztr, Zs, rng):
    from sklearn.decomposition import PCA
    W = 8
    emb = lambda Z: np.concatenate([np.roll(Z, k, 0) for k in range(W)], 1)[W - 1:].astype(np.float32)
    E = emb(Ztr); pca = PCA(n_components=0.95, svd_solver='full').fit(E[rng.choice(len(E), min(len(E), 50000), replace=False)])
    out = []
    for Z in Zs:
        Ez = emb(Z); p = np.concatenate([((c - pca.inverse_transform(pca.transform(c))) ** 2).mean(1) for c in np.array_split(Ez, max(1, len(Ez) // 50000))])
        out.append(np.r_[np.full(W - 1, np.nan), p])
    return out


def det_kmeans(Ztr, Zs, rng):
    from numpy.lib.stride_tricks import sliding_window_view
    from sklearn.cluster import KMeans
    W, K = 40, 10
    def wins(Z, a0, b0):
        v = sliding_window_view(Z[a0 - W + 1:b0], W, axis=0).reshape(b0 - a0, -1).astype(np.float32)
        m, s = v.mean(1, keepdims=True), v.std(1, ddof=1, keepdims=True); return (v - m) / np.where(s < 1e-8, 1.0, s)
    ends = np.arange(W - 1, len(Ztr)); sel = np.sort(rng.choice(ends, min(len(ends), 50000), replace=False))
    Xf = Ztr[sel[:, None] - W + 1 + np.arange(W)].transpose(0, 2, 1).reshape(len(sel), -1).astype(np.float32)
    m_, s_ = Xf.mean(1, keepdims=True), Xf.std(1, ddof=1, keepdims=True); Xf = (Xf - m_) / np.where(s_ < 1e-8, 1.0, s_)
    km = KMeans(n_clusters=K, n_init=3, random_state=a.seed).fit(Xf)
    out = []
    for Z in Zs:
        p = np.full(len(Z), np.nan)
        for a0 in range(W - 1, len(Z), 20000):
            b0 = min(len(Z), a0 + 20000); X = wins(Z, a0, b0)
            p[a0:b0] = np.linalg.norm(X - km.cluster_centers_[km.predict(X)], axis=1)
        out.append(p)
    return out


def tsbad_setup():
    sys.path.insert(0, a.tsbad)
    try: import torchinfo
    except ImportError: sys.modules['torchinfo'] = types.SimpleNamespace(summary=lambda *x, **k: None)
    import TSB_AD.utils.dataset as D
    import importlib
    mods = {n: importlib.import_module(f'TSB_AD.models.{n}') for n in ('CNN', 'LSTMAD', 'USAD', 'OmniAnomaly')}
    for m in mods.values():
        if hasattr(m, 'ForecastDataset'): m.ForecastDataset = lambda data, window_size, pred_len, normalize=False, _D=D: _D.ForecastDataset(data, window_size, pred_len, normalize=False)
        if hasattr(m, 'ReconstructDataset'): m.ReconstructDataset = lambda data, window_size, stride=1, normalize=False, _D=D: _D.ReconstructDataset(data, window_size, stride=stride, normalize=False)
    return mods


def det_deep(name, Ztr, Zs):
    import torch
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    M = tsbad_setup(); C = Ztr.shape[1]
    if name == 'cnn': clf, w, kind = M['CNN'].CNN(window_size=50, num_channel=[32, 32, 40], feats=C, lr=0.0008, batch_size=128), 50, 'fc'
    elif name == 'lstmad': clf, w, kind = M['LSTMAD'].LSTMAD(window_size=150, pred_len=1, lr=0.0008, feats=C, batch_size=128), 150, 'fc'
    elif name == 'usad': clf, w, kind = M['USAD'].USAD(win_size=100, feats=C, lr=0.001), 100, 'rec'
    elif name == 'omni': clf, w, kind = M['OmniAnomaly'].OmniAnomaly(win_size=100, feats=C, lr=0.002), 100, 'rec'
    clf.fit(Ztr.astype(np.float32))
    out = []
    for Z in Zs:
        s = np.asarray(clf.decision_function(Z.astype(np.float32)), dtype=np.float64).ravel(); n = len(Z); p = np.full(n, np.nan)
        if kind == 'fc':
            assert len(s) == n; p[w:] = s[w:]
        else:
            nw = n - w + 1; off = math.ceil((w - 1) / 2); raw = s[off:off + nw] if len(s) == n else s[:nw]
            assert len(raw) == nw; p[w - 1:] = raw
        out.append(p)
    return out


rng = np.random.default_rng(a.seed)
for name in a.dets.split(','):
    t0 = time.time(); Zs = [Zte] + [v for v, _ in VAL]
    if name == 'pca': P = det_pca(Ztr, Zs, rng)
    elif name == 'kmeans': P = det_kmeans(Ztr, Zs, rng)
    else: P = det_deep(name, Ztr, Zs)
    np.savez_compressed(f'{a.out}/{a.ds}_{name}.npz', p_test=P[0].astype(np.float32),
                        **{f'p_val{s}': P[1 + i].astype(np.float32) for i, s in enumerate(INJ_SEEDS)}, seconds=time.time() - t0)
    print(f'{a.ds} {name} hecho en {time.time() - t0:.0f} s; NaN test {np.isnan(P[0]).sum()}', flush=True)
print('DONE')
