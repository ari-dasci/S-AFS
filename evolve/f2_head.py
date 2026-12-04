"""Exploratory analysis carried out before AFS was designed: self-supervised risk head trained on validation data with injected anomalies.
Usage: python evolve/f2_head.py --ds MSL --version v1|v2 --state_dir <f2_state dir> --evolve_dir <f2_evolve dir> --data <data dir> --npz <evolve_{ds}_s2021.npz> --out <dir> [--seeds 2021,2022,2023]
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch
from torch import nn

ap = argparse.ArgumentParser()
for k in ('ds', 'version', 'state_dir', 'evolve_dir', 'data', 'npz', 'out'): ap.add_argument(f'--{k}', required=True)
ap.add_argument('--seeds', default='2021,2022,2023')
ap.add_argument('--smoke_dets', default='')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tsap_inject import inject
T, F, S, NINJ, EPS = 96, 128, 32, 25, 1e-12
DETS = ['pca', 'kmeans', 'cnn', 'lstmad', 'usad', 'omni']
SEL = {'MSL': 'lstmad', 'PSM': 'pca', 'SMD': 'pca'}
TRAIN_SEEDS, STOP_SEEDS = range(0, 20), range(20, 25)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load(root, ds):
    d = f'{root}/{ds}'
    if ds == 'PSM':
        tr = np.nan_to_num(pd.read_csv(f'{d}/train.csv').values[:, 1:]); te = np.nan_to_num(pd.read_csv(f'{d}/test.csv').values[:, 1:])
    else:
        tr = np.load(f'{d}/{ds}_train.npy'); te = np.load(f'{d}/{ds}_test.npy')
    if ds == 'MSL':
        E = json.load(open(f'{d}/entities.json'))
        def reorder(arr, lst):
            b = np.cumsum([0] + [n for _, n in lst]); segs = {nm: arr[b[k]:b[k + 1]] for k, (nm, n) in enumerate(lst)}
            return np.concatenate([segs[k] for k in sorted(segs)])
        tr, te = reorder(tr, E['train'])[:, :1], reorder(te, E['test'])[:, :1]
    return tr.astype(np.float64), te.astype(np.float64)


tr, te = load(a.data, a.ds)
vs = int(np.load(a.npz)['val_start_in_train'])
mu, sd = tr[:vs].mean(0), tr[:vs].std(0); sd = np.where(sd < 1e-8, 1.0, sd)
Zva, Zte = (tr[vs:] - mu) / sd, (te - mu) / sd
nv = len(Zva); cut = int(0.7 * nv)
VAL = [inject(Zva, np.random.default_rng(s)) for s in range(NINJ)]


def hist(x, O):
    return x[O[:, None] - T + np.arange(T)]


def summ(H):
    out = []; ok = ~np.isnan(H); Hz = np.nan_to_num(H)
    for hl in (4, 16, 64):
        w = 0.5 ** (np.arange(T)[::-1] / hl); W = ok * w; den = W.sum(1)
        out.append(np.where(den > 0, (Hz * W).sum(1) / np.maximum(den, EPS), 0.0))
    for L in (16, T):
        h = np.where(ok[:, -L:], H[:, -L:], -np.inf).max(1); out.append(np.where(np.isfinite(h), h, 0.0))
    return np.stack(out, 1)


def sig2(Z, O):
    w = Z[O[:, None] - T + np.arange(T)]; return np.log(w.var(1).mean(1) + 1e-5)


def agg16(p, O):
    H = hist(p, O); ok = ~np.isnan(H); w = ok * 0.5 ** (np.arange(T)[::-1] / 16); den = w.sum(1)
    return np.where(den > 0, (np.nan_to_num(H) * w).sum(1) / np.maximum(den, EPS), np.nan)


dets = [SEL[a.ds]] if a.version == 'v1' else DETS
if a.smoke_dets: dets = a.smoke_dets.split(','); SEL[a.ds] = dets[0]; print('PRUEBA con detectores', dets)
inj_masks = None
for f in sorted(os.listdir(a.state_dir)):
    if f.startswith(f'{a.ds}_inj_'):
        m = np.load(f'{a.state_dir}/{f}')
        if inj_masks is None: inj_masks = [m[f'mask{s}'] for s in range(NINJ)]
        assert all(np.array_equal(m[f'mask{s}'], inj_masks[s]) for s in range(NINJ)), f
assert all(np.array_equal(inj_masks[s], VAL[s][1]) for s in range(NINJ)), 'inyección distinta a la de la vía de estado'
P = {d: np.load(f'{a.state_dir}/{a.ds}_{d}.npz') for d in (set(dets) | {SEL[a.ds]})}


def logstd(d):
    lc = np.log(P[d]['p_valclean'].astype(float) + EPS); return np.nanmean(lc), np.nanstd(lc) + EPS


STD = {d: logstd(d) for d in P}


def state_feats(series_key, O, Z):
    cols = []
    for d in dets:
        m, s = STD[d]; cols.append(summ(hist((np.log(P[d][series_key].astype(float) + EPS) - m) / s, O)))
    if a.version == 'v2': cols.append(((sig2(Z, O) - SIG_M) / SIG_S)[:, None])
    return np.concatenate(cols, 1).astype(np.float32)


Od_all = T + S * np.arange((nv - T - F) // S + 1)
lsc = sig2(Zva, Od_all); SIG_M, SIG_S = lsc.mean(), lsc.std() + EPS
Ote = None
rows = []
for seed in [int(x) for x in a.seeds.split(',')]:
    ez = np.load(f'{a.evolve_dir}/evolve_{a.ds}_f2_official_s{seed}.npz')
    assert bool(ez['official_equal']) and np.array_equal(ez['dense_origins'], Od_all), 'rejilla densa distinta'
    assert all(np.array_equal(ez['inj_masks'][s], inj_masks[s]) for s in range(NINJ)), 'máscaras EVOLVE != estado'
    lec = np.log(ez['dense_clean'].astype(float) + EPS); EM, ES = lec.mean(), lec.std() + EPS
    lmc = lec.mean(1); MM, MS = lmc.mean(), lmc.std() + EPS
    efeat = lambda post: (((np.log(post.astype(float) + EPS) - EM) / ES).astype(np.float32),
                          (((np.log(post.astype(float) + EPS)).mean(1) - MM) / MS).astype(np.float32))

    def build(seeds, lo, hi):
        sel = (Od_all - T >= lo) & (Od_all + F <= hi); O = Od_all[sel]; Xs, Es, Ms, Ys = [], [], [], []
        for s in seeds:
            Xs.append(state_feats(f'p_val{s}', O, VAL[s][0])); e, em = efeat(ez['dense_inj'][s][sel]); Es.append(e); Ms.append(em)
            Ys.append(inj_masks[s][O[:, None] + np.arange(F)].astype(np.float32))
        return [torch.tensor(np.concatenate(v)).to(dev) for v in (Xs, Es, Ms, Ys)]

    Xtr, Etr, Mtr, Ytr = build(TRAIN_SEEDS, 0, cut); Xst, Est, Mst, Yst = build(STOP_SEEDS, cut, nv)
    tau = torch.arange(F, device=dev, dtype=torch.float32) / F
    d_in = Xtr.shape[1] + 3
    torch.manual_seed(seed); np.random.seed(seed)
    net = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3); bce = nn.BCEWithLogitsLoss()

    def rows_in(X, E, Mm, io, it):
        return torch.cat([X[io], E[io, it][:, None], Mm[io][:, None], tau[it][:, None]], 1)

    def eval_bce(X, E, Mm, Y):
        net.eval(); tot, n = 0.0, 0
        with torch.no_grad():
            for i0 in range(0, len(X), 512):
                io = torch.arange(i0, min(len(X), i0 + 512), device=dev).repeat_interleave(F); it = torch.arange(F, device=dev).repeat(len(io) // F)
                tot += nn.functional.binary_cross_entropy_with_logits(net(rows_in(X, E, Mm, io, it))[:, 0], Y[io, it], reduction='sum').item(); n += len(io)
        return tot / n

    best, best_state, bad, hist_l = np.inf, None, 0, []
    N = len(Xtr) * F; t0 = time.time()
    for ep in range(50):
        net.train(); perm = torch.randperm(N, device=dev)
        for b0 in range(0, N, 4096):
            r = perm[b0:b0 + 4096]; io, it = r // F, r % F
            loss = bce(net(rows_in(Xtr, Etr, Mtr, io, it))[:, 0], Ytr[io, it]); opt.zero_grad(); loss.backward(); opt.step()
        v = eval_bce(Xst, Est, Mst, Yst); hist_l.append(v)
        if v < best - 1e-5: best, best_state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 5: break
    net.load_state_dict(best_state); net.eval()
    n_te = ez['post_test'].shape[0]; Ote = T + F * np.arange(n_te)
    Xte = torch.tensor(state_feats('p_test', Ote, Zte)).to(dev); e, em = efeat(ez['post_test'])
    Ete, Mte = torch.tensor(e).to(dev), torch.tensor(em).to(dev)
    with torch.no_grad():
        prob = np.concatenate([torch.sigmoid(net(rows_in(Xte, Ete, Mte, torch.arange(i0, min(n_te, i0 + 512), device=dev).repeat_interleave(F),
                               torch.arange(F, device=dev).repeat(min(n_te, i0 + 512) - i0)))[:, 0]).cpu().numpy()
                               for i0 in range(0, n_te, 512)]).reshape(n_te, F)
    ds_ = SEL[a.ds]; st_c = agg16(P[ds_]['p_valclean'].astype(float), Od_all); st_t = agg16(P[ds_]['p_test'].astype(float), Ote)
    st_t = np.where(np.isnan(st_t), np.nanmedian(st_c), st_t)
    fixed = ((st_t - np.nanmean(st_c)) / (np.nanstd(st_c) + EPS))[:, None] + (np.log(ez['post_test'].astype(float) + EPS) - EM) / ES
    np.savez_compressed(f'{a.out}/{a.ds}_{a.version}_s{seed}.npz', prob=prob.astype(np.float32), fixed=fixed.astype(np.float32),
                        evolve=ez['post_test'].astype(np.float32), sig2_evolve=ez['sig2_test'].astype(np.float32), test_label=ez['test_label'],
                        val_bce=np.array(hist_l), best_bce=best, n_train_rows=N, d_in=d_in)
    print(f'{a.ds} {a.version} seed {seed}: d_in {d_in}, filas {N}, épocas {len(hist_l)}, BCE parada {best:.4f}, {time.time() - t0:.0f} s', flush=True)
print('DONE')
