"""Alternative forecasters of the future scores, with the same encoder, forecasting head and cross-channel detector as
AFS (v6): the risk head (base), a linear model per stream (lin), DLinear per stream (dlin) and forecast-then-detect (ftd),
which applies the same detectors to the mean forecast of the signal. Each output stores r (with the future uncertainty)
and r_base (without it).
Usage: python afs/afs_alt.py --ds MSL --data <data dir> --out <dir> --seed 2021 --F 128 --tag _alt [--configs base,lin,dlin,ftd]
"""
import argparse, json, os, time
import numpy as np, pandas as pd, torch
from torch import nn

ap = argparse.ArgumentParser()
ap.add_argument('--ds', required=True); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--seed', type=int, default=2021); ap.add_argument('--F', type=int, default=128)
ap.add_argument('--steps1', type=int, default=40000); ap.add_argument('--tag', default='')
ap.add_argument('--mask', type=float, default=0.4); ap.add_argument('--configs', default='base,lin,dlin,ftd')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
VS = {'MSL': 46653, 'PSM': 105984, 'SMD': 566724}
TABLEN = {'GECCO': 69260, 'SWAN': 60000, 'Genesis': 3604, 'CalIt2': 2520, 'NYC': 13104, 'PUMP': 76901, 'CICIDS': 85115, 'Creditcard': 142403, 'ECG': 56104, 'DLR': 11565, 'SMAP': 135183, 'SWAT': 495000}
YTE = None
T, P, F = 96, 8, a.F; NP = T // P; D, EPS = 128, 1e-6
torch.manual_seed(a.seed); np.random.seed(a.seed); rng = np.random.default_rng(a.seed)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu'); torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
t00 = time.time()


def load(root, ds):
    global YTE
    if ds in TABLEN:
        df = pd.read_csv(f'{root}/{ds}.csv')
        if not pd.api.types.is_numeric_dtype(df['date']): df['date'] = pd.to_datetime(df['date'])
        w = df.pivot(index='date', columns='cols', values='data').sort_index()
        y = w.pop('label').values.astype(float); n = TABLEN[ds]; YTE = y[n:]
        VS[ds] = int(n * 0.8); return np.nan_to_num(w.values[:n].astype(np.float64)), np.nan_to_num(w.values[n:].astype(np.float64))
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


tr, te = load(a.data, a.ds); vs = VS[a.ds]
mu, sd = tr[:vs].mean(0), tr[:vs].std(0); sd = np.where(sd < 1e-8, 1.0, sd)
Ztr, Zva, Zte = [torch.tensor(((x - mu) / sd).T.copy(), dtype=torch.float32, device=dev) for x in (tr[:vs], tr[vs:], te)]
C = Ztr.shape[0]; print(a.ds, 'C', C, 'train', Ztr.shape[1], 'val', Zva.shape[1], 'test', Zte.shape[1], flush=True)


class Enc(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb = nn.Linear(P, D); s.pos = nn.Parameter(torch.randn(NP, D) * 0.02); s.mtok = nn.Parameter(torch.zeros(D))
        s.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 8, 256, 0.1, batch_first=True, norm_first=True), 3)
        s.rec = nn.Linear(D, P)

    def forward(s, x, mask):
        h = s.emb(x); h = torch.where(mask[..., None], s.mtok.expand_as(h), h)
        return s.tf(h + s.pos)


enc = Enc().to(dev); opt = torch.optim.AdamW(enc.parameters(), 1e-3, weight_decay=1e-4)


def windows(Z, starts, ch):
    idx = torch.as_tensor(starts, device=dev)[:, None] + torch.arange(T, device=dev)
    return Z[torch.as_tensor(ch, device=dev)[:, None], idx].reshape(-1, NP, P)


def rec_loss(Z, n_b, gen):
    st = gen.integers(0, Z.shape[1] - T, n_b); ch = gen.integers(0, C, n_b); x = windows(Z, st, ch)
    m = torch.rand(n_b, NP, device=dev) < a.mask
    out = enc.rec(enc(x, m)); return ((out - x) ** 2).mean(-1)[m].mean()


best, best_sd, vgen = np.inf, None, np.random.default_rng(7)
vbatch = [(vgen.integers(0, Zva.shape[1] - T, 2048), vgen.integers(0, C, 2048)) for _ in range(4)]
t0 = time.time()
bad1 = 0
for step in range(a.steps1):
    enc.train(); loss = rec_loss(Ztr, 512, rng); opt.zero_grad(); loss.backward(); opt.step()
    if (step + 1) % 500 == 0 or step + 1 == a.steps1:
        enc.eval(); g = torch.Generator(device=dev).manual_seed(11); vl = 0.0
        with torch.no_grad():
            for st, ch in vbatch:
                x = windows(Zva, st, ch); m = torch.rand(len(st), NP, device=dev, generator=g) < a.mask
                vl += ((enc.rec(enc(x, m)) - x) ** 2).mean(-1)[m].mean().item() / len(vbatch)
        if vl < best * (1 - 1e-3): best, best_sd, bad1 = vl, {k: v.clone() for k, v in enc.state_dict().items()}, 0
        else: bad1 += 1
        if bad1 >= 6: break
        print(f'  etapa1 paso {step + 1}: train {loss.item():.4f} val {vl:.4f}', flush=True)
enc.load_state_dict(best_sd); enc.eval(); print(f'etapa1 {time.time() - t0:.0f} s, mejor val {best:.4f}', flush=True)


fc = nn.Sequential(nn.Flatten(), nn.Linear(NP * D, 256), nn.GELU(), nn.Linear(256, 2 * F)).to(dev)
opt3 = torch.optim.AdamW(fc.parameters(), 1e-3, weight_decay=1e-4)


def fc_out(Z, st, ch):
    x = windows(Z, st, ch)
    with torch.no_grad(): h = enc(x, torch.zeros(len(st), NP, dtype=torch.bool, device=dev))
    o = fc(h); idx = torch.as_tensor(st, device=dev)[:, None] + T + torch.arange(F, device=dev)
    return o[:, :F], o[:, F:].clamp(-10, 10), Z[torch.as_tensor(ch, device=dev)[:, None], idx]


nll = lambda mu, lv, y: (0.5 * (lv + (y - mu) ** 2 * torch.exp(-lv))).mean()
vb3 = [(vgen.integers(0, Zva.shape[1] - T - F, 2048), vgen.integers(0, C, 2048)) for _ in range(4)]
best3, bsd3, bad3, t0 = np.inf, None, 0, time.time()
for step in range(20000):
    fc.train(); st, ch = rng.integers(0, Ztr.shape[1] - T - F, 512), rng.integers(0, C, 512)
    l = nll(*fc_out(Ztr, st, ch)); opt3.zero_grad(); l.backward(); opt3.step()
    if (step + 1) % 500 == 0:
        fc.eval()
        with torch.no_grad(): vl3 = np.mean([nll(*fc_out(Zva, st, ch)).item() for st, ch in vb3])
        if vl3 < best3 - 1e-3: best3, bsd3, bad3 = vl3, {k: v.clone() for k, v in fc.state_dict().items()}, 0
        else:
            bad3 += 1
            if bad3 >= 6: break
fc.load_state_dict(bsd3); fc.eval(); print(f'cabeza 3 (pronóstico): {step + 1} pasos, NLL val {best3:.4f}, {time.time() - t0:.0f} s', flush=True)


@torch.no_grad()
def unc_raw(Z, starts, chunk=None):
    chunk = chunk or max(1, 8192 // C); U_ = []
    for i in range(0, len(starts), chunk):
        st = starts[i:i + chunk]; B = len(st)
        idx = torch.as_tensor(st, device=dev)[:, None] + torch.arange(T, device=dev)
        x = Z[:, idx].permute(1, 0, 2).reshape(B * C, NP, P)
        U_.append(fc(enc(x, torch.zeros(B * C, NP, dtype=torch.bool, device=dev)))[:, F:].clamp(-10, 10).reshape(B, C, F))
    return torch.cat(U_)

EYE = torch.eye(NP, dtype=torch.bool, device=dev)


@torch.no_grad()
def score_and_feat(Z, starts, chunk=None):
    chunk = chunk or max(1, 4096 // C); A, L = [], []
    for i in range(0, len(starts), chunk):
        st = starts[i:i + chunk]; B = len(st)
        idx = torch.as_tensor(st, device=dev)[:, None] + torch.arange(T, device=dev)
        x = Z[:, idx].permute(1, 0, 2).reshape(B * C, NP, P)
        xr = x.repeat_interleave(NP, 0); m = EYE.repeat(B * C, 1)
        out = enc.rec(enc(xr, m)).reshape(B * C, NP, NP, P)
        err = ((out - x[:, None]) ** 2)[:, torch.arange(NP), torch.arange(NP)]
        A.append(torch.log(err.reshape(B, C, T) + EPS))
        L.append(enc(x, torch.zeros(B * C, NP, dtype=torch.bool, device=dev)).mean(1).reshape(B, C, D))
    return torch.cat(A), torch.cat(L)


KTOP = max(1, int(np.ceil(C / 10)))


def agg(lz, dim):
    return 0.5 * (lz.mean(dim) + lz.topk(KTOP, dim=dim).values.mean(dim))


@torch.no_grad()
def blocks_raw(Z):
    n = Z.shape[1]; st = np.arange(0, n - T + 1, T)
    if st[-1] + T < n: st = np.append(st, n - T)
    loga, _ = score_and_feat(Z, st); s = torch.empty((n, C), device=dev)
    s[(torch.as_tensor(st, device=dev)[:, None] + torch.arange(T, device=dev)).reshape(-1)] = loga.permute(0, 2, 1).reshape(-1, C)
    return s


raw_va = blocks_raw(Zva); CM, CS = raw_va.median(0).values, raw_va.std(0) + 1e-3
cal = lambda loga: (loga - CM[None, :, None]) / CS[None, :, None]
series_score = lambda Z, raw=None: agg(((blocks_raw(Z) if raw is None else raw) - CM) / CS, 1)


L = 8


def lagvec(Z, ends):
    ii = ends[:, None] - torch.arange(L - 1, -1, -1, device=dev)
    return Z[:, ii].permute(1, 2, 0).reshape(len(ends), L * C)


with torch.no_grad():
    ends = torch.as_tensor(rng.choice(np.arange(L - 1, Ztr.shape[1]), min(200000, Ztr.shape[1] - L + 1), replace=False), device=dev)
    V = lagvec(Ztr, ends).double(); vm = V.mean(0); ev, U = torch.linalg.eigh((V - vm).T @ (V - vm) / len(V))
    ev, U = ev.flip(0), U.flip(1); vm = vm.float(); del V
Uk, kk = None, 0


def set_pca(var):
    global Uk, kk
    kk = int((torch.cumsum(ev, 0) / ev.sum() < var).sum().item()) + 1; Uk = U[:, :kk].float()
    print(f'PCA entre canales: dim {L * C}, {kk} componentes ({100 * var:.0f} %)', flush=True)


@torch.no_grad()
def pca_raw(Z):
    n = Z.shape[1]; out = torch.empty((n, C), device=dev)
    for i0 in range(L - 1, n, 100000):
        e = torch.arange(i0, min(n, i0 + 100000), device=dev); Vc = lagvec(Z, e) - vm
        out[e] = torch.log(((Vc - (Vc @ Uk) @ Uk.T) ** 2).reshape(len(e), L, C).mean(1) + EPS)
    out[:L - 1] = out[L - 1]; return out


def pca_hist(sp, starts):
    idx = torch.as_tensor(starts, device=dev)[:, None] + torch.arange(L - 1, T, device=dev)
    h = sp[idx]; return torch.cat([h[:, :1].expand(-1, L - 1), h], 1)


@torch.no_grad()
def parts(Z, starts):
    chunk = max(1, 4096 // C); out = []
    for i in range(0, len(starts), chunk):
        loga, lat = score_and_feat(Z, starts[i:i + chunk]); lz = cal(loga)
        out.append((agg(lz, 1), lz.topk(KTOP, dim=1).values.mean(1), lat.mean(1), lat.max(1).values))
    return [torch.cat(z) for z in zip(*out)]


feats = lambda P_, ph: torch.cat([P_[0], P_[1], ph, P_[2], P_[3]], 1)
t0 = time.time(); s_tr, s_va = series_score(Ztr), series_score(Zva, raw_va)
stride = max(4, Ztr.shape[1] // 40000)
Otr = np.arange(T, Ztr.shape[1] - F + 1, stride); Ova = np.arange(T, Zva.shape[1] - F + 1, stride)
n_te = (Zte.shape[1] - T) // F; Ote = T + F * np.arange(n_te); Ov3 = np.arange(T, Zva.shape[1] - F + 1, F)
Ptr, Pva, Pte, Pv3 = parts(Ztr, Otr - T), parts(Zva, Ova - T), parts(Zte, Ote - T), parts(Zva, Ov3 - T)
fut = lambda s, O: s[torch.as_tensor(O, device=dev)[:, None] + torch.arange(F, device=dev)]
Y1tr, Y1va = fut(s_tr, Otr), fut(s_va, Ova); y1m, y1s = Y1tr.mean(), Y1tr.std() + EPS
print(f'rasgos sin PCA: {len(Otr)} orígenes train, {len(Ova)} val, {time.time() - t0:.0f} s', flush=True)

uv = unc_raw(Zva, Ov3 - T); UM, US = uv.permute(1, 0, 2).reshape(C, -1).median(1).values, uv.permute(1, 0, 2).reshape(C, -1).std(1) + 1e-3
ucal = lambda u: agg((u - UM[None, :, None]) / US[None, :, None], 1)
uva = ucal(uv); um_, us_ = uva.mean().item(), uva.std().item() + EPS
r_unc = ((ucal(unc_raw(Zte, Ote - T)) - um_) / us_).cpu().numpy(); v_unc = ((uva - um_) / us_).cpu().numpy()
det_rec = series_score(Zte).cpu().numpy().astype(np.float32)

@torch.no_grad()
def rec_win(w):
    B = w.shape[0]; x = w.reshape(B * C, NP, P); xr = x.repeat_interleave(NP, 0); m = EYE.repeat(B * C, 1)
    out = enc.rec(enc(xr, m)).reshape(B * C, NP, NP, P)
    err = ((out - x[:, None]) ** 2)[:, torch.arange(NP), torch.arange(NP)]
    return torch.log(err.reshape(B, C, T) + EPS)


@torch.no_grad()
def ftd_scores(Z, starts):
    chunk = max(1, 4096 // C); R_, P_ = [], []
    ends = [e for e in range(T + F, T, -T)]
    for i in range(0, len(starts), chunk):
        st = starts[i:i + chunk]; B = len(st)
        idx = torch.as_tensor(st, device=dev)[:, None] + torch.arange(T, device=dev)
        hist = Z[:, idx].permute(1, 0, 2)
        mu_ = fc(enc(hist.reshape(B * C, NP, P), torch.zeros(B * C, NP, dtype=torch.bool, device=dev)))[:, :F].reshape(B, C, F)
        S = torch.cat([hist, mu_], 2)
        rec = torch.full((B, C, F), float('nan'), device=dev)
        for e in ends:
            lg = rec_win(S[:, :, e - T:e]); pos = torch.arange(e - T, e, device=dev); keep = pos >= T
            tgt = pos[keep] - T; new = torch.isnan(rec[:, :, tgt])
            rec[:, :, tgt] = torch.where(new, lg[:, :, keep], rec[:, :, tgt])
        R_.append(agg(cal(rec), 1))
        V = S.unfold(2, L, 1)[:, :, T - L + 1:T + F - L + 1, :].permute(0, 2, 3, 1).reshape(B * F, L * C) - vm
        res = torch.log(((V - (V @ Uk) @ Uk.T) ** 2).reshape(B * F, L, C).mean(1) + EPS)
        P_.append(agg((res - PM) / PS, 1).reshape(B, F))
    return torch.cat(R_), torch.cat(P_)


class LinHead(nn.Module):
    def __init__(s, dl):
        super().__init__(); s.dl = dl
        s.l = nn.ModuleList([nn.Linear(T, F) for _ in range(2)]); s.t = nn.ModuleList([nn.Linear(T, F) for _ in range(2)]) if dl else None

    def forward(s, X):
        hs = [(X[:, :T] - y1m) / y1s, (X[:, 2 * T:3 * T] - y2m) / y2s]; out = []
        for j, h in enumerate(hs):
            if s.dl:
                tr = nn.functional.avg_pool1d(nn.functional.pad(h[:, None], (12, 12), mode='replicate'), 25, 1)[:, 0]
                out.append(s.l[j](h - tr) + s.t[j](tr))
            else: out.append(s.l[j](h))
        o = torch.cat(out, 1); return o, torch.zeros_like(o)


CFG = {'base': (16, 0.95, 'tanh'), 'lin': (16, 0.95, 'lin'), 'dlin': (16, 0.95, 'dlin'), 'ftd': (16, 0.95, 'ftd')}
cur_var, cache = None, {}
for name in a.configs.split(','):
    hl, var, mode = CFG[name]; t1 = time.time()
    if var != cur_var:
        set_pca(var); praw_va = pca_raw(Zva); PM, PS = praw_va.median(0).values, praw_va.std(0) + 1e-3
        series_pca = lambda Z, raw=None: agg(((pca_raw(Z) if raw is None else raw) - PM) / PS, 1)
        p_tr, p_va, p_te = series_pca(Ztr), series_pca(Zva, praw_va), series_pca(Zte)
        Xtr, Xva = feats(Ptr, pca_hist(p_tr, Otr - T)), feats(Pva, pca_hist(p_va, Ova - T))
        Xte, Xv3 = feats(Pte, pca_hist(p_te, Ote - T)), feats(Pv3, pca_hist(p_va, Ov3 - T))
        Y2tr, Y2va = fut(p_tr, Otr), fut(p_va, Ova); y2m, y2s = Y2tr.mean(), Y2tr.std() + EPS
        Ytr = torch.cat([(Y1tr - y1m) / y1s, (Y2tr - y2m) / y2s], 1); Yva = torch.cat([(Y1va - y1m) / y1s, (Y2va - y2m) / y2s], 1)
        xm, xs = Xtr.mean(0), Xtr.std(0) + EPS; cur_var = var
    wts = torch.tensor(0.5 ** (np.arange(T)[::-1] / hl), dtype=torch.float32, device=dev); wts = wts / wts.sum()
    amu = lambda X: X[:, :T]; phu = lambda X: X[:, 2 * T:3 * T]
    zstate = lambda X: torch.stack([((amu(X) @ wts) - y1m) / y1s, ((phu(X) @ wts) - y2m) / y2s], 1)

    class Head(nn.Module):
        def __init__(s, d_in):
            super().__init__()
            s.mlp = nn.Sequential(nn.Linear(d_in, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 2 * F))
            s.a = nn.Parameter(torch.zeros(2, F)); s.b = nn.Parameter(torch.zeros(2, F))

        def forward(s, X):
            xn = ((X - xm) / xs).clamp(-5, 5); zs = zstate(X); c = s.mlp(xn).reshape(-1, 2, F)
            pers = nn.functional.softplus(s.a)[None] * zs[:, :, None] + s.b[None]
            if mode == 'mlp': pers = torch.zeros_like(pers)
            corr = torch.tanh(c) if mode == 'tanh' else c
            return (pers + corr).reshape(-1, 2 * F), pers.reshape(-1, 2 * F)

    torch.manual_seed(a.seed + 1)
    if mode == 'ftd':
        fr, fp = ftd_scores(Zte, Ote - T); fvr, fvp = ftd_scores(Zva, Ov3 - T)
        out = torch.cat([(fr - y1m) / y1s, (fp - y2m) / y2s], 1).cpu().numpy(); out_v = torch.cat([(fvr - y1m) / y1s, (fvp - y2m) / y2s], 1).cpu().numpy()
        pers = np.zeros_like(out); alpha = beta = np.full((2, F), np.nan); best2, ep = np.nan, -1
    head = (LinHead(mode == 'dlin') if mode in ('lin', 'dlin') else Head(Xtr.shape[1])).to(dev); opt2 = torch.optim.AdamW(head.parameters(), 1e-3, weight_decay=1e-4)
    best2, bsd2, bad, ep = (np.inf, None, 0, 0) if mode != 'ftd' else (np.nan, None, 0, -1)
    for ep in (range(200) if mode != 'ftd' else []):
        head.train(); perm = torch.randperm(len(Xtr), device=dev)
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]; l = ((head(Xtr[b])[0] - Ytr[b]) ** 2).mean(); opt2.zero_grad(); l.backward(); opt2.step()
        head.eval()
        with torch.no_grad(): vl = ((head(Xva)[0] - Yva) ** 2).mean().item()
        if vl < best2 - 1e-4: best2, bsd2, bad = vl, {k: v.clone() for k, v in head.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 10: break
    if mode != 'ftd':
        head.load_state_dict(bsd2); head.eval()
        with torch.no_grad():
            out, pers = [t.cpu().numpy() for t in head(Xte)]; out_v = head(Xv3)[0].cpu().numpy()
            alpha = nn.functional.softplus(head.a).cpu().numpy() if hasattr(head, 'a') else np.full((2, F), np.nan)
            beta = head.b.cpu().numpy() if hasattr(head, 'b') else np.full((2, F), np.nan)
    r_rec, r_pca = out[:, :F], out[:, F:]
    w = 0.5 ** (np.arange(T)[::-1] / hl); ewm = lambda h: (h * w).sum(1) / w.sum()
    am, phn = Pte[0].cpu().numpy(), pca_hist(p_te, Ote - T).cpu().numpy()
    abl = {'estado_rec_ewm16': ewm(am), 'estado_pca_ewm16': ewm(phn),
           'estado_suma_ewm16': (ewm(am) - y1m.item()) / y1s.item() + (ewm(phn) - y2m.item()) / y2s.item()}
    fn = f'{a.out}/afs_{a.ds}_F{F}_s{a.seed}{a.tag}' + ('' if name == 'base' else f'_{name}') + '.npz'
    np.savez_compressed(fn + '.tmp.npz', r=(r_rec + r_pca + r_unc).astype(np.float32), r_base=(r_rec + r_pca).astype(np.float32), r_unc=r_unc.astype(np.float32),
                        r_pers=(pers[:, :F] + pers[:, F:]).astype(np.float32), r_rec=r_rec.astype(np.float32), r_pca=r_pca.astype(np.float32),
                        val_rec=out_v[:, :F].astype(np.float32), val_pca=out_v[:, F:].astype(np.float32), val_unc=v_unc.astype(np.float32),
                        alpha=alpha.astype(np.float32), beta=beta.astype(np.float32), half_life=hl, pca_var=var, mode=mode, mask=a.mask,
                        origins=Ote, T=T, F=F, **({'test_label': YTE} if YTE is not None else {}), det_rec=det_rec, det_pca=p_te.cpu().numpy().astype(np.float32),
                        val_mse=best2, steps1_val=best, n_pca=kk, **{k: v.astype(np.float32) for k, v in abl.items()})
    os.replace(fn + '.tmp.npz', fn)
    print(f'{name}: {ep + 1} épocas, MSE val {best2:.4f}, alfa medio {np.nanmean(alpha) if np.isfinite(alpha).any() else float('nan'):.3f}; guardado {fn} ({time.time() - t1:.0f} s)', flush=True)
print(f'total {time.time() - t00:.0f} s', flush=True)
