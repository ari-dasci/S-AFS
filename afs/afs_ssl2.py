"""SS-AFS (outputs _ssl2): AFS (afs_v6v.py, unchanged) plus a self-supervised head that predicts, for each horizon step,
whether an injected anomaly will occur (known mask, cross-entropy loss). Variant not adopted.
Usage: python afs/afs_ssl2.py --ds MSL --data <data dir> --out <dir> [--seed 2021] [--F 128]
"""
import argparse, json, os, time
import numpy as np, pandas as pd, torch
from torch import nn

ap = argparse.ArgumentParser()
ap.add_argument('--ds', required=True); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--seed', type=int, default=2021); ap.add_argument('--F', type=int, default=128)
ap.add_argument('--kinds', default='0,1,2'); ap.add_argument('--grad', type=int, default=2)
ap.add_argument('--steps1', type=int, default=40000); ap.add_argument('--tag', default='')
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
    m = torch.rand(n_b, NP, device=dev) < 0.4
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
                x = windows(Zva, st, ch); m = torch.rand(len(st), NP, device=dev, generator=g) < 0.4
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
    ev, U = ev.flip(0), U.flip(1); kk = int((torch.cumsum(ev, 0) / ev.sum() < 0.95).sum().item()) + 1
    Uk, vm = U[:, :kk].float(), vm.float(); del V
print(f'PCA entre canales: dim {L * C}, {kk} componentes (95 %)', flush=True)


@torch.no_grad()
def pca_raw(Z):
    n = Z.shape[1]; out = torch.empty((n, C), device=dev)
    for i0 in range(L - 1, n, 100000):
        e = torch.arange(i0, min(n, i0 + 100000), device=dev); Vc = lagvec(Z, e) - vm
        out[e] = torch.log(((Vc - (Vc @ Uk) @ Uk.T) ** 2).reshape(len(e), L, C).mean(1) + EPS)
    out[:L - 1] = out[L - 1]; return out


praw_va = pca_raw(Zva); PM, PS = praw_va.median(0).values, praw_va.std(0) + 1e-3
series_pca = lambda Z, raw=None: agg(((pca_raw(Z) if raw is None else raw) - PM) / PS, 1)


def pca_hist(sp, starts):
    idx = torch.as_tensor(starts, device=dev)[:, None] + torch.arange(L - 1, T, device=dev)
    h = sp[idx]; return torch.cat([h[:, :1].expand(-1, L - 1), h], 1)


def feats(loga, lat, ph):
    lz = cal(loga); am, ax = agg(lz, 1), lz.topk(KTOP, dim=1).values.mean(1)
    return torch.cat([am, ax, ph, lat.mean(1), lat.max(1).values], 1)


t0 = time.time(); s_tr, s_va = series_score(Ztr), series_score(Zva, raw_va); p_tr, p_va, p_te = series_pca(Ztr), series_pca(Zva, praw_va), series_pca(Zte)
stride = max(4, Ztr.shape[1] // 40000)
Otr = np.arange(T, Ztr.shape[1] - F + 1, stride); Ova = np.arange(T, Zva.shape[1] - F + 1, stride)
Xtr = feats(*score_and_feat(Ztr, Otr - T), pca_hist(p_tr, Otr - T)); Xva = feats(*score_and_feat(Zva, Ova - T), pca_hist(p_va, Ova - T))
fut = lambda s, O: s[torch.as_tensor(O, device=dev)[:, None] + torch.arange(F, device=dev)]
Y1tr, Y1va, Y2tr, Y2va = fut(s_tr, Otr), fut(s_va, Ova), fut(p_tr, Otr), fut(p_va, Ova)
y1m, y1s, y2m, y2s = Y1tr.mean(), Y1tr.std() + EPS, Y2tr.mean(), Y2tr.std() + EPS
Ytr = torch.cat([(Y1tr - y1m) / y1s, (Y2tr - y2m) / y2s], 1); Yva = torch.cat([(Y1va - y1m) / y1s, (Y2va - y2m) / y2s], 1)
xm, xs = Xtr.mean(0), Xtr.std(0) + EPS
print(f'rasgos: {len(Otr)} orígenes train, {len(Ova)} val, dim {Xtr.shape[1]}, {time.time() - t0:.0f} s', flush=True)

wts = torch.tensor(0.5 ** (np.arange(T)[::-1] / 16), dtype=torch.float32, device=dev); wts = wts / wts.sum()
amu = lambda X: X[:, :T]; phu = lambda X: X[:, 2 * T:3 * T]
def zstate(X): return torch.stack([((amu(X) @ wts) - y1m) / y1s, ((phu(X) @ wts) - y2m) / y2s], 1)


class Head(nn.Module):
    def __init__(s, d_in):
        super().__init__()
        s.mlp = nn.Sequential(nn.Linear(d_in, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 2 * F))
        s.a = nn.Parameter(torch.zeros(2, F)); s.b = nn.Parameter(torch.zeros(2, F))

    def forward(s, X):
        xn = ((X - xm) / xs).clamp(-5, 5); zs = zstate(X)
        pers = nn.functional.softplus(s.a)[None] * zs[:, :, None] + s.b[None]
        return (pers + torch.tanh(s.mlp(xn)).reshape(-1, 2, F)).reshape(-1, 2 * F), pers.reshape(-1, 2 * F)


head = Head(Xtr.shape[1]).to(dev)
opt2 = torch.optim.AdamW(head.parameters(), 1e-3, weight_decay=1e-4)
best2, bsd2, bad, ep = np.inf, None, 0, 0
for ep in range(200):
    head.train(); perm = torch.randperm(len(Xtr), device=dev)
    for i in range(0, len(perm), 512):
        b = perm[i:i + 512]; l = ((head(Xtr[b])[0] - Ytr[b]) ** 2).mean(); opt2.zero_grad(); l.backward(); opt2.step()
    head.eval()
    with torch.no_grad(): vl = ((head(Xva)[0] - Yva) ** 2).mean().item()
    if vl < best2 - 1e-4: best2, bsd2, bad = vl, {k: v.clone() for k, v in head.state_dict().items()}, 0
    else:
        bad += 1
        if bad >= 10: break
head.load_state_dict(bsd2); head.eval()
print(f'etapa2: {ep + 1} épocas, MSE val {best2:.4f} (ref. predecir la media {Yva.pow(2).mean().item():.4f})', flush=True)

n_te = (Zte.shape[1] - T) // F; Ote = T + F * np.arange(n_te)
loga, lat = score_and_feat(Zte, Ote - T); ph = pca_hist(p_te, Ote - T)
with torch.no_grad(): out, pers = [t.cpu().numpy() for t in head(feats(loga, lat, ph))]
r_rec, r_pca = out[:, :F], out[:, F:]
Ov3 = np.arange(T, Zva.shape[1] - F + 1, F)
uv = unc_raw(Zva, Ov3 - T); UM, US = uv.permute(1, 0, 2).reshape(C, -1).median(1).values, uv.permute(1, 0, 2).reshape(C, -1).std(1) + 1e-3
ucal = lambda u: agg((u - UM[None, :, None]) / US[None, :, None], 1)
uva = ucal(uv); um_, us_ = uva.mean().item(), uva.std().item() + EPS
r_unc = ((ucal(unc_raw(Zte, Ote - T)) - um_) / us_).cpu().numpy()
loga_v, lat_v = score_and_feat(Zva, Ov3 - T); ph_v = pca_hist(p_va, Ov3 - T)
with torch.no_grad(): out_v = head(feats(loga_v, lat_v, ph_v))[0].cpu().numpy()
v_rec, v_pca, v_unc = out_v[:, :F], out_v[:, F:], ((uva - um_) / us_).cpu().numpy()
w = 0.5 ** (np.arange(T)[::-1] / 16); ewm = lambda h: (h * w).sum(1) / w.sum()
am, phn = agg(cal(loga), 1).cpu().numpy(), ph.cpu().numpy()
abl = {'estado_rec_ewm16': ewm(am), 'estado_pca_ewm16': ewm(phn),
       'estado_suma_ewm16': (ewm(am) - y1m.item()) / y1s.item() + (ewm(phn) - y2m.item()) / y2s.item()}
t0 = time.time(); gen_aug = np.random.default_rng(a.seed + 1000); tg = torch.Generator(device=dev).manual_seed(a.seed + 1000); torch.manual_seed(a.seed + 2000)


KINDS = [int(k) for k in a.kinds.split(',')]


def inject(Z, cover=0.15):
    Za = Z.clone(); n = Z.shape[1]; M = torch.zeros(n, device=dev); tot = 0
    while tot < cover * n:
        d = int(np.exp(gen_aug.uniform(np.log(4), np.log(4 * T)))); s0 = int(gen_aug.integers(T, max(T + 1, n - d))); d = min(d, n - s0)
        m = max(1, int(round(C * gen_aug.uniform(0.05, 0.5)))); ch = torch.as_tensor(gen_aug.choice(C, m, replace=False), device=dev)
        kind = int(gen_aug.choice(KINDS)); env = torch.ones(d, device=dev)
        if (gen_aug.integers(0, 2) if a.grad == 2 else a.grad): env = (torch.arange(1, d + 1, device=dev) / max(1, d // 2)).clamp(max=1.0)
        seg = Za[ch, s0:s0 + d]
        if kind == 0: seg = seg + torch.as_tensor(gen_aug.choice([-1.0, 1.0], m) * gen_aug.uniform(1, 4, m), dtype=torch.float32, device=dev)[:, None] * env
        elif kind == 1: seg = seg + torch.randn(m, d, device=dev, generator=tg) * float(gen_aug.uniform(1, 3)) * env
        else: seg = seg * (1 - env) + seg[:, :1] * env
        Za[ch, s0:s0 + d] = seg; M[s0:s0 + d] = 1.0; tot += d
    return Za, M


def inj_set(Z, O):
    Za, M = inject(Z); return feats(*score_and_feat(Za, O - T), pca_hist(series_pca(Za), O - T)), fut(M, O)


sets = [inj_set(Ztr, Otr) for _ in range(2)]; XmV, YmV = inj_set(Zva, Ova)
XmT = torch.cat([Xtr] + [x for x, _ in sets]); YmT = torch.cat([torch.zeros(len(Xtr), F, device=dev)] + [y for _, y in sets]); del sets
XmV = torch.cat([Xva, XmV]); YmV = torch.cat([torch.zeros(len(Xva), F, device=dev), YmV])
nrm = lambda X: ((X - xm) / xs).clamp(-5, 5)
mh = nn.Sequential(nn.Linear(XmT.shape[1], 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, F)).to(dev)
opt3 = torch.optim.AdamW(mh.parameters(), 1e-3, weight_decay=1e-4); bce = nn.functional.binary_cross_entropy_with_logits
best3, bsd3, bad, ep = np.inf, None, 0, 0
for ep in range(200):
    mh.train(); perm = torch.randperm(len(XmT), device=dev)
    for i in range(0, len(perm), 512):
        b = perm[i:i + 512]; l = bce(mh(nrm(XmT[b])), YmT[b]); opt3.zero_grad(); l.backward(); opt3.step()
    mh.eval()
    with torch.no_grad(): vl = bce(mh(nrm(XmV)), YmV).item()
    if vl < best3 - 1e-4: best3, bsd3, bad = vl, {k: v.clone() for k, v in mh.state_dict().items()}, 0
    else:
        bad += 1
        if bad >= 10: break
mh.load_state_dict(bsd3); mh.eval(); p0 = YmV.mean().item(); ref3 = -(p0 * np.log(p0) + (1 - p0) * np.log(1 - p0))
with torch.no_grad(): lg_v = mh(nrm(feats(loga_v, lat_v, ph_v))); lg_t = mh(nrm(feats(loga, lat, ph)))
r_mask = ((lg_t - lg_v.mean()) / (lg_v.std() + EPS)).cpu().numpy(); v_mask = ((lg_v - lg_v.mean()) / (lg_v.std() + EPS)).cpu().numpy()
print(f'SS-AFS: {len(XmT)} orígenes train, {ep + 1} épocas, BCE val {best3:.4f} (ref. tasa base {ref3:.4f}), positivos {p0:.3f}, {time.time() - t0:.0f} s', flush=True)
fn = f'{a.out}/afs_{a.ds}_F{F}_s{a.seed}{a.tag}.npz'
np.savez_compressed(fn, r=(r_rec + r_pca + r_unc).astype(np.float32), r_base=(r_rec + r_pca).astype(np.float32), r_unc=r_unc.astype(np.float32), r_pers=(pers[:, :F] + pers[:, F:]).astype(np.float32), r_rec=r_rec.astype(np.float32), r_pca=r_pca.astype(np.float32), val_rec=v_rec.astype(np.float32), val_pca=v_pca.astype(np.float32), val_unc=v_unc.astype(np.float32),
                    r_mask=r_mask.astype(np.float32), val_mask=v_mask.astype(np.float32), mask_bce=best3, mask_ref=ref3, origins=Ote, T=T, F=F, **({'test_label': YTE} if YTE is not None else {}), det_rec=series_score(Zte).cpu().numpy().astype(np.float32), det_pca=p_te.cpu().numpy().astype(np.float32), val_mse=best2, steps1_val=best, n_pca=kk, **{k: v.astype(np.float32) for k, v in abl.items()})
print(f'guardado {fn}; total {time.time() - t00:.0f} s', flush=True)
