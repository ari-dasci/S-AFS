"""TAP (Hu et al., IEEE TKDE 2026) under the protocol of EVOLVE: our implementation from the paper, since no code is
published. One run gives the four horizons.
Usage: python baselines/tap_driver.py --data data --ds MSL --seed 2021 --out results/afs
"""
import argparse, os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ap_common as C

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--ds', required=True)
ap.add_argument('--seed', type=int, default=2021); ap.add_argument('--out', required=True)
ap.add_argument('--epochs', type=int, default=10); ap.add_argument('--patience', type=int, default=3)
ap.add_argument('--batch', type=int, default=64); ap.add_argument('--lr', type=float, default=1e-5)
ap.add_argument('--max_windows', type=int, default=60000); ap.add_argument('--tag', default='_tap')
a = ap.parse_args()
outs = {F: C.out_path(a.out, a.ds, F, a.seed, a.tag) for F in C.FS}
if all(os.path.exists(p) for p in outs.values()): print('ya existe'); sys.exit(0)
T = C.T; t0 = time.time()
tr, te, y = C.load(a.data, a.ds); NV = tr.shape[1]
from sklearn.preprocessing import StandardScaler
sc = StandardScaler().fit(tr); Ztr, Zva = C.split(sc.transform(tr).astype(np.float32)); Zte = sc.transform(te).astype(np.float32)
print(a.ds, 'C', NV, 'train', len(Ztr), 'val', len(Zva), 'test', len(Zte), flush=True)

import torch, torch.nn as nn, torch.nn.functional as Fn
C.seed_all(a.seed); dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PS, D, NH, DFF, DROP, K, SMAX = (2, 4, 8), 128, 8, 256, 0.1, 2, 0.5
HSUB, SSUB = T // 2, T // 8


def periods(x):
    sub = x.unfold(-1, HSUB, SSUB)
    A = torch.fft.rfft(sub, dim=-1).abs()[..., 1:]
    An = A / (A.norm(dim=-1, keepdim=True) + 1e-8); S = An @ An.transpose(1, 2)
    S = S - 2 * torch.eye(S.shape[1], device=x.device)
    idx = S.flatten(1).argmax(1); i, j = idx // S.shape[1], idx % S.shape[1]
    ar = torch.arange(len(x), device=x.device)
    f = torch.topk(A[ar, i] + A[ar, j], K, dim=-1).indices + 1
    return (HSUB / f.float()).round().clamp(1, T // 2).long()


def last_mask(r):
    return (torch.arange(T, device=r.device)[None, :] >= (T - r)[:, None]).float()


def negatives(x, r):
    M = len(x); m = last_mask(r); kind = torch.randint(0, 6, (M,), device=x.device)
    sig = torch.rand(M, 1, device=x.device) * SMAX; mu = x.mean(-1, keepdim=True)
    t_idx = torch.arange(T, device=x.device).float()[None, :].expand(M, T)
    comp = (T - 1 - (T - 1 - t_idx) * 2).clamp(0, T - 1).long()
    shift = (t_idx - (r[:, None].float() / 2).clamp(min=1)).clamp(0, T - 1).long()
    vm = (2 * (T - r[:, None]) + r[:, None] - 1 - t_idx.long()).clamp(0, T - 1)
    cands = torch.stack([x * (1 + sig * torch.sign(torch.randn(M, 1, device=x.device))),
                         torch.gather(x, 1, comp), 2 * mu - x, torch.gather(x, 1, shift),
                         x * (sig * torch.randn_like(x) + 1), torch.gather(x, 1, vm)], 0)
    xn = cands[kind, torch.arange(M, device=x.device)]
    return x * (1 - m) + xn * m


class TAP(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb = nn.ModuleList([nn.Linear(p, D) for p in PS]); s.pos = nn.ParameterList([nn.Parameter(torch.randn(T // p, D) * 0.02) for p in PS])
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, NH, DFF, DROP, activation='gelu', batch_first=True), 3)
        s.dec = nn.Sequential(nn.Linear(sum(T // p for p in PS) * D, D), nn.GELU(), nn.Linear(D, T))
    def encode(s, x):
        return [s.enc(s.emb[k](x.reshape(len(x), T // p, p)) + s.pos[k]) for k, p in enumerate(PS)]
    def recon(s, zs): return s.dec(torch.cat([z.flatten(1) for z in zs], 1))


model = TAP().to(dev); opt = torch.optim.Adam(model.parameters(), lr=a.lr)


def inorm(xb):
    mu = xb.mean(1, keepdim=True); sd = torch.sqrt(xb.var(1, keepdim=True, unbiased=False) + 1e-5)
    return ((xb - mu) / sd).transpose(1, 2).reshape(-1, T)


def con_loss(zp, zn, B):
    s_ = len(zp); P = torch.stack(zp, 0).reshape(s_, B, NV, -1); Nn = torch.stack(zn, 0).reshape(s_, B, NV, -1); L = 0.0
    for p in range(s_):
        anc = P[p]
        num = sum(torch.exp((anc * P[q]).sum(-1)) for q in range(s_) if q != p)
        sim_all = torch.einsum('bid,kbjd->bkij', anc, P)
        off = ~torch.eye(NV, dtype=torch.bool, device=anc.device)
        den_v = (torch.exp(sim_all) * off[None, None]).sum((1, 3))
        den_n = torch.exp((anc * Nn[p]).sum(-1))
        L = L - torch.log(num / (den_v + den_n)).mean()
    return L / s_


def step(xb, train=True):
    B = xb.shape[0]; x = inorm(xb)
    with torch.no_grad(): per = periods(x)
    r = per[torch.arange(len(x), device=dev), torch.randint(0, K, (len(x),), device=dev)] if train else per[:, 0]
    xm = x * (1 - last_mask(r))
    zs = model.encode(xm); xr = model.recon(zs); l_rec = Fn.mse_loss(xr, x)
    zn = model.encode(negatives(x, r))
    zp = [Fn.normalize(z.mean(1), dim=-1) for z in zs]; zq = [Fn.normalize(z.mean(1), dim=-1) for z in zn]
    return 0.3 * con_loss(zp, zq, B) + 0.7 * l_rec, (x, xr, zs)


rng = np.random.default_rng(a.seed); itr = np.arange(len(Ztr) - T + 1); iva = np.arange(len(Zva) - T + 1)
win = lambda Z, idx: torch.tensor(np.stack([Z[i:i + T] for i in idx]), device=dev)
best, bad, state = np.inf, 0, None
for ep in range(a.epochs):
    model.train(); idx = rng.permutation(C.subsample(itr, a.max_windows, rng)); te0 = time.time(); tl = []
    for i in range(0, len(idx), a.batch):
        loss, _ = step(win(Ztr, idx[i:i + a.batch])); opt.zero_grad(); loss.backward(); opt.step(); tl.append(loss.item())
    model.eval(); vl = []
    with torch.no_grad():
        for i in range(0, len(iva), 256): b = iva[i:i + 256]; vl.append(step(win(Zva, b), train=False)[0].item() * len(b))
    vl = float(np.sum(vl) / len(iva)) if len(iva) else float(np.mean(tl))
    print(f'época {ep + 1}: pérdida {np.mean(tl):.4f}, validación {vl:.4f}, {time.time() - te0:.0f} s', flush=True)
    if vl < best: best, bad, state = vl, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= a.patience: print('parada temprana', flush=True); break
model.load_state_dict(state); model.eval(); t1 = time.time()


@torch.no_grad()
def score(ends):
    out = []
    for i in range(0, len(ends), 128):
        xb = torch.tensor(np.stack([Zte[o - T + 1:o + 1] for o in ends[i:i + 128]]), device=dev); B = xb.shape[0]
        _, (x, xr, zs) = step(xb, train=False)
        up = [Fn.normalize(z, dim=-1).repeat_interleave(p, dim=1) for z, p in zip(zs, PS)]
        dist = sum((up[i_] - up[j_]).norm(dim=-1) for i_ in range(len(PS)) for j_ in range(i_ + 1, len(PS)))
        pt = (xr - x) ** 2 + dist
        out.append(pt.reshape(B, NV, T).mean((1, 2)).cpu().numpy())
    return np.concatenate(out)


for F in C.FS:
    O = C.origins(len(Zte), F); C.save(a.out, a.ds, F, a.seed, a.tag, C.hold(score(O - 1), F), y, 'TAP (implementación propia)', fit_seconds=t1 - t0)
print(f'total {time.time() - t0:.0f} s', flush=True)
