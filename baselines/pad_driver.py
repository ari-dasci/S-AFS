"""PAD (Jhin et al., KDD 2023) under the protocol of EVOLVE: our implementation from the paper with torchcde, since in the
published code (https://github.com/sheoyon-jhin/PAD, commit ca0e9b0) the distillation term does not propagate gradients
to the precursor branch.
Usage: python baselines/pad_driver.py --data data --ds MSL --F 64 --seed 2021 --out results/afs
"""
import argparse, os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ap_common as C

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--ds', required=True); ap.add_argument('--F', type=int, required=True)
ap.add_argument('--seed', type=int, default=2021); ap.add_argument('--out', required=True)
ap.add_argument('--epochs', type=int, default=50); ap.add_argument('--patience', type=int, default=10)
ap.add_argument('--batch', type=int, default=256); ap.add_argument('--lr', type=float, default=1e-2); ap.add_argument('--wd', type=float, default=1e-4)
ap.add_argument('--gamma', type=float, default=0.1); ap.add_argument('--tag', default='_pad')
ap.add_argument('--max_windows', type=int, default=2048)
a = ap.parse_args()
fn = C.out_path(a.out, a.ds, a.F, a.seed, a.tag)
if os.path.exists(fn): print('ya existe', fn); sys.exit(0)
T, Fh = C.T, a.F; t0 = time.time()
tr, te, y = C.load(a.data, a.ds); N = tr.shape[1]
from sklearn.preprocessing import StandardScaler
sc = StandardScaler().fit(tr); Ztr, Zva = C.split(sc.transform(tr).astype(np.float32)); Zte = sc.transform(te).astype(np.float32)


def augment(Z, gamma, rng):
    M = len(Z); L = []
    while sum(L) <= gamma * M: L.append(int(rng.integers(100, 501)))
    L = [min(l, M // 2) for l in L]
    starts = np.sort(rng.integers(0, M, len(L))); src = rng.integers(0, M, len(L))
    parts, lab, prev = [], [], 0
    for s0, r0, l in zip(starts, src, L):
        parts.append(Z[prev:s0]); lab.append(np.zeros(s0 - prev))
        seg = Z[r0:r0 + l]; parts.append(seg); lab.append(np.ones(len(seg))); prev = s0
    parts.append(Z[prev:]); lab.append(np.zeros(M - prev))
    return np.concatenate(parts).astype(np.float32), np.concatenate(lab).astype(np.float32)


rng = np.random.default_rng(a.seed)
Xtr, Ltr = augment(Ztr, a.gamma, rng); Xva, Lva = augment(Zva, a.gamma, rng)
print(a.ds, 'C', N, 'F', Fh, 'train', len(Xtr), f'({Ltr.mean():.3f} generadas)', 'val', len(Xva), 'test', len(Zte), flush=True)

import torch, torch.nn as nn, torchcde
C.seed_all(a.seed); dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
HD, HF, HG, HC = 64, 256, 512, 256


def mlp(i, w, o, depth):
    L = [nn.Linear(i, w), nn.ReLU()]
    for _ in range(depth - 2): L += [nn.Linear(w, w), nn.ReLU()]
    return nn.Sequential(*L, nn.Linear(w, o), nn.Tanh())


class Field(nn.Module):
    def __init__(s):
        super().__init__(); s.f = mlp(HD, HF, HD * N, 5); s.g = mlp(HD, HG, HD * N, 5); s.c = mlp(HD, HC, HD * N, 2)
    def forward(s, t, hz):
        h, z = hz[..., :HD], hz[..., HD:]
        fh = (s.f(h) + s.c(h)).view(-1, HD, N); gz = (s.g(z) + s.c(z)).view(-1, HD, N)
        return torch.cat([fh, gz], 1)


class PAD(nn.Module):
    def __init__(s):
        super().__init__(); s.field = Field(); s.ih = nn.Linear(N, HD); s.iz = nn.Linear(N, HD); s.ra = nn.Linear(HD, 1); s.rp = nn.Linear(HD, 1)
    def forward(s, x):
        X = torchcde.CubicSpline(torchcde.hermite_cubic_coefficients_with_backward_differences(x))
        x0 = X.evaluate(X.interval[0]); hz0 = torch.cat([s.ih(x0), s.iz(x0)], -1)
        hzT = torchcde.cdeint(X=X, func=s.field, z0=hz0, t=X.interval, adjoint=False, method='rk4', options=dict(step_size=1.0))[:, -1]
        return s.ra(hzT[:, :HD]).squeeze(-1), s.rp(hzT[:, HD:]).squeeze(-1)


model = PAD().to(dev); opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd); bce = nn.functional.binary_cross_entropy_with_logits


def windows(X, L):
    ts = np.arange(T, len(X) - Fh + 1, T)
    return (torch.tensor(np.stack([X[t - T:t] for t in ts])), torch.tensor(np.array([L[t - T:t].max() for t in ts]), dtype=torch.float32),
            torch.tensor(np.stack([X[t:t + Fh] for t in ts])))


def loss_of(xb, yb, nb):
    la, lp = model(xb)
    with torch.no_grad(): tea = torch.sigmoid(model(nb)[0])
    return bce(la, yb) + bce(lp, tea)


Wtr, Ytr, Ntr = windows(Xtr, Ltr); Wva, Yva, Nva = windows(Xva, Lva)
print('ventanas', len(Wtr), 'validación', len(Wva), flush=True)
best, bad, state = np.inf, 0, None
for ep in range(a.epochs):
    model.train(); perm = torch.randperm(len(Wtr), generator=torch.Generator().manual_seed(a.seed + ep))[:a.max_windows]; te0 = time.time(); tl = []
    for i in range(0, len(perm), a.batch):
        b = perm[i:i + a.batch]; loss = loss_of(Wtr[b].to(dev), Ytr[b].to(dev), Ntr[b].to(dev))
        opt.zero_grad(); loss.backward(); opt.step(); tl.append(loss.item())
    model.eval(); vl = []
    with torch.no_grad():
        for i in range(0, len(Wva), a.batch): vl.append(loss_of(Wva[i:i + a.batch].to(dev), Yva[i:i + a.batch].to(dev), Nva[i:i + a.batch].to(dev)).item() * len(Wva[i:i + a.batch]))
    vl = float(np.sum(vl) / len(Wva)) if len(Wva) else float(np.mean(tl))
    print(f'época {ep + 1}: pérdida {np.mean(tl):.4f}, validación {vl:.4f}, {time.time() - te0:.0f} s', flush=True)
    if vl < best: best, bad, state = vl, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= a.patience: print('parada temprana', flush=True); break
model.load_state_dict(state); model.eval(); t1 = time.time()
O = C.origins(len(Zte), Fh); s = []
with torch.no_grad():
    for i in range(0, len(O), a.batch):
        s.append(torch.sigmoid(model(torch.tensor(np.stack([Zte[o - T:o] for o in O[i:i + a.batch]]), device=dev))[1]).cpu().numpy())
C.save(a.out, a.ds, Fh, a.seed, a.tag, C.hold(np.concatenate(s), Fh), y, 'PAD (implementación propia)', fit_seconds=t1 - t0)
print(f'total {time.time() - t0:.0f} s', flush=True)
