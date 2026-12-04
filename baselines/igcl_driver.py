"""IGCL (Zhao et al., KDD 2025) under the protocol of EVOLVE: our implementation from the paper, with the details that the
paper does not give taken from the code of the authors (https://github.com/zhkai/IGCL, commit dceb6a2) when it has an
equivalent. One run gives the four horizons.
Usage: python baselines/igcl_driver.py --data data --ds MSL --seed 2021 --out results/afs
"""
import argparse, os, sys, time, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ap_common as C

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--ds', required=True)
ap.add_argument('--seed', type=int, default=2021); ap.add_argument('--out', required=True)
ap.add_argument('--epochs', type=int, default=10); ap.add_argument('--max_windows', type=int, default=60000); ap.add_argument('--tag', default='_igcl')
a = ap.parse_args()
outs = {F: C.out_path(a.out, a.ds, F, a.seed, a.tag) for F in C.FS}
if all(os.path.exists(p) for p in outs.values()): print('ya existe'); sys.exit(0)
T = C.T; t0 = time.time()
tr, te, y = C.load(a.data, a.ds); N = tr.shape[1]
from sklearn.preprocessing import StandardScaler
sc = StandardScaler().fit(tr); Ztr, Zva = C.split(sc.transform(tr).astype(np.float32)); Zte = sc.transform(te).astype(np.float32)
print(a.ds, 'C', N, 'train', len(Ztr), 'val', len(Zva), 'test', len(Zte), flush=True)

import torch, torch.nn as nn, torch.nn.functional as Fn
C.seed_all(a.seed); dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
H, P, D, S, K, TAU, LAM, DROP = 32, 2, 64, 3, 16, 0.1, 0.5, 0.2
BETA = torch.tensor([0.1, 0.2, 0.3], device=dev)


class TCN(nn.Module):
    def __init__(s):
        super().__init__(); s.emb = nn.Linear(N, D); s.br = nn.ModuleList()
        for k in (2, 3):
            L = math.ceil(math.log2((2 * H - 1) / (k - 1) + 1)); s.br.append(nn.ModuleList([nn.Conv1d(D, D, k, dilation=2 ** l) for l in range(L)]))
        s.do = nn.Dropout(DROP)
    def forward(s, x):
        v = torch.relu(s.emb(x)).transpose(1, 2); outs = []
        for convs in s.br:
            h = v
            for c in convs: h = h + s.do(torch.relu(c(Fn.pad(h, ((c.kernel_size[0] - 1) * c.dilation[0], 0)))))
            outs.append(h)
        return torch.stack(outs, 0).mean(0).transpose(1, 2)


class Gen(nn.Module):
    def __init__(s):
        super().__init__(); s.mlp = nn.Sequential(nn.Linear(2 * H + 1, 128), nn.ReLU(), nn.Linear(128, 2 * H))
    def forward(s, xi):
        x = torch.randn_like(xi); kl = 0.0
        for st in range(S, 0, -1):
            o = s.mlp(torch.cat([x, torch.full_like(xi[:, :1], st / S), xi], 1)); mu, ls = o[:, :H], o[:, H:].clamp(-5, 5)
            sig2 = torch.exp(2 * ls); b = BETA[st - 1]
            x = (x - torch.sqrt(b) * (torch.exp(ls) * torch.randn_like(x) + mu)) / torch.sqrt(1 - b)
            kl = kl + 0.5 * (-torch.log(sig2) + sig2 - 1).mean()
        return x, kl


enc, gen = TCN().to(dev), Gen().to(dev)
opt = torch.optim.Adam(list(enc.parameters()) + list(gen.parameters()), lr=1e-4, weight_decay=1e-8)
memory = []


def inorm(x):
    mu = x.mean(1, keepdim=True); sd = torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5); return (x - mu) / sd


def inject(x, pat):
    return torch.cat([x[:, :T - H], x[:, T - H:] + pat], 1)


def batch_terms(xb, train=True):
    x = inorm(xb); B = len(x)
    var = torch.randint(0, N, (B,), device=dev); ar = torch.arange(B, device=dev)
    R, kl = gen(x[ar, T - H:, var])
    pat = torch.zeros(B, H, N, device=dev); pat[ar, :, var] = R
    Z = Fn.normalize(enc(torch.cat([x, inject(x, pat)] + [inject(x, m) for m in memory], 0)), dim=-1).view(2 + len(memory), B, T, -1)
    zp, negs = Z[0], Z[1:]
    anc = zp[:, T - H:]
    pos = torch.stack([zp[:, T - H - j * H:T - j * H] for j in range(1, P + 1)], 0)
    ps = torch.exp((anc[None] * pos).sum(-1) / TAU).sum(0)
    nsim = torch.stack([(anc * n[:, T - H:]).sum(-1) for n in negs], 0)
    lc = -torch.log(ps / (torch.exp(nsim / TAU).sum(0) + ps)).mean()
    loss = lc + LAM * kl + 0.5 * (R ** 2).mean()
    if train:
        with torch.no_grad():
            new = pat.mean(0).detach()
            for j in range(len(memory)): memory[j] = memory[j] + new
            memory.append(new)
            if len(memory) > K:
                Zi = Fn.normalize(enc(torch.cat([inject(x, m) for m in memory], 0)), dim=-1).view(len(memory), B, T, -1)[:, :, T - H:]
                memory.pop(int((anc[None] * Zi).sum((1, 2, 3)).argmin()))
    return loss


rng = np.random.default_rng(a.seed); itr = np.arange(len(Ztr) - T + 1); iva = np.arange(len(Zva) - T + 1)
win = lambda Z, idx: torch.tensor(np.stack([Z[i:i + T] for i in idx]), device=dev)
vals, best_epoch, cur_pat, state = [], 0, 1, None
for ep in range(a.epochs):
    enc.train(); gen.train(); idx = rng.permutation(C.subsample(itr, a.max_windows, rng)); te0 = time.time(); tl = []
    for i in range(0, len(idx), 32):
        loss = batch_terms(win(Ztr, idx[i:i + 32])); opt.zero_grad(); loss.backward(); opt.step(); tl.append(loss.item())
    enc.eval(); gen.eval(); vl = []
    with torch.no_grad():
        for i in range(0, len(iva), 256): b = iva[i:i + 256]; vl.append(batch_terms(win(Zva, b), train=False).item() * len(b))
    vals.append(float(np.sum(vl) / len(iva)) if len(iva) else float(np.mean(tl)))
    print(f'época {ep + 1}: pérdida {np.mean(tl):.4f}, validación {vals[-1]:.4f}, memoria {len(memory)}, {time.time() - te0:.0f} s', flush=True)
    if len(vals) == 1 or vals[best_epoch] - vals[-1] >= 1e-5:
        state = ({k: v.detach().clone() for k, v in enc.state_dict().items()}, [m.clone() for m in memory]); best_epoch = ep; cur_pat = 1
    else:
        if cur_pat == 2: print('parada temprana', flush=True); break
        cur_pat += 1
enc.load_state_dict(state[0]); memory = state[1]; enc.eval(); t1 = time.time()


@torch.no_grad()
def score(ends):
    out = []
    for i in range(0, len(ends), 128):
        x = inorm(torch.tensor(np.stack([Zte[o - T + 1:o + 1] for o in ends[i:i + 128]]), device=dev))
        zp = Fn.normalize(enc(x), dim=-1); zt = zp[:, -1]
        Zn = Fn.normalize(enc(torch.cat([inject(x, m) for m in memory], 0)), dim=-1).view(len(memory), len(x), T, -1)[:, :, -1]
        neg = (zt[None] * Zn).sum(-1).sum(0)
        posi = sum((zt * zp[:, T - 1 - j * H]).sum(-1) for j in range(1, P + 1))
        out.append((neg - posi).cpu().numpy())
    return np.concatenate(out)


for F in C.FS:
    O = C.origins(len(Zte), F); C.save(a.out, a.ds, F, a.seed, a.tag, C.hold(score(O - 1), F), y, 'IGCL (implementación propia)', fit_seconds=t1 - t0)
print(f'total {time.time() - t0:.0f} s', flush=True)
