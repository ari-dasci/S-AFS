"""RED-F (Chen et al., arXiv 2511.20044) under the protocol of EVOLVE: our implementation from the paper, since no code
is published.
Usage: python baselines/redf_driver.py --data data --ds MSL --F 64 --seed 2021 --out results/afs
"""
import argparse, os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ap_common as C

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--ds', required=True); ap.add_argument('--F', type=int, required=True)
ap.add_argument('--seed', type=int, default=2021); ap.add_argument('--out', required=True)
ap.add_argument('--epochs', type=int, default=10); ap.add_argument('--patience', type=int, default=3)
ap.add_argument('--batch', type=int, default=32); ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--max_windows', type=int, default=60000); ap.add_argument('--tag', default='_redf')
a = ap.parse_args()
fn = C.out_path(a.out, a.ds, a.F, a.seed, a.tag)
if os.path.exists(fn): print('ya existe', fn); sys.exit(0)
T, H, NMSP = C.T, a.F, 2; t0 = time.time()
tr, te, y = C.load(a.data, a.ds); Cc = tr.shape[1]
from sklearn.preprocessing import StandardScaler
sc = StandardScaler().fit(tr); Ztr, Zva = C.split(sc.transform(tr).astype(np.float32)); Zte = sc.transform(te).astype(np.float32)
print(a.ds, 'C', Cc, 'F', H, 'train', len(Ztr), 'val', len(Zva), 'test', len(Zte), flush=True)

import torch, torch.nn as nn, torch.nn.functional as Fn
C.seed_all(a.seed); dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
P_, S_, D, NH, DFF, DROP = 16, 8, 256, 8, 512, 0.1
NP = (T - P_) // S_ + 1


def tel(): return nn.TransformerEncoderLayer(D, NH, DFF, DROP, activation='gelu', batch_first=True, norm_first=True)


def inorm(x):
    mu = x.mean(1, keepdim=True).detach(); sd = torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5).detach()
    return (x - mu) / sd, mu, sd


class MaskedLayer(nn.Module):
    def __init__(s):
        super().__init__(); s.ln1 = nn.LayerNorm(D); s.ln2 = nn.LayerNorm(D); s.att = nn.MultiheadAttention(D, NH, dropout=DROP, batch_first=True)
        s.ffn = nn.Sequential(nn.Linear(D, DFF), nn.GELU(), nn.Dropout(DROP), nn.Linear(DFF, D)); s.do = nn.Dropout(DROP)
    def forward(s, x, bias):
        x1 = s.ln1(x); o, _ = s.att(x1, x1, x1, attn_mask=bias, need_weights=False); xs = x1 + s.do(o)
        return s.ffn(s.ln2(xs)) + xs


class REM(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb_e = nn.Linear(2 * P_, D); s.emb_a = nn.Linear(2 * P_, D); s.pos = nn.Parameter(torch.randn(NP, D) * 0.02)
        s.w = nn.Parameter(torch.ones(D)); s.inter = MaskedLayer(); s.intra = tel()
        s.dec_r = nn.Sequential(nn.Linear(NP * D, 2 * D), nn.GELU(), nn.Linear(2 * D, T))
        s.dec_i = nn.Sequential(nn.Linear(NP * D, 2 * D), nn.GELU(), nn.Linear(2 * D, T))
    def graph_bias(s, f):
        n = f.shape[1]; fw = f * s.w.abs()
        d = torch.cdist(fw, fw, p=1); sim = 1.0 / (d + 1e-6)
        eye = torch.eye(n, device=f.device, dtype=torch.bool)
        off = sim.masked_fill(eye, 0.0); prob = off / (off.amax(-1, keepdim=True) + 1e-12); prob = prob.masked_fill(eye, 1.0).clamp(1e-4, 1 - 1e-4)
        if s.training:
            u = torch.rand_like(prob).clamp(1e-6, 1 - 1e-6)
            soft = torch.sigmoid((torch.log(prob) - torch.log1p(-prob) + torch.log(u) - torch.log1p(-u)) / 0.5)
            m = (soft > 0.5).float() + soft - soft.detach()
        else: m = (prob > 0.5).float()
        m = torch.maximum(m, eye.float())
        return ((m - 1.0) * 10.0).repeat_interleave(NH, dim=0)
    def forward(s, x):
        B = x.shape[0]; xn, mu, sd = inorm(x); xc = xn.transpose(1, 2)
        Xf = torch.fft.fft(xc, dim=-1); R, I = Xf.real, Xf.imag
        tok = torch.cat([R.unfold(-1, P_, S_), I.unfold(-1, P_, S_)], -1)
        fe = s.emb_e(tok).permute(0, 2, 1, 3).reshape(B * NP, Cc, D)
        ge = s.inter(fe, s.graph_bias(fe)).reshape(B, NP, Cc, D).permute(0, 2, 1, 3)
        fa = s.intra(s.emb_a(tok).reshape(B * Cc, NP, D) + s.pos).reshape(B, Cc, NP, D)
        h = (ge + fa).reshape(B, Cc, NP * D)
        Rr, Ir = s.dec_r(h), s.dec_i(h)
        xr = torch.fft.ifft(torch.complex(Rr, Ir), dim=-1).real.transpose(1, 2) * sd + mu
        return xr, R, I, Rr, Ir


class DFM(nn.Module):
    def __init__(s):
        super().__init__()
        s.rw = nn.Parameter(torch.ones(Cc)); s.rb = nn.Parameter(torch.zeros(Cc))
        s.emb = nn.Linear(P_, D); s.pos = nn.Parameter(torch.randn(NP, D) * 0.02)
        s.enc = nn.ModuleList([tel() for _ in range(3)]); s.head = nn.Linear(NP * D, H)
        s.lp = nn.ModuleList([nn.LayerNorm(D) for _ in range(NMSP)]); s.lh = nn.ModuleList([nn.LayerNorm(D) for _ in range(NMSP)])
        s.lin = nn.ModuleList([nn.Linear(2 * D, D) for _ in range(NMSP)]); s.menc = nn.ModuleList([tel() for _ in range(NMSP)])
    def embed(s, x):
        xn, mu, sd = inorm(x); xn = xn * s.rw + s.rb; B = x.shape[0]
        return s.emb(xn.transpose(1, 2).unfold(-1, P_, S_)).reshape(B * Cc, NP, D) + s.pos, mu, sd
    def out(s, h, mu, sd, B):
        yy = s.head(h.reshape(B * Cc, NP * D)).reshape(B, Cc, H).transpose(1, 2)
        return (yy - s.rb) / (s.rw + 1e-10) * sd + mu
    def forward(s, x):
        B = x.shape[0]; p, mu, sd = s.embed(x)
        for e in s.enc: p = p + e(p)
        return s.out(p, mu, sd, B), p
    def msp(s, k, xk, hprev):
        B = xk.shape[0]; pk, mu, sd = s.embed(xk)
        hk = s.menc[k](s.lin[k](torch.cat([s.lp[k](pk), s.lh[k](hprev)], -1)))
        return s.out(hk, mu, sd, B), hk


rem, dfm = REM().to(dev), DFM().to(dev)
opt = torch.optim.Adam(list(rem.parameters()) + list(dfm.parameters()), lr=a.lr); mse = nn.MSELoss()


def batch(Z, idx, k=0):
    xs = np.stack([Z[t - T + k * H:t + k * H] for t in idx]); ys = np.stack([Z[t + k * H:t + (k + 1) * H] for t in idx])
    return torch.tensor(xs, device=dev), torch.tensor(ys, device=dev)


def losses(x, yy, msp=None):
    xr, R, I, Rr, Ir = rem(x)
    l_rem = mse(xr, x) + 0.2 * (mse(Rr, R) + mse(Ir, I))
    y0, h = dfm(x); y0r, _ = dfm(xr)
    l_main = mse(y0, yy); l_con = mse(y0, y0r); l_msp = 0.0
    if msp is not None:
        for k, (xk, yk) in enumerate(msp):
            yh, h = dfm.msp(k, xk, h); l_msp = l_msp + mse(yh, yk)
        return l_rem + 0.5 * l_main + 0.5 * l_msp + l_con
    return l_rem + 0.5 * l_main + l_con


rng = np.random.default_rng(a.seed)
itr = np.arange(T, len(Ztr) - (NMSP + 1) * H + 1); iva = np.arange(T, len(Zva) - H + 1)
print('ventanas de entrenamiento', len(itr), 'de validación', len(iva), flush=True)
best, bad, state = np.inf, 0, None
for ep in range(a.epochs):
    rem.train(); dfm.train(); idx = rng.permutation(C.subsample(itr, a.max_windows, rng)); te0 = time.time(); tl = []
    for i in range(0, len(idx), a.batch):
        b = idx[i:i + a.batch]; x, yy = batch(Ztr, b)
        loss = losses(x, yy, [batch(Ztr, b, k + 1) for k in range(NMSP)])
        opt.zero_grad(); loss.backward(); opt.step(); tl.append(loss.item())
    rem.eval(); dfm.eval(); vl = []
    with torch.no_grad():
        for i in range(0, len(iva), 128):
            x, yy = batch(Zva, iva[i:i + 128]); vl.append(losses(x, yy).item() * len(x))
    vl = float(np.sum(vl) / len(iva)) if len(iva) else float(np.mean(tl))
    print(f'época {ep + 1}: pérdida {np.mean(tl):.4f}, validación {vl:.4f}, {time.time() - te0:.0f} s', flush=True)
    if vl < best: best, bad, state = vl, 0, ({k: v.detach().clone() for k, v in rem.state_dict().items()}, {k: v.detach().clone() for k, v in dfm.state_dict().items()})
    else:
        bad += 1
        if bad >= a.patience: print('parada temprana', flush=True); break
rem.load_state_dict(state[0]); dfm.load_state_dict(state[1]); rem.eval(); dfm.eval(); t1 = time.time()
O = C.origins(len(Zte), H); r = []
with torch.no_grad():
    for i in range(0, len(O), 128):
        x = torch.tensor(np.stack([Zte[o - T:o] for o in O[i:i + 128]]), device=dev)
        xr = rem(x)[0]; y0, _ = dfm(x); y0r, _ = dfm(xr)
        r.append(((y0 - y0r) ** 2).mean(-1).cpu().numpy())
C.save(a.out, a.ds, H, a.seed, a.tag, np.concatenate(r), y, 'RED-F (implementación propia)', fit_seconds=t1 - t0)
print(f'total {time.time() - t0:.0f} s', flush=True)
