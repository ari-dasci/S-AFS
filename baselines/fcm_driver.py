"""FCM (Zhao et al., Abnormality Forecasting: Time Series Anomaly Prediction via Future Context Modeling; official code
https://github.com/mala-lab/FCM, commit 67e4c84) under the protocol of EVOLVE, with the official model and its training
loop. One run gives the four horizons.
Usage: python baselines/fcm_driver.py --fcm ext/fcm --data data --ds MSL --seed 2021 --out results/afs
"""
import argparse, os, sys, time, types, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ap_common as C

ap = argparse.ArgumentParser()
ap.add_argument('--fcm', required=True); ap.add_argument('--data', required=True); ap.add_argument('--ds', required=True)
ap.add_argument('--seed', type=int, default=2021); ap.add_argument('--out', required=True)
ap.add_argument('--epochs', type=int, default=10); ap.add_argument('--patience', type=int, default=3)
ap.add_argument('--batch', type=int, default=16); ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--max_windows', type=int, default=60000); ap.add_argument('--tag', default='_fcm')
a = ap.parse_args()
outs = {F: C.out_path(a.out, a.ds, F, a.seed, a.tag) for F in C.FS}
if all(os.path.exists(p) for p in outs.values()): print('ya existe'); sys.exit(0)
T = C.T; t0 = time.time()
tr, te, y = C.load(a.data, a.ds); D = tr.shape[1]
from sklearn.preprocessing import StandardScaler
sc = StandardScaler().fit(tr); Ztr, Zva = C.split(sc.transform(tr).astype(np.float32)); Zte = sc.transform(te).astype(np.float32)
print(a.ds, 'C', D, 'train', len(Ztr), 'val', len(Zva), 'test', len(Zte), flush=True)

import torch, torch.nn as nn
if not torch.cuda.is_available(): torch.Tensor.cuda = lambda self, *x, **k: self
sys.path.insert(0, os.path.abspath(a.fcm))
sys.modules.setdefault('reformer_pytorch', types.SimpleNamespace(LSHSelfAttention=None))
from models.FCM import Model
C.seed_all(a.seed); dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
cfg = types.SimpleNamespace(task_name='long_term_forecast', seq_len=T, label_len=T // 2, pred_len=T, output_attention=False,
                            d_model=128, d_ff=128, e_layers=4, d_layers=1, n_heads=8, factor=3, dropout=0.1, embed='timeF', freq='h',
                            activation='gelu', enc_in=D, dec_in=D, c_out=D)
model = Model(cfg).float().to(dev)
opt = torch.optim.Adam(model.parameters(), lr=a.lr); mse = nn.MSELoss()


def my_kl_loss(p, q):
    res = p * (torch.log(p + 0.0001) - torch.log(q + 0.0001)); return torch.mean(torch.sum(res, dim=-1), dim=1)


def norm_prior(pr): return pr / torch.unsqueeze(torch.sum(pr, dim=-1), dim=-1).repeat(1, 1, 1, T)


def windows(Z, idx, fut=True):
    x = np.stack([Z[i:i + T] for i in idx]); return (x, np.stack([Z[i + T:i + 2 * T] for i in idx])) if fut else x


DS_MOD = {'SWAT': 15000, 'SMD': 30000, 'SMAP': 4000, 'PSM': 5000, 'MSL': 2500}
rng = np.random.default_rng(a.seed); itr = np.arange(len(Ztr) - 2 * T + 1); iva = np.arange(0, len(Zva) - 2 * T + 1)
nb = int(np.ceil(min(len(itr), a.max_windows) / a.batch))
module_epoch = DS_MOD.get(a.ds, nb - nb / 10)
print('lotes por época', nb, 'module_epoch', module_epoch, flush=True)
best, bad, state = np.inf, 0, None
for ep in range(a.epochs):
    model.train(); idx = rng.permutation(C.subsample(itr, a.max_windows, rng)); te0 = time.time(); tl = []
    for i in range(0, len(idx), a.batch):
        bi = i // a.batch; x, yy = windows(Ztr, idx[i:i + a.batch])
        bx = torch.tensor(x, device=dev); by = torch.tensor(yy, device=dev)
        opt.zero_grad()
        outputs, AD_enc_out, series, prior, _ = model(bx, None, torch.zeros_like(by), None)
        if bi > module_epoch:
            with torch.no_grad():
                _, AD_enc_out, series, prior, _ = model(outputs.detach(), None, bx.detach(), None, con_cat=True)
        series_loss = prior_loss = 0.0
        for u in range(len(prior)):
            series_loss += (torch.mean(my_kl_loss(series[u], norm_prior(prior[u]).detach())) + torch.mean(my_kl_loss(norm_prior(prior[u]).detach(), series[u])))
            prior_loss += (torch.mean(my_kl_loss(norm_prior(prior[u]), series[u].detach())) + torch.mean(my_kl_loss(series[u].detach(), norm_prior(prior[u]))))
        series_loss = series_loss / len(prior); prior_loss = prior_loss / len(prior)
        rec_loss = mse(AD_enc_out, bx); k = 3
        loss1 = rec_loss - k * series_loss; loss2 = rec_loss + k * prior_loss
        loss = mse(outputs[:, -T:, :], by); tl.append(loss.item())
        loss1.requires_grad_(True); loss2.requires_grad_(True); loss.requires_grad_(True)
        loss1.backward(retain_graph=True); loss2.backward(retain_graph=True); loss.backward(); opt.step()
    model.eval(); vl = []
    with torch.no_grad():
        for i in range(0, len(iva), 256):
            x, yy = windows(Zva, iva[i:i + 256]); o = model(torch.tensor(x, device=dev), None, torch.zeros(len(x), T, D, device=dev), None)[0]
            vl.append(((o[:, -T:, :].cpu().numpy() - yy) ** 2).mean() * len(x))
    vl = float(np.sum(vl) / len(iva)) if len(iva) else float(np.mean(tl))
    print(f'época {ep + 1}: pérdida {np.mean(tl):.4f}, validación {vl:.4f}, {time.time() - te0:.0f} s', flush=True)
    if vl < best: best, bad, state = vl, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= a.patience: print('parada temprana', flush=True); break
    for g in opt.param_groups: g['lr'] = a.lr * 0.5 ** ep
model.load_state_dict(state); model.eval(); t1 = time.time()


@torch.no_grad()
def score(ends):
    out = []
    for i in range(0, len(ends), 128):
        bx = torch.tensor(np.stack([Zte[o - T + 1:o + 1] for o in ends[i:i + 128]]), device=dev)
        outputs = model(bx, None, torch.zeros_like(bx), None)[0]
        _, AD_enc_out, series, prior, _ = model(outputs, None, bx, None, con_cat=True)
        sl = pl = 0.0
        for u in range(len(prior)):
            sl = sl + my_kl_loss(series[u], norm_prior(prior[u])) * 50; pl = pl + my_kl_loss(norm_prior(prior[u]), series[u]) * 50
        rec = torch.mean((bx - AD_enc_out) ** 2, dim=-1); cri = torch.softmax(-sl - pl, dim=-1) * rec
        out.append(cri.mean(-1).cpu().numpy())
    return np.concatenate(out)


for F in C.FS:
    O = C.origins(len(Zte), F); s = score(O - 1)
    C.save(a.out, a.ds, F, a.seed, a.tag, C.hold(s, F), y, 'FCM', fit_seconds=t1 - t0)
print(f'total {time.time() - t0:.0f} s', flush=True)
