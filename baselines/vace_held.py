"""VACE as the state detector of the formulation of AFS (held score plus future uncertainty), with the official code of
VACE (ext/VACE) and its published configuration. Three changes adapt it to the protocol: the two component scores are
scaled with the validation split, each step is scored causally by the patch that ends at it, and the held score at each
origin is an exponentially weighted mean (half-life 16) of the history.
Usage: python -I baselines/vace_held.py <repo root> <dataset> <seed>
"""
import sys, os, json, time, random, numpy as np, pandas as pd, torch
import torch.nn.functional as Fn

root, ds, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path.insert(0, os.path.join(root, 'ext', 'VACE'))
from model import PatchChannelEncoder
from train import train_model
from utils.evaluation import build_velocity_bank

T, HL, P, DELTA, W_VEL, TOPK = 96, 16, 96, 48, 1.0, 3
NUM_ITERS, BATCH, LR, EXPANSION, REG = 20, 512, 1e-4, 8, 1e-6
FS = (32, 64, 128, 192)
VS = {'MSL': 46653, 'PSM': 105984, 'SMD': 566724}
TABLEN = {'GECCO': 69260, 'SWAN': 60000, 'Genesis': 3604, 'CalIt2': 2520, 'NYC': 13104, 'PUMP': 76901, 'CICIDS': 85115,
          'Creditcard': 142403, 'ECG': 56104, 'DLR': 11565, 'SMAP': 135183, 'SWAT': 495000}


def low_priority():
    try:
        import ctypes; k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]; k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)
    except Exception: pass


def load(droot, ds):
    if ds in TABLEN:
        df = pd.read_csv(f'{droot}/{ds}.csv')
        if not pd.api.types.is_numeric_dtype(df['date']): df['date'] = pd.to_datetime(df['date'])
        w = df.pivot(index='date', columns='cols', values='data').sort_index()
        y = w.pop('label').values.astype(float); n = TABLEN[ds]
        return np.nan_to_num(w.values[:n].astype(float)), np.nan_to_num(w.values[n:].astype(float)), int(n * 0.8), y[n:]
    d = f'{droot}/{ds}'
    if ds == 'PSM':
        tr = np.nan_to_num(pd.read_csv(f'{d}/train.csv').values[:, 1:]); te = np.nan_to_num(pd.read_csv(f'{d}/test.csv').values[:, 1:])
        y = pd.read_csv(f'{d}/test_label.csv').values[:, 1].astype(float)
    else:
        tr = np.load(f'{d}/{ds}_train.npy'); te = np.load(f'{d}/{ds}_test.npy'); y = np.load(f'{d}/{ds}_test_label.npy').astype(float)
    if ds == 'MSL':
        E = json.load(open(f'{d}/entities.json'))
        def reorder(arr, lst):
            b = np.cumsum([0] + [n for _, n in lst]); segs = {nm: arr[b[k]:b[k + 1]] for k, (nm, n) in enumerate(lst)}
            return np.concatenate([segs[k] for k in sorted(segs)])
        tr, te, y = reorder(tr, E['train'])[:, :1], reorder(te, E['test'])[:, :1], reorder(y, E['test'])
    return tr.astype(float), te.astype(float), VS[ds], y


class Patches:
    def __init__(self, x, dev):
        self.x = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev); self.u = self.x.unfold(0, P, 1)
    def __len__(self): return self.u.shape[0]
    def __getitem__(self, i): return self.u[i]


class Loader:
    def __init__(self, pt, bs, gen): self.pt, self.bs, self.gen = pt, bs, gen
    def __iter__(self):
        perm = torch.randperm(len(self.pt), generator=self.gen)
        for k in range(0, len(perm), self.bs):
            idx = perm[k:k + self.bs]
            if len(idx) < 2: continue
            yield self.pt.u[idx.to(self.pt.x.device)].contiguous(), idx.unsqueeze(1)


@torch.inference_mode()
def embed(model, pt, bs=4096):
    model.eval(); out = []
    for k in range(0, len(pt), bs): out.append(torch.nan_to_num(model.embedding(pt.u[k:k + bs].contiguous()), nan=0.0, posinf=0.0, neginf=0.0))
    return torch.cat(out)


def step_scores(model, x, mu, prec, bank, dev):
    E = embed(model, Patches(x, dev))
    c = E - mu; pos = torch.sqrt(torch.clamp(((c @ prec) * c).sum(1), min=0.0))
    vel = Fn.normalize(E[DELTA:] - E[:-DELTA], dim=1, eps=1e-12); vel = torch.nan_to_num(vel, nan=0.0)
    d = []
    for k in range(0, len(vel), 8192):
        sims = torch.nan_to_num(vel[k:k + 8192] @ bank.T, nan=-1.0)
        d.append((1.0 - torch.topk(sims, k=min(TOPK, bank.shape[0]), dim=1).values.mean(1)).clamp(0.0, 2.0))
    d = torch.cat(d)
    return pos[DELTA:].double().cpu().numpy(), d.double().cpu().numpy()


def main():
    low_priority(); t0 = time.time()
    RR = os.path.join(root, 'results', 'afs'); od = os.path.join(RR, 'vace'); os.makedirs(od, exist_ok=True)
    outs = {F: os.path.join(RR, f'afs_{ds}_F{F}_s{seed}_vace.npz') for F in FS}
    if all(os.path.exists(o) for o in outs.values()): print('hecho', ds, seed); return
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    dev = torch.device('cuda')
    tr, te, vs, _ = load(os.path.join(root, 'data'), ds)
    C = tr.shape[1]; L0 = P - 1 + DELTA
    fit = Patches(tr[:vs], dev)
    model = PatchChannelEncoder(in_channels=C, use_revin=True, channel_expansion=EXPANSION, use_bn=True).to(dev)
    gen = torch.Generator().manual_seed(seed)
    train_model(model, Loader(fit, BATCH, gen), fit, dev, num_iter=NUM_ITERS, pretext_step=P, lr=LR, pretext_fraction=1.0)
    t_train = time.time() - t0
    E = embed(model, fit).double(); mu = E.mean(0); c = E - mu
    S = (c.T @ c) / E.shape[0] + REG * torch.eye(E.shape[1], dtype=torch.float64, device=dev)
    lam, U = torch.linalg.eigh(S); prec = ((U * (1.0 / lam)) @ U.T).float(); mu = mu.float()
    bank = Fn.normalize(build_velocity_bank(E.float().cpu(), delta=DELTA, num_cores=0.1).to(dev), dim=1, eps=1e-12)
    del E, c
    pv, dv = step_scores(model, tr[vs - L0:], mu, prec, bank, dev)
    sc = dict(pmin=float(pv.min()), pmax=float(pv.max()), dmin=float(dv.min()), dmax=float(dv.max()))
    rp = max(sc['pmax'] - sc['pmin'], 1e-12); rd = max(sc['dmax'] - sc['dmin'], 1e-12)
    pt, dt = step_scores(model, np.concatenate([tr[-L0:], te]), mu, prec, bank, dev)
    assert len(pt) == len(te)
    s = ((pt - sc['pmin']) / rp) * (1.0 + W_VEL * (dt - sc['dmin']) / rd)
    w = 0.5 ** (np.arange(T)[::-1] / HL); w = w / w.sum()
    info = dict(ds=ds, seed=seed, C=int(C), n_fit=len(fit), n_val=len(pv), n_test=len(te), bank=int(bank.shape[0]),
                cond=float(lam[-1] / lam[0]), secs_train=round(t_train, 1), **sc)
    for F in FS:
        n_o = (len(te) - T) // F; O = T + F * np.arange(n_o)
        h = np.array([s[o - T:o] @ w for o in O])
        np.savez(outs[F] + '.tmp.npz', r=np.repeat(h[:, None], F, 1).astype(np.float32), T=T, h=h, F=F, seed=seed)
        os.replace(outs[F] + '.tmp.npz', outs[F])
    np.savez(os.path.join(od, f'vace_{ds}_s{seed}.npz'), s=s.astype(np.float32), pos=pt.astype(np.float32), vel=dt.astype(np.float32))
    info['secs'] = round(time.time() - t0, 1)
    json.dump(info, open(os.path.join(od, f'vace_{ds}_s{seed}.json'), 'w'), indent=1); print(json.dumps(info), flush=True)


if __name__ == '__main__':
    main()
