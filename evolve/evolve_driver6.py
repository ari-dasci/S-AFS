"""Official EVOLVE code (commit cd978e0) with three options, without changing its repository: --norm window|none (official
per-window normalisation or none), --cfg auto|msl|gecco (official per-horizon configuration of MSL or GECCO) and
--epochs N. It also stores the validation curve and the time needed to score the test split.
Usage: python evolve/evolve_driver6.py --repo <EVOLVE repo> --data <data dir> --tab <TAB csv dir> --ds <dataset> --F 32 --seed 2021 [--norm none] [--cfg gecco] [--epochs 10] --out <dir>
"""
import argparse, json, os, sys, time
T_START = time.time()
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--repo', required=True); ap.add_argument('--data', required=True)
ap.add_argument('--ds', required=True); ap.add_argument('--seed', type=int, default=2021)
ap.add_argument('--out', required=True); ap.add_argument('--smoke', action='store_true')
ap.add_argument('--F', type=int, default=128); ap.add_argument('--tab', default='')
ap.add_argument('--norm', default='window', choices=['window', 'none']); ap.add_argument('--cfg', default='auto', choices=['auto', 'msl', 'gecco'])
ap.add_argument('--epochs', type=int, default=0)
a = ap.parse_args()
_parts = (['nonorm'] if a.norm == 'none' else []) + ([f"cfg{a.cfg[0].upper()}_e{a.epochs or 'off'}"] if (a.cfg != 'auto' or a.epochs) else [])
a.variant = '_'.join(_parts) or 'official'
_tag = f'{a.ds}_{a.variant}_F{a.F}_s{a.seed}' + ('_smoke' if a.smoke else '')
if os.path.exists(f'{a.out}/evolve_{_tag}.json'): print('ya existe', _tag, flush=True); sys.exit(0)
os.makedirs(a.out, exist_ok=True)
os.chdir(a.repo); sys.path.insert(0, a.repo)
for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
    if _n not in np.__dict__: setattr(np, _n, _v)
import torch
import inspect, importlib
import ts_benchmark.baselines.Evolve.models.Evolve_model as EM
_src = inspect.getsource(EM)
_a = "        z, logits = self.ALR_Module(x_encoder)\n"
assert _src.count(_a) == 1
_src = _src.replace(_a, _a + "        self._tsap_logits = logits.detach()   # [TSAP] probabilidad de modo para puntuar\n")
_nrm = ("        means = x.mean(1, keepdim=True).detach()\n        x = x - means\n"
        "        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)\n        x /= stdev\n")
assert _src.count(_nrm) == 2
if a.norm == 'none':
    _src = _src.replace(_nrm, "        means = torch.zeros_like(x[:, :1, :])   # [TSAP-NONORM]\n        stdev = torch.ones_like(x[:, :1, :])   # [TSAP-NONORM]\n")
    assert _src.count('[TSAP-NONORM]') == 4
exec(compile(_src, EM.__file__, 'exec'), EM.__dict__)
EV = importlib.import_module('ts_benchmark.baselines.Evolve.Evolve')
EV.EVOLVEModel = EM.EVOLVEModel
_s = inspect.getsource(EV)
for old, new in [("        total_loss = []\n", "        total_loss = []\n        _tsap_mse = []   # [TSAP-VAL]\n"),
                 ("                total_loss.append(loss.item())\n",
                  "                total_loss.append(loss.item())\n                _tsap_mse.append(loss_mse_normal.item())   # [TSAP-VAL]\n"),
                 ("        total_loss = np.mean(total_loss)\n",
                  "        total_loss = np.mean(total_loss)\n        self.__dict__.setdefault('_tsap_hist', []).append((float(total_loss), float(np.mean(_tsap_mse))))   # [TSAP-VAL]\n")]:
    assert _s.count(old) == 1, old
    _s = _s.replace(old, new)
exec(compile(_s, EV.__file__, 'exec'), EV.__dict__)
Evolve = EV.Evolve
from ts_benchmark.baselines.utils import train_val_split, anomaly_prediction_data_provider
from ts_benchmark.utils.random_utils import fix_random_seed
from ts_benchmark.data.utils import read_data
from ts_benchmark.evaluation.metrics import classification_metrics_label as M

T, F = 96, a.F
HPF = {32: {"latent_size": 512, "batch_size": 16, "d_ff": 512, "dilation": 3, "K": 20, "n_clusters": 3, "lamda": 1},
       64: {"latent_size": 128, "batch_size": 32}, 128: {"latent_size": 128, "batch_size": 16}, 192: {"latent_size": 128, "batch_size": 32}}
HPG = {32: {"latent_size": 8, "num_epochs": 20, "batch_size": 16, "d_ff": 256, "dilation": 6, "K": 10, "n_clusters": 3, "lamda": 1},
       64: {"latent_size": 16, "batch_size": 32, "d_ff": 256, "dilation": 2}, 128: {"latent_size": 128, "batch_size": 16}, 192: {"latent_size": 128, "batch_size": 64}}
_cfg = HPG if (a.cfg == 'gecco' or (a.cfg == 'auto' and a.ds == 'GECCO')) else HPF
HP = {"seq_len": 96, "pre_len": F, "n_heads": 8, "d_model": 256, "num_epochs": 1, "lr": 1e-3, "patience": 3, "hidden_dim": 64, **_cfg[F]}
if a.epochs: HP["num_epochs"] = a.epochs
print(a.variant, HP, flush=True)

TABLEN = {'MSL': 58317, 'GECCO': 69260, 'SWAN': 60000, 'Genesis': 3604, 'CalIt2': 2520, 'NYC': 13104, 'PUMP': 76901, 'CICIDS': 85115, 'Creditcard': 142403, 'ECG': 56104, 'DLR': 11565, 'SMAP': 135183, 'SWAT': 495000}
if a.ds in TABLEN:
    src = os.path.join(a.repo, f'dataset/anomaly_detect/data/{a.ds}.csv') if a.ds in ('MSL', 'GECCO') else os.path.join(a.tab, f'{a.ds}.csv')
    df = read_data(src).reset_index(drop=True)
    train_len = TABLEN[a.ds]
    X = df.loc[:, df.columns != 'label']; Y = df[['label']]
else:
    d = f'{a.data}/{a.ds}'
    if a.ds == 'PSM':
        tr = np.nan_to_num(pd.read_csv(f'{d}/train.csv').values[:, 1:]); te = np.nan_to_num(pd.read_csv(f'{d}/test.csv').values[:, 1:])
        lb = pd.read_csv(f'{d}/test_label.csv').values[:, 1]
    else:
        tr = np.load(f'{d}/{a.ds}_train.npy'); te = np.load(f'{d}/{a.ds}_test.npy'); lb = np.load(f'{d}/{a.ds}_test_label.npy')
    train_len = len(tr)
    cols = [f'col_{i}' for i in range(tr.shape[1])]
    X = pd.DataFrame(np.r_[tr, te].astype(np.float64), columns=cols)
    Y = pd.DataFrame({'label': np.r_[np.zeros(len(tr)), lb].astype(float)})
HP['c_in'] = X.shape[1]
if a.smoke:
    X = pd.concat([X.iloc[:train_len // 8], X.iloc[train_len:train_len + 6000]]).reset_index(drop=True)
    Y = pd.concat([Y.iloc[:train_len // 8], Y.iloc[train_len:train_len + 6000]]).reset_index(drop=True)
    train_len = train_len // 8
train_X, test_X = X.iloc[:train_len], X.iloc[train_len:]
train_Y, test_Y = Y.iloc[:train_len], Y.iloc[train_len:]
print(f'{a.ds} seed={a.seed} train={train_X.shape} test={test_X.shape} anom_test={test_Y.values.mean():.4f}', flush=True)

fix_random_seed(a.seed)
model = Evolve(**HP)
t0 = time.time(); model.detect_fit(train_X, train_Y); fit_s = time.time() - t0
print(f'fit {fit_s:.0f}s', flush=True)
model.model.load_state_dict(model.early_stopping.check_point)
net = model.model.module if isinstance(model.model, torch.nn.DataParallel) else model.model
dev = model.device


def score_grid(Z, seed):
    lab = pd.DataFrame({'label': np.zeros(len(Z))})
    loader = anomaly_prediction_data_provider(pd.DataFrame(Z), lab, batch_size=HP['batch_size'], seq_len=T, pre_len=F,
                                              step=F, mode='thre')
    torch.manual_seed(seed)
    post, pre, sig2, pdev = [], [], [], []
    net.eval()
    with torch.no_grad():
        for batch_x, batch_y, _ in loader:
            x = batch_x.float().to(dev); y = batch_y.float().to(dev)
            out = net('test', x, y)
            v = torch.var(out, dim=0, unbiased=False)
            xs = x - x.mean(1, keepdim=True)
            s2 = torch.var(xs, dim=1, keepdim=True, unbiased=False) + 1e-5
            post.append(v.mean(-1).cpu().numpy()); pre.append((v / s2).mean(-1).cpu().numpy())
            sig2.append(s2[:, 0, :].mean(-1).cpu().numpy())
            pl = torch.softmax(net._tsap_logits, -1)[..., 1].mean(0)
            pdev.append(pl.reshape(x.shape[0], -1).mean(-1).cpu().numpy())
    n = len(loader.dataset)
    origins = T + F * np.arange(n)
    return origins, np.concatenate(post), np.concatenate(pre), np.concatenate(sig2), np.concatenate(pdev)


Zte = model.scaler.transform(test_X.values)
tr_part, va_part = train_val_split(train_X, 0.8, None)
Zva = model.scaler.transform(va_part.values)
SEED_SCORE = 12345
t1 = time.time(); o_te, post_te, pre_te, sig_te, pd_te = score_grid(Zte, SEED_SCORE); score_s = time.time() - t1; pipe_s = time.time() - T_START
print(f'puntuación del test {score_s:.0f}s; hasta aquí {pipe_s:.0f}s', flush=True)
o_va, post_va, pre_va, sig_va, pd_va = score_grid(Zva, SEED_SCORE + 1)

torch.manual_seed(SEED_SCORE)
preds, energy = model.detect_label(test_X, test_Y)
actual = test_Y.to_numpy().flatten().astype(float)
energy = np.pad(energy, (0, max(0, len(actual) - len(energy))))
same = np.allclose(energy[T:T + post_te.size], post_te.reshape(-1), rtol=1e-4, atol=1e-7)
print('official energy == instrumented post:', same, 'max abs diff %.3g' % np.abs(energy[T:T + post_te.size] - post_te.reshape(-1)).max(), flush=True)
def _safe(f):
    try: return float(f(1, actual, None, energy))
    except Exception as e: return f'error: {e}'
off = {'VUS_ROC': _safe(M.VUS_ROC), 'VUS_PR': _safe(M.VUS_PR), 'AUC_ROC': _safe(M.auc_roc), 'AUC_PR': _safe(M.auc_pr), 'AFF_F1': {}}
for r, p in preds.items():
    p = np.pad(p, (0, max(0, len(actual) - len(p))))
    try: off['AFF_F1'][int(r)] = float(M.affiliation_f(r, actual, p.astype(float), energy))
    except Exception as e: off['AFF_F1'][int(r)] = None
print({k: v for k, v in off.items() if k != 'AFF_F1'}, 'AFF_F1 max %.4f at ratio %s' % max((v, k) for k, v in off['AFF_F1'].items() if v is not None), flush=True)

tag = f'{a.ds}_{a.variant}_F{F}_s{a.seed}' + ('_smoke' if a.smoke else '')
np.savez_compressed(f'{a.out}/evolve_{tag}.npz', origins_test=o_te, post_test=post_te, pre_test=pre_te, sig2_test=sig_te,
                    origins_val=o_va, post_val=post_va, pre_val=pre_va, sig2_val=sig_va, pdev_test=pd_te, pdev_val=pd_va, variant=a.variant, official_energy=energy,
                    test_label=actual, T=T, F=F, val_start_in_train=len(tr_part), official_equal=same)
hist = getattr(model, '_tsap_hist', []); kb = int(np.argmin([h[0] for h in hist])) if hist else -1
json.dump(dict(ds=a.ds, variant=a.variant, norm=a.norm, cfg=a.cfg, seed=a.seed, hp=HP, fit_seconds=fit_s, score_test_seconds=score_s, pipeline_seconds=pipe_s, official=off, official_equal=bool(same),
               val_hist=hist, epochs_run=len(hist), best_epoch=kb + 1, val_loss_best=hist[kb][0] if hist else None,
               val_mse_best=hist[kb][1] if hist else None,
               n_origins_test=int(len(o_te)), n_origins_val=int(len(o_va))), open(f'{a.out}/evolve_{tag}.json', 'w'), indent=1)
print('saved', tag, flush=True)
