"""Same as evolve_driver2.py that also scores the clean validation split and copies of it with injected anomalies
(exploratory).
Usage: python evolve/evolve_driver3.py --repo <EVOLVE repo> --data <data dir> --ds MSL|PSM|SMD --seed 2021 --out <dir>
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tsap_inject import inject
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--repo', required=True); ap.add_argument('--data', required=True)
ap.add_argument('--ds', required=True); ap.add_argument('--seed', type=int, default=2021)
ap.add_argument('--out', required=True); ap.add_argument('--smoke', action='store_true')
ap.add_argument('--variant', default='official', choices=['official', 'crps'])
a = ap.parse_args()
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
exec(compile(_src, EM.__file__, 'exec'), EM.__dict__)
EV = importlib.import_module('ts_benchmark.baselines.Evolve.Evolve')
EV.EVOLVEModel = EM.EVOLVEModel
if a.variant == 'crps':
    _s = inspect.getsource(EV)
    _crps = "\ndef _tsap_crps(yk, y):\n    t1 = (yk - y.unsqueeze(0)).abs().mean()\n    t2 = (yk.unsqueeze(0) - yk.unsqueeze(1)).abs().mean()\n    return t1 - 0.5 * t2\n"
    _s = _s.replace("class Evolve:", _crps + "\nclass Evolve:")
    for old, new in [
        ("                var_normal = torch.var(y_normal, dim=0, unbiased=False)\n                loss_var_normal = var_normal.mean()\n",
         "                loss_var_normal = torch.zeros((), device=y_normal.device)   # [TSAP-CRPS]\n"),
        ("                mean_normal = torch.mean(y_normal, dim=0)\n                loss_mse_normal = self.criterion(mean_normal, input_y)\n",
         "                loss_mse_normal = _tsap_crps(y_normal, input_y)   # [TSAP-CRPS] regla propia, no colapsa\n"),
        ("                mean_normal = torch.mean(y_normal, dim=0)\n                loss_mse_normal = criterion(mean_normal, input_y)\n",
         "                loss_mse_normal = _tsap_crps(y_normal, input_y)   # [TSAP-CRPS]\n")]:
        n = _s.count(old); assert n >= 1, old
        _s = _s.replace(old, new)
    assert _s.count('[TSAP-CRPS]') == 4, _s.count('[TSAP-CRPS]')
    exec(compile(_s, EV.__file__, 'exec'), EV.__dict__)
Evolve = EV.Evolve
from ts_benchmark.baselines.utils import train_val_split, anomaly_prediction_data_provider
from ts_benchmark.utils.random_utils import fix_random_seed
from ts_benchmark.data.utils import read_data
from ts_benchmark.evaluation.metrics import classification_metrics_label as M

T, F = 96, 128
HP = {"seq_len": 96, "pre_len": 128, "n_heads": 8, "d_model": 256, "latent_size": 128, "num_epochs": 1,
      "batch_size": 16, "lr": 1e-3, "patience": 3, "hidden_dim": 64}

if a.ds == 'MSL':
    df = read_data(os.path.join(a.repo, 'dataset/anomaly_detect/data/MSL.csv')).reset_index(drop=True)
    train_len = 58317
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


def score_dense(Z, seed, step=32):
    lab = pd.DataFrame({'label': np.zeros(len(Z))})
    loader = anomaly_prediction_data_provider(pd.DataFrame(Z), lab, batch_size=HP['batch_size'], seq_len=T, pre_len=F,
                                              step=step, mode='thre')
    torch.manual_seed(seed); post = []; net.eval()
    with torch.no_grad():
        for batch_x, batch_y, _ in loader:
            out = net('test', batch_x.float().to(dev), batch_y.float().to(dev))
            post.append(torch.var(out, dim=0, unbiased=False).mean(-1).cpu().numpy())
    post = np.concatenate(post); return T + step * np.arange(len(post)), post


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
o_te, post_te, pre_te, sig_te, pd_te = score_grid(Zte, SEED_SCORE)
o_va, post_va, pre_va, sig_va, pd_va = score_grid(Zva, SEED_SCORE + 1)

mu_v, sd_v = tr_part.values.mean(0), tr_part.values.std(0); sd_v = np.where(sd_v < 1e-8, 1.0, sd_v)
Zo = (va_part.values - mu_v) / sd_v
od, dense_clean = score_dense(Zva, SEED_SCORE + 2)
dense_inj, masks = [], []
for s_ in range(25):
    Zi, m_ = inject(Zo, np.random.default_rng(s_))
    _, p_ = score_dense(model.scaler.transform(Zi * sd_v + mu_v), SEED_SCORE + 100 + s_)
    dense_inj.append(p_.astype(np.float32)); masks.append(m_)
print('F2 densa: orígenes', len(od), 'copias', len(dense_inj), flush=True)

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

tag = f'{a.ds}_f2_{a.variant}_s{a.seed}' + ('_smoke' if a.smoke else '')
np.savez_compressed(f'{a.out}/evolve_{tag}.npz', origins_test=o_te, post_test=post_te, pre_test=pre_te, sig2_test=sig_te,
                    origins_val=o_va, post_val=post_va, pre_val=pre_va, sig2_val=sig_va, pdev_test=pd_te, pdev_val=pd_va, variant=a.variant, official_energy=energy,
                    test_label=actual, T=T, F=F, val_start_in_train=len(tr_part), official_equal=same,
                    dense_origins=od, dense_clean=dense_clean.astype(np.float32), dense_inj=np.stack(dense_inj), inj_masks=np.stack(masks))
json.dump(dict(ds=a.ds, variant=a.variant, seed=a.seed, hp=HP, fit_seconds=fit_s, official=off, official_equal=bool(same),
               n_origins_test=int(len(o_te)), n_origins_val=int(len(o_va))), open(f'{a.out}/evolve_{tag}.json', 'w'), indent=1)
print('saved', tag, flush=True)
