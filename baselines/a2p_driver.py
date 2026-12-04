"""A2P (Park et al., ICML 2025; official code https://github.com/KU-VGI/AP) under the protocol of EVOLVE, with origins
o_k = T + kF and T = 96. The score of each future step is the energy of the Anomaly Transformer of A2P on the forecast
signal, as in its test function.
Usage: python baselines/a2p_driver.py --a2p ext/a2p --data data --ds MSL --F 64 --seed 2021 --out results/afs [--tag _a2p]
"""
import argparse, os, sys, json, time, types, tempfile, numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--a2p', required=True); ap.add_argument('--data', required=True); ap.add_argument('--ds', required=True)
ap.add_argument('--F', type=int, required=True); ap.add_argument('--seed', type=int, default=2021); ap.add_argument('--out', required=True)
ap.add_argument('--tag', default='_a2p'); ap.add_argument('--epochs', type=int, default=5)
a = ap.parse_args()
T = 96
VS = {'MSL': 46653, 'PSM': 105984, 'SMD': 566724}
TABLEN = {'GECCO': 69260, 'SWAN': 60000, 'Genesis': 3604, 'CalIt2': 2520, 'NYC': 13104, 'PUMP': 76901, 'CICIDS': 85115, 'Creditcard': 142403, 'ECG': 56104, 'DLR': 11565, 'SMAP': 135183, 'SWAT': 495000}


def load(root, ds):
    if ds in TABLEN:
        df = pd.read_csv(f'{root}/{ds}.csv')
        if not pd.api.types.is_numeric_dtype(df['date']): df['date'] = pd.to_datetime(df['date'])
        w = df.pivot(index='date', columns='cols', values='data').sort_index()
        y = w.pop('label').values.astype(float); n = TABLEN[ds]
        return np.nan_to_num(w.values[:n].astype(float)), np.nan_to_num(w.values[n:].astype(float)), y[n:]
    d = f'{root}/{ds}'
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
    return tr.astype(float), te.astype(float), y


fn = os.path.join(a.out, f'afs_{a.ds}_F{a.F}_s{a.seed}{a.tag}.npz')
if os.path.exists(fn): print('ya existe', fn); sys.exit(0)
t0 = time.time()
tr, te, y = load(a.data, a.ds); C = tr.shape[1]
F = a.F; SEQ = {32: 32, 64: 64, 128: 64, 192: 96}[F]; cut = T - SEQ
tmp = tempfile.mkdtemp(prefix=f'a2p_{a.ds}_')
np.save(f'{tmp}/kpi_train.npy', tr.astype(np.float32)); np.save(f'{tmp}/kpi_test.npy', te[cut:].astype(np.float32)); np.save(f'{tmp}/kpi_test_label.npy', y[cut:].astype(np.float32))
print(a.ds, 'C', C, 'train', len(tr), 'test', len(te), flush=True)

sys.path.insert(0, os.path.abspath(a.a2p)); os.chdir(os.path.abspath(a.a2p))
vm = types.ModuleType('vus.metrics'); vm.get_metrics = lambda *x, **k: {}
sys.modules.setdefault('vus', types.ModuleType('vus')); sys.modules['vus.metrics'] = vm
for _n, _v in [('Inf', np.inf), ('NaN', np.nan), ('float', float), ('int', int), ('bool', bool), ('object', object)]:
    if _n not in np.__dict__: setattr(np, _n, _v)
import torch
import FE as _FE
def _fe_init(self, input_ch, d_model):
    torch.nn.Module.__init__(self); self.model = _FE.Transformer(win_size=SEQ, enc_in=input_ch, c_out=input_ch, d_model=d_model)
_FE.FE_model.__init__ = _fe_init
from config.parser import get_parser
from utils.utils import fix_seed
from solvers.joint_solver import Solver
argv = ['--random_seed', str(a.seed), '--root_path', tmp, '--dataset', 'kpi', '--model_id', f'F+AD_{SEQ}_{F}',
        '--seq_len', str(SEQ), '--pred_len', str(F), '--win_size', str(SEQ), '--step', str(F), '--noise_step', '100',
        '--joint_epochs', str(a.epochs), '--share', '--AD_model', 'AT', '--d_model', '256', '--noise_injection', '--pretrain_noise',
        '--contrastive_loss', '--forecast_loss', '--cross_attn', '--cross_attn_epochs', str(a.epochs), '--cross_attn_nheads', '1',
        '--ftr_idx', '0', '--contrastive_loss_coeff', '1.0', '--forecast_loss_coeff', '1.0', '--cross_attn_loss_coeff', '1.0',
        '--recon_loss_coeff', '1.0', '--af_loss_coeff', '1.0', '--prompt_num', '3', '--pool_size', '10', '--top_k', '3', '--model', 'PatchTST',
        '--model_save_path', tmp, '--checkpoints', tmp]
args = get_parser(argparse.ArgumentParser()).parse_args(argv)
args.input_c = args.output_c = args.c_out = args.enc_in = args.dec_in = C
args.use_gpu = torch.cuda.is_available()
fix_seed(a.seed)
solver = Solver(vars(args), args)
if args.noise_injection or (args.cross_attn and args.aafn_amplify): solver.train_ftr_extractor()
solver.train_noise_and_cross(AAFN=solver.AAFN, model=solver.fe, args=args)
solver.train(epoch=args.joint_epochs)
for p in solver.model.parameters(): p.requires_grad = False
t1 = time.time()
pred, lab, _ = solver.predict()
solver.test_loader.dataset.data = pred; solver.test_loader.dataset.test_label = lab
solver.test_loader.dataset.step = SEQ
crit = torch.nn.MSELoss(reduction='none'); en = []
with torch.no_grad():
    for xb, _ in solver.test_loader:
        xb = xb.float().to(solver.device)
        out, series, prior, *_ = solver.model.AD_model(xb)
        loss = torch.mean(crit(xb, out), dim=-1)
        sl, pl = solver.calc_series_prior_loss_test(series, prior)
        en.append((torch.softmax(-sl - pl, dim=-1) * loss).cpu().numpy())
en = np.concatenate(en, 0).reshape(-1)
no = (len(te) - T) // F; assert len(en) >= no * F, (len(en), no * F)
r = en[:no * F].reshape(no, F)
os.makedirs(a.out, exist_ok=True)
np.savez_compressed(fn, r=r.astype(np.float32), T=T, F=F, test_label=y.astype(np.int8), method='A2P', seed=a.seed, a2p_seq_len=SEQ, fit_seconds=t1 - t0)
print(f'guardado {fn}; entrenamiento {t1 - t0:.0f} s, total {time.time() - t0:.0f} s', flush=True)
