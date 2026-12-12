# S-AFS: Anomaly Future Score

Code, launchers and summarized results of the paper

> J. Luengo, A. D. Cencillo, L. Concepción and I. Triguero, *Predicting Anomaly Scores, Not Signals: Anomaly Future Score for Multivariate Time Series Anomaly Prediction*, submitted to IEEE Transactions on Knowledge and Data Engineering.

Anomaly prediction asks whether the next F steps of a multivariate time series will be anomalous, given only the history observed so far. Instead of forecasting the future values of the signal and applying a detector to that forecast, AFS forecasts the anomaly score of each future step. A single network, trained on the training split without labels, learns the anomaly score of each step through masked reconstruction with a channel-independent patch encoder, and a risk head predicts the scores of the next F steps from the observed history. The experiments follow the protocol of EVOLVE (history of T = 96 steps, horizons F ∈ {32, 64, 128, 192}, seeds 2021 to 2023) on 15 multivariate datasets of the TAB benchmark: MSL, PSM, SMD, SWAN, GECCO and Genesis (the six benchmarks of EVOLVE), and CalIt2, NYC, ECG, PUMP, CICIDS, Creditcard, DLR, SMAP and SWaT.

No script depends on where the repository is cloned: the Python scripts resolve their paths from their own location or receive them as arguments, the PowerShell launchers from `launchers/common.ps1`, and the SLURM jobs from the folder they are submitted from. The suffixes `_r2`, `_r3` and `_r4` in file and folder names mark successive rounds of experiments. The runs were distributed over a SLURM cluster and two workstations; each list in `lists/` gathers all the runs of one experiment, wherever they were run. Each script starts with a short description of what it does and how it is run.

## Repository layout

| Folder | Contents |
|---|---|
| `afs/` | AFS. `afs_v6.py` is the version in the paper; `afs_v6t.py` adds the loader for the TAB format; `afs_v6v.py` also stores the validation outputs (additional datasets and fusion rules); `afs_v6r.py` adds a generic `.npy` loader (RFTF case study). The remaining files are variants evaluated in the ablation, sensitivity and cost analyses: other ways of forecasting the score (`afs_alt.py`), sensitivity to the hyperparameters (`afs_sens.py`), inference cost (`afs_lat.py`), self-supervised heads (`afs_ssl.py`, `afs_ssl2.py`), uncertainty from a pretrained foundation model (`afs_v6f.py`), variance head (`afs_v6p.py`), per-channel risk head (`afs_v6s.py`), probabilistic forecaster coupled across channels (`afs_v6x.py`), conformal validity gate (`afs_v10.py`, `afs_v10r.py`) and a third state stream (`afs_v12.py`). `afs/variants/` keeps the development versions. |
| `evolve/` | Runs the official EVOLVE code and evaluates it (`evolve_driver*.py`). `evolve_driver6.py` adds `--norm none` (no per-window normalization), `--cfg msl\|gecco` (hyperparameters of those datasets) and `--epochs N`, and stores the validation curve and the time needed to score the test split. The other scripts of this folder are exploratory analyses carried out before AFS was designed. |
| `baselines/` | Anomaly predictors and held-score baselines under the protocol of EVOLVE. `a2p_driver.py` (A2P) and `fcm_driver.py` (FCM) run the official code; `igcl_driver.py` (IGCL), `tap_driver.py` (TAP), `pad_driver.py` (PAD) and `redf_driver.py` (RED-F) are our implementations from the papers; `tslib_hold_driver.py` trains TimesNet, PatchTST, DLinear or iTransformer with the detection adapter of TAB and holds the score of the last observed window over the horizon; `vace_held.py` does the same with VACE (official code). Each driver states in its header what it takes from the original code or paper and what the protocol fixes; `ap_common.py` holds the data loader, the forecast origins and the output format. |
| `evaluation/` | Metrics of the protocol (VUS-ROC, VUS-PR, AFF-F1) and point-wise AUC on the saved outputs (`afs_eval.py` and the `*_val.py` scripts): controls of the forecast uncertainty, fusion and combination rules, chance levels (`rand_val.py`), metrics without label-dependent parameters (`lf_val.py`, completed for the EVOLVE runs by `lf_val_evolve.py`; `lf_aff_ties.py` recomputes the affiliation F1 flagging the steps tied at the threshold), the check of inverted scores (`ramp_val.py`, completed for the EVOLVE runs by `ramp_val_evolve.py`), the same score-level metrics for the official EVOLVE runs with F = 128 on MSL, PSM and SMD, which were repeated saving their scores (`evolve128_scores.py`, list `lists/evolve_r9.txt`; its results in `results/afs/evolve128_r5` replace the EVOLVE rows of `lf_r3`, `lf_aff_r4` and `ramp_r3` for these runs and are already included in `results/afs/lf_r3_all.csv`), configuration selection checked on held-out halves (`half_val.py`), the point-wise AUC of all methods and the instances of the formulation that add the forecast uncertainty to a held detector score (`r4_val.py` to `r4d_val.py`; `r4d_val.py` evaluates VACE). |
| `analysis/` | Tables, statistical tests (Friedman, exact Wilcoxon with Holm correction, and the Bayesian signed-rank test in `bayes_sr.py`), figures, ablation (`ablation_r3.py`), onset and persistence decomposition (`decomp_r3.py`), configuration selection per dataset and horizon (`tab_protocol_r4.py`), cost (`cost_table.py`) and the percentage of anomalous steps in the training parts (`train_anomalies.py`). |
| `rftf/` | Case study on the public SNS RF Test Facility data: preparation, evaluation, tables and figure. |
| `launchers/` | PowerShell launchers for a Windows workstation: `common.ps1` (repository root and settings), `config.example.ps1` (template of local settings) and `local/` (environment setup, GPU training and CPU evaluation at low priority). |
| `slurm/` | `sbatch` jobs for a SLURM cluster. `evolve_r2.sbatch`, `afs_v12.sbatch` and `baseline_list.sbatch` run one line of a list per array task (`LIST=lists/<list>.txt`). |
| `lists/` | Runs of each experiment, one per line ("dataset F seed [options]" for EVOLVE and AFS v12, the arguments of the driver for the baselines). The same list serves the Windows launchers and the SLURM jobs. |
| `results/` | Summarized results per run and per table (CSV and JSON). |
| `docs/data.md5` | MD5 checksums of the data files used, to check that the same files are used. |

## Not included

- `data/`: the datasets (see below).
- `ext/`: third-party code (EVOLVE, A2P, FCM and VACE).
- The Python environment, the per-run outputs (`*.npz`), the logs and `launchers/config.ps1`.
- `paper_afs/`: local folder where the scripts of `analysis/` and `rftf/` write the LaTeX tables and the figures. It is created when needed.

## Setup

1. Clone the repository in any folder.
2. Third-party code in `ext/`:
   - EVOLVE: https://github.com/jianxinjin038-sketch/Evolve in `ext/evolve_git`. The metrics of the protocol, the EVOLVE drivers and `baselines/tslib_hold_driver.py` import its `ts_benchmark` package.
   - A2P: https://github.com/KU-VGI/AP in `ext/a2p` (commit b4c1e7d, unchanged), plus the `finch-clust` package.
   - FCM: https://github.com/mala-lab/FCM in `ext/fcm` (commit 67e4c84).
   - VACE: https://github.com/ari-dasci/S-VACE in `ext/VACE`.
   - PAD needs `torchcde`.
3. Python 3 environment with PyTorch (CUDA), NumPy, pandas, SciPy and Matplotlib, plus the dependencies of EVOLVE. The experiments were run with Python 3.13, PyTorch 2.10, NumPy 2.4, pandas 3.1 and SciPy 1.18. On Windows with Anaconda, `powershell -File launchers\local\setup_env.ps1 [-conda <Anaconda folder>]` creates `venv_evolve` at the repository root, installs those dependencies and checks that EVOLVE can be imported.
4. Data in `data/` (they can be checked with `docs/data.md5`):
   - `data/MSL/`, `data/SMD/` (`*_train.npy`, `*_test.npy`, `*_test_label.npy`, `entities.json`) and `data/PSM/` (`train.csv`, `test.csv`, `test_label.csv`): the files of the protocol of EVOLVE.
   - `data/<dataset>.csv` in the long format of TAB (`date`, `data`, `cols`, with the `label` column) for SWAN, GECCO, Genesis, CalIt2, NYC, ECG, PUMP, CICIDS, Creditcard, DLR, SMAP and SWaT (`DLR.csv`, `SMAP.csv` and `SWAT.csv`; in the TAB package the DLR file is named `249_DLR.csv`).
   - RFTF case study: public data of Radaideh et al., *Data in Brief* 51 (2023) 109658 (Mendeley Data 9zxrt6pf2k, CC BY 4.0). `python rftf/prep_rftf.py <downloaded folder> data` creates `data/RFTF/`.
5. Only if Python or EVOLVE are not in their default locations: copy `launchers/config.example.ps1` as `launchers/config.ps1` and fill it in.

## Usage

All commands are run from the repository root.

- AFS on one dataset (training and output per forecast origin):
  `python afs/afs_v6.py --ds MSL --data data --out results/afs --seed 2021 --F 64 --tag _v6`
  (`afs/afs_v6t.py` or `afs/afs_v6v.py` for the datasets in the TAB format; `afs/afs_v6r.py --ds RFTF` for the case study).
- Metrics of the protocol for one output:
  `python -I evaluation/afs_eval.py ext/evolve_git results/evolve results/afs/eval_MSL_F64_s2021_v6.csv results/afs/afs_MSL_F64_s2021_v6.npz`
- EVOLVE (one run per line of `lists/evolve_r*.txt`, "dataset F seed [options]"):
  `python evolve/evolve_driver6.py --repo ext/evolve_git --data data --tab data --ds PSM --F 64 --seed 2021 --out results/evolve_r2 [--norm none]`
- Baselines:
  `python baselines/tslib_hold_driver.py --repo ext/evolve_git --data data --ds MSL --model TimesNet --seed 2021 --out results/afs`,
  `python baselines/a2p_driver.py --a2p ext/a2p --data data --ds MSL --F 64 --seed 2021 --out results/afs`,
  and likewise `baselines/fcm_driver.py --fcm ext/fcm`, `igcl_driver.py`, `tap_driver.py`, `pad_driver.py` and `redf_driver.py` (lists `lists/*_r2.txt` and `lists/*_r2b.txt`);
  VACE: `python -I baselines/vace_held.py . MSL 2021`, evaluated with `python -I evaluation/r4d_val.py . ext/evolve_git 4 MSL,PSM`.
- Tables and figures from `results/` (written to `paper_afs/`):
  `python analysis/paper_tables_r3.py .` (datasets, main comparison, additional datasets and paired tests),
  `python analysis/baselines_table.py .` (anomaly predictors and held-score baselines),
  `python -I analysis/ablation_r3.py . ext/evolve_git 12` (ablation),
  `python analysis/decomp_r3.py .` (onsets and persistence),
  `python analysis/tab_protocol_r4.py .` (configuration selection),
  `python analysis/cost_table.py .` (cost) and
  `python -I analysis/train_anomalies.py .` (anomalous steps in the training parts; needs `data/`).
  The scripts that work on the scores of each step (`decomp_r3.py`, `ablation_r3.py`, the figures of cases and the `evaluation/*_val.py` scripts) need the per-run `.npz` outputs, which are not included and have to be generated first.
- RFTF case study, once `data/RFTF/` exists and AFS (`afs/afs_v6r.py --ds RFTF --tag _v6vr`) and EVOLVE have been run on it:
  `python -I rftf/rftf_eval2.py ext/evolve_git results/afs <EVOLVE dir> data/RFTF/RFTF_meta.json results/rftf/r4 results/evolve_r2 data/RFTF` (uniform random scores, EVOLVE, EVOLVE without per-window normalisation and the z-score),
  `python -I rftf/rftf_eval3.py ext/evolve_git results/afs data/RFTF/RFTF_meta.json results/rftf/v6vr data/RFTF` (AFS, its persistence term and the held state, with their validation thresholds),
  `python rftf/rftf_table2.py results/rftf/r4 results/rftf/v6vr data/RFTF/RFTF_meta.json paper_afs/tables/tab_rftf.tex` (table of the supplementary material),
  `python rftf/fig_rftf.py results/afs <EVOLVE dir> data/RFTF paper_afs/figures/fig_rftf 32 2021 1,8,19 _v6vr` (figure) and
  `python -I rftf/rftf_vus.py ext/evolve_git results/afs/afs_RFTF_F32_s2021_v6vr.npz data/RFTF/RFTF_meta.json 32 results/rftf/vus_afs_F32_s2021_v6vr.json` (VUS with the window of the protocol).
- On Windows, `launchers\local\run_afs_local.ps1` chains training and evaluation of several runs at low priority, e.g.
  `powershell -File launchers\local\run_afs_local.ps1 -jobs "MSL:2021,PSM:2021" -F 64 -script afs\afs_v6.py -tag _v6`;
  `run_evolve6_local.ps1` and `run_list_local.ps1` run the lists of `lists/` (one run per line; two launchers on the same list share the work), e.g. `powershell -File launchers\local\run_evolve6_local.ps1 -list lists\evolve_r3.txt -streams 3 -threads 1`, and `run_vace.ps1` runs VACE.
- SLURM: submit from the repository root, with the `logs/` folder created, e.g. `sbatch -p <partition> --array=0-5%3 slurm/afs_rftf.sbatch`. Python is taken from `$TSAP_PY` (by default, `python3` of the active environment) and the root from `$TSAP_ROOT` (by default, the submission folder); the EVOLVE jobs also accept `$TSAP_EVOLVE_REPO` (by default `ext/evolve_git`) and `$TSAP_TAB` (folder of the TAB CSV files, by default `data/`). List jobs: `sbatch -p <partition> --array=0-75%4 --export=ALL,LIST=lists/evolve_r3.txt slurm/evolve_r2.sbatch`.

## Reproducibility

The seeds are fixed, but training on the GPU is not deterministic: running AFS, EVOLVE or the other neural baselines again with the same seed gives slightly different scores. The files in `results/` are those of the runs reported in the paper.

## License

The code in this repository is released under the MIT license (see `LICENSE`). The third-party code in `ext/` and the datasets keep their own licenses.

## Citation

The reference will be added here once the paper is published.
