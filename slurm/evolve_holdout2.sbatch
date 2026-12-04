#!/usr/bin/env bash
# Official EVOLVE on CalIt2, NYC and ECG, seed 2023.
# Array 0-11: DS = [CalIt2,NYC,ECG][i%3], F = [32,64,128,192][i/3], SEED = 2023
#   sbatch -p <partition> --array=0-11%4 slurm/evolve_holdout2.sbatch
#SBATCH --job-name=tsap_evoH2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
R=${TSAP_ROOT:-$SLURM_SUBMIT_DIR}
PY=${TSAP_PY:-python3}
DSL=(CalIt2 NYC ECG); FL=(32 64 128 192); i=$SLURM_ARRAY_TASK_ID
DS=${DSL[$((i % 3))]}; F=${FL[$((i / 3))]}; SEED=2023
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
mkdir -p $R/results/evolve_hold
echo "host=$(hostname) EVOLVE ds=$DS F=$F seed=$SEED gpu=${CUDA_VISIBLE_DEVICES:-none} start=$(date -Is)"
$PY -u $R/evolve/evolve_driver5.py --repo $R/ext/evolve_code --data $R/data --tab $R/ext/tab --ds $DS --seed $SEED --F $F --out $R/results/evolve_hold
echo "end=$(date -Is)"
