#!/usr/bin/env bash
# Exploratory: official EVOLVE retrained with additional score variants (evolve/evolve_driver2.py).
# Array 0-17: VAR = [official,crps][i/9], DS = [MSL,PSM,SMD][i%3], SEED = [2021,2022,2023][(i/3)%3]
#   sbatch -p <partition> --array=0-17%4 slurm/evolve2_gpu_array.sbatch
#SBATCH --job-name=tsap_evolve2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
R=${TSAP_ROOT:-$SLURM_SUBMIT_DIR}
PY=${TSAP_PY:-python3}
VL=(official crps); DSL=(MSL PSM SMD); SL=(2021 2022 2023); i=$SLURM_ARRAY_TASK_ID
VAR=${VL[$((i / 9))]}; DS=${DSL[$((i % 3))]}; SEED=${SL[$(((i / 3) % 3))]}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
echo "host=$(hostname) var=$VAR ds=$DS seed=$SEED gpu=${CUDA_VISIBLE_DEVICES:-none} start=$(date -Is)"
$PY -u $R/evolve/evolve_driver2.py --repo $R/ext/evolve_code --data $R/data --ds $DS --seed $SEED --variant $VAR --out $R/results/evolve2
echo "end=$(date -Is)"
