#!/usr/bin/env bash
# AFS v6 (afs/afs_v6r.py, tag _v6v) on the RFTF case study, horizons 128 and 192.
# Array 0-5: F = [128,192][i/3], SEED = [2021,2022,2023][i%3]
#   sbatch -p <partition> --array=0-5%3 slurm/afs_rftf.sbatch
#SBATCH --job-name=tsap_afsR
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
R=${TSAP_ROOT:-$SLURM_SUBMIT_DIR}
PY=${TSAP_PY:-python3}
FL=(128 192); SL=(2021 2022 2023); i=$SLURM_ARRAY_TASK_ID
F=${FL[$((i / 3))]}; SEED=${SL[$((i % 3))]}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
mkdir -p $R/results/afs_rftf
echo "host=$(hostname) AFS ds=RFTF F=$F seed=$SEED gpu=${CUDA_VISIBLE_DEVICES:-none} start=$(date -Is)"
$PY -u $R/afs/afs_v6r.py --ds RFTF --data $R/data --out $R/results/afs_rftf --seed $SEED --F $F --tag _v6v
echo "end=$(date -Is)"
