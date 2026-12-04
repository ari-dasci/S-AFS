#!/usr/bin/env bash
# Exploratory: deep state detectors of TSB-AD (evolve/state_route.py).
# Array 0-11: DS = [MSL,PSM,SMD][i%3], DET = [cnn,lstmad,usad,omni][i/3]
#   sbatch -p <partition> --array=0-11%4 slurm/f1_state_gpu.sbatch
#SBATCH --job-name=tsap_f1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
R=${TSAP_ROOT:-$SLURM_SUBMIT_DIR}
PY=${TSAP_PY:-python3}
DSL=(MSL PSM SMD); DL=(cnn lstmad usad omni); i=$SLURM_ARRAY_TASK_ID; DS=${DSL[$((i % 3))]}; DET=${DL[$((i / 3))]}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
echo "host=$(hostname) ds=$DS det=$DET gpu=${CUDA_VISIBLE_DEVICES:-none} start=$(date -Is)"
$PY -u $R/evolve/state_route.py --tsbad $R/ext/tsbad --data $R/data --npz $R/results/evolve/evolve_${DS}_s2021.npz \
  --ds $DS --dets $DET --out $R/results/f1 2>&1 | grep -v -E "it/s\]|s/it\]"
echo "end=$(date -Is)"
