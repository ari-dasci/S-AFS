#!/usr/bin/env bash
# First runs of official EVOLVE (evolve/evolve_driver.py) on CPU.
# Array 0-8: DS = [MSL,PSM,SMD][i%3], SEED = [2021,2022,2023][i/3]
#   sbatch -p <partition> --array=0-8%2 slurm/evolve_cpu_array.sbatch
#SBATCH --job-name=tsap_evolve_cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
R=${TSAP_ROOT:-$SLURM_SUBMIT_DIR}
PY=${TSAP_PY:-python3}
DSL=(MSL PSM SMD); SL=(2021 2022 2023); i=$SLURM_ARRAY_TASK_ID; DS=${DSL[$((i % 3))]}; SEED=${SL[$((i / 3))]}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=
echo "host=$(hostname) ds=$DS seed=$SEED start=$(date -Is)"
$PY -u $R/evolve/evolve_driver.py --repo $R/ext/evolve_code --data $R/data --ds $DS --seed $SEED --out $R/results/evolve
echo "end=$(date -Is)"
