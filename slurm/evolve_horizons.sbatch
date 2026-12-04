#!/usr/bin/env bash
# Official EVOLVE on the horizons 32, 64 and 192 for MSL, PSM and SMD (horizon 128: results/evolve2).
# Array 0-26: DS = [SMD,PSM,MSL][i%3], F = [32,64,192][(i/3)%3], SEED = [2021,2022,2023][i/9]
#   sbatch -p <partition> --array=0-26%4 slurm/evolve_horizons.sbatch
#SBATCH --job-name=tsap_evoF
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
R=${TSAP_ROOT:-$SLURM_SUBMIT_DIR}
PY=${TSAP_PY:-python3}
DSL=(SMD PSM MSL); FL=(32 64 192); SL=(2021 2022 2023); i=$SLURM_ARRAY_TASK_ID
DS=${DSL[$((i % 3))]}; F=${FL[$(((i / 3) % 3))]}; SEED=${SL[$((i / 9))]}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
mkdir -p $R/results/evolve_F
echo "host=$(hostname) EVOLVE ds=$DS F=$F seed=$SEED gpu=${CUDA_VISIBLE_DEVICES:-none} start=$(date -Is)"
$PY -u $R/evolve/evolve_driver4.py --repo $R/ext/evolve_code --data $R/data --ds $DS --seed $SEED --F $F --out $R/results/evolve_F
echo "end=$(date -Is)"
