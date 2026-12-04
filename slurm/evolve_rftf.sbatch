#!/usr/bin/env bash
# Official EVOLVE on the RFTF case study, seeds 2022 and 2023.
# Array 0-7: F = [32,64,128,192][i/2], SEED = [2022,2023][i%2]
#   sbatch -p <partition> --array=0-7%4 slurm/evolve_rftf.sbatch
#SBATCH --job-name=tsap_evoR
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
R=${TSAP_ROOT:-$SLURM_SUBMIT_DIR}
PY=${TSAP_PY:-python3}
FL=(32 64 128 192); SL=(2022 2023); i=$SLURM_ARRAY_TASK_ID
F=${FL[$((i / 2))]}; SEED=${SL[$((i % 2))]}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
mkdir -p $R/results/evolve_rftf
echo "host=$(hostname) EVOLVE ds=RFTF F=$F seed=$SEED gpu=${CUDA_VISIBLE_DEVICES:-none} start=$(date -Is)"
$PY -u $R/evolve/evolve_driver5.py --repo $R/ext/evolve_code --data $R/data --tab $R/ext/tab --ds RFTF --seed $SEED --F $F --out $R/results/evolve_rftf
echo "end=$(date -Is)"
