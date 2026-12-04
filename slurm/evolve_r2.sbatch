#!/usr/bin/env bash
# EVOLVE (evolve/evolve_driver6.py): each array task runs one line of $LIST ("dataset F seed [options]").
# From the repository root, with logs/ created:
#   sbatch -p <partition> --array=0-143%4 --export=ALL,LIST=lists/evolve_r2.txt slurm/evolve_r2.sbatch
# Optional variables: TSAP_PY (Python), TSAP_EVOLVE_REPO (EVOLVE code, ext/evolve_git by default), TSAP_TAB (TAB CSV files, data/ by default).
#SBATCH --job-name=tsap_evoR2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=72:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
R=${TSAP_ROOT:-$SLURM_SUBMIT_DIR}
PY=${TSAP_PY:-python3}
LINE=$(grep -v '^#' "$R/$LIST" | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
read -r DS F SEED OPT <<< "$LINE" || true
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
mkdir -p $R/results/evolve_r2
echo "host=$(hostname) EVOLVE ds=$DS F=$F seed=$SEED opt=${OPT:-} gpu=${CUDA_VISIBLE_DEVICES:-none} start=$(date -Is)"
$PY -u $R/evolve/evolve_driver6.py --repo ${TSAP_EVOLVE_REPO:-$R/ext/evolve_git} --data $R/data --tab ${TSAP_TAB:-$R/data} \
  --ds $DS --seed $SEED --F $F --out $R/results/evolve_r2 ${OPT:-}
echo "end=$(date -Is)"
