#!/usr/bin/env bash
# AFS v12 (third state stream): each array task trains one line of $LIST ("dataset F seed").
# From the repository root, with logs/ created:
#   sbatch -p <partition> --array=0-71%3 --export=ALL,LIST=lists/afs_v12.txt slurm/afs_v12.sbatch
# Optional variables: TSAP_PY (Python), TSAP_TAB (TAB CSV files, data/ by default).
#SBATCH --job-name=tsap_afsV12
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
R=${TSAP_ROOT:-$SLURM_SUBMIT_DIR}
PY=${TSAP_PY:-python3}
LINE=$(grep -v '^#' "$R/$LIST" | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
read -r DS F SEED <<< "$LINE" || true
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
mkdir -p $R/results/afs_v12
echo "host=$(hostname) AFS v12 ds=$DS F=$F seed=$SEED gpu=${CUDA_VISIBLE_DEVICES:-none} start=$(date -Is)"
if [ -f "$R/results/afs_v12/afs_${DS}_F${F}_s${SEED}_v12var.npz" ]; then echo "ya hecho"; exit 0; fi
$PY -u $R/afs/afs_v12.py --ds $DS --data ${TSAP_TAB:-$R/data} --out $R/results/afs_v12 --seed $SEED --F $F --tag _v12var --third var
echo "end=$(date -Is)"
