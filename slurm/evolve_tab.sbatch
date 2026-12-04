#!/usr/bin/env bash
# Official EVOLVE on SWAN and GECCO, horizons 32, 64, 128 and 192, three seeds.
# Array 0-23: DS = [GECCO,SWAN][i%2], F = [32,64,128,192][(i/2)%4], SEED = [2021,2022,2023][i/8]
#   sbatch -p <partition> --array=0-23%4 slurm/evolve_tab.sbatch
#SBATCH --job-name=tsap_evoT
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
R=${TSAP_ROOT:-$SLURM_SUBMIT_DIR}
PY=${TSAP_PY:-python3}
DSL=(GECCO SWAN); FL=(32 64 128 192); SL=(2021 2022 2023); i=$SLURM_ARRAY_TASK_ID
DS=${DSL[$((i % 2))]}; F=${FL[$(((i / 2) % 4))]}; SEED=${SL[$((i / 8))]}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
mkdir -p $R/results/evolve_tab
echo "host=$(hostname) EVOLVE ds=$DS F=$F seed=$SEED gpu=${CUDA_VISIBLE_DEVICES:-none} start=$(date -Is)"
$PY -u $R/evolve/evolve_driver5.py --repo $R/ext/evolve_code --data $R/data --tab $R/ext/tab --ds $DS --seed $SEED --F $F --out $R/results/evolve_tab
echo "end=$(date -Is)"
