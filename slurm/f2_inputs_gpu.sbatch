#!/usr/bin/env bash
# Exploratory: inputs of the self-supervised risk head. Array 0-20:
#   0-8   official EVOLVE (evolve/evolve_driver3.py): DS = [SMD,PSM,MSL][i%3], SEED = [2021,2022,2023][i/3]
#   9-20  state route with 25 injected copies (evolve/state_route2.py): DS = [SMD,PSM,MSL][(i-9)%3], DET = [cnn,lstmad,usad,omni][(i-9)/3]
#   sbatch -p <partition> --array=0-20%4 slurm/f2_inputs_gpu.sbatch
#SBATCH --job-name=tsap_f2in
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
R=${TSAP_ROOT:-$SLURM_SUBMIT_DIR}
PY=${TSAP_PY:-python3}
DSL=(SMD PSM MSL); SL=(2021 2022 2023); DL=(cnn lstmad usad omni); i=$SLURM_ARRAY_TASK_ID
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
if [ $i -lt 9 ]; then
  DS=${DSL[$((i % 3))]}; SEED=${SL[$((i / 3))]}
  echo "host=$(hostname) EVOLVE ds=$DS seed=$SEED gpu=${CUDA_VISIBLE_DEVICES:-none} start=$(date -Is)"
  $PY -u $R/evolve/evolve_driver3.py --repo $R/ext/evolve_code --data $R/data --ds $DS --seed $SEED --out $R/results/f2_evolve
else
  j=$((i - 9)); DS=${DSL[$((j % 3))]}; DET=${DL[$((j / 3))]}
  echo "host=$(hostname) ESTADO ds=$DS det=$DET gpu=${CUDA_VISIBLE_DEVICES:-none} start=$(date -Is)"
  $PY -u $R/evolve/state_route2.py --tsbad $R/ext/tsbad --data $R/data --npz $R/results/evolve/evolve_${DS}_s2021.npz \
    --ds $DS --dets $DET --out $R/results/f2_state 2>&1 | grep -v -E "it/s\]|s/it\]"
fi
echo "end=$(date -Is)"
