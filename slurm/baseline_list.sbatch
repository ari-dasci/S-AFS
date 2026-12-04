#!/usr/bin/env bash
# Baselines (A2P, FCM, IGCL, PAD, RED-F and the held-score TSLib models). Each array task runs $SCRIPT with the arguments of
# $PAR consecutive lines of $LIST (task k: lines k*PAR to k*PAR+PAR-1) in parallel on the same GPU. From the repository root,
# with logs/ created:
#   sbatch -p <partition> --array=0-47%1 --export=ALL,SCRIPT=baselines/tslib_hold_driver.py,LIST=lists/tslib_r2.txt,PAR=3 slurm/baseline_list.sbatch
#   sbatch -p <partition> --array=0-35%1 --export=ALL,SCRIPT=baselines/a2p_driver.py,LIST=lists/a2p_r2.txt,PAR=4 slurm/baseline_list.sbatch
#SBATCH --job-name=tsap_base
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -uo pipefail
R=${TSAP_ROOT:-$SLURM_SUBMIT_DIR}
PY=${TSAP_PY:-python3}
TAB=${TSAP_TAB:-$R/data}
PAR=${PAR:-1}
case "$SCRIPT" in
  *tslib*) FIX="--repo ${TSAP_EVOLVE_REPO:-$R/ext/evolve_git}" ;;
  *a2p*)   FIX="--a2p ${TSAP_A2P:-$R/ext/a2p}" ;;
  *fcm*)   FIX="--fcm ${TSAP_FCM:-$R/ext/fcm}" ;;
  *)       FIX="" ;;
esac
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$(( 8 / PAR > 0 ? 8 / PAR : 1 )) MKL_NUM_THREADS=$(( 8 / PAR > 0 ? 8 / PAR : 1 ))
mkdir -p $R/results/afs
echo "host=$(hostname) $SCRIPT tarea=$SLURM_ARRAY_TASK_ID par=$PAR gpu=${CUDA_VISIBLE_DEVICES:-none} start=$(date -Is)"
for j in $(seq 0 $((PAR - 1))); do
  LINE=$(grep -v '^#' "$R/$LIST" | sed -n "$((SLURM_ARRAY_TASK_ID * PAR + j + 1))p")
  [ -z "$LINE" ] && continue
  DS=$(sed -E 's/.*--ds ([^ ]+).*/\1/' <<< "$LINE")
  if [ -f "$TAB/$DS.csv" ]; then D=$TAB; else D=$R/data; fi
  echo "  $LINE"
  $PY -u $R/$SCRIPT $FIX --data $D --out $R/results/afs $LINE > >(sed "s/^/[$j] /") 2>&1 &
done
wait
echo "end=$(date -Is)"
