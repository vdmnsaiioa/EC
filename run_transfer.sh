#!/bin/bash
#SBATCH --job-name=transfer
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=sm3090el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=18G
#SBATCH --time=30:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/transfer_%A_%a.out
#SBATCH --error=logs_error/transfer_%A_%a.err

# The transfer test (24 Dec 2026; notes/transfer-registration.md): one MACE backbone (2 layers, 6 A, 64 channels,
# max_L 1) on four electrostatics, trained on one side and read on B2a's structures of both. Task = 4 * side + arm, seed 0
# (TRANSFER_SEED=1 or 2 where section 5 asks for more):
#   sides 0 bulk (189 cells), 1 clusters (2,592), each with 200 isolated molecules
#   arms  0 mace, 1 uiu, 2 uiun (neutral molecules), 3 ours (MACE on the labels less our electrostatics)
# About 49,000 and 52,000 gradient steps, the full training's 52,000: 500 epochs at batch 4, 300 at batch 16. A task
# continues from its checkpoint when sent again; out of memory: TRANSFER_BATCH=8 (clusters) or 2 (bulk).
#   sbatch run_transfer_prep.sh            # first
#   sbatch run_transfer.sh

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_MACE_ENV:-mace-polar}"
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
T=${SLURM_ARRAY_TASK_ID:?an array task, 0-7}
SEED=${TRANSFER_SEED:-0}
case $((T / 4)) in
    0) SIDE=bulk;     EPOCHS=500; SWA=333; BATCH=${TRANSFER_BATCH:-4} ;;
    1) SIDE=clusters; EPOCHS=300; SWA=200; BATCH=${TRANSFER_BATCH:-16} ;;
    *) echo "task 0-7, got $T"; exit 1 ;;
esac
FILES=$SIDE
case $((T % 4)) in
    0) ARM=mace; EXTRA=(MODEL=MACE) ;;
    1) ARM=uiu;  EXTRA=(MODEL=MACELES_UIU LES=baselines/mace/les_uiu.yaml) ;;
    2) ARM=uiun; EXTRA=(MODEL=MACELES_UIU LES=baselines/mace/les_uiu_neutral.yaml) ;;
    3) ARM=ours; EXTRA=(MODEL=MACE); FILES=${SIDE}_ours ;;
esac
TRAIN=data/e4/transfer/${FILES}_train.extxyz; VALID=data/e4/transfer/${FILES}_valid.extxyz
for f in "$TRAIN" "$VALID"; do
    [ -s "$f" ] || { echo "no $f: run_transfer_prep.sh first"; exit 1; }
done
NAME=${SIDE}_${ARM}_s${SEED}; OUT=results/transfer/runs/$NAME
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  $NAME: $EPOCHS epochs, batch $BATCH, $TRAIN"
nvidia-smi -L || true
env "${EXTRA[@]}" NAME="$NAME" OUT="$OUT" N0=0 SEED="$SEED" EPOCHS=$EPOCHS SWA=$SWA BATCH="$BATCH" \
    TRAIN="$TRAIN" VALID="$VALID" bash baselines/mace/train.sh || exit $?
python -u baselines/mace/phaseb_read.py "$OUT/${NAME}_stagetwo.model" --out_dir results/transfer/mace
STATUS=$?
echo "== done: $(date), exit $STATUS"
exit $STATUS
