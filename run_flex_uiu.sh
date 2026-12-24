#!/bin/bash
#SBATCH --job-name=flex_uiu
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=sm3090el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=18G
#SBATCH --time=48:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/flex_uiu_%A_%a.out
#SBATCH --error=logs_error/flex_uiu_%A_%a.err

# Phase B, MACELES-uiu on the flexible labels (24 Dec 2026; notes/phaseb-uiu-registration.md), seed 0 of each arm:
#   0  maceles_uiu_r45: the published water model's backbone (1 layer, 4.5 A, 128 channels, max_L 2, batch 4)
#   1  maceles_uiu_r6: the family's backbone (2 layers, 6 A, 64 channels, max_L 1, batch 16)
#   2  maceles_z: no training -- run_flex_mace.sh's three MACE-LES models read again, with their Born charges
# and, after their reading (section 9 of the note; submit by number, the header's array is the first three):
#   3  maceles_uiun_r6: task 1 with neutral molecules (les_uiu_neutral.yaml), nothing else changed; UIU_SEED=1 or 2 for
#      the seeds section 9 asks for when a reading is close to its band
#   4  the leak check: no training, CPU, minutes -- baselines/mace/uiu_leak.py on the five trained models
# Tasks 0, 1 and 3 train as run_flex_mace.sh's arms do (300 epochs, stage two from 200, the same files), then the
# validation tenth's score and the model-only predictions on B2a's structures (baselines/mace/phaseb_read.py). A task
# continues from its checkpoint when sent again; out of memory: FLEX_BATCH=8 (tasks 1, 3) or 2 (task 0).
#   python scripts/phaseb_read.py eps-train                  # first, once, login node (env ec): the arms' eps_inf input
#   sbatch run_flex_uiu.sh

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_MACE_ENV:-mace-polar}"
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
T=${SLURM_ARRAY_TASK_ID:-0}
SEED=${UIU_SEED:-0}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  task $T"
nvidia-smi -L || true
if [ "$T" = 2 ]; then
    STATUS=0
    for s in 0 1 2; do
        M=results/flex_mace/maceles_s$s/maceles_s${s}_stagetwo.model
        [ -s "$M" ] || { echo "no $M: run_flex_mace.sh first"; STATUS=1; continue; }
        python -u baselines/mace/phaseb_read.py "$M" --tag "maceles_z_s${s}_stagetwo" || STATUS=$?
    done
    echo "== done: $(date), exit $STATUS"
    exit $STATUS
fi
if [ "$T" = 4 ]; then
    MODELS=()
    for m in maceles_uiu_r6_s0 maceles_uiu_r45_s0 maceles_s0 maceles_s1 maceles_s2; do
        MODELS+=("results/flex_mace/$m/${m}_stagetwo.model")
    done
    python -u baselines/mace/uiu_leak.py "${MODELS[@]}"
    STATUS=$?
    echo "== done: $(date), exit $STATUS"
    exit $STATUS
fi
LES=baselines/mace/les_uiu.yaml
case "$T" in
    0) ARM=maceles_uiu_r45; BACKBONE=(RMAX=4.5 LAYERS=1 CHANNELS=128 MAXL=2); BATCH=${FLEX_BATCH:-4} ;;
    1) ARM=maceles_uiu_r6;  BACKBONE=(RMAX=6.0 LAYERS=2 CHANNELS=64 MAXL=1);  BATCH=${FLEX_BATCH:-16} ;;
    3) ARM=maceles_uiun_r6; BACKBONE=(RMAX=6.0 LAYERS=2 CHANNELS=64 MAXL=1);  BATCH=${FLEX_BATCH:-16}
       LES=baselines/mace/les_uiu_neutral.yaml ;;
    *) echo "task 0-4, got $T"; exit 1 ;;
esac
for f in data/e4/flex/flex_train.extxyz data/e4/flex/flex_valid.extxyz; do
    [ -s "$f" ] || { echo "no $f: python scripts/flex_train.py export-mace first"; exit 1; }
done
NAME=${ARM}_s${SEED}; OUT=results/flex_mace/$NAME
echo "$NAME: ${BACKBONE[*]}, batch $BATCH, $LES"
env MODEL=MACELES_UIU LES="$LES" "${BACKBONE[@]}" NAME="$NAME" OUT="$OUT" N0=0 SEED="$SEED" \
    EPOCHS=300 SWA=200 BATCH="$BATCH" TRAIN=data/e4/flex/flex_train.extxyz VALID=data/e4/flex/flex_valid.extxyz \
    bash baselines/mace/train.sh || exit $?
M=$OUT/${NAME}_stagetwo.model
python -u baselines/mace/lc_score.py "$M" --tag "$NAME" --valid data/e4/flex/flex_valid.extxyz \
    --out results/flex_train/scores || exit $?
python -u baselines/mace/phaseb_read.py "$M"
STATUS=$?
echo "== done: $(date), exit $STATUS"
exit $STATUS
