#!/bin/bash
#SBATCH --job-name=e4_a3_lc_mace
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=sm3090el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=18G
#SBATCH --time=48:00:00
#SBATCH --array=0-35
#SBATCH --output=logs/e4_a3_lc_mace_%A_%a.out
#SBATCH --error=logs_error/e4_a3_lc_mace_%A_%a.err

# Exploratory (16 Dec 2026): the learning curves' MACE-family points (notes/e4-a3-gpu-week2.md). One arm, fraction and
# seed a task: task = 9 * arm + 3 * fraction + seed; arms maceles, lesdip, mace; fractions 10, 25, 50 %; seeds 0-2. Job
# 19's settings (run_a3_mace.sh) on data/e4/a3_train_f<pct>.extxyz, with the epochs scaled by 100 / pct so that every
# point takes about as many optimiser steps as A3's 100 % runs; then the validation set's score
# (baselines/mace/lc_score.py). The 100 % points are A3's runs, scored with LC_SCORE_ONLY=1 --array=27-35.
#   for f in 10 25 50; do python scripts/e4_a3_bulk.py export-lc --fraction $f; done           # first, once
#   sbatch --reservation=<name> run_a3_lc_mace.sh
#   LC_SCORE_ONLY=1 sbatch --reservation=<name> --array=27-35 --time=02:00:00 run_a3_lc_mace.sh # A3's runs, scored
# A task continues from its latest checkpoint when sent again (train.sh's --restart_latest).

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_MACE_ENV:-mace-polar}"
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
ARMS=(maceles lesdip mace)
FRACS=(10 25 50)
T=${SLURM_ARRAY_TASK_ID:-0}
if [ "$T" -ge 27 ]; then                           # A3's 100 % runs: scored only
    U=$((T - 27)); ARM=${ARMS[$((U / 3))]}; SEED=$((U % 3)); TAG=${ARM}_s${SEED}
    python -u baselines/mace/lc_score.py "results/e4_a3_mace/$TAG/${TAG}_stagetwo.model" --tag "${ARM}_f100_s${SEED}"
    exit $?
fi
ARM=${ARMS[$((T / 9))]:?task 0-26}
F=${FRACS[$(((T % 9) / 3))]}
SEED=$((T % 3))
case "$ARM" in
    mace)    EXTRA=(MODEL=MACE) ;;
    maceles) EXTRA=(MODEL=MACELES) ;;
    lesdip)  EXTRA=(MODEL=MACELES_DIPOLE DIPOLE=1000 SWA_DIPOLE=100) ;;
esac
TRAIN=data/e4/a3_train_f${F}.extxyz
[ -s "$TRAIN" ] || { echo "no $TRAIN: python scripts/e4_a3_bulk.py export-lc --fraction $F first"; exit 1; }
NAME=${ARM}_f${F}_s${SEED}; OUT=results/e4_a3_lc/mace/$NAME
EPOCHS=$((300 * 100 / F)); SWA=$((200 * 100 / F))
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  $NAME: $EPOCHS epochs (stage two from $SWA)"
nvidia-smi -L || true
if [ -z "${LC_SCORE_ONLY:-}" ]; then
    env "${EXTRA[@]}" NAME="$NAME" OUT="$OUT" N0=0 SEED="$SEED" EPOCHS=$EPOCHS SWA=$SWA BATCH=16 \
        TRAIN="$TRAIN" VALID=data/e4/a3_valid.extxyz bash baselines/mace/train.sh || exit $?
fi
python -u baselines/mace/lc_score.py "$OUT/${NAME}_stagetwo.model" --tag "$NAME"
STATUS=$?
echo "== done: $(date), exit $STATUS"
exit $STATUS
