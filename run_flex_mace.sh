#!/bin/bash
#SBATCH --job-name=flex_mace
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=sm3090el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=18G
#SBATCH --time=48:00:00
#SBATCH --array=0-8
#SBATCH --output=logs/flex_mace_%A_%a.out
#SBATCH --error=logs_error/flex_mace_%A_%a.err

# Phase B, the MACE family on the flexible labels (18 Dec 2026; scripts/flex_train.py export-mace): task = 3 * arm +
# seed, arms mace, maceles, polarmace; seeds 0-2. A3's settings (run_a3_mace.sh: 300 epochs, stage two from 200,
# batch 16, dipoles weighted 1000 then 100) on data/e4/flex/flex_{train,valid}.extxyz, totals relative to the monomer
# at the fit's minimum (E0s zero); then the validation tenth's score (baselines/mace/lc_score.py) beside ours.
#   python scripts/flex_train.py export-mace                 # first, once (env ec)
#   sbatch --reservation=<name> run_flex_mace.sh
# PolarMACE did not fit a 3090 at batch 16 with A1's 64-molecule cells (13 Dec): FLEX_BATCH=8 for tasks 6-8, or an A100
# (sbatch -p a100el9 --array=6-8 run_flex_mace.sh). A task continues from its checkpoint when sent again.

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_MACE_ENV:-mace-polar}"
export PYTHONNOUSERSITE=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
ARMS=(mace maceles polarmace)
T=${SLURM_ARRAY_TASK_ID:-0}
ARM=${ARMS[$((T / 3))]:?task 0-8}
SEED=$((T % 3))
POLAR1="--atomic_multipoles_max_l=1 --field_feature_max_l=1 --field_feature_widths=[1.0,2.0] --num_recursion_steps=2"
case "$ARM" in
    mace)      EXTRA=(MODEL=MACE) ;;
    maceles)   EXTRA=(MODEL=MACELES) ;;
    polarmace) EXTRA=(MODEL=PolarMACE DIPOLE=1000 SWA_DIPOLE=100 "POLAR=$POLAR1") ;;
esac
for f in data/e4/flex/flex_train.extxyz data/e4/flex/flex_valid.extxyz; do
    [ -s "$f" ] || { echo "no $f: python scripts/flex_train.py export-mace first"; exit 1; }
done
NAME=${ARM}_s${SEED}; OUT=results/flex_mace/$NAME
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  $NAME"
nvidia-smi -L || true
env "${EXTRA[@]}" NAME="$NAME" OUT="$OUT" N0=0 SEED="$SEED" EPOCHS=300 SWA=200 BATCH="${FLEX_BATCH:-16}" \
    TRAIN=data/e4/flex/flex_train.extxyz VALID=data/e4/flex/flex_valid.extxyz bash baselines/mace/train.sh || exit $?
python -u baselines/mace/lc_score.py "$OUT/${NAME}_stagetwo.model" --tag "$NAME" --valid data/e4/flex/flex_valid.extxyz \
    --out results/flex_train/scores
STATUS=$?
echo "== done: $(date), exit $STATUS"
exit $STATUS
