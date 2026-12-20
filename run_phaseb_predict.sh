#!/bin/bash
#SBATCH --job-name=phaseb_pred
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=sm3090el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=18G
#SBATCH --time=08:00:00
#SBATCH --array=0-15
#SBATCH --output=logs/phaseb_pred_%A_%a.out
#SBATCH --error=logs_error/phaseb_pred_%A_%a.err

# Phase B, B2a: our arms' predictions on the flexible test sets (19 Dec 2026; scripts/phaseb_read.py predict,
# notes/phaseb-registration.md section 5). Model-only: positions from data/e4/flex/test_clusters.npz and
# test_cells.npz, never a label, so it can run as soon as an arm is trained, before the labels are in.
# Tasks: 0-2 ours seeds 0-2 (results/flex_train/ours_seed<S>.params.pkl), 3 the rigid recipe (A3's ours_born seed 0),
# 4-6 ours_alpha seeds 0-2 (results/flex_train_alpha/; the registration's addendum 2), 7-9 ours_v2 seeds 0-2
# (results/flex_train_v2/; validation, addendum 3), 10-12 ours_v3 seeds 0-2 (validation); exploratory, seed 0: 13
# ours_v2_noflux, 14 ours_v3_pre, 15 ours_v3_ew10 (the energy-weight screen, 20 Dec). A later reading:
# phaseb_read.py read --tag <name>. On CPU it takes about 30 min a seed (20 Dec: --partition=xeon24el9_512, no GPU).
# A part already written is skipped, so a task sent again continues.
#   sbatch --reservation=<name> --array=3 run_phaseb_predict.sh          # the rigid recipe alone (no training needed)
#   sbatch --reservation=<name> --array=0-2 run_phaseb_predict.sh        # ours, once trained (4-6: ours_alpha)

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_ENV:-ec}"
export PYTHONNOUSERSITE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
TASKS=(ours:0 ours:1 ours:2 rigid:0 ours_alpha:0 ours_alpha:1 ours_alpha:2 ours_v2:0 ours_v2:1 ours_v2:2 ours_v3:0 ours_v3:1 ours_v3:2
       ours_v2_noflux:0 ours_v3_pre:0 ours_v3_ew10:0)
T=${TASKS[${SLURM_ARRAY_TASK_ID:-0}]:?task 0-$((${#TASKS[@]} - 1))}
ARM=${T%%:*}; SEED=${T##*:}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Arm: $ARM  Seed: $SEED"
nvidia-smi -L || true
python -u scripts/phaseb_read.py predict --arm "$ARM" --seed "$SEED"
STATUS=$?
echo "== done: $(date), exit $STATUS"
exit $STATUS
