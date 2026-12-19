#!/bin/bash
#SBATCH --job-name=flex_train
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
#SBATCH --output=logs/flex_train_%A_%a.out
#SBATCH --error=logs_error/flex_train_%A_%a.err

# Phase B, our flexible model (18 Dec 2026; scripts/flex_train.py, configs/flex_train.yaml, notes/phase-b-flex.md
# section 8): the recipe that passed T5' made flexible, warm-started from its seed 0, E_0 trained on the flexible
# clusters and cells (every atomic force, the read-out held), seed = the array task; then its validation score.
# Double precision (training): about the rigid recipe's cost a step, 10,000 Adam steps; the 48 h clock is ample.
#   python scripts/flex_train.py data                       # first, login node: the counts and the labels' range
#   SMOKE=20 sbatch --reservation=<name> --array=0 --time=01:00:00 run_flex_train.sh    # 20 steps, written apart
#   sbatch --reservation=<name> run_flex_train.sh
#   python scripts/flex_train.py report                     # ours against the MACE family (run_flex_mace.sh)

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_ENV:-ec}"
export PYTHONNOUSERSITE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
SEED=${SLURM_ARRAY_TASK_ID:-0}
CFG=${FLEX_CONFIG:-configs/flex_train.yaml}      # 19 Dec: FLEX_CONFIG=configs/flex_train_alpha.yaml, the arm ours_alpha
if [ -n "${SMOKE:-}" ]; then                      # a smoke writes elsewhere: never mistaken for a run
    sed "s#^out: \(.*\)#out: \1/smoke#" "$CFG" > "${TMPDIR:-/tmp}/flex_train_smoke_$$.yaml"
    CFG=${TMPDIR:-/tmp}/flex_train_smoke_$$.yaml
fi
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Seed: $SEED  Smoke: ${SMOKE:-no}  Config: $CFG"
nvidia-smi -L || true
python -u scripts/flex_train.py --config "$CFG" train --seed "$SEED" ${SMOKE:+--smoke "$SMOKE"} || exit $?
python -u scripts/flex_train.py --config "$CFG" score --seed "$SEED"
STATUS=$?
echo "== done: $(date), exit $STATUS"
exit $STATUS
