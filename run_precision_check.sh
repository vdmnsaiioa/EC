#!/bin/bash
#SBATCH --job-name=precision_check
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=sm3090el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=18G
#SBATCH --time=01:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/precision_check_%A_%a.out
#SBATCH --error=logs_error/precision_check_%A_%a.err

# Exploratory (16 Dec 2026; scripts/precision_check.py, notes/e4-a3-gpu-week2.md section 1): single against double
# precision on a 3090, for the MD campaign's three harness models (configs/e4_a3_md.yaml), on 4 of A1's validation
# cells: the forces' agreement and each precision's time a force call. Minutes a task.
#   sbatch --reservation=<name> run_precision_check.sh
# A model that is not "fit for MD" gets x32: false in configs/e4_a3_md.yaml (double precision: slower, not wrong).

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_ENV:-ec}"
export PYTHONNOUSERSITE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
T=${SLURM_ARRAY_TASK_ID:-0}
RUNS=("adam30kew1w3 ours_born" "adam30kew1 ours_calibrated" "adam30kew1 dagger")
read -r VARIANT ARM <<< "${RUNS[$T]}"
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  $VARIANT $ARM seed 0"
nvidia-smi -L || true
python -u scripts/precision_check.py --variant "$VARIANT" --arm "$ARM" --seed 0
