#!/bin/bash
#SBATCH --job-name=e4_a3_born
#SBATCH --partition=xeon24el9_512,xeon24el9_week,xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=10G
#SBATCH --time=01:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/e4_a3_born_%A_%a.out
#SBATCH --error=logs_error/e4_a3_born_%A_%a.err

# Phase A, A3, exploratory (15 Dec 2026, after T5 was read): our four arms' forces at zero field and at 0.03 V/A along
# x, y and z on A1's 20 WP5 cells (train and valid frames, no test structure), for the comparison with VASP's Born
# charges (scripts/e4_a3_born.py; then `python scripts/e4_a3_born.py compare` on the login node).
#   tasks 0-3: ours, ours_calibrated, dagger, learned_q, seed 0 (A3_SEED to change)
# Sizes: T5's field part took 31 s a cell for two evaluations on 8 cores, 6 GB peak (11486599_3); this is four.

set -uo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
cd ~/EC
conda activate ec
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export JAX_PLATFORMS=cpu
ARMS=(ours ours_calibrated dagger learned_q)
TASK=${SLURM_ARRAY_TASK_ID:-0}
echo "e4_a3_born task $TASK (${ARMS[$TASK]}) on $(hostname), $(date)"
python -u scripts/e4_a3_born.py predict --arm "${ARMS[$TASK]}" --seed "${A3_SEED:-0}"
