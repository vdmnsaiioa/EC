#!/bin/bash
#SBATCH --job-name=e4_a3_train
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=sm3090el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=18G
#SBATCH --time=48:00:00
#SBATCH --array=0-11
#SBATCH --output=logs/e4_a3_train_%A_%a.out
#SBATCH --error=logs_error/e4_a3_train_%A_%a.err
# --mem=18G (16 Dec, the GPU week): ten tasks fill the GPU node's 186.5 GB.

# Phase A, A3: the four harness arms' training (scripts/e4_a3_train.py, configs/e4_a3.yaml), one arm and seed a task:
#   task = 3 * arm + seed, arms 0 ours, 1 ours_calibrated, 2 dagger, 3 learned_q; seeds 0-2 (A2a section 1)
# Seeds 3 and 4 (the top-up) for one arm: A3_SEEDS="3 4" sbatch --array=<3 * arm>-<3 * arm + 1> ...
# On the s004 reservation (10 RTX 3090s to 26 Dec):  sbatch --reservation=<its name> run_a3_train.sh
#
# PROBE=1 first (exploratory, allowed before the registration): one task an arm, a few timed steps, the peak memory and
# a run's projected hours into results/e4_a3_train/probe_<arm>.json; set --time and the cell batch and chunk from it.
#   PROBE=1 sbatch --reservation=<name> --array=0-3 --time=03:00:00 run_a3_train.sh
# Training refuses until notes/e4-a2-registration.md is committed as Registered (scripts/e4_a3_train.py train).
# A task whose results/e4_a3_train/<arm>_seed<s>.json exists exits at once, so the array can be sent again.

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_ENV:-ec}"
export PYTHONNOUSERSITE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
ARMS=(ours ours_calibrated dagger learned_q)
T=${SLURM_ARRAY_TASK_ID:-0}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Task: $T  Probe: ${PROBE:-0}"
nvidia-smi -L || true
if [ -n "${PROBE:-}" ]; then
    ARM=${ARMS[$T]:?PROBE: one task an arm, 0-3}
    python -u scripts/e4_a3_train.py probe --arm "$ARM" --adam "${PROBE_ADAM:-20}" --lbfgs "${PROBE_LBFGS:-4}"
    exit $?
fi
read -r -a SEEDS <<< "${A3_SEEDS:-0 1 2}"
ARM=${ARMS[$((T / 3))]:?task 0-11}
SEED=${SEEDS[$((T % 3))]:?no seed for task $T}
python -u scripts/e4_a3_train.py train --arm "$ARM" --seed "$SEED"
STATUS=$?
echo "== done: $(date), exit $STATUS"
exit $STATUS
