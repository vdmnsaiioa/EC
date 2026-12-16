#!/bin/bash
#SBATCH --job-name=speed_bench
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=sm3090el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=18G
#SBATCH --time=12:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/speed_bench_%A_%a.out
#SBATCH --error=logs_error/speed_bench_%A_%a.err
# --mem=18G (16 Dec, the GPU week): ten tasks fill the GPU node's 186.5 GB.

# Exploratory (the GPU week of 13 Dec; scripts/speed_bench.py): can the model run at Phase C's size?  One task a model,
# each on one GPU, up the sizes 64, 128, 256, 512, 1024, 2048, 4096 molecules (A1's first training cell replicated),
# stopping at the first size that fails (out of memory, an error, or over an hour), then a 256-molecule slab:
#   0 ours (A3's headline form; job 20's parameters if results/e4_job20/... is there, else the response switched on)
#   1 dagger (the same long-range sums, no response)       2 e0 (E_0 alone: the local floor)
#   3 MACE and MACE-LES (job 19's trained models, the mace env)    4 ours in single precision (exploratory)
#   sbatch --reservation=<s004's name> run_speed_bench.sh
# Then on the login node:  python scripts/speed_bench.py report   (results/speed_bench/: the table and the projection)

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
export PYTHONNOUSERSITE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
T=${SLURM_ARRAY_TASK_ID:-0}
REPS=(1,1,1 2,1,1 2,2,1 2,2,2 4,2,2 4,4,2 4,4,4)
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Task: $T"
nvidia-smi -L || true

sweep() {   # sweep <label> <command prefix ...>: each size in its own process (a clean peak memory), stop at a failure
    local label=$1; shift
    for R in "${REPS[@]}"; do
        echo "== $label $R: $(date +%T)"
        timeout 3600 "$@" --rep "$R" || { echo "== $label stops at $R (exit $?)"; break; }
    done
}

case "$T" in
    0) conda activate "${A3_ENV:-ec}"
       sweep ours python -u scripts/speed_bench.py run --arm ours
       timeout 3600 python -u scripts/speed_bench.py run --arm ours --rep 2,2,1 --slab 15 ;;
    1) conda activate "${A3_ENV:-ec}"
       sweep dagger python -u scripts/speed_bench.py run --arm dagger
       timeout 3600 python -u scripts/speed_bench.py run --arm dagger --rep 2,2,1 --slab 15 ;;
    2) conda activate "${A3_ENV:-ec}"
       sweep e0 python -u scripts/speed_bench.py run --arm e0 ;;
    3) conda activate "${A3_MACE_ENV:-mace-polar}"
       for NAME in mace maceles; do
           M=results/e4_job19_mace/${NAME}_job19_s0/${NAME}_job19_s0_stagetwo.model
           [ -f "$M" ] || M=results/e4_job19_mace/${NAME}_job19_s0/${NAME}_job19_s0.model
           [ -f "$M" ] || { echo "no model for $NAME under results/e4_job19_mace"; continue; }
           sweep "$NAME" python -u scripts/speed_bench.py mace --model "$M" --name "$NAME"
       done ;;
    4) conda activate "${A3_ENV:-ec}"
       sweep ours_x32 python -u scripts/speed_bench.py run --arm ours --x32 --no_count ;;
esac
echo "== done: $(date)"
