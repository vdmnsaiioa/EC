#!/bin/bash
#SBATCH --job-name=flex_speed
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=sm3090el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=18G
#SBATCH --time=04:00:00
#SBATCH --output=logs/flex_speed_%j.out
#SBATCH --error=logs_error/flex_speed_%j.err

# Exploratory (20 Dec, Phase C's question; scripts/speed_bench.py flex): can the frozen flexible model run the slabs
# Phase C's SFG needs?  One GPU, one job:
#   1. double precision at 256 and 512 molecules (slabs, 30 A of vacuum): the reference forces and double's speed;
#   2. single precision, slabs of 256, 512, 1024, 2048 and 4096 molecules (the flexible cell replicated 2x2x1 ... 4x4x4),
#      stopping at the first size that fails (out of memory, an error, or over 45 minutes).
# The report compares single precision's forces with double's (the MD's precision rule) and projects to 10^4 atoms at
# 0.5 fs a step.  FLEX_ARM: ours_v3 (default) once its seed 0 is trained, ours_v3_pre before (the same response;
# E_0 is v2's, the same network and cost).
#   FLEX_ARM=ours_v3_pre sbatch --reservation=<name> run_flex_speed.sh
# Then, on the login node:  python scripts/speed_bench.py report    (results/speed_bench/)

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_ENV:-ec}"
export PYTHONNOUSERSITE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
ARM=${FLEX_ARM:-ours_v3}
GAP=${FLEX_GAP:-30}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Arm: $ARM  Gap: $GAP A"
nvidia-smi -L || true
for R in 2,2,1 2,2,2; do
    echo "== double $R: $(date +%T)"
    timeout 2700 python -u scripts/speed_bench.py flex --arm "$ARM" --rep "$R" --slab "$GAP" \
        || echo "== double $R failed (exit $?)"
done
for R in 2,2,1 2,2,2 2,2,4 4,4,2 4,4,4; do
    echo "== single $R: $(date +%T)"
    timeout 2700 python -u scripts/speed_bench.py flex --arm "$ARM" --rep "$R" --slab "$GAP" --x32 \
        || { echo "== single stops at $R (exit $?)"; break; }
done
python scripts/speed_bench.py report
echo "== done: $(date)"
