#!/bin/bash
#SBATCH --job-name=e4_a1_assemble
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon56el9
#SBATCH --constraint=xeon6348
#SBATCH --nodes=1
#SBATCH --ntasks=56
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=logs/e4_a1_assemble_%j.out
#SBATCH --error=logs_error/e4_a1_assemble_%j.err

# Phase A, A1, WP7 (notes/e4-a1-runbook.md section 4): the assembled training files, `scripts/e4_a1.py assemble`
# (run_wp7): WP2's checks first; then e4_job19.py's assemble --tag a1 (data/e4/a1_clusters.npz, a1_probes.npz,
# a1_{train,valid}.extxyz; it completes results/e4_a1/pins.json only if its fit is the pins-only record's), WP3's D3
# added to the clusters and probes, results/e4_a1/a1_cells_n64.npz, and the check (verify_wp7) into
# results/e4_a1/wp7.json. NumPy, seconds to minutes. Each step runs once; sending it again finishes what is left.
# The CPU is the login node's (Xeon Gold 6348, xeon56el9's nodes), with 4 threads: WP4 wrote the pins-only record
# there, and the full fit must reproduce it exactly (Vadic, 7 Dec). On xeon24el9_test's E5-2650 v4 (job 11439402,
# 9 Dec) BLAS rounds differently: the dipole and quadrupoles move by one unit in the last place (1e-16), q_H and
# gamma do not, and the check stops; on a 6348 it reproduces bit for bit (1 and 4 threads).
# xeon56el9 takes whole nodes (56 tasks); one 4-thread process runs.
#   sbatch run_e4_a1_assemble.sh

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate ec
export PYTHONNOUSERSITE=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "CPU: $(grep -m1 'model name' /proc/cpuinfo | sed 's/.*: //')"
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)"
python -u scripts/e4_a1.py assemble
echo "== exit $?, $(date)"
