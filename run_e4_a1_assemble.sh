#!/bin/bash
#SBATCH --job-name=e4_a1_assemble
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=logs/e4_a1_assemble_%j.out
#SBATCH --error=logs_error/e4_a1_assemble_%j.err

# Phase A, A1, WP7 (notes/e4-a1-runbook.md section 4): the assembled training files, `scripts/e4_a1.py assemble`
# (run_wp7): WP2's checks first; then e4_job19.py's assemble --tag a1 (data/e4/a1_clusters.npz, a1_probes.npz,
# a1_{train,valid}.extxyz; it completes results/e4_a1/pins.json only if its fit is the pins-only record's), WP3's D3
# added to the clusters and probes, results/e4_a1/a1_cells_n64.npz, and the check (verify_wp7) into
# results/e4_a1/wp7.json. NumPy, seconds to minutes: a test-partition job, not the login node. Each step runs once;
# sending it again finishes what is left.
#   sbatch run_e4_a1_assemble.sh

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate ec
export PYTHONNOUSERSITE=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)"
python -u scripts/e4_a1.py assemble
echo "== exit $?, $(date)"
