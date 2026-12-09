#!/bin/bash
#SBATCH --job-name=flex_read
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/flex_read_%j.out
#SBATCH --error=logs_error/flex_read_%j.err

# Phase B, step 1: the revPBE0 read (notes/phase-b-flex.md, section 6, item 1), after run_flex_monomer.sh's full run
# (11430012, 4000 geometries). NumPy and seconds-scale fits (the MB-pol rehearsal's fit took 31 s), so a test-partition
# job, not the login node.
#   1. collect: results/flex/pyscf/geom_*.npz -> results/flex/pyscf.npz
#   2. d3 (env d3): the monomer's own D3, four variants -> results/flex/pyscf_d3.npz
#   3. fit (env ec), three targets side by side (Vadic, 9 Dec: the damping is A2's choice):
#        revpbe0          revPBE0 alone
#        revpbe0_d3zero   revPBE0 + the monomer's own two-body D3, zero damping (E1's target, section 1)
#        revpbe0_d3bj     the same with Becke-Johnson damping
#      gamma: A1's revPBE0 ESP-fitted M-site fraction (results/e4_a1/pins.json fit.gamma), not TTM's default; with gamma
#      fixed the dipole, E1 and alpha surfaces do not depend on it, only the stored charges do.
#   sbatch run_flex_read.sh

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/anaconda3/etc/profile.d/conda.sh
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
GAMMA=0.407220393773828
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  gamma: $GAMMA"

conda activate ec
python -u scripts/flex_monomer.py collect
conda activate d3
python -u scripts/flex_monomer.py d3 --data results/flex/pyscf.npz
conda activate ec
python -u scripts/flex_monomer.py fit --data results/flex/pyscf.npz --tag revpbe0 --gamma "$GAMMA"
python -u scripts/flex_monomer.py fit --data results/flex/pyscf.npz --tag revpbe0_d3zero --d3 zero --gamma "$GAMMA"
python -u scripts/flex_monomer.py fit --data results/flex/pyscf.npz --tag revpbe0_d3bj --d3 bj --gamma "$GAMMA"
echo "== done: $(date)"
