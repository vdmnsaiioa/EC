#!/bin/bash
#SBATCH --job-name=preprint_mf_sep
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_512
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --output=logs/preprint_mf_sep_%j.out
#SBATCH --error=logs_error/preprint_mf_sep_%j.err

# The label-free preprint: MACE-Field on Table 2's separability and rotation tests (exploratory, 7 Dec 2026).
# CPU only, forward passes on open structures (up to 96 atoms). The smoke test (one pair, one cluster pair, H2O in
# 8 orientations; model load included) took 18 s on 2 threads on the login node; the full set is about 1500 single
# points per model and head, three of them, so roughly 10 minutes; 40 minutes at most. 8 GB: the registered LO-TO run
# (up to 256 atoms, periodic) fitted in 16 GB.
#   MACE-Field: mace-field-torch 1.1.0 in the mace-field env, checkpoints in ~/models/mace-field.
#
#   sbatch run_preprint_macefield_sep.sh

set -uo pipefail
cd ~/EC
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)"
git status --porcelain preprint/ run_preprint_macefield_sep.sh
~/anaconda3/envs/mace-field/bin/python -s -W ignore -u preprint/macefield_separability.py || exit 1
echo "Completed at $(date)"
