#!/bin/bash
#SBATCH --job-name=preprint_more_models
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_512
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=logs/preprint_more_models_%j.out
#SBATCH --error=logs_error/preprint_more_models_%j.err

# The label-free preprint: SpookyNet and MACE-Field, registered in preprint/more_models_prereg.md (7 Dec 2026).
# CPU only, forward passes. Smoke tests on the login node: SpookyNet's CH4-NH3 and CH3 + F in under a second;
# MACE-Field's KCl to N = 8 in 10 s (4 threads). The full sets are ~1000 SpookyNet single points (up to 96 atoms) and
# ~400 MACE-Field ones (up to 256 atoms in float64), so about 10 minutes; 40 minutes at most. xeon24el9_512 was
# predicted to start at once on 7 Dec, xeon24el9 after 31 h.
#   SpookyNet: github.com/OUnke/SpookyNet at d57b1fc in ~/src/SpookyNet, run in ~/envs/spookynet (the mace-polar env
#              plus scikit-learn 1.7.2);
#   MACE-Field: mace-field-torch 1.1.0 in the mace-field env, checkpoints in ~/models/mace-field.
#
#   sbatch run_preprint_more_models.sh

set -uo pipefail
cd ~/EC
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)"
git status --porcelain preprint/ run_preprint_more_models.sh
PYTHONPATH=~/src/SpookyNet ~/envs/spookynet/bin/python -s -W ignore -u preprint/spookynet_tests.py || exit 1
~/anaconda3/envs/mace-field/bin/python -s -W ignore -u preprint/macefield_tests.py || exit 1
echo "Completed at $(date)"
