#!/bin/bash
#SBATCH --job-name=preprint_les_sweep
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --array=0-5
#SBATCH --output=logs/preprint_les_sweep_%A_%a.out
#SBATCH --error=logs_error/preprint_les_sweep_%A_%a.err

# The label-free preprint, Proposition 2 (exploratory, not registered): job 17Q's separability sweep on job 19's six
# MACE-LES models (with and without the dipole loss, seeds 0-2, trained on wB97M-V), out to 10^4 A, so the tail's slope
# can be read (1/R if the latent charges on a neutral cluster do not sum to zero, R^-3 or faster otherwise) together
# with each cluster's net latent charge.  Forward passes only, CPU: one model per array task (job 17Q took minutes for
# all its models on one GPU).
#
#   sbatch run_preprint_les_sweep.sh

set -uo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
conda activate mace-polar
export PYTHONNOUSERSITE=1
cd ~/EC
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
MODELS=(maceles_job19_s0 maceles_job19_s1 maceles_job19_s2 lesdip_job19_s0 lesdip_job19_s1 lesdip_job19_s2)
M=${MODELS[${SLURM_ARRAY_TASK_ID:-0}]}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Model: $M"
python -u baselines/mace/separability.py results/e4_job19_mace/$M/${M}_stagetwo.model --device cpu \
    --extra_gaps 50,100,200,500,1000,3000,10000 --out_dir results/preprint/les_sweep
