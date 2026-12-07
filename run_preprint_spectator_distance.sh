#!/bin/bash
#SBATCH --job-name=preprint_spec_dist
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_512
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:40:00
#SBATCH --output=logs/preprint_spec_dist_%j.out
#SBATCH --error=logs_error/preprint_spec_dist_%j.err

# The label-free preprint, spectator test, EXPLORATORY (7 Dec 2026, after the registered run): MACE-POLAR-1 S, M, L,
# test A's shifts from 25 A to 1e6 A, because the registered plateau check (1e3 vs 1e4 A) failed in all three.
# 3 x (9 + 2 reactions x 6 spectators x 10 distances x 3 frames) = about 1100 single points of at most 12 atoms; the
# registered job ran S and M (test A with Prop. 1 at two distances, B1 up to 196 atoms) within 8G (job 11414628).
# Job 11414944 (8G): 14 min (S 271 s, M 240 s, L 320 s), MaxRSS 8.39 GB, at the limit: hence 12G for a rerun.
#
#   sbatch run_preprint_spectator_distance.sh   (xeon24el9_512: started at once on 7 Dec; xeon24el9 predicted the next day)

set -uo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
cd ~/EC
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)"
MP=~/anaconda3/envs/mace-polar/bin/python
$MP -u baselines/mace/preprint_spectator_distance.py run || exit 1
$MP -u baselines/mace/preprint_spectator_distance.py read
echo "Completed at $(date)"
