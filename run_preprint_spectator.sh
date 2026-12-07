#!/bin/bash
#SBATCH --job-name=preprint_spectator
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/preprint_spectator_%j.out
#SBATCH --error=logs_error/preprint_spectator_%j.err

# The label-free preprint: does the spin misallocation change something that matters?  Registered before this run in
# preprint/spectator_prereg.md (7 Dec 2026).  CPU only, forward passes and a small NEB:
#   1. the reaction paths (MACE-POLAR-1 M, doublet; 7- and 6-atom NEBs), mace-polar env;
#   2. MACE-POLAR-1 S, M, L on tests A, B1, B2, with Proposition 1's prediction (about 700 small single points for L;
#      the radicals ran at 8-55 s a model and the Prop. 1 check at 35-290 s, results/preprint/radicals.json, prop1.json);
#   3. AIMNet2-NSE members 0-3 (aimnet env; 5-6 s a member on the earlier tests);
#   4. the read (NumPy).
# The test partition's 10 minutes would not hold the NEB, hence xeon24el9 for an hour at most.
# Job 11414628 (8G): the paths (38 min; R1's NEB 317 steps), S and M complete; L ran out of memory (8.39 GB) in B1,
# the radical among up to 64 waters (196 atoms), before writing.  Hence 32G, the paths kept (never rebuilt once
# written: the registered geometries), and the MACE models chosen by MACE_MODELS:
#
#   sbatch run_preprint_spectator.sh
#   sbatch --export=ALL,MACE_MODELS=polar-1-l run_preprint_spectator.sh

set -uo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
cd ~/EC
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)"
MP=~/anaconda3/envs/mace-polar/bin/python
AN=~/anaconda3/envs/aimnet/bin/python
[ -f results/preprint/spectator/paths.npz ] || $MP -u baselines/mace/preprint_spectator.py path || exit 1
$MP -u baselines/mace/preprint_spectator.py run --backend mace --models "${MACE_MODELS:-polar-1-s,polar-1-m,polar-1-l}" || exit 1
$AN -s -u baselines/mace/preprint_spectator.py run --backend aimnet || exit 1
$MP -u baselines/mace/preprint_spectator.py read
echo "Completed at $(date)"
