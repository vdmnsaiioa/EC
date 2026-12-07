#!/bin/bash
#SBATCH --job-name=preprint_condensed
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_512
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH --output=logs/preprint_condensed_%j.out
#SBATCH --error=logs_error/preprint_condensed_%j.err

# The label-free preprint: the condensed phase (C) and structure and vibrations at a distance (V).  Registered before
# this run in preprint/condensed_prereg.md (7 Dec 2026).  CPU only, forward passes: one model (or AIMNet2-NSE's four
# members) per job, so that the models run side by side; each writes its JSON after every step (C's small cells, V,
# then the (3,3,3) cells), so a job that runs out of memory or time keeps what it finished.
#   STAGE=run (default): BACKEND=mace MODELS=polar-1-s | ... ; BACKEND=aimnet (members 0-3)
#   STAGE=read: the read (NumPy), after the runs
# Sized from the probe jobs on seed 3 (not registered): AIMNet2-NSE 0, 1728 molecules in 27 s and 2.9 GB (11415176);
# MACE-POLAR-1 L, 512 molecules in 166 s and 95 GB, 1728 out of memory at 200 GB (11415175).  So MACE-POLAR-1 stops at
# (2,2,2) (--no_big; the registration, Sec. 0) and asks for 120G; AIMNet2-NSE runs (3,3,3) in 8G.
#
#   sbatch --export=ALL,BACKEND=mace,MODELS=polar-1-s run_preprint_condensed.sh
#   sbatch --export=ALL,BACKEND=aimnet run_preprint_condensed.sh
#   sbatch --dependency=afterany:<ids> -p xeon24el9_test --time=00:10:00 --mem=4G --cpus-per-task=1 \
#          --export=ALL,STAGE=read run_preprint_condensed.sh
# L's V after 11415202 ran out of time (7 Dec; V reached the JSON only at its end, since fixed), one molecule a job:
#   sbatch --mem=32G --time=02:00:00 --export=ALL,BACKEND=mace,MODELS=polar-1-l,EXTRA="--tests V --mols HF \
#          --out results/preprint/condensed/l_split/HF" run_preprint_condensed.sh

set -uo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
cd ~/EC
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)"
MP=~/anaconda3/envs/mace-polar/bin/python
AN=~/anaconda3/envs/aimnet/bin/python
case "${STAGE:-run}" in
  run)
    if [ "${BACKEND:-mace}" = mace ]; then
      $MP -u baselines/mace/preprint_condensed.py run --backend mace --models "${MODELS:-polar-1-s}" --no_big ${EXTRA:-} || exit 1
    else
      $AN -s -u baselines/mace/preprint_condensed.py run --backend aimnet --models "${MODELS:-aimnet2-nse_0,aimnet2-nse_1,aimnet2-nse_2,aimnet2-nse_3}" || exit 1
    fi ;;
  read)
    $MP -u baselines/mace/preprint_condensed.py read ;;
esac
echo "Completed at $(date)"
