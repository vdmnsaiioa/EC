#!/bin/bash
#SBATCH --job-name=preprint_ours_sweep
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=logs/preprint_ours_sweep_%j.out
#SBATCH --error=logs_error/preprint_ours_sweep_%j.err

# The label-free preprint, Fig. 1(c): our model (job 20's rs arm, both seeds) on job 17's cluster pairs at the gaps
# between 30 and 1000 A, so the curve has no hole there.  Exploratory, a figure's points, not a test: the registered
# reading is T0 at 1000 A (K19.0a / K20.0), already read.  Forward passes only, CPU.
# Each point is scripts/e4_job19.py t0 with --gap (it also repeats the 8-orientation rotation, which costs little).
# Sized from job 20's read job 11403060 (T0 51 s a run on 4 cores; it requested 16G, sacct saw 2.3 GB): 4G ran out
# of memory (job 11406189, JAX's compile peak is missed by sacct), so 12G.
# 2 seeds x 9 gaps = 18 runs, about 17 min.
#
#   sbatch run_preprint_ours_sweep.sh
#   Or one seed a job, to fit xeon24el9_test's 10-min limit (9 runs, about 8 min; a gap already written is skipped, so a
#   job cut off by the limit is finished by resubmitting it):
#   SEEDS=0 sbatch -p xeon24el9_test --time=00:10:00 run_preprint_ours_sweep.sh
#   SEEDS=1 sbatch -p xeon24el9_test --time=00:10:00 run_preprint_ours_sweep.sh
#   ~/anaconda3/envs/mace-polar/bin/python preprint/make_figures.py      # afterwards, on the login node

set -uo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
conda activate ec
cd ~/EC
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export JAX_PLATFORMS=cpu
OUT=results/preprint/ours_sweep
FAILED=0
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)"
for S in ${SEEDS:-0 1}; do
    R=results/e4_job20/M_16C2pm_us_d20_rs_seed$S
    [ -f "$R.params.pkl" ] || { echo "no $R.params.pkl"; exit 1; }
    for G in 40 50 70 100 150 200 300 500 700; do
        D=$OUT/gap_$G
        F=$D/t0__e4_job20__M_16C2pm_us_d20_rs__seed$S.json
        if [ -f "$F" ]; then echo "== seed $S, $G A: exists, skipped"; continue; fi
        t0=$(date +%s)
        if python -u scripts/e4_job19.py t0 --run "$R" --gap "$G" --out_dir "$D"; then
            echo "== seed $S, $G A: $(( $(date +%s) - t0 )) s"
        else
            echo "== seed $S, $G A: FAILED"; FAILED=1
        fi
    done
done
echo "Completed at $(date)"
exit $FAILED
