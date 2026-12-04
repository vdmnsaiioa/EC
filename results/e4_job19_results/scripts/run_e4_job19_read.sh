#!/bin/bash
#SBATCH --job-name=e4_job19_read
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=<your address>
#SBATCH --partition=xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --array=0
#SBATCH --output=logs/e4_job19_read_%A_%a.out
#SBATCH --error=logs_error/e4_job19_read_%A_%a.err

# E4, job 19 (notes/e4-job19-preregistration.md): every model on the test structures, on CPUs (forward passes and
# field derivatives only: no training, no GPU needed).  Model outputs only; scripts/e4_job19.py read compares them with
# the reference afterwards (NumPy, on the login node).  Each task skips what it has written already and what is not
# trained yet, so it can be submitted again as more models finish.
#   0  MACE-POLAR-1 S, M and L as released: job 17's pairs, the test clusters, the response set
#      (baselines/mace/job19_read.py; ~10-30 min each), and T0 (job19_read.py --t0: the pairs at 1000 A, the monomer
#      in 8 orientations; minutes)
#   1  ours and ours calibrated (results/e4_job19, results/e4_job19c, M_16C2pm_us_d20): job 17's pairs with the
#      reference's pins (scripts/e4_job17.py harness), the response set (scripts/e4_job17p.py harness), T0
#      (scripts/e4_job19.py t0) and the test clusters by term (scripts/e4_job19.py decompose)
#   2  the dagger, learned charges, E_0 alone: the same
#   3  the MACE family trained here (results/e4_job19_mace/*/<name>_stagetwo.model): job19_read.py and its --t0
# v0.0.50, 4 Dec: T0 and the decomposition added.  Tasks already run add only them when submitted again.
#
# Needs python scripts/e4_job19.py assemble-test run first (data/e4/job17_wb97mv.npz, job19_test_truth.npz,
# job19_response.npz) and the envs ec and mace-polar.
#
#   mkdir -p results/e4_job19_mace/read results/e4_job19_mace/t0 results/e4_job19_harness logs logs_error
#   sbatch --array=0 run_e4_job19_read.sbatch          # now: MACE-POLAR-1 as released
#   sbatch --array=1-2 run_e4_job19_read.sbatch        # when run_e4_job19_train.sbatch is done
#   sbatch --array=3 run_e4_job19_read.sbatch          # when run_e4_job19_mace.sbatch is done
#
# Then, on the login node:
#   python scripts/e4_job19.py read
# and send me its output.

set -uo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
cd ~/EC
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-24}
export JAX_PLATFORMS=cpu
TASK=${SLURM_ARRAY_TASK_ID:-0}
FAILED=0
step() {      # label, command...: run it, log its time; a failure is logged and the task goes on
    local label=$1 t0
    shift
    t0=$(date +%s)
    echo "== $label: $(date)"
    if ! "$@"; then
        echo "== $label: FAILED"; FAILED=1; return 1
    fi
    echo "== $label: run time $(( $(date +%s) - t0 )) s"
}
mace_read() { # a model file or a foundation name
    local tag
    tag=$(basename "$1" .model)
    if [ -f "results/e4_job19_mace/read/$tag.npz" ]; then echo "== $tag: read already"
    else step "$tag" python -u baselines/mace/job19_read.py "$1" --device cpu; fi
    if [ -f "results/e4_job19_mace/t0/$tag.npz" ]; then echo "== $tag: T0 read already"
    else step "$tag: T0" python -u baselines/mace/job19_read.py "$1" --device cpu --t0; fi
}
ours_read() { # a run's stem: results/<dir>/<rung>_seed<s>
    local R=$1 TAG
    if [ ! -f "$R.params.pkl" ]; then echo "== $R: not trained yet, skipped"; return 0; fi
    TAG="$(basename "$(dirname "$R")")__$(basename "$R" | sed 's/_seed/__seed/')"
    [ -f "results/e4_job19_harness/$TAG.json" ] || \
        step "$R: pairs" python -u scripts/e4_job17.py harness --run "$R" --pins data/e4/job19_clusters.npz \
            --truth data/e4/job17_wb97mv.npz --slabs none --out_dir results/e4_job19_harness --chunk 8
    [ -f "results/e4_job19_harness/response__$TAG.json" ] || \
        step "$R: response" python -u scripts/e4_job17p.py harness --run "$R" --clusters data/e4/job19_clusters.npz \
            --resp data/e4/job19_response.npz --out_dir results/e4_job19_harness
    [ -f "results/e4_job19_harness/t0__$TAG.json" ] || step "$R: T0" python -u scripts/e4_job19.py t0 --run "$R"
    [ -f "results/e4_job19_harness/decomp__$TAG.json" ] || \
        step "$R: by term" python -u scripts/e4_job19.py decompose --run "$R"
}

echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Task $TASK"
mkdir -p results/e4_job19_mace/read results/e4_job19_mace/t0 results/e4_job19_harness
for f in data/e4/job17_wb97mv.npz data/e4/job19_test_truth.npz data/e4/job19_response.npz; do
    [ -f "$f" ] || { echo "no $f: run python scripts/e4_job19.py assemble-test first"; exit 1; }
done
case "$TASK" in
    0) conda activate mace-polar; export PYTHONNOUSERSITE=1
       for M in polar-1-m polar-1-s polar-1-l; do mace_read $M; done ;;
    1) conda activate ec
       for D in results/e4_job19 results/e4_job19c; do
           for S in 0 1; do ours_read $D/M_16C2pm_us_d20_seed$S; done
       done ;;
    2) conda activate ec
       for RUNG in M_16pm_us_d20 M_1w100 M_inf; do
           for S in 0 1; do ours_read results/e4_job19/${RUNG}_seed$S; done
       done ;;
    3) conda activate mace-polar; export PYTHONNOUSERSITE=1
       for M in results/e4_job19_mace/*/*_stagetwo.model; do
           [ -f "$M" ] && mace_read "$M"
       done ;;
    *) echo "unknown task $TASK"; exit 1 ;;
esac
echo "Completed at $(date)"
exit $FAILED
