#!/bin/bash
#SBATCH --job-name=e4_job20_read
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=<your address>
#SBATCH --partition=sm3090el9_devel
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/e4_job20_read_%j.out
#SBATCH --error=logs_error/e4_job20_read_%j.err

# E4, job 20 (notes/e4-job20-preregistration.md, v0.0.51): the RS arms' model outputs on job 19's test files, CPU only
# (forward passes and field derivatives, nothing trained).  For every trained run of results/e4_job20 and
# results/e4_job20c: job 17's pairs (scripts/e4_job17.py harness), the response set (scripts/e4_job17p.py harness), T0
# and the test clusters by term (scripts/e4_job19.py t0, decompose); beside, the training clusters by term for both
# seeds 0 (scripts/e4_job19.py diagnose).  Everything into results/e4_job19_harness, beside job 19's (the tags carry the
# run's directory).  Job 19's took 2-4 min a run on 24 cores; a step whose output exists is skipped.
#
#   sbatch run_e4_job20_read.sbatch          # after run_e4_job20_train.sbatch
#   python scripts/e4_job20.py read          # afterwards, on the login node (NumPy); send me its output

set -uo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
conda activate ec
cd ~/EC
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export XLA_FLAGS=--xla_gpu_autotune_level=0   # GPU copy for devel (the steps set it too)
FAILED=0
step() {      # label, command...: run it, log its time; a failure is logged and the job goes on
    local label=$1 t0
    shift
    t0=$(date +%s)
    echo "== $label: $(date)"
    if ! "$@"; then
        echo "== $label: FAILED"; FAILED=1; return 1
    fi
    echo "== $label: run time $(( $(date +%s) - t0 )) s"
}
HD=results/e4_job19_harness
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)"
for f in data/e4/job17_wb97mv.npz data/e4/job19_test_truth.npz data/e4/job19_response.npz; do
    [ -f "$f" ] || { echo "no $f (job 19's assemble-test)"; exit 1; }
done
mkdir -p "$HD"
for D in results/e4_job20 results/e4_job20c; do
    for S in 0 1; do
        R=$D/M_16C2pm_us_d20_rs_seed$S
        if [ ! -f "$R.params.pkl" ]; then echo "== $R: not trained yet, skipped"; continue; fi
        TAG="$(basename "$D")__M_16C2pm_us_d20_rs__seed$S"
        [ -f "$HD/$TAG.json" ] || step "$R: pairs" python -u scripts/e4_job17.py harness --run "$R" \
            --pins data/e4/job19_clusters.npz --truth data/e4/job17_wb97mv.npz --slabs none --out_dir "$HD" --chunk 8
        [ -f "$HD/response__$TAG.json" ] || step "$R: response" python -u scripts/e4_job17p.py harness --run "$R" \
            --clusters data/e4/job19_clusters.npz --resp data/e4/job19_response.npz --out_dir "$HD"
        [ -f "$HD/t0__$TAG.json" ] || step "$R: T0" python -u scripts/e4_job19.py t0 --run "$R"
        [ -f "$HD/decomp__$TAG.json" ] || step "$R: by term" python -u scripts/e4_job19.py decompose --run "$R"
        if [ "$S" = 0 ] && [ ! -f "$HD/diag__$TAG.json" ]; then
            step "$R: training clusters by term (beside)" python -u scripts/e4_job19.py diagnose --run "$R"
        fi
    done
done
echo "Completed at $(date)"
exit $FAILED
