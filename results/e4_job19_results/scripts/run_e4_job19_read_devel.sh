#!/bin/bash
#SBATCH --job-name=e4_job19_read_g
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=<your address>
#SBATCH --partition=sm3090el9_devel
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=logs/e4_job19_read_g_%j.out
#SBATCH --error=logs_error/e4_job19_read_g_%j.err

# E4, job 19: run_e4_job19_read.sh's task 3 (the MACE family trained here: results/e4_job19_mace/*/*_stagetwo.model) on
# a devel 3090 instead of 24 CPU cores, moved on 4 Dec because the CPU partitions (xeon24el9, its test partition) were
# booked until 6 Dec / the evening.  The same commands (baselines/mace/job19_read.py, then its --t0), with
# --device cuda; job19_read.py builds the calculator in float64 either way.  The same outputs
# (results/e4_job19_mace/read/, t0/) and skips: a model read already is not read again, so a job stopped at its limit
# can be submitted again and continues.
#
# Sizing: no GPU timing of job19_read.py yet.  On 24 CPU cores MACE-POLAR-1 took 2.3-13.8 min a model (+ 0.3-2 min T0);
# the trained models are 9-16 MB (polar-1-m_ft 135 MB).  1 GPU, 4 cores and 16 GB as the MACE trainings here.
#
#   sbatch run_e4_job19_read_devel.sh
#   (when done) grep -h "run time\|FAILED\|already\|Completed" logs/e4_job19_read_g_<job ID>.out

set -uo pipefail
source ~/anaconda3/etc/profile.d/conda.sh
cd ~/EC
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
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
mace_read() { # a model file (as run_e4_job19_read.sh, on the GPU)
    local tag
    tag=$(basename "$1" .model)
    if [ -f "results/e4_job19_mace/read/$tag.npz" ]; then echo "== $tag: read already"
    else step "$tag" python -u baselines/mace/job19_read.py "$1" --device cuda; fi
    if [ -f "results/e4_job19_mace/t0/$tag.npz" ]; then echo "== $tag: T0 read already"
    else step "$tag: T0" python -u baselines/mace/job19_read.py "$1" --device cuda --t0; fi
}

echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
mkdir -p results/e4_job19_mace/read results/e4_job19_mace/t0
for f in data/e4/job17_wb97mv.npz data/e4/job19_test_truth.npz data/e4/job19_response.npz; do
    [ -f "$f" ] || { echo "no $f: run python scripts/e4_job19.py assemble-test first"; exit 1; }
done
conda activate mace-polar; export PYTHONNOUSERSITE=1
# the small models first, polar-1-m_ft (the largest) last
for M in $(ls results/e4_job19_mace/*/*_stagetwo.model | grep -v polar-1-m_ft) \
         results/e4_job19_mace/polar-1-m_ft_job19_s?/*_stagetwo.model; do
    [ -f "$M" ] && mace_read "$M"
done
echo "Completed at $(date)"
exit $FAILED
