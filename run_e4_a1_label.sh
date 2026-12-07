#!/bin/bash
#SBATCH --job-name=e4_a1_label
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_512
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/e4_a1_label_%j.out
#SBATCH --error=logs_error/e4_a1_label_%j.err

# Phase A, A1, WP1 (notes/e4-a1-runbook.md section 4): one of job 19's training-side cluster sets with job 19's
# labeller at section 2's PySCF settings (revPBE0, def2-QZVPPD, density fitted with def2-universal-jkfit, grid 4,
# conv_tol 1e-9), into results/e4_a1/labels/<set>/.  One set a job, in the order match, calibration, train:
#   SET=match sbatch run_e4_a1_label.sh          # about 13 h (12 threads, scaled from A0)
#   SET=calibration sbatch run_e4_a1_label.sh    # about 5 h
#   SET=train sbatch run_e4_a1_label.sh          # about 11 h
# The labeller resumes chunk by chunk: a stopped job is sent again unchanged.  Never a test set (section 5).

set -uo pipefail
SET=${SET:?SET=match, calibration or train}
case "$SET" in
    match|calibration|train) ;;
    *) echo "SET=$SET: A1 labels match, calibration or train only (runbook section 5)"; exit 1 ;;
esac
cd "$SLURM_SUBMIT_DIR"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate qm
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-12}
export PYSCF_TMPDIR=${TMPDIR:-/tmp}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Set: $SET  Threads: $OMP_NUM_THREADS"
python -c "import pyscf; print('PySCF', pyscf.__version__)" || { echo "no PySCF in this env"; exit 1; }
python -u scripts/e4_job19.py label --set "$SET" --xc "0.25*HF + 0.75*GGA_X_PBE_R, GGA_C_PBE" \
    --basis def2-qzvppd --grid 4 --conv_tol 1e-9 --max_memory 56000 --out_dir results/e4_a1/labels
STATUS=$?
echo "== done: $(date), exit $STATUS"
exit $STATUS
