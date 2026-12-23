#!/bin/bash
#SBATCH --job-name=bias_anchors
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/bias_anchors_%j.out
#SBATCH --error=logs_error/bias_anchors_%j.err

# The bias theory without a network (notes/bias-theory-audit.md, A11; scripts/bias_anchors.py), on E4's own training
# cells with E4's own labels (the whole of MB-pol): which scale the labels ask of the students' band after a linear
# local model has absorbed what it can -- pair potentials inside 3, 4.5 and 6 A, and pairs with the local three-body
# basis inside 4.5 and 6 A -- and how much of the band's dependence on the scale that model leaves (eta').
# CPU only, no MBX, no training: the band on 180 cells at five edges (minutes), then least squares; the three-body
# basis at 6 A is the long part. Under an hour on 8 cores.
#   sbatch run_bias_anchors.sh
# Reading: the log's lines "inside 4.5 A, ..." and "inside 6.0 A, ..." against A11's ranges.

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_ENV:-ec}"
export PYTHONNOUSERSITE=1 JAX_PLATFORMS=cpu
N=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=$N OPENBLAS_NUM_THREADS=$N MKL_NUM_THREADS=$N
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)"
DATA=${DATA:-data/e4/train_n64.npz}
[ -f "$DATA" ] || { echo "error: no $DATA"; exit 1; }
python -u scripts/bias_anchors.py run --data "$DATA" --rcuts 3.0 4.5 6.0 --three_body 4.5 6.0 \
    --out results/bias_anchors/anchors_e4_train.json
STATUS=$?
echo "== done: $(date), exit $STATUS"
exit $STATUS
