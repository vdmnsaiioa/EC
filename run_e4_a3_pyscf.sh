#!/bin/bash
#SBATCH --job-name=e4_a3_pyscf
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_512,xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/e4_a3_pyscf_%A_%a.out
#SBATCH --error=logs_error/e4_a3_pyscf_%A_%a.err

# Phase A, A3, the clusters on CPUs (notes/e4-a2-registration.md section 5: T1, T2, T8): job 19's test sets with job
# 19's labeller at A1's settings (run_e4_a1_label.sh: revPBE0, def2-QZVPPD, density fitted with def2-universal-jkfit,
# grid 4, conv_tol 1e-9), into results/e4_a3/labels/<set>/, one shard (every n-th chunk) an array task:
#   SET=test_small sbatch --array=0-1 --mem=32G run_e4_a3_pyscf.sh       # 522 structures, <= 8 molecules; ~5 node-h
#   SET=test_medium sbatch --array=0-5 run_e4_a3_pyscf.sh                # 124, 16 molecules (A0: 748 s an SCF, 54 GB
#                                                                         # peak at QZVPPD); ~45 node-h, 6 shards
# test_large (32 molecules) goes to an A100 (D4, run_e4_a3_gpu.sh).  Job 19's CPU route remains as the fallback, a
# whole 24-core node a shard (its 32-molecule SCFs peaked at 198-289 GB; 300 GB over 12 CPUs would trip the Slurm
# trap of 7 Dec):
#   SET=test_large A3_BACKEND=cpu sbatch --array=0-1 --cpus-per-task=24 --mem=300G --time=48:00:00 run_e4_a3_pyscf.sh
# Shards and chunk sizes are fixed per set in scripts/e4_a3.py (SHARDS, CHUNK): the labeller's manifest holds a
# folder to one chunk size.  It resumes chunk by chunk, so a stopped task is sent again unchanged.
#
# Nothing runs before the registration: scripts/e4_a3.py pyscf-label refuses until notes/e4-a2-registration.md is
# committed as Registered, and only then starts scripts/e4_job19.py label in its place.  Never call e4_job19.py
# label --set test_* directly.  Then: python scripts/e4_a3.py assemble <set> (after its D3, run_e4_a3_d3.sh).

set -uo pipefail
SET=${SET:?SET=test_small or test_medium (test_large: run_e4_a3_gpu.sh)}
SHARD=${A3_SHARD:-${SLURM_ARRAY_TASK_ID:?an array task (one shard each), or A3_SHARD}}
cd "$SLURM_SUBMIT_DIR"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate qm
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-12}
export PYSCF_TMPDIR=${TMPDIR:-/tmp}
MAXMEM=$(( ${SLURM_MEM_PER_NODE:-65536} * 85 / 100 ))          # MB for PySCF (A1: 56000 of 64G)
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Set: $SET  Shard: $SHARD" \
    "Threads: $OMP_NUM_THREADS"
python -c "import pyscf; print('PySCF', pyscf.__version__)" || { echo "no PySCF in this env"; exit 1; }
python -u scripts/e4_a3.py pyscf-label --set "$SET" --shard "$SHARD" --backend "${A3_BACKEND:-cpu}" \
    --max_memory "$MAXMEM"
STATUS=$?
echo "== done: $(date), exit $STATUS"
exit $STATUS
