#!/bin/bash
#SBATCH --job-name=e4_a3_gpu
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=a100el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=240G
#SBATCH --time=12:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/e4_a3_gpu_%A_%a.out
#SBATCH --error=logs_error/e4_a3_gpu_%A_%a.err

# Phase A, A3, test_large on an A100 (notes/e4-a2-registration.md, D4: job 19's route): job 18's 16 test clusters of
# 32 molecules (8 with their polarisability, three field SCFs each) and job 17's 72 pairs of 16 + 16 from 9 A, with
# job 19's labeller on gpu4pyscf at A1's settings (revPBE0, def2-QZVPPD, def2-universal-jkfit, grid 4, conv_tol
# 1e-9), two shards (array tasks), chunks of 4.  Why not CPUs: 32 molecules took 3.0-6.9 h and 198-289 GB a CPU task
# in job 19 (56 node-hours of 300 GB nodes; at QZVPPD more), the A100 was 10-20x faster above 16 molecules
# (notes/e4-job19-plan.md section 4b).  Request as job 19's GPU dry run (a100el9, 240 GB of host memory: gpu4pyscf
# held 32 molecules at TZVPPD in 50 GB); section 9: about 5 A100-hours, at QZVPPD likely more.  The labeller resumes
# chunk by chunk: a task that runs out of time is sent again unchanged (--array=<its index>).  The first chunk's
# time a structure (in the log) sizes the rest.
#   sbatch run_e4_a3_gpu.sh                       # A3_GPU_ENV=<env> if gpu4pyscf is not in qm
#
# Nothing runs before the registration: scripts/e4_a3.py pyscf-label refuses until notes/e4-a2-registration.md is
# committed as Registered.  Then: python scripts/e4_a3.py assemble test_large (after its D3, run_e4_a3_d3.sh).

set -uo pipefail
SHARD=${A3_SHARD:-${SLURM_ARRAY_TASK_ID:?an array task (one shard each), or A3_SHARD}}
cd "$SLURM_SUBMIT_DIR"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_GPU_ENV:-qm}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export PYSCF_TMPDIR=${TMPDIR:-/tmp}
MAXMEM=$(( ${SLURM_MEM_PER_NODE:-245760} * 85 / 100 ))         # MB of host memory for PySCF
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Set: test_large  Shard: $SHARD"
nvidia-smi -L
python -c "import pyscf, gpu4pyscf, cupy; print('PySCF', pyscf.__version__, 'gpu4pyscf', gpu4pyscf.__version__)" \
    || { echo "no gpu4pyscf in env ${A3_GPU_ENV:-qm}: set A3_GPU_ENV to the env job 19's GPU dry run used"; exit 1; }
python -u scripts/e4_a3.py pyscf-label --set test_large --shard "$SHARD" --backend gpu --max_memory "$MAXMEM"
STATUS=$?
echo "== done: $(date), exit $STATUS"
exit $STATUS
