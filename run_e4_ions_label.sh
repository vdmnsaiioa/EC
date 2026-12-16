#!/bin/bash
#SBATCH --job-name=e4_ions_label
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=sm3090el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=18G
#SBATCH --time=24:00:00
#SBATCH --array=0-9
#SBATCH --output=logs/e4_ions_label_%A_%a.out
#SBATCH --error=logs_error/e4_ions_label_%A_%a.err

# The ion-water training data, labels (16 Dec 2026; scripts/e4_ions.py, notes/e4-a3-gpu-week2.md section 5):
# gpu4pyscf on one 3090 a task at A1's settings (revPBE0/def2-QZVPPD, def2-universal-jkfit, grid 4, conv_tol 1e-9),
# shard T of 10 of data/e4/ions/clusters.npz; task 0 first labels the fragments (the monomer, Na+, Cl-). Each cluster
# is saved as it finishes, and a task sent again skips what is done. About 3,500 clusters: s004's probe (13 Dec) ran
# 6 waters in 8-25 s and 16 in 177 s, so about 25 GPU-h in all, 2-3 h a task.
#   sbatch --reservation=<name> run_e4_ions_label.sh
#   ION_LIMIT=2 sbatch --reservation=<name> --array=0 --time=01:00:00 run_e4_ions_label.sh   # smoke: the refs and
#       shard 0's two largest (16 waters: each shard labels its largest first); the time and host peak in the log
#   conda activate d3; python scripts/e4_ions.py assemble     # then, login node: data/e4/ions/ions_a1.npz with D3
# 18G a task: ten tasks fill the node's 186.5 GB.

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_GPU_ENV:-qm}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export PYSCF_TMPDIR=${TMPDIR:-/tmp}
T=${SLURM_ARRAY_TASK_ID:-0}
N=${ION_SHARDS:-10}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Shard: $T of $N"
nvidia-smi -L || true
python -c "import pyscf, gpu4pyscf, cupy; print('PySCF', pyscf.__version__, 'gpu4pyscf', gpu4pyscf.__version__)" \
    || { echo "no gpu4pyscf in env ${A3_GPU_ENV:-qm}"; exit 1; }
[ -f data/e4/ions/clusters.npz ] || { echo "no data/e4/ions/clusters.npz: sample and cut first"; exit 1; }
if [ "$T" = "0" ] && [ ! -f results/e4_ions/refs.json ]; then
    python -u scripts/e4_ions.py refs --backend gpu --max_memory 16000 || exit 1
fi
python -u scripts/e4_ions.py label --backend gpu --max_memory 16000 --shard "$T" --shards "$N" --limit "${ION_LIMIT:-0}" \
    --sets "${ION_SETS:-}"
