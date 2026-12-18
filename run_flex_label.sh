#!/bin/bash
#SBATCH --job-name=flex_label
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
#SBATCH --output=logs/flex_label_%A_%a.out
#SBATCH --error=logs_error/flex_label_%A_%a.err

# Phase B's cluster labels (17 Dec 2026; scripts/flex_data.py label): gpu4pyscf on one 3090 a task at A1's settings
# (revPBE0/def2-QZVPPD, def2-universal-jkfit, grid 4, conv_tol 1e-9), shard T of 10 of data/e4/flex/clusters.npz,
# the largest first; task 0 first labels the monomer (refs). E, F, the dipole; alpha for the calibration sets. Each
# cluster is saved as it finishes and a task sent again skips what is done. About 2,900 clusters: s004's probe ran
# 6 molecules in 8-25 s and 16 in 177 s, so about 45 GPU-h, 4-5 h a task.
#   FLEX_LIMIT=2 sbatch --reservation=<name> --array=0 --time=01:00:00 run_flex_label.sh    # smoke: refs, two 16s
#   sbatch --reservation=<name> run_flex_label.sh
#   python scripts/flex_data.py assemble        # then, env ec (with dftd3 for D3): results/flex_data/labels_a1.npz
# 18G a task: ten tasks fill the node's 186.5 GB.

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_GPU_ENV:-qm}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export PYSCF_TMPDIR=${TMPDIR:-/tmp}
T=${SLURM_ARRAY_TASK_ID:-0}
N=${FLEX_SHARDS:-10}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Shard: $T of $N"
nvidia-smi -L || true
python -c "import pyscf, gpu4pyscf, cupy; print('PySCF', pyscf.__version__, 'gpu4pyscf', gpu4pyscf.__version__)" \
    || { echo "no gpu4pyscf in env ${A3_GPU_ENV:-qm}"; exit 1; }
[ -f data/e4/flex/clusters.npz ] || { echo "no data/e4/flex/clusters.npz: sample and cut first"; exit 1; }
# Phase B's test clusters (18 Dec), after the registration only (the labeller refuses before):
#   FLEX_TEST=1 sbatch --reservation=<name> --array=0-3 run_flex_label.sh      # about 22 GPU-h; the 32s may want an A100
if [ "$T" = "0" ] && [ ! -f results/flex_data/refs_a1.json ]; then
    python -u scripts/flex_data.py refs --backend gpu --max_memory 16000 || exit 1
fi
python -u scripts/flex_data.py label --backend gpu --max_memory 16000 --shard "$T" --shards "$N" \
    --limit "${FLEX_LIMIT:-0}" --sets "${FLEX_SETS:-}" ${FLEX_TEST:+--test}
