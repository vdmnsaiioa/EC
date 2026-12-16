#!/bin/bash
#SBATCH --job-name=e4_a3_md
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=sm3090el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=18G
#SBATCH --time=48:00:00
#SBATCH --array=0-12
#SBATCH --output=logs/e4_a3_md_%A_%a.out
#SBATCH --error=logs_error/e4_a3_md_%A_%a.err

# Exploratory (16 Dec 2026): the MD campaign (scripts/e4_a3_md.py, configs/e4_a3_md.yaml; notes/e4-a3-gpu-week2.md).
# One run of the config a task, in its order (python scripts/e4_a3_md.py list). Our arms in env ec, the MACE family in
# mace-polar. A run stopped on the clock continues where it stopped when its task is sent again.
#   python scripts/e4_a3_md.py epsinf --model born            # first, once a harness model (eps_inf for the reading)
#   MD_SMOKE=1 sbatch --reservation=<name> --array=0,5,7 --time=00:30:00 run_a3_md.sh   # 10 steps each, written apart
#   sbatch --reservation=<name> run_a3_md.sh
#   python scripts/e4_a3_md.py read                            # login node, NumPy
# 18G a task: ten tasks fill the node's 186.5 GB.

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_ENV:-ec}"
export PYTHONNOUSERSITE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
T=${SLURM_ARRAY_TASK_ID:-0}
CFG=${MD_CONFIG:-configs/e4_a3_md.yaml}
ENGINE=$(python - "$CFG" "$T" <<'PY'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
r = c["runs"][int(sys.argv[2])]
print(c["models"][r["model"]]["engine"])
PY
) || exit 1
if [ "$ENGINE" = "mace" ]; then conda activate "${A3_MACE_ENV:-mace-polar}"; fi
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Task $T ($ENGINE)"
nvidia-smi -L || true
python -u scripts/e4_a3_md.py --md "$CFG" run --index "$T" ${MD_SMOKE:+--smoke}
STATUS=$?
echo "== done: $(date), exit $STATUS"
exit $STATUS
