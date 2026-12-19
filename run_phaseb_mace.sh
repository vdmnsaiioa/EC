#!/bin/bash
#SBATCH --job-name=phaseb_mace
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=sm3090el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=18G
#SBATCH --time=04:00:00
#SBATCH --array=0-8
#SBATCH --output=logs/phaseb_mace_%A_%a.out
#SBATCH --error=logs_error/phaseb_mace_%A_%a.err

# Phase B, B2a: the MACE family's predictions on the flexible test sets (19 Dec 2026; baselines/mace/phaseb_read.py,
# notes/phaseb-registration.md section 5). Model-only, so it can run before the labels are in. Task = 3 * arm + seed,
# arms mace, maceles, polarmace (run_flex_mace.sh's models), seeds 0-2.
#   sbatch --reservation=<name> run_phaseb_mace.sh

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_MACE_ENV:-mace-polar}"
export PYTHONNOUSERSITE=1
ARMS=(mace maceles polarmace)
T=${SLURM_ARRAY_TASK_ID:-0}
ARM=${ARMS[$((T / 3))]:?task 0-8}
SEED=$((T % 3))
MODEL=results/flex_mace/${ARM}_s${SEED}/${ARM}_s${SEED}_stagetwo.model
[ -s "$MODEL" ] || { echo "no $MODEL: run_flex_mace.sh first"; exit 1; }
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  $MODEL"
nvidia-smi -L || true
python -u baselines/mace/phaseb_read.py "$MODEL"
STATUS=$?
echo "== done: $(date), exit $STATUS"
exit $STATUS
