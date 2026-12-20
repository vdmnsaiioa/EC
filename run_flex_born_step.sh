#!/bin/bash
#SBATCH --job-name=flex_born
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=sm3090el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=logs/flex_born_%j.out
#SBATCH --error=logs_error/flex_born_%j.err

# Phase B, after B2a: the read-out's Born step on the flexible training cells, the charge flux's linear gamma refitted
# between its rounds (21 Dec 2026; scripts/flex_born.py born-step, notes/phase-b-flex.md section 13). Exploratory:
# training cells only (the 20 LCALCEPS cells of FLEX_TRAIN=1 run_flex_eps.sh; 15 fitted, 5 held out). T5''s Born step
# took 3.3 h on a 3090; here every step also differentiates the flux and alpha(geometry), so 7 h are budgeted and the
# result is written when the budget ends. A GPU, not the CPU: about 200 rounds of field-force gradients (the gamma fit
# needed forward passes alone).
#   BORN_SMOKE=1 sbatch --time=00:40:00 run_flex_born_step.sh       # first: one cell each, few probes, 2 steps a round
#   sbatch --reservation=<name> run_flex_born_step.sh
# Then ours_v3: FLEX_CONFIG=configs/flex_train_v3.yaml sbatch --reservation=<name> --mem=24G run_flex_train.sh

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_ENV:-ec}"
export PYTHONNOUSERSITE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Smoke: ${BORN_SMOKE:-no}"
nvidia-smi -L || true
python -u scripts/flex_born.py born-step ${BORN_SMOKE:+--smoke}
STATUS=$?
echo "== done: $(date), exit $STATUS"
exit $STATUS
