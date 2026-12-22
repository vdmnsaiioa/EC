#!/bin/bash
#SBATCH --job-name=bias_stacked
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=sm3090el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --array=0-6
#SBATCH --output=logs/bias_stacked_%A_%a.out
#SBATCH --error=logs_error/bias_stacked_%A_%a.err

# The bias theory's linear computation on jobs 10-14's polished students (notes/bias-stacked-registration.md,
# scripts/bias_stacked.py): one task per (reach, reference scale), seed 0. Each builds the training objective's residual
# vector at the trained network, the band's derivative in the charge scale, and two Golub-Kahan bidiagonalisations
# (the whole band, then its far part beyond L_s = reach / 2.5). GPU: each iteration is a JVP and a VJP over the 180
# training cells, about twice a training gradient; at kmax 400 a task takes about 0.5 h (4.5 A) to 3.5 h (12 A).
# Task 6 (addendum 1): E4's own model D', its charges scaled through the site model, J on its dagger, no split.
#   sbatch run_bias_stacked.sh                  # all seven
#   sbatch --array=4,5 run_bias_stacked.sh      # the 4.5 A pair first (the cheapest)
#   KMAX=800 sbatch --array=0 run_bias_stacked.sh
# Reading: python scripts/bias_stacked.py read (or the json's "ridge"[primary] and "split"["rows"][split_primary]).

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_ENV:-ec}"
export PYTHONNOUSERSITE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
T=${SLURM_ARRAY_TASK_ID:-0}
#        config                       rung             params                                                  split dagger          tag
TASKS=("configs/e4_job10.yaml        M_1q110          results/e4_job10/M_1q110_seed0.params.pkl               4.8   -               r12_q110"
       "configs/e4_job11.yaml        M_1q100          results/e4_job11/M_1q100_seed0.params.pkl               4.8   -               r12_q100"
       "configs/e4_job14_r6.yaml     M_1q110          results/e4_job14_r6/M_1q110_seed0.params.pkl            2.4   -               r6_q110"
       "configs/e4_job14_r6.yaml     M_1q100          results/e4_job14_r6/M_1q100_seed0.params.pkl            2.4   -               r6_q100"
       "configs/e4_job14_r45.yaml    M_1q110          results/e4_job14_r45/M_1q110_seed0.params.pkl           1.8   -               r45_q110"
       "configs/e4_job14_r45.yaml    M_1q100          results/e4_job14_r45/M_1q100_seed0.params.pkl           1.8   -               r45_q100"
       "configs/e4_job11d.yaml       M_16C2pm_us_d20  results/e4_job11/M_16C2pm_us_d20_seed0.params.pkl       -     M_16pm_us_d20   dprime_r12")
read -r CFG RUNG PARAMS SPLIT DAGGER TAG <<< "${TASKS[$T]}"
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Task: $T ($TAG)"
nvidia-smi -L || true
[ -f "$PARAMS" ] || { echo "error: no $PARAMS"; exit 1; }
EXTRA=()
[ "$SPLIT" != "-" ] && EXTRA+=(--split_angstrom "$SPLIT")
[ "$DAGGER" != "-" ] && EXTRA+=(--dagger "$DAGGER")
python -u scripts/bias_stacked.py run --config "$CFG" --rung "$RUNG" --params "$PARAMS" ${EXTRA[@]+"${EXTRA[@]}"} \
    --kmax "${KMAX:-400}" --out "results/bias_stacked/${TAG}_s0.json"
STATUS=$?
echo "== done: $(date), exit $STATUS"
exit $STATUS
