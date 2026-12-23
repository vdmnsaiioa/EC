#!/bin/bash
#SBATCH --job-name=bias_cont
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=sm3090el9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --array=0-13
#SBATCH --output=logs/bias_cont_%A_%a.out
#SBATCH --error=logs_error/bias_cont_%A_%a.err

# The bias theory's continuation (notes/bias-continuation-registration.md): option 2 of 23 Dec, with its hard stop.
# Seed 0, E_0's reach 4.5 A (one layer): the O/H students, pinned (M_1q{c}) and, in arm F, learned by species.
#   Tasks 0-5   arm C: the from-scratch profile's six runs (c = 0.9, 0.95, 1.0, 1.05, 1.1, 1.2; each polished 1000
#               steps by job 14 or job 15 A) polished 2 x 1000 more steps (results/bias_cont_c1, then _c2).
#   Tasks 6-9   arm W: job 14's M_1q100 moved to c = 0.9, 0.95, 1.05, 1.1 and polished 2 x 1000 steps (_w1, _w2).
#   Tasks 10-11 arm F: learned charges by species alone released from job 14's M_1q100 and M_1q110 (M_1zr100,
#               M_1zr110), polished 2 x 1000 steps (_f1, _f2).
#   Tasks 12-13 arm L at 1000 steps: the Gauss-Newton and the full-Hessian computations (bias_stacked.py run
#               --full_hessian) on job 14's M_1q100 and M_1q110, the stacked computation's networks.
#   Tasks 14-15 arm L at 3000 steps: the same on arm C's M_1q100 and M_1q110; they need tasks 2 and 4.
# A training task is two polishes of 1000 L-BFGS steps at 4.5 A: 0.3-1.3 h each with pinned charges, about 1-1.3 h
# with learned ones (jobs 14 and 15, RTX 3090); a linear task is a bidiagonalisation and a Lanczos run of up to 400
# steps each, about 0.5-1 h.
#   sbatch run_bias_cont.sh                                              # tasks 0-13
#   sbatch --array=14,15 --dependency=afterok:<JOBID>_2:<JOBID>_4 run_bias_cont.sh
# Reading: python scripts/bias_stacked.py read_cont

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/EC}"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "${A3_ENV:-ec}"
export PYTHONNOUSERSITE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
T=${SLURM_ARRAY_TASK_ID:-0}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Task: $T"
nvidia-smi -L || true
C_RUNGS=(M_1q090 M_1q095 M_1q100 M_1q105 M_1q110 M_1q120)
W_RUNGS=(M_1q090 M_1q095 M_1q105 M_1q110)
F_RUNGS=(M_1zr100 M_1zr110)
STATUS=0
train() {          # arm, rung: the two polishes of 1000 steps
    local arm=$1 rung=$2
    for blk in 1 2; do
        python -u scripts/e4_water.py train --config "configs/bias_cont_${arm}${blk}.yaml" --rungs "$rung" --seeds 0 \
            --out_dir "results/bias_cont_${arm}${blk}" || return 1
    done
}
linear() {         # rung, params, tag
    local rung=$1 params=$2 tag=$3
    [ -f "$params" ] || { echo "error: no $params"; return 1; }
    python -u scripts/bias_stacked.py run --config configs/e4_job14_r45.yaml --rung "$rung" --params "$params" \
        --full_hessian --kmax "${KMAX:-400}" --out "results/bias_cont/${tag}.json"
}
if [ "$T" -le 5 ]; then
    train c "${C_RUNGS[$T]}" || STATUS=1
elif [ "$T" -le 9 ]; then
    train w "${W_RUNGS[$((T - 6))]}" || STATUS=1
elif [ "$T" -le 11 ]; then
    train f "${F_RUNGS[$((T - 10))]}" || STATUS=1
elif [ "$T" -eq 12 ]; then
    linear M_1q100 results/e4_job14_r45/M_1q100_seed0.params.pkl lin_q100_k1000 || STATUS=1
elif [ "$T" -eq 13 ]; then
    linear M_1q110 results/e4_job14_r45/M_1q110_seed0.params.pkl lin_q110_k1000 || STATUS=1
elif [ "$T" -eq 14 ]; then
    linear M_1q100 results/bias_cont_c2/M_1q100_seed0.params.pkl lin_q100_k3000 || STATUS=1
elif [ "$T" -eq 15 ]; then
    linear M_1q110 results/bias_cont_c2/M_1q110_seed0.params.pkl lin_q110_k3000 || STATUS=1
fi
echo "== done: $(date), exit $STATUS"
exit $STATUS
