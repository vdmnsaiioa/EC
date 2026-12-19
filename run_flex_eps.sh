#!/bin/bash
#SBATCH --job-name=flex_eps
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9,xeon24el9_512
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=16:00:00
#SBATCH --array=0-9%4
#SBATCH --output=logs/flex_eps_%A_%a.out
#SBATCH --error=logs_error/flex_eps_%A_%a.err

# Phase B's test cells under LCALCEPS (18 Dec 2026; scripts/flex_data.py eps-inputs): the first 10 of the 30 test
# cells, A1's WP5 run (revPBE0 with LCALCEPS from scratch, vasp_std at Gamma, 12 ranks; A1's took 9.8-16 h, 68 GB):
# epsilon_inf and every atom's Born charges, from which the field's atomic forces Z*.E follow (T5's dry run: within
# 1 % of a real field run). Refused until notes/phaseb-registration.md is registered in a commit. A cell whose OUTCAR
# finished is skipped; its parsing comes with the registration's reading code.
#   sbatch run_flex_eps.sh
# 19 Dec, after B2a's reading: the same run on 20 training cells (flex_data.eps_train_cells(), never validation), the
# Born charges the charge flux's gamma and a flexible Born step fit to:
#   FLEX_TRAIN=1 sbatch --array=0-19%5 run_flex_eps.sh

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate ec
export PYTHONNOUSERSITE=1
PY=$(which python)
K=${SLURM_ARRAY_TASK_ID:?an array task}
if [ -n "${FLEX_TRAIN:-}" ]; then                  # 19 Dec: the K-th of flex_data.eps_train_cells() (training data)
    IDX=$("$PY" -c "import sys; sys.path.insert(0, 'scripts'); import flex_data as F; print(F.eps_train_cells()[$K])") || exit 1
    D=results/flex_data/eps_train/cell_$IDX; ARGS=("$K" --train); WHAT="training cell $IDX"
else
    D=results/flex_data/eps_test/cell_$K; ARGS=("$K"); WHAT="test cell $K"
fi
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  LCALCEPS: $WHAT"
if grep -q "General timing and accounting" "$D/OUTCAR" 2>/dev/null; then
    echo "== eps $K: finished before, skipped"; exit 0
fi
"$PY" scripts/flex_data.py eps-inputs "${ARGS[@]}" || { echo "== eps $K: FAILED to write its inputs (registered?)"; exit 1; }
{ hostname; grep -m1 "model name" /proc/cpuinfo | sed 's/^[^:]*: *//'; } > "$D/node.txt"
type module > /dev/null 2>&1 || source /usr/share/lmod/lmod/init/bash
module purge
module use /home/modules/energy/modules/all
module load VASP/6.5.1-intel-2025b
export OMP_NUM_THREADS=1
rm -f "$D/OUTCAR" "$D/WAVECAR"
t0=$(date +%s)
( cd "$D" && mpiexec -n "$SLURM_NTASKS" vasp_std > vasp.log 2>&1 < /dev/null )
rc=$?
echo "== eps $K: exit $rc, $(( $(date +%s) - t0 )) s, $(grep -c 'LOOP:' "$D/OUTCAR" 2>/dev/null) SCF steps"
rm -f "$D/WAVECAR"
grep -q "General timing and accounting" "$D/OUTCAR" 2>/dev/null || { echo "== eps $K: unfinished"; exit 1; }
echo "== eps $K: done, $(date)"
