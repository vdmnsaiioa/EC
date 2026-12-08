#!/bin/bash
#SBATCH --job-name=e4_a1_eps
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9,xeon24el9_512
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=12:44:00
#SBATCH --array=0-19%1
#SBATCH --output=logs/e4_a1_eps_%A_%a.out
#SBATCH --error=logs_error/e4_a1_eps_%A_%a.err

# Phase A, A1, WP5 (notes/e4-a1-runbook.md section 4; Vadic, 9 Dec: start on A0's ε_∞ run, before the planning
# session's stage b read): ε_∞ of the first 20 cells of WP2's order, one array task a cell, as A0's cell_eps
# (11419079): revPBE0 with LCALCEPS from scratch, vasp_std at Γ, 12 ranks. That run took 9.82 h and peaked at 68.1 GiB,
# so 1.3 x 9.82 h = 12.7 h and 90 GB (7.5 GB a core, under both partitions' MaxMemPerCPU: no CPU bump). One at a time
# while WP2's cells run or wait (Vadic, 8 Dec); up to 4 once they are done (raise the throttle).
#   1. inputs in results/e4_a1/eps/cell_K/ (scripts/e4_a1.py eps-inputs K);
#   2. vasp_std;
#   3. parsed into results/e4_a1/eps/eps_K.json (scripts/e4_a1.py eps-parse K), or eps_K.failed.json.
# A cell whose eps_K.json exists is skipped, so a resubmitted array finishes the rest.
#   sbatch run_e4_a1_eps.sh

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate ec
export PYTHONNOUSERSITE=1
PY=$(which python)
K=${SLURM_ARRAY_TASK_ID:?an array task}
D=results/e4_a1/eps/cell_$K
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  eps cell: $K  Ranks: $SLURM_NTASKS"
if [ -f "results/e4_a1/eps/eps_$K.json" ]; then
    echo "== eps $K: done before, skipped"; exit 0
fi
"$PY" scripts/e4_a1.py eps-inputs "$K" || { echo "== eps $K: FAILED to write its inputs"; exit 1; }
{ hostname; grep -m1 "model name" /proc/cpuinfo | sed 's/^[^:]*: *//'; } > "$D/node.txt"

type module > /dev/null 2>&1 || source /usr/share/lmod/lmod/init/bash
module purge
module use /home/modules/energy/modules/all
module load VASP/6.5.1-intel-2025b
export OMP_NUM_THREADS=1

rm -f "$D/OUTCAR" "$D/WAVECAR"
t0=$(date +%s)
echo "== eps $K: vasp_std, $(date)"
( cd "$D" && mpiexec -n "$SLURM_NTASKS" vasp_std > vasp.log 2>&1 < /dev/null )
echo "== eps $K: exit $?, $(( $(date +%s) - t0 )) s, $(grep -c 'LOOP:' "$D/OUTCAR" 2>/dev/null) SCF steps"
module purge
if "$PY" scripts/e4_a1.py eps-parse "$K"; then
    rm -f "$D/WAVECAR" "$D/CHG" "$D/CHGCAR"
    echo "== eps $K: done, $(date)"
else
    echo "== eps $K: parse FAILED (results/e4_a1/eps/eps_$K.failed.json)"; exit 2
fi
