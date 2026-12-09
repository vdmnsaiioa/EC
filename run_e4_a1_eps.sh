#!/bin/bash
#SBATCH --job-name=e4_a1_eps
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9,xeon24el9_512
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=16:00:00
#SBATCH --array=0-19%1
#SBATCH --output=logs/e4_a1_eps_%A_%a.out
#SBATCH --error=logs_error/e4_a1_eps_%A_%a.err

# Phase A, A1, WP5 (notes/e4-a1-runbook.md section 4; Vadic, 9 Dec: start on A0's ε_∞ run, before the planning
# session's stage b read): ε_∞ of the first 20 cells of WP2's order, one array task a cell, as A0's cell_eps
# (11419079): revPBE0 with LCALCEPS from scratch, vasp_std at Γ, 12 ranks. That run took 9.82 h and peaked at 68.1 GiB,
# so 1.3 x 9.82 h = 12.7 h and 90 GB (7.5 GB a core, under both partitions' MaxMemPerCPU: no CPU bump). One at a time
# while WP2's cells run or wait (Vadic, 8 Dec); up to 4 once they are done (raise the throttle). Vadic, 9 Dec: 16 h,
# after cell 0 timed out at 12.7 h on a shared node; up to 12 ε_∞ jobs at once across the lanes (this array, cell 0's
# rerun, and run_e4_a1_eps_node.sh's whole nodes, 4 cells each), kept by logs/a1_scout_eps.sh through the throttle.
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
# A1_CELL, A1_RANKS, A1_PIN: set by run_e4_a1_eps_node.sh (four cells on one whole node, each on its own cores;
# Vadic, 9 Dec). Without them, one array task a cell on SLURM_NTASKS ranks, as before.
K=${A1_CELL:-${SLURM_ARRAY_TASK_ID:?an array task}}
NR=${A1_RANKS:-$SLURM_NTASKS}
D=results/e4_a1/eps/cell_$K
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  eps cell: $K  Ranks: $NR${A1_PIN:+  Cores: $A1_PIN}"
if [ -f "results/e4_a1/eps/eps_$K.json" ]; then
    echo "== eps $K: done before, skipped"; exit 0
fi
# Never two jobs on one cell (the lanes of 9 Dec): a lock with this job's id; skip if another job holding it runs.
# A node job, given A1_MAIN_ARRAY=<the main array's id>, also holds that array's task K, or skips if it runs.
LOCK=$D/LOCK
if [ -f "$LOCK" ] && [ "$(cat "$LOCK")" != "$SLURM_JOB_ID" ] \
        && [ -n "$(squeue -h -j "$(cat "$LOCK")" -t R,CG -o %T 2>/dev/null)" ]; then
    echo "== eps $K: job $(cat "$LOCK") is running it, skipped"; exit 0
fi
if [ -n "${A1_MAIN_ARRAY:-}" ]; then
    ST=$(squeue -h -r -j "${A1_MAIN_ARRAY}_$K" -o "%T" 2>/dev/null)
    case "$ST" in
        RUNNING|COMPLETING) echo "== eps $K: running in ${A1_MAIN_ARRAY}_$K, skipped"; exit 0 ;;
        PENDING) scontrol hold "${A1_MAIN_ARRAY}_$K" && echo "== eps $K: held ${A1_MAIN_ARRAY}_$K" ;;
    esac
fi
"$PY" scripts/e4_a1.py eps-inputs "$K" || { echo "== eps $K: FAILED to write its inputs"; exit 1; }
echo "$SLURM_JOB_ID" > "$LOCK"
{ hostname; grep -m1 "model name" /proc/cpuinfo | sed 's/^[^:]*: *//'; } > "$D/node.txt"

type module > /dev/null 2>&1 || source /usr/share/lmod/lmod/init/bash
module purge
module use /home/modules/energy/modules/all
module load VASP/6.5.1-intel-2025b
export OMP_NUM_THREADS=1

rm -f "$D/OUTCAR" "$D/WAVECAR"
t0=$(date +%s)
echo "== eps $K: vasp_std, $(date)"
if [ -n "${A1_PIN:-}" ]; then                             # a share of the node: Intel MPI's local launcher, own cores
    ( cd "$D" && I_MPI_HYDRA_BOOTSTRAP=fork I_MPI_PIN_PROCESSOR_LIST="$A1_PIN" I_MPI_DEBUG=4 \
          mpiexec -n "$NR" vasp_std > vasp.log 2>&1 < /dev/null )
else
    ( cd "$D" && mpiexec -n "$NR" vasp_std > vasp.log 2>&1 < /dev/null )
fi
rc=$?
echo "== eps $K: exit $rc, $(( $(date +%s) - t0 )) s, $(grep -c 'LOOP:' "$D/OUTCAR" 2>/dev/null) SCF steps"
module purge
rm -f "$LOCK"
if "$PY" scripts/e4_a1.py eps-parse "$K"; then
    rm -f "$D/WAVECAR" "$D/CHG" "$D/CHGCAR"
    echo "== eps $K: done, $(date)"
else
    echo "== eps $K: parse FAILED (results/e4_a1/eps/eps_$K.failed.json)"; exit 2
fi
