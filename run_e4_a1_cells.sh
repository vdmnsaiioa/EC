#!/bin/bash
#SBATCH --job-name=e4_a1_cells
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_512,xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=1
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --array=0-209%4
#SBATCH --output=logs/e4_a1_cells_%A_%a.out
#SBATCH --error=logs_error/e4_a1_cells_%A_%a.err

# Partitions (Vadic, 8 Dec, fit into the cracks): xeon24el9_512 first (priority factor 5000), xeon24el9 too, the same
# E5-2650 v4 nodes (80 GB / 12 cores = 6.7 GB a core, under both partitions' MaxMemPerCPU, so no CPU bump).
# Phase A, A1, WP2 (notes/e4-a1-runbook.md section 4): one 64-molecule training cell per array task, VASP 6.5.1, the
# hard PAW sets at 1000 eV (section 2).  Task K is cell K of the fixed order (scripts/e4_a1.py order):
#   1. inputs in results/e4_a1/vasp/cell_K/ (scripts/e4_a1.py cell-inputs K);
#   2. revPBE (writes WAVECAR; about 0.5 h on 12 ranks), kept as OUTCAR.revpbe;
#   3. revPBE0 from its wavefunctions (about 2.1 h; peak 58.8 GB in cell 0, so 80 GB asked), with LCALCPOL if WP6 decided so;
#   4. parsed into results/e4_a1/cells/cell_K.npz (scripts/e4_a1.py cell-parse K), then the WAVECARs deleted.
# A cell whose npz exists is skipped, so a resubmitted array finishes the rest; a cell whose revPBE run finished
# starts again at revPBE0.  First cell 0 alone, with WP6's check (LCALCPOL):
#   sbatch --array=0 run_e4_a1_cells.sh
# then, after `python scripts/e4_a1.py wp6`:
#   sbatch --array=1-209%4 run_e4_a1_cells.sh
# Extra cells in the cracks (Vadic, 8 Dec), a block whose tasks in the first array are held:
#   sbatch --array=A-B%4 --partition=xeon24el9,xeon40el9,xeon56el9 --time=03:15:00 \
#       --export=ALL,A1_MAIN_ARRAY=<first array id> run_e4_a1_cells.sh

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate ec
export PYTHONNOUSERSITE=1
PY=$(which python)
# A1_CELL, A1_RANKS, A1_PIN: set by run_e4_a1_cells_node.sh (four cells on one node, each on its own cores)
K=${A1_CELL:-${SLURM_ARRAY_TASK_ID:?an array task}}
NR=${A1_RANKS:-$SLURM_NTASKS}
D=results/e4_a1/vasp/cell_$K
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Cell: $K  Ranks: $NR${A1_PIN:+  Cores: $A1_PIN}"
if [ -f "results/e4_a1/cells/cell_$K.npz" ]; then
    echo "== cell $K: labelled before, skipped"; exit 0
fi
# Never two jobs on one cell (Vadic, 8 Dec: extra cells run in the cracks as a second array, on other partitions):
# skip if an older e4_a1_cells job is running this cell. A crack array, submitted with A1_MAIN_ARRAY=<the first
# array's id>, also holds the first array's task K before it starts, and skips if that task is running.
ME=${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}
if squeue -h -u "$USER" -t R,CG -n e4_a1_cells -o "%A %K" \
        | awk -v k="$K" -v me="$ME" '$2 == k && $1 + 0 < me + 0 {f = 1} END {exit !f}'; then
    echo "== cell $K: an older job is running it, skipped"; exit 0
fi
if [ -n "${A1_MAIN_ARRAY:-}" ]; then
    ST=$(squeue -h -r -j "${A1_MAIN_ARRAY}_$K" -o "%T" 2>/dev/null)
    case "$ST" in
        RUNNING|COMPLETING) echo "== cell $K: running in ${A1_MAIN_ARRAY}_$K, skipped"; exit 0 ;;
        PENDING) scontrol hold "${A1_MAIN_ARRAY}_$K" && echo "== cell $K: held ${A1_MAIN_ARRAY}_$K" ;;
    esac
fi
"$PY" scripts/e4_a1.py cell-inputs "$K" || { echo "== cell $K: FAILED to write its inputs"; exit 1; }
{ hostname; grep -m1 "model name" /proc/cpuinfo | sed 's/^[^:]*: *//'; } > "$D/node.txt"   # the time band's CPU

type module > /dev/null 2>&1 || source /usr/share/lmod/lmod/init/bash
module purge
module use /home/modules/energy/modules/all
module load VASP/6.5.1-intel-2025b
export OMP_NUM_THREADS=1

run_vasp () {   # $1: revpbe or revpbe0
    local t0=$(date +%s)
    echo "== cell $K: $1, vasp_gam, $(date)"
    if [ -n "${A1_PIN:-}" ]; then                         # a share of the node: Intel MPI's local launcher, own cores
        ( cd "$D" && I_MPI_HYDRA_BOOTSTRAP=fork I_MPI_PIN_PROCESSOR_LIST="$A1_PIN" I_MPI_DEBUG=4 \
              mpiexec -n "$NR" vasp_gam > "vasp.$1.log" 2>&1 < /dev/null )
    else
        ( cd "$D" && mpiexec -n "$NR" vasp_gam > "vasp.$1.log" 2>&1 < /dev/null )
    fi
    local rc=$?
    echo "== cell $K: $1 exit $rc, $(( $(date +%s) - t0 )) s, $(grep -c 'LOOP:' "$D/OUTCAR" 2>/dev/null) SCF steps"
    grep -q "General timing and accounting" "$D/OUTCAR" 2>/dev/null
}

if grep -q "General timing and accounting" "$D/OUTCAR.revpbe" 2>/dev/null && [ -s "$D/WAVECAR.revpbe" ]; then
    echo "== cell $K: revPBE finished before"
else
    rm -f "$D/WAVECAR" "$D/WAVECAR.revpbe" "$D/OUTCAR"
    cp "$D/INCAR.revpbe" "$D/INCAR"
    run_vasp revpbe || { echo "== cell $K: revPBE FAILED (see $D/vasp.revpbe.log)"; exit 1; }
    mv "$D/OUTCAR" "$D/OUTCAR.revpbe"
    mv "$D/OSZICAR" "$D/OSZICAR.revpbe"
    mv "$D/WAVECAR" "$D/WAVECAR.revpbe"
    [ -f "$D/vasprun.xml" ] && mv "$D/vasprun.xml" "$D/vasprun.revpbe.xml"
fi
cp "$D/WAVECAR.revpbe" "$D/WAVECAR"
cp "$D/INCAR.revpbe0" "$D/INCAR"
rm -f "$D/OUTCAR"
run_vasp revpbe0 || { echo "== cell $K: revPBE0 FAILED (see $D/vasp.revpbe0.log)"; exit 1; }

module purge
if "$PY" scripts/e4_a1.py cell-parse "$K"; then
    rm -f "$D/WAVECAR" "$D/WAVECAR.revpbe"                 # A1's own scratch, 0.3 GB each
    echo "== cell $K: done, $(date)"
else
    echo "== cell $K: parse FAILED (results/e4_a1/cells/cell_$K.failed.json); WAVECARs kept"; exit 2
fi
