#!/bin/bash
#SBATCH --job-name=flex_cells
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_512,xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=1
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --array=0-209%4
#SBATCH --output=logs/flex_cells_%A_%a.out
#SBATCH --error=logs_error/flex_cells_%A_%a.err

# Phase B's flexible cells (17 Dec 2026; scripts/flex_data.py cell-inputs / cell-parse, notes/phase-b-flex.md section
# 7): A1's VASP recipe on cell K of data/e4/flex/cells.npz -- revPBE (WAVECAR), then revPBE0 from it, the hard PAW sets
# at 1000 eV, Gamma, LCALCPOL as A1's WP6 decided; about 2.6 h a cell on 12 ranks of an E5-2650 v4 node (A1's).
# A cell whose npz exists is skipped, and one whose revPBE run finished starts again at revPBE0.
#   sbatch --array=0 run_flex_cells.sh            # one cell first
#   sbatch --array=1-209%4 run_flex_cells.sh      # then the rest, at most 4 at once (raise as the queue allows)
# Phase B's test cells, after the registration: FLEX_TEST=1 sbatch --array=0-29%4 run_flex_cells.sh
# The run directories stay on Niflheim (results/flex_data/vasp/ is not committed: POTCARs); the parsed cells,
# results/flex_data/cells/cell_K.npz, are.

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate ec
export PYTHONNOUSERSITE=1
PY=$(which python)
K=${SLURM_ARRAY_TASK_ID:?an array task}
RUNS=vasp; DONE=cells; TEST=()
if [ -n "${FLEX_TEST:-}" ]; then                  # Phase B's 30 test cells: refused until the registration is a commit
    RUNS=vasp_test; DONE=test_cells; TEST=(--test)
fi
D=results/flex_data/$RUNS/cell_$K
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Flexible cell: $K${FLEX_TEST:+ (test)}"
if [ -f "results/flex_data/$DONE/cell_$K.npz" ]; then
    echo "== cell $K: labelled before, skipped"; exit 0
fi
"$PY" scripts/flex_data.py cell-inputs "$K" "${TEST[@]}" || { echo "== cell $K: FAILED to write its inputs"; exit 1; }
{ hostname; grep -m1 "model name" /proc/cpuinfo | sed 's/^[^:]*: *//'; } > "$D/node.txt"

type module > /dev/null 2>&1 || source /usr/share/lmod/lmod/init/bash
module purge
module use /home/modules/energy/modules/all
module load VASP/6.5.1-intel-2025b
export OMP_NUM_THREADS=1

run_vasp () {   # $1: revpbe or revpbe0
    local t0=$(date +%s)
    echo "== cell $K: $1, vasp_gam, $(date)"
    ( cd "$D" && mpiexec -n "$SLURM_NTASKS" vasp_gam > "vasp.$1.log" 2>&1 < /dev/null )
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
if "$PY" scripts/flex_data.py cell-parse "$K" "${TEST[@]}"; then
    rm -f "$D/WAVECAR" "$D/WAVECAR.revpbe"
    echo "== cell $K: done, $(date)"
else
    echo "== cell $K: parse FAILED (results/flex_data/$DONE/cell_$K.failed.json); WAVECARs kept"; exit 2
fi
