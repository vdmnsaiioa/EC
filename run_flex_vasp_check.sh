#!/bin/bash
#SBATCH --job-name=flex_vasp
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=1
#SBATCH --mem=80G
#SBATCH --time=07:00:00
#SBATCH --output=logs/flex_vasp_%j.out
#SBATCH --error=logs_error/flex_vasp_%j.err

# Phase B, step 3 (notes/phase-b-flex.md section 6): the VASP check of E1's shape. E1 is fitted to PySCF; A1's cells
# are VASP's, and their labels take each molecule's E1 off with VASP's own monomer as the zero, so VASP must vary across
# monomer geometries as the PySCF fit does. 31 monomers at A1's settings (revPBE0, O_h and H_h, 1000 eV, PRECFOCK
# Normal, ALGO Normal, Gamma only; a 20 A box with the dipole correction, as A0's hard clusters): the fit's minimum and
# 30 geometries of results/flex/geometries.npz nearest a grid in (r1, r2, theta) inside a bead's reach, E1 0.3-24
# kcal/mol above the minimum (scripts/flex_monomer.py vasp-inputs, written here if missing).
#
# Size: A0's hard monomer (job 11407574, 12 ranks, 20 A box, 1000 eV, ALGO All) took 618 s, 21 SCF steps, 5.5 GB on
# rank 0 (cluster6 there: 9.5 GB on rank 0, 110 GB in all, so about 65 GB for the monomer). 31 x 0.17 h = 5.3 h, less
# with ALGO Normal (1.36 x faster on A0d's cell); 7 h and 80 GB asked. A calculation whose OUTCAR finished is skipped,
# so a stopped job is sent again unchanged. xeon24el9_512 (the same nodes) often starts 12-rank jobs sooner.
#   sbatch run_flex_vasp_check.sh
# Then, on the login node (env ec): python scripts/flex_monomer.py vasp-read  -> results/flex/vasp_check.json
# Commit the inputs, OSZICAR, OUTCAR and vasp.log as A0 did; never the POTCARs (VASP licence; not in .gitignore).

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source ~/anaconda3/etc/profile.d/conda.sh
conda activate ec
export PYTHONNOUSERSITE=1
PY=$(which python)
R=results/flex/vasp
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Ranks: $SLURM_NTASKS"
if [ ! -f "$R/inputs.json" ]; then
    "$PY" scripts/flex_monomer.py vasp-inputs || { echo "== FAILED to write the inputs"; exit 1; }
fi

type module > /dev/null 2>&1 || source /usr/share/lmod/lmod/init/bash
module purge
module use /home/modules/energy/modules/all
module load VASP/6.5.1-intel-2025b
export OMP_NUM_THREADS=1

while read -r c; do
    [ -z "$c" ] && continue
    if grep -q "General timing and accounting" "$R/$c/OUTCAR" 2>/dev/null; then
        echo "== $c: finished before, skipped"; continue
    fi
    t0=$(date +%s)
    echo "== $c: vasp_gam, $(date)"
    ( cd "$R/$c" && mpiexec -n "$SLURM_NTASKS" vasp_gam > vasp.log 2>&1 < /dev/null )
    rc=$?
    echo "== $c: exit $rc, $(( $(date +%s) - t0 )) s, $(grep -c 'LOOP:' "$R/$c/OUTCAR" 2>/dev/null) SCF steps"
done < "$R/calcs.list"

module purge
"$PY" scripts/flex_monomer.py vasp-read
echo "== done: $(date)"
