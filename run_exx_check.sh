#!/bin/bash
#SBATCH --job-name=exx_check
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_512,xeon24el9
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=1
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --output=logs/exx_check_%j.out
#SBATCH --error=logs_error/exx_check_%j.err
# Training cell 0 again, its recipe unchanged but for HFRCUT = -1 (26 Dec 2026): exact exchange with the Coulomb kernel
# cut off, which has no k / V error.  Predicted: TOTEN higher by 0.91 eV (0.87-0.96).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
A=$PWD/results/flex_data/vasp/cell_0; D=$PWD/results/flex_data/vasp_exx_check/cell_0
mkdir -p "$D" && cp "$A"/{POSCAR,KPOINTS,POTCAR,INCAR.revpbe,INCAR.revpbe0} "$D/" || exit 1
echo "HFRCUT = -1" >> "$D/INCAR.revpbe0"
type module > /dev/null 2>&1 || source /usr/share/lmod/lmod/init/bash
module purge; module use /home/modules/energy/modules/all; module load VASP/6.5.1-intel-2025b
export OMP_NUM_THREADS=1
cd "$D"
for x in revpbe revpbe0; do
    cp INCAR.$x INCAR
    mpiexec -n "$SLURM_NTASKS" vasp_gam > vasp.$x.log 2>&1 < /dev/null
    grep -q "General timing and accounting" OUTCAR || { echo "$x did not finish: see $D/vasp.$x.log"; exit 1; }
    mv OUTCAR OUTCAR.$x
done
rm -f WAVECAR
grep -m1 HFRCUT OUTCAR.revpbe0
e() { grep "free  energy   TOTEN" "$1" | tail -1 | awk '{print $5}'; }
awk -v a="$(e "$A/OUTCAR")" -v b="$(e OUTCAR.revpbe0)" \
    'BEGIN {printf "TOTEN %.4f, with the cut-off %.4f: %+.4f eV (predicted +0.91)\n", a, b, b - a}'
