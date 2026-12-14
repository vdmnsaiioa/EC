#!/bin/bash
#SBATCH --job-name=e4_a2_t5dry
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9,xeon24el9_512
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=20:00:00
#SBATCH --output=logs/e4_a2_t5dry_%j.out
#SBATCH --error=logs_error/e4_a2_t5dry_%j.err

# Phase A, A2, T5's dry run (notes/e4-a2-registration.md section 10, Vadic's D3 of 10 Dec): A1's training cell 0 under
# a uniform field of 0.03 V/A along z by VASP's Berry-phase finite field (EFIELD_PEAD), revPBE0 at section 2's settings,
# vasp_std at Gamma, 12 ranks -- WP5's run with the field instead of LCALCEPS.  Sized from WP5 (cell 0: 13.75 h, peak
# 68 GiB at 12 ranks; the field's ground state converges to EDIFF/100, so it may take as long): 90 GB.  The first
# run (11461256, results/e4_a2/t5_dry/: 8.9 h, 67.7 GiB) lacked LPEAD_RELAX, so its forces carried no field; the
# second (11478401, t5_dry_relax/: 9.0 h) had it with ALGO Normal and NSW 0, and VASP 6.5.1 printed no forces.  This
# one has ALGO = All and one ionic step (scripts/e4_a2.py dry_incar; revPBE check 11480223): 1.36x Normal's cost
# (A0d), about 12 h, so 20 h.  T5_DIR picks the folder under results/e4_a2/ (default t5_dry_all).
#
#   python scripts/e4_a2.py t5-dry-inputs              # login node, NumPy: results/e4_a2/t5_dry_all/
#   sbatch run_e4_a2_t5_dry.sh
#
# When it is done:  python scripts/e4_a2.py t5-dry-read   and send me the output (or push results/e4_a2/).

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
D=results/e4_a2/${T5_DIR:-t5_dry_all}
[ -f "$D/INCAR" ] || { echo "no $D/INCAR: python scripts/e4_a2.py t5-dry-inputs first"; exit 1; }
type module > /dev/null 2>&1 || source /usr/share/lmod/lmod/init/bash
module purge
module use /home/modules/energy/modules/all
module load VASP/6.5.1-intel-2025b
export OMP_NUM_THREADS=1
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD)  Ranks: $SLURM_NTASKS"
t0=$(date +%s)
( cd "$D" && mpiexec -n "$SLURM_NTASKS" vasp_std > vasp.log 2>&1 < /dev/null ) || echo "== FAILED (see $D/vasp.log)"
echo "== $(( $(date +%s) - t0 )) s, $(grep -c 'LOOP:' "$D/OUTCAR" 2>/dev/null) SCF steps"
rm -f "$D/WAVECAR" "$D/CHG" "$D/CHGCAR"
echo "== done: $(date)"
