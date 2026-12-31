#!/bin/bash
#SBATCH --job-name=hfo2_vasp
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9,xeon24el9_512
#SBATCH --nodes=1
#SBATCH --ntasks=24
#SBATCH --cpus-per-task=1
#SBATCH --mem=0
#SBATCH --time=10:00:00
#SBATCH --array=0,1,10
#SBATCH --output=logs/hfo2_vasp_%A_%a.out
#SBATCH --error=logs_error/hfo2_vasp_%A_%a.err

# HfO2's films (notes/hfo2-films.md; scripts/hfo2_film.py): VASP, PBEsol, the public data set's settings.
# Array tasks: 0 the bulk's unit cell; 1 the public check cell; 2 to 13 the (111) films (2-5: 2 layers, 6-9: 3, 10-13:
# 4); section 14 (31 Dec): 14 to 21 the blind test's films, 22 the monoclinic unit cell, 23 and 24 the forty thin films
# to train on, twenty in each, one after another.
#   sbatch run_hfo2_vasp.sh                             # first: bulk, check and one film of 4 layers, for the settings
#   python scripts/hfo2_film.py status                  #   and the cost
#   sbatch --array=2-9,11-13 run_hfo2_vasp.sh           # then the other eleven films
#   sbatch --array=14-24 run_hfo2_vasp.sh               # section 14's
# A task runs its stages in order (e: energy and forces; r: eps_inf and Born charges; f: energy and forces of a thin
# film), skips one whose OUTCAR finished, and parses when all are there.  Environment for tests: HFO2_VASP,
# HFO2_POTCARS, HFO2_PY, HFO2_NO_MODULES, HFO2_TASK.

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
T=${HFO2_TASK:-${SLURM_ARRAY_TASK_ID:?an array task, or HFO2_TASK}}
case $T in
    0) SET=bulk KS=0 ;; 1) SET=check KS=0 ;; 22) SET=bulk KS=1 ;;
    23) SET=thin KS=$(seq 0 19) ;; 24) SET=thin KS=$(seq 20 39) ;;
    *) if [ "$T" -lt 14 ]; then SET=film KS=$((T - 2)); else SET=new KS=$((T - 14)); fi ;;
esac
if [ -z "${HFO2_PY:-}" ]; then
    source ~/anaconda3/etc/profile.d/conda.sh
    conda activate ec
fi
export PYTHONNOUSERSITE=1
PY=${HFO2_PY:-$(which python)}
VASP=${HFO2_VASP:-vasp_std}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD 2>/dev/null)  $SET $(echo $KS)  Ranks:" \
    "${SLURM_NTASKS:-24}"
IN=()
[ -n "${HFO2_POTCARS:-}" ] && IN+=(--potcars "$HFO2_POTCARS")
export OMP_NUM_THREADS=1
modules () {                                            # on: VASP's; off: none, or python takes their libraries
    [ -n "${HFO2_NO_MODULES:-}" ] && return 0
    type module > /dev/null 2>&1 || source /usr/share/lmod/lmod/init/bash
    module purge
    [ "$1" = off ] && return 0
    module use /home/modules/energy/modules/all
    module load VASP/6.5.1-intel-2025b
}
finished () { grep -q "General timing and accounting" "$1" 2>/dev/null; }
for K in $KS; do
D=results/hfo2/vasp/${SET}_$K
if [ -f "results/hfo2/dft/${SET}_$K.npz" ]; then echo "== $SET $K: done before, skipped"; continue; fi
"$PY" scripts/hfo2_film.py inputs "$SET" "$K" ${IN[@]+"${IN[@]}"} || exit 1
modules on
while read -r s; do
    if finished "$D/OUTCAR.$s"; then echo "== $SET $K: $s finished before"; continue; fi
    W=$D/work_$s
    rm -rf "$W"; mkdir -p "$W"
    cp "$D/POSCAR" "$D/POTCAR" "$W/"
    cp "$D/INCAR.$s" "$W/INCAR"
    [ -f "$D/KPOINTS.$s" ] && cp "$D/KPOINTS.$s" "$W/KPOINTS"
    t0=$(date +%s)
    ( cd "$W" && mpiexec -n "${SLURM_NTASKS:-24}" "$VASP" > vasp.log 2>&1 < /dev/null )
    echo "== $SET $K: $s exit $?, $(( $(date +%s) - t0 )) s, $(grep -c 'LOOP:' "$W/OUTCAR" 2>/dev/null) steps"
    if ! finished "$W/OUTCAR"; then
        cp "$W/vasp.log" "$D/vasp.$s.log" 2>/dev/null
        echo "== $SET $K: $s FAILED (see $D/vasp.$s.log)"; exit 1
    fi
    mv "$W/OUTCAR" "$D/OUTCAR.$s"
    mv "$W/vasp.log" "$D/vasp.$s.log"
    [ -f "$W/OSZICAR" ] && mv "$W/OSZICAR" "$D/OSZICAR.$s"
    rm -rf "$W"
done < "$D/stages.list"
modules off
"$PY" scripts/hfo2_film.py parse "$SET" "$K" || exit 1
echo "== $SET $K: finished $(date)"
done
