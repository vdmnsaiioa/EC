#!/bin/bash
#SBATCH --job-name=b3_vasp
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_512
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=1
#SBATCH --mem=150G
#SBATCH --time=12:00:00
#SBATCH --array=0-7%15
#SBATCH --output=logs/b3_vasp_%A_%a.out
#SBATCH --error=logs_error/b3_vasp_%A_%a.err

# Phase B, B3 (notes/phaseb-b3-registration.md; scripts/phaseb_interface.py): VASP on the flexible liquid-vapour slabs.
# One unit a job (the array task):
#   1. its inputs (phaseb_interface.py inputs SET K): the registration guard; before the registration it refuses and
#      nothing runs (B3_DRY=1: a slab from a flexible training cell, exempt, results/phaseb_b3/vasp/dry_<set>/);
#   2. its stages in order (stages.list), each from its seed stage's wavefunctions, as A3's run_e4_a3_vasp.sh;
#      a stage whose OUTCAR.<stage> finished is skipped;
#   3. parsed (phaseb_interface.py parse SET K) once every stage has finished; its WAVECARs then deleted.
# Sets (B3_SET):
#   normal   LDIPOL, IDIPOL 3: gga (revPBE, a seed) -> f0 (revPBE0, 0 V/A) -> fp (+0.1 V/A) and fm (-0.1 V/A), both
#            from f0.  A0's slab measured gga 1.7 h, f0 4.95 h, f1 16.9 h (ALGO Normal, 77 steps; B3 runs All), peak
#            122 GiB on 12 ranks: xeon24el9_512 only.  Three passes, each a job a unit, inside 2 days 2 h:
#              sbatch run_b3_vasp.sh                                                    # gga + f0, 8 units
#              sbatch --time=26:00:00 --export=ALL,B3_ONLY=fp run_b3_vasp.sh            # after pass 1, any order
#              sbatch --time=26:00:00 --export=ALL,B3_ONLY=fm run_b3_vasp.sh            #   (fp and fm in parallel)
#   inplane  LCALCEPS (vasp_std, no dipole correction), units 0, 1, 4, 5 (the cut's in-plane slabs):
#              sbatch --array=0,1,4,5 --time=48:00:00 --mem=200G --export=ALL,B3_SET=inplane run_b3_vasp.sh
# The films of confined water (B3_FILM=1, 2 or 3 layers; 27 Dec): the same passes, 4 units each (--array=0-3), in-plane
#   units 0 and 2.  They need less memory and time than the slab: by the electrons squared and the box, about 0.04, 0.2
#   and 0.5 of it; the dry run says.
# The dry run (before registering: timing and the scripts on a slab from training cell 0):
#   B3_DRY=1 sbatch --array=0 run_b3_vasp.sh ; then B3_ONLY=fp ; and B3_SET=inplane the same way; with B3_FILM a film's
# Environment: B3_SET (normal), B3_FILM, B3_UNIT (the array task), B3_DRY, B3_ONLY (one stage, its seed's WAVECAR
#   there), B3_STOP_AFTER (stop after this stage; default: pass 1 of normal stops after f0), B3_POTCARS, B3_PY,
#   B3_NO_MODULES (tests).

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
SET=${B3_SET:-normal}
K=${B3_UNIT:-${SLURM_ARRAY_TASK_ID:?an array task, or B3_UNIT}}
if [ -z "${B3_PY:-}" ]; then
    source ~/anaconda3/etc/profile.d/conda.sh
    conda activate ec
fi
export PYTHONNOUSERSITE=1
PY=${B3_PY:-$(which python)}
TAG=$SET
DRY=()
if [ -n "${B3_FILM:-}" ]; then TAG=film${B3_FILM}_$TAG; DRY+=(--film "$B3_FILM"); fi
if [ -n "${B3_DRY:-}" ]; then TAG=dry_$TAG; DRY+=(--dry); fi
D=results/phaseb_b3/vasp/$TAG/unit_$K
NPZ=results/phaseb_b3/$TAG/unit_$K.npz
NR=${SLURM_NTASKS:-12}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD 2>/dev/null)  Set: $TAG  Unit: $K  Ranks: $NR"
if [ -f "$NPZ" ]; then
    echo "== $TAG $K: done before, skipped"; exit 0
fi
IN=()
[ -n "${B3_POTCARS:-}" ] && IN+=(--potcars "$B3_POTCARS")
"$PY" scripts/phaseb_interface.py inputs "$SET" "$K" ${DRY[@]+"${DRY[@]}"} ${IN[@]+"${IN[@]}"} \
    || { echo "== $TAG $K: no inputs written (the registration guard, or inputs that differ: see above)"; exit 1; }
LOCK=$D/LOCK.${B3_ONLY:-all}
ME=${SLURM_JOB_ID:-$$}
if [ -f "$LOCK" ] && [ "$(cat "$LOCK")" != "$ME" ] \
        && [ -n "$(squeue -h -j "$(cat "$LOCK")" -t R,CG -o %T 2>/dev/null)" ]; then
    echo "== $TAG $K: job $(cat "$LOCK") is running it, skipped"; exit 0
fi
echo "$ME" > "$LOCK"
{ hostname; grep -m1 "model name" /proc/cpuinfo | sed 's/^[^:]*: *//'; } > "$D/node.txt"

mapfile -t ST < "$D/stages.list"
N=${#ST[@]}
finished () { grep -q "General timing and accounting" "$1" 2>/dev/null; }
RUN=()                                   # the stages this job runs, in order
if [ -n "${B3_ONLY:-}" ]; then
    for ((i = 0; i < N; i++)); do
        read -r s _ seed <<< "${ST[i]}"
        if [ "$s" = "$B3_ONLY" ]; then
            if [ "$seed" != "-" ] && [ ! -s "$D/WAVECAR.$seed" ]; then
                echo "== $TAG $K: $s needs WAVECAR.$seed (run the earlier pass first)"; rm -f "$LOCK"; exit 1
            fi
            finished "$D/OUTCAR.$s" || RUN+=("$i")
        fi
    done
else
    STOP=${B3_STOP_AFTER:-}
    [ -z "$STOP" ] && [ "$SET" = normal ] && STOP=f0
    for ((i = 0; i < N; i++)); do
        read -r s _ _ <<< "${ST[i]}"
        finished "$D/OUTCAR.$s" || RUN+=("$i")
        [ "$s" = "$STOP" ] && break
    done
fi
if [ "${#RUN[@]}" -gt 0 ] && [ -z "${B3_NO_MODULES:-}" ]; then
    type module > /dev/null 2>&1 || source /usr/share/lmod/lmod/init/bash
    module purge
    module use /home/modules/energy/modules/all
    module load VASP/6.5.1-intel-2025b
fi
export OMP_NUM_THREADS=1
W=$D/work_${B3_ONLY:-all}                  # each pass in its own directory: fp and fm can run at once
for i in ${RUN[@]+"${RUN[@]}"}; do
    read -r s exe seed <<< "${ST[i]}"
    rm -rf "$W"; mkdir -p "$W"
    cp "$D/POSCAR" "$D/KPOINTS" "$D/POTCAR" "$W/"
    cp "$D/INCAR.$s" "$W/INCAR"
    if [ "$seed" != "-" ]; then
        cp "$D/WAVECAR.$seed" "$W/WAVECAR" || { echo "== $TAG $K: no WAVECAR.$seed for $s"; rm -f "$LOCK"; exit 1; }
    fi
    t0=$(date +%s)
    echo "== $TAG $K: $s, vasp_$exe, from ${seed/#-/scratch}, $(date)"
    ( cd "$W" && mpiexec -n "$NR" "vasp_$exe" > "vasp.log" 2>&1 < /dev/null )
    rc=$?
    echo "== $TAG $K: $s exit $rc, $(( $(date +%s) - t0 )) s, $(grep -c 'LOOP:' "$W/OUTCAR" 2>/dev/null) SCF steps"
    if ! finished "$W/OUTCAR"; then
        cp "$W/vasp.log" "$D/vasp.$s.log" 2>/dev/null
        echo "== $TAG $K: $s FAILED (see $D/vasp.$s.log)"; rm -f "$LOCK"; exit 1
    fi
    mv "$W/OUTCAR" "$D/OUTCAR.$s"
    mv "$W/vasp.log" "$D/vasp.$s.log"
    [ -f "$W/OSZICAR" ] && mv "$W/OSZICAR" "$D/OSZICAR.$s"
    if [ -s "$W/WAVECAR" ] && grep -q "^LWAVE = .TRUE." "$D/INCAR.$s"; then
        mv "$W/WAVECAR" "$D/WAVECAR.$s"          # a later stage's seed
    fi
    rm -rf "$W"
done
rm -f "$LOCK"
ALL=1
for ((i = 0; i < N; i++)); do
    read -r s _ _ <<< "${ST[i]}"
    finished "$D/OUTCAR.$s" || ALL=0
done
if [ "$ALL" = 0 ]; then
    echo "== $TAG $K: pass done, not every stage yet: not parsed ($(date))"; exit 0
fi
type module > /dev/null 2>&1 && [ -z "${B3_NO_MODULES:-}" ] && module purge
if "$PY" scripts/phaseb_interface.py parse "$SET" "$K" ${DRY[@]+"${DRY[@]}"}; then
    rm -f "$D"/WAVECAR*
    echo "== $TAG $K: done, $(date)"
else
    echo "== $TAG $K: parse FAILED (results/phaseb_b3/$TAG/unit_$K.failed.json); WAVECARs kept"; exit 2
fi
