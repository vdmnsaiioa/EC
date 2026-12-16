#!/bin/bash
# Phase A, A3 (notes/e4-a2-registration.md section 5): the VASP part of every A3 VASP batch script.  run_e4_a3_t3a.sh,
# _t3b64.sh, _t4.sh and _t5.sh hold the Slurm request and exec this with A3_SET; it is not sent on its own.  One unit a job (array task):
#   1. its inputs in results/e4_a3/vasp/<set>/unit_K/ (scripts/e4_a3.py inputs SET K).  For a test set this is the
#      registration guard: before the registration is committed it refuses, and nothing below runs;
#   2. its stages in order (stages.list: stage, executable, the seed stage whose wavefunctions it starts from, or -).
#      A stage whose OUTCAR.<stage> finished is skipped; one whose wavefunctions a later stage needs but lost is run
#      again.  Each run's outputs are kept as OUTCAR.<stage>, OSZICAR.<stage>, vasp.<stage>.log, WAVECAR.<stage>;
#   3. parsed into results/e4_a3/<set>/unit_K.npz (scripts/e4_a3.py parse SET K, guarded too), then its WAVECARs
#      deleted (A3's own scratch); a failed parse keeps them and writes unit_K.failed.json.
# A unit whose npz exists is skipped, and a unit another running job holds (LOCK) too, so a resubmitted array finishes
# the rest.  Environment:
#   A3_SET         t3a, t3b64, t4, t5 or t5p (the wrapper sets it; t5p: T5′, 16 Dec)
#   A3_UNIT        the unit (default: the array task)
#   A3_FIELD       T5's field, V/A along z (required for t5 and t5p; at most 0.05, from the dry run)
#   A3_T5_DRY_READ T5's dry run's read.json (default results/e4_a2/t5_dry_all/read.json)
#   A3_DRY=1       the set's inputs on training frames (exempt from the guard): checks the scripts before the
#                  registration, into vasp/dry_<set>/
#   A3_STOP_AFTER  stop after this stage, unparsed (T4's first pass: f0)
#   A3_POTCARS, A3_PY, A3_NO_MODULES   the PAW sets' directory, a python, no Lmod (tests)

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
SET=${A3_SET:?A3_SET: t3a, t3b64, t4, t5 or t5p}
K=${A3_UNIT:-${SLURM_ARRAY_TASK_ID:?an array task, or A3_UNIT}}
if [ -z "${A3_PY:-}" ]; then
    source ~/anaconda3/etc/profile.d/conda.sh
    conda activate ec
fi
export PYTHONNOUSERSITE=1
PY=${A3_PY:-$(which python)}
TAG=$SET
DRY=()
IN=()
if [ -n "${A3_DRY:-}" ]; then TAG=dry_$SET; DRY=(--dry); fi
if [ "$SET" = t5 ] || [ "$SET" = t5p ]; then
    IN+=(--field "${A3_FIELD:?A3_FIELD: the T5 field in V/A along z, set from the dry run}")
    [ -n "${A3_T5_DRY_READ:-}" ] && IN+=(--dry_read "$A3_T5_DRY_READ")
fi
[ -n "${A3_POTCARS:-}" ] && IN+=(--potcars "$A3_POTCARS")
D=results/e4_a3/vasp/$TAG/unit_$K
NPZ=results/e4_a3/$TAG/unit_$K.npz
NR=${SLURM_NTASKS:-12}
echo "Node: $(hostname)  Date: $(date)  Git commit: $(git rev-parse HEAD 2>/dev/null)  Set: $TAG  Unit: $K  Ranks: $NR"
if [ -f "$NPZ" ]; then
    echo "== $TAG $K: done before, skipped"; exit 0
fi
"$PY" scripts/e4_a3.py inputs "$SET" "$K" ${DRY[@]+"${DRY[@]}"} ${IN[@]+"${IN[@]}"} \
    || { echo "== $TAG $K: no inputs written (the registration guard, or inputs that differ: see above)"; exit 1; }
# never two jobs on one unit: a lock with this job's id; skip if another job holding it is running
LOCK=$D/LOCK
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
STOP=${A3_STOP_AFTER:-}
LAST=$((N - 1))
if [ -n "$STOP" ]; then
    LAST=-1
    for ((i = 0; i < N; i++)); do
        read -r s _ _ <<< "${ST[i]}"
        [ "$s" = "$STOP" ] && LAST=$i
    done
    if [ "$LAST" -lt 0 ]; then
        echo "== $TAG $K: A3_STOP_AFTER=$STOP is not a stage of $(cut -d' ' -f1 "$D/stages.list" | tr '\n' ' ')"
        rm -f "$LOCK"; exit 1
    fi
fi
START=$N
for ((i = 0; i < N; i++)); do
    read -r s _ _ <<< "${ST[i]}"
    if ! finished "$D/OUTCAR.$s"; then START=$i; break; fi
done
while [ "$START" -gt 0 ] && [ "$START" -lt "$N" ]; do         # the seed's wavefunctions lost: run the seed again
    read -r _ _ seed <<< "${ST[START]}"
    if [ "$seed" = "-" ] || [ -s "$D/WAVECAR.$seed" ]; then break; fi
    START=$((START - 1))
done

if [ "$START" -le "$LAST" ]; then
    if [ -z "${A3_NO_MODULES:-}" ]; then
        type module > /dev/null 2>&1 || source /usr/share/lmod/lmod/init/bash
        module purge
        module use /home/modules/energy/modules/all
        module load VASP/6.5.1-intel-2025b
    fi
    export OMP_NUM_THREADS=1
fi
for ((i = START; i <= LAST; i++)); do
    read -r s exe seed <<< "${ST[i]}"
    rm -f "$D/WAVECAR" "$D/OUTCAR" "$D/OSZICAR" "$D/vasprun.xml"
    cp "$D/INCAR.$s" "$D/INCAR"
    if [ "$seed" != "-" ]; then
        cp "$D/WAVECAR.$seed" "$D/WAVECAR" || { echo "== $TAG $K: no WAVECAR.$seed for $s"; rm -f "$LOCK"; exit 1; }
    fi
    t0=$(date +%s)
    echo "== $TAG $K: $s, vasp_$exe, from ${seed/#-/scratch}, $(date)"
    ( cd "$D" && mpiexec -n "$NR" "vasp_$exe" > "vasp.$s.log" 2>&1 < /dev/null )
    rc=$?
    echo "== $TAG $K: $s exit $rc, $(( $(date +%s) - t0 )) s, $(grep -c 'LOOP:' "$D/OUTCAR" 2>/dev/null) SCF steps"
    if ! finished "$D/OUTCAR"; then
        echo "== $TAG $K: $s FAILED (see $D/vasp.$s.log)"; rm -f "$LOCK"; exit 1
    fi
    mv "$D/OUTCAR" "$D/OUTCAR.$s"
    [ -f "$D/OSZICAR" ] && mv "$D/OSZICAR" "$D/OSZICAR.$s"
    [ -f "$D/vasprun.xml" ] && mv "$D/vasprun.xml" "$D/vasprun.$s.xml"
    if [ -s "$D/WAVECAR" ] && grep -q "^LWAVE = .TRUE." "$D/INCAR.$s"; then
        mv "$D/WAVECAR" "$D/WAVECAR.$s"                      # this stage's own wavefunctions, a later stage's seed
    else
        rm -f "$D/WAVECAR"                                   # the seed's copy, read and not rewritten
    fi
done
# 15 Dec: this line's length keeps the read offsets of jobs started before and after an in-place edit valid (bash reads a running script from the file); do not edit this file while A3 jobs run ####################################################################################################################################
rm -f "$LOCK"
if [ "$LAST" -lt $((N - 1)) ]; then
    echo "== $TAG $K: stopped after $STOP (A3_STOP_AFTER), not parsed; the next pass runs the rest"; exit 0
fi

type module > /dev/null 2>&1 && [ -z "${A3_NO_MODULES:-}" ] && module purge
if "$PY" scripts/e4_a3.py parse "$SET" "$K" ${DRY[@]+"${DRY[@]}"}; then
    rm -f "$D"/WAVECAR*                                      # A3's own scratch
    echo "== $TAG $K: done, $(date)"
else
    echo "== $TAG $K: parse FAILED (results/e4_a3/$TAG/unit_$K.failed.json); WAVECARs kept"; exit 2
fi
