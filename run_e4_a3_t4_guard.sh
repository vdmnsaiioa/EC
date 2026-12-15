#!/bin/bash
#SBATCH --job-name=a3_t4_guard
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=500M
#SBATCH --time=01:15:00
#SBATCH --output=logs/e4_a3_t4_guard_%j.out
# Phase A, A3, T4: a guard against a slab's VASP stage being killed at its job's time limit, which loses the whole
# stage (VASP writes WAVECAR only when it ends).  Submitted with --begin about 50 min before job G_JOB's end:
#   sbatch --begin=HH:MM --export=ALL,G_JOB=<job id>,G_UNIT=<unit> run_e4_a3_t4_guard.sh
# If G_JOB is still running unit G_UNIT's stage, unfinished, it writes STOPCAR (LABORT): VASP stops after its current SCF
# step and writes its wavefunctions, the job's parse fails (EDIFF not reached) and keeps them, so the stage can go on
# from there.  It then waits for G_JOB to end and sets the STOPCAR aside, so no later run reads it.  Otherwise nothing.
# (15 Dec 2026, under Vadic's go-ahead of the night of 14-15 Dec to get T4's slabs converged.)
set -u
cd "${SLURM_SUBMIT_DIR:-.}"
D=results/e4_a3/vasp/t4/unit_${G_UNIT:?G_UNIT}
J=${G_JOB:?G_JOB}
running () { [ -n "$(squeue -h -j "$J" -t R,CG -o %T 2>/dev/null)" ]; }
echo "$(date) guard: job $J, $D"
if ! running; then echo "job $J not running: nothing to do"; exit 0; fi
if [ "$(cat "$D/LOCK" 2>/dev/null)" != "$J" ]; then echo "LOCK is not $J: nothing to do"; exit 0; fi
if [ ! -f "$D/OUTCAR" ] || grep -q "General timing and accounting" "$D/OUTCAR"; then
    echo "no unfinished OUTCAR: nothing to do"; exit 0
fi
echo "LABORT = .TRUE." > "$D/STOPCAR"
echo "$(date) STOPCAR written after $(grep -cE '^(DAV|CGA|RMM)' "$D/OSZICAR") SCF steps; last: $(grep -E '^(DAV|CGA|RMM)' "$D/OSZICAR" | tail -1)"
while running; do sleep 30; done
mv "$D/STOPCAR" "$D/STOPCAR.used_$J"
echo "$(date) job $J ended; STOPCAR set aside as STOPCAR.used_$J"
ls -la "$D"/WAVECAR* 2>/dev/null
