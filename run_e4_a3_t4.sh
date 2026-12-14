#!/bin/bash
#SBATCH --job-name=e4_a3_t4
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9_512
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=1
#SBATCH --mem=150G
#SBATCH --time=12:00:00
#SBATCH --array=0-11%15
#SBATCH --output=logs/e4_a3_t4_%A_%a.out
#SBATCH --error=logs_error/e4_a3_t4_%A_%a.err

# Phase A, A3, T4 (notes/e4-a2-registration.md section 5): liquid-vapour slabs of 64 molecules, A0's construction
# (a test_n64 frame, its box lengthened along z by the gap, the molecules moved up by half of it; LDIPOL, IDIPOL = 3,
# DIPOL 0.5 0.5 0.5, EFIELD), run as A0's slab chain of 8 Dec: revPBE (gga), revPBE0 at 0 V/A from it (f0), revPBE0
# at 0.1 V/A from f0's wavefunctions (f1).  Units 0-7: test_n64 frames 0-7 at 15 A, both fields (T4b); units 8-11:
# frames 3 and 2 at 9 and 24 A, zero field only (T4a: 3@9, 3@24, 2@9, 2@24; the largest |M_z|, section 7).
# vasp_gam, 12 ranks.
#
# A0's slab measured (8-10 Dec): gga 1.7 h (35 steps), f0 4.95 h (22 steps), f1 16.9 h (77 steps), peak 122 GiB:
# 150 GB, 12.5 GB a core, so xeon24el9_512 only (MaxMemPerCPU 21.5 GB; xeon24el9's 10.75 would trip the Slurm trap of
# 7 Dec).  One job would need ~24 h, so two passes, each about 1.3x its measured time:
#   sbatch run_e4_a3_t4.sh                                  # pass 1, all 12: gga + f0 (6.7 h), 12 h; T4a's 4 end here
#   for k in 0 1 2 3 4 5 6 7; do sbatch --array=$k --time=22:00:00 --export=ALL,A3_PASS=2 \
#       --dependency=afterok:<pass 1's job id>_$k run_e4_a3_t4.sh; done    # pass 2, the 15 A slabs: f1 (16.9 h)
# (one job a slab: Niflheim's Slurm 26.05 refuses --dependency=aftercorresponding, 14 Dec).  VASP arrays run at most
# 15 at a time (Vadic, 14 Dec; was 4).
# Section 9: about 340 h.  A pass sent again skips what finished (a stage whose OUTCAR finished; a unit parsed).
#
# Nothing runs before the registration: each task's first step is `scripts/e4_a3.py inputs t4 K`, which refuses until
# notes/e4-a2-registration.md is committed as Registered.  Then: python scripts/e4_a3.py assemble t4

export A3_SET=t4
if [ "${A3_PASS:-1}" = 1 ]; then export A3_STOP_AFTER=f0; else unset A3_STOP_AFTER; fi
cd "$SLURM_SUBMIT_DIR" && exec bash run_e4_a3_vasp.sh
