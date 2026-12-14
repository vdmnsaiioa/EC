#!/bin/bash
#SBATCH --job-name=e4_a3_t5
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9,xeon24el9_512
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=12:00:00
#SBATCH --array=0-9%15
#SBATCH --output=logs/e4_a3_t5_%A_%a.out
#SBATCH --error=logs_error/e4_a3_t5_%A_%a.err

# Phase A, A3, T5 (notes/e4-a2-registration.md section 5, kept only if the dry run keeps it, D3): test_n64 frames 0-9
# (T3a's, whose LCALCEPS ground states give the same cells' zero-field forces in vasp_std; T3b gives them in vasp_gam)
# under a uniform field along z by the Berry phase, the dry run's INCAR exactly (scripts/e4_a2.py dry_incar: revPBE0
# from scratch, EFIELD_PEAD 0 0 F, LPEAD_RELAX, LCALCPOL, ALGO All, one ionic step), vasp_std at Gamma, 12 ranks.  Sized
# from the dry run (11480240, 14 Dec: 8.2 h, 33 SCF steps, 68 GB MaxRSS): 90 GB, 12 h.  Section 9: about 85 h.
#
# The field F (V/A) is the dry run's, 0.03 (section 5, registered 14 Dec); inputs refuse without the dry run's
# read (results/e4_a2/t5_dry_all/read.json, or A3_T5_DRY_READ) keeping T5:
#   A3_FIELD=0.03 sbatch run_e4_a3_t5.sh
# Nothing runs before the registration: each task's first step is `scripts/e4_a3.py inputs t5 K --field F`, which
# refuses until notes/e4-a2-registration.md is committed as Registered.  Then: python scripts/e4_a3.py assemble t5
# (after t3a and t3b64, so that it carries their zero-field forces).

export A3_SET=t5
cd "$SLURM_SUBMIT_DIR" && exec bash run_e4_a3_vasp.sh
