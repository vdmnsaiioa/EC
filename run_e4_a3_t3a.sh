#!/bin/bash
#SBATCH --job-name=e4_a3_t3a
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=s234633@dtu.dk
#SBATCH --partition=xeon24el9,xeon24el9_512
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --cpus-per-task=1
#SBATCH --mem=90G
#SBATCH --time=16:00:00
#SBATCH --array=0-9%15
#SBATCH --output=logs/e4_a3_t3a_%A_%a.out
#SBATCH --error=logs_error/e4_a3_t3a_%A_%a.err

# Phase A, A3, T3a (notes/e4-a2-registration.md section 5): epsilon_inf of test_n64 frames 0-9 ("the first 10"), one
# array task a cell, WP5's INCAR exactly (revPBE0 with LCALCEPS from scratch; scripts/e4_a3.py's eps_incar), vasp_std at
# Gamma, 12 ranks.  Sized as WP5 (run_e4_a1_eps.sh): 10.0-13.9 h, peak 68 GiB on 12 ranks, so 90 GB (7.5 GB a core,
# under both partitions' MaxMemPerCPU) and 16 h.  Section 9: about 100-160 h.  The run's ground state also gives the
# cell's zero-field forces in vasp_std, which T5 (the same 10 frames) reads beside.
#
# Nothing runs before the registration: each task's first step is `scripts/e4_a3.py inputs t3a K`, which refuses
# until notes/e4-a2-registration.md is committed as Registered.
#   sbatch run_e4_a3_t3a.sh
#   python scripts/e4_a3.py status
# A task whose results/e4_a3/t3a/unit_K.npz exists is skipped.  Then: python scripts/e4_a3.py assemble t3a

export A3_SET=t3a
cd "$SLURM_SUBMIT_DIR" && exec bash run_e4_a3_vasp.sh
