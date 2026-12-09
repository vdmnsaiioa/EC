# EC: notes for Claude Code

Compact JAX harness (package `sseft`) for the multiscale-EFT water model, with MACE-family baselines in
`baselines/mace/`. Experiments are numbered jobs under E4. Vadic writes and pushes the code; you help him run, read and
debug it.

## Current work: Phase A, A1, the build (status 7 Dec 2026)

**Read `notes/e4-a1-runbook.md` before any A1 work.** A Claude session on Niflheim carries A1's training labels on its
own (WP1–WP7: the clusters in PySCF, the 210 bulk cells in VASP, D3, the pins' inputs, ε_∞ on 20 cells, the assembled
files), under Vadic's standing authorisation of 7 Dec (the runbook's §1): it may submit A1's listed jobs without
asking, at most 4 VASP and 1 PySCF jobs at once, within 1,000 h of 12-rank VASP and 60 h of PySCF, and commit and
push A1's files. It never labels a test structure (§5), never deletes or overwrites what it did not create, and stops
and reports on anything the runbook does not cover (§7). It works in its own clone, `~/EC-a1`. The harness code
(v0.0.52) comes from the planning session as patches. Status: `results/e4_a1/STATUS.md`.

## Phase A's dry run A0 (status 7 Dec 2026: done but for stage b, ε_∞ and the slab, running)

- **A0d read 7 Dec:** ALGO = Normal is the same calculation as All and 1.36× faster, adopted; the revPBE0 cell takes
  2.06 h on 12 ranks; Phase A's periodic set projects at 962 h; def2-QZVPPD on 32 molecules 0.92 h.

Vadic's decisions of 5 Dec: the truth for Phase A is revPBE0-D3 for everything; the periodic code is VASP
(`VASP/6.5.1-intel-2025b`, CPU only), standard PBE PAW set; clusters stay in PySCF. A0 (`notes/e4-a0-plan.md`, a dry
run, not a test) fixes VASP's cutoff, measures revPBE0's cost on a 64-molecule cell, and checks that VASP and PySCF agree
on the clusters' interaction, the monomer's dipole and α_zz within bands fixed before the runs.

- **Entry point:** `scripts/e4_a0.py` — `structures`, `vasp-inputs --potcars DIR`, `pyscf`, `read`.
- **Batch scripts:** `run_e4_a0_vasp.sbatch` (stage a; then `STAGE=b` for ε_∞ and the slab), `run_e4_a0_pyscf.sbatch`.
  On Niflheim VASP needs `module use /home/modules/energy/modules/all` first, `mpiexec ... < /dev/null` inside a
  `while read` loop, and PySCF is in the `qm` env.
- **Stage a read 5 Dec** (`results/e4_a0/SUMMARY.md`, ba019a5): outside the bands in both bases, so by the registered
  rule the clusters move to VASP. Before acting on it, an exploratory check (`notes/e4-a0-plan.md` §5, its branches
  fixed before it runs): VASP again with the hard PAW sets O_h/H_h at 1000 eV, and with the standard sets in a 25 Å box
  (`vasp-inputs --variant hard | box25`, `run_e4_a0_paw.sbatch`; `read` prints them beside the verdict).
- **The check, read 6 Dec** (job 11407574): the hard sets put VASP inside every band against both PySCF bases. The
  25 Å box changes nothing, so the gap was the standard PAW sets. §5's first branch: proposed to Vadic, VASP with the
  hard sets for the periodic labels and the clusters in PySCF. Awaiting his decision. The hard sets cost about 3× on
  cluster6 (peak 110 GB). Stage b (ε_∞, the slab) has not run: 11407254 was cancelled.
- **D3** is added after, from one implementation for both codes; its damping is still to be fixed.
- **Next in the code:** v0.0.52 (9 Dec) puts the range-separated near term in periodic cells
  (`notes/e4-a1-code.md`); next, slabs under a field with the dipole correction (v0.0.53, after A0's stage b is read),
  then the ion pins and the charged slab.
- **A0c** (Vadic's decisions of 6 Dec: the hard sets for the periodic labels, the clusters in PySCF, def2-TZVPPD with
  a check on a 16-molecule cluster; `notes/e4-a0-plan.md` §6, rules fixed before its runs): `vasp-inputs --variant
  hard_cell` (`run_e4_a0c_vasp.sbatch`, stage a then `STAGE=b`), `pyscf --only monomer_df,cut16_df`
  (`run_e4_a0c_pyscf.sbatch`); `read` prints the adopted cutoff, PRECFOCK, basis and the projected cost.
- **A0c stage a read 6 Dec** (`results/e4_a0/SUMMARY.md`): 1000 eV, PRECFOCK Normal (Fast outside), clusters in
  def2-QZVPPD (TZVPPD 0.0166 off, outside 0.013); the revPBE0 cell 2.8 h on 12 ranks, Phase A projected at 1307 h.
  Next: stage b, after writing its inputs again with `--precfock_b Normal`. On Niflheim the scripts are `.sh`
  (`run_e4_a0c_vasp.sh`); `xeon24el9_512` (priority factor 5000) starts 12-rank jobs far sooner than `xeon24el9`.
- **A0d** (`notes/e4-a0-plan.md` §7): stage c, the revPBE0 cell with ALGO = Normal (`STAGE=c`); then stage b as two
  jobs (`STAGE=b_slab`, `STAGE=b_eps`, inputs written with `--precfock_b Normal` and `--algo_b` as stage c decides);
  def2-QZVPPD on 32 molecules (`pyscf --only cut32_df --bases def2-qzvppd`, `run_e4_a0d_pyscf.sbatch`, a 512 GB node).

## E4 job 20 (read 5 Dec 2026; results on GitHub 2d8c147)

All seven readings hold: the range-separated response is the model's form from here; rs_calibrated is the candidate
for Phase B (Vadic's decision).

The range-separated response, registered 4 Dec before any training (`notes/e4-job20-preregistration.md`, v0.0.51).
Job 19's size-dependent over-binding is E₀ failing to extrapolate its cancellation of the response's near-field energy.
`Rung.bf_near_on / bf_near_off` takes the read-out's response to the near sources alone (5–6 Å, whole molecules) off the
energy; the dipoles and the polarisability are unchanged by construction.

- **Rung:** `M_16C2pm_us_d20_rs` (`scripts/e4_water.py`). **Arms:** rs (job 19's "ours" read-out held), rs_calibrated
  (job 19's "calibrated" read-out held), seeds 0 and 1: `configs/e4_job20.yaml`, `e4_job20c.yaml`, with
  `job18.readout_from` (`e4_job18.held_matched`: nothing is matched; it needs job 19's `matched_*.pkl` caches).
- **Readings:** K20.0–K20.6 (`scripts/e4_job20.py read`, NumPy): T0; the training fit; the leftover over the dagger at
  32; T8 at 32; T8b (job 17's single clusters of 8 and 16, never read before); T1 and T2 unchanged; the MACE family.
- **Batch scripts:** `run_e4_job20_train.sbatch` (4 × 3090), then `run_e4_job20_read.sbatch` (CPU; into
  `results/e4_job19_harness`).

## E4 job 19 (read 4 Dec 2026; results on GitHub e1964be)

The fair comparison: our model against the MACE family. The truth is ωB97M-V/def2-TZVPPD (PySCF), which has charge
penetration, every multipole, non-linear polarisation and VV10 dispersion. None of these is exactly in our model's form.

- **Registered on 2 Dec**, before any test label or training (`notes/e4-job19-preregistration.md`; the plan is
  `notes/e4-job19-plan.md`). The readings are T0 (separability at 1000 Å, rotation), T1 (job 17's pairs from 9 Å),
  T2 (the monomer's and the 6/16/32 test clusters' polarisability) and T8 (probes, far trimers). Never change a
  registered threshold, arm or reading after seeing results. Label anything new as exploratory.
- **Every label is done:** train (2020 clusters), match (446), test_small 522, test_medium 124, test_large 88,
  calibration 60. None failed.
- **Pins:** `results/e4_job19/pins.json` (q_H = +0.5577 e, γ = 0.4061; VV10 C₆ by atom). Polarisability is a reading,
  not a pin.
- **Arms:** ours (read-out on the far probes); ours calibrated on the 60 clusters' whole polarisability; the dagger;
  learned charges; E₀ (diagnostic); MACE; MACE-LES; MACE-LES with dipoles; both PolarMACEs; MACE-POLAR-1 M as released
  and fine-tuned for 60 epochs. Two seeds for ours, three for the learned arms.
- **Read 4 Dec:** `results/e4_job19_results/`; the over-binding's diagnosis led to job 20.

### Entry points

- `scripts/e4_job19.py`: `dryrun`, `label`, `assemble`, `assemble-test`, `read` (T0, T1, T8, T2, K19.x), `t0` and
  `decompose` (one of our runs: K19.0; the test clusters' interaction by term), `diagnose` and `read-diag` (the
  over-binding's checks: the response near and far, the training clusters' range)
- `baselines/mace/job19_read.py <model | polar-1-s/m/l>`: a MACE-family model's energies on the pairs and the test
  clusters, plus dipole and polarisability on the response set; `--t0`: K19.0
- Ours: `e4_job17.py harness --pins data/e4/job19_clusters.npz --truth data/e4/job17_wb97mv.npz --slabs none` and
  `e4_job17p.py harness --clusters data/e4/job19_clusters.npz --resp data/e4/job19_response.npz`
- Data: `data/e4/job19_clusters.npz`, `probes_wb97mv.npz`, `job17_wb97mv.npz`, `job19_test_truth.npz`,
  `job19_response.npz/.extxyz`; MACE `job19_{train,valid}.extxyz`
- Batch scripts: `run_e4_job19_read.sbatch` (CPU), `run_e4_job19_timing.sbatch`, `run_e4_job19_label*.sbatch`

## Cluster rules (Niflheim): always follow these

- **Scheduling priority is very low, so request the minimum** cores, memory, time and GPUs. Size requests from measured
  costs (job 19 plan §9: e.g. test_medium peaked at 26–38 GB, test_large at 198–289 GB), not from guesses.
- **CPU before GPU.** Before proposing any GPU job, say why CPU isn't reasonable. Already settled: the readings run on
  CPUs. Our arms train on Niflheim's 3090s (the L-BFGS stage's wall-clock limit binds on CPUs). The MACE family trains
  on Vadic's laptop GPU (README: "Job 19, the MACE family on the laptop GPU").
- **No heavy compute on the login node.** Run imports, tiny tests and file inspection there. Everything else goes
  through `sbatch`.
- **Submit with `sbatch` without asking** (Vadic's standing permission of 7 Dec 2026), within the rules above, then
  say what was submitted (job id, partition, request) and why. A1's jobs keep the limits of `notes/e4-a1-runbook.md`
  §1. A failed run is fixed and resubmitted the same way, sized from the failure.
- **Ask before** `scancel` or anything that deletes results or labels.
- **Commit and push only when asked.** Push to `main` after `git pull --ff-only`; never force-push. If the pull
  conflicts, stop and show Vadic. A1's session pushes A1's files without asking (the runbook's §1).
