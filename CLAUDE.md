# EC: notes for Claude Code

Compact JAX harness (package `sseft`) for the multiscale-EFT water model, with MACE-family baselines in
`baselines/mace/`. Experiments are numbered jobs under E4. Vadic writes and pushes the code; you help him run, read and
debug it.

## Current work: E4 job 19 (status 3 Dec 2026)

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
- **Next:** train the arms, then read.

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
- **Ask before** `sbatch`, `scancel` or anything that deletes results or labels.
- **Never `git push`.** Vadic pushes himself. Commit only when asked.
