# E4 job 19: intermediary results (3 Dec 2026, 23:15 CET)

A snapshot taken while training is still running. Nothing here is a registered reading yet: `scripts/e4_job19.py read`
(T0, T1, T2, T8, K19.x) has not been run. The model weights (`*.params.pkl`, `*_stagetwo.model`) stay on Niflheim and
hp (the laptop) and are not in git; this patch holds only readings, logs and summaries.

## Our arms (Niflheim, `sm3090el9_devel` RTX 3090s)

| arm | rung | seed 0 | seed 1 |
|---|---|---|---|
| ours | M_16C2pm_us_d20 (`results/e4_job19`) | trained (4075 s) and read; training E rms 0.0310 | trained (4267 s) and read; 0.0315 |
| ours calibrated | M_16C2pm_us_d20 (`results/e4_job19c`) | trained (4195 s) and read; 0.0298; calibration clusters' response 0.9999 (trace) | trained (4330 s) and read; 0.0295; 0.9999 |
| the dagger | M_16pm_us_d20 | trained (3081 s) and read; 0.0173 | **training** (job 11396273_4, since 23:05) |
| learned charges | M_1w100 | trained and read; 0.0204 | trained and read; 0.0193 |
| E₀ alone | M_inf | trained and read; 0.0453 | trained and read; 0.0468 |

Training energy rms in kcal/mol per molecule. Files: `ours/e4_job19/*.json`, `ours/e4_job19c/*.json` (each run's
readings), `ours/e4_job19/pins.json`, `ours/e4_job19/readings_released.json`, and the Slurm logs in `ours/logs/`.

- **The test clusters' errors, the far probes' non-additivity and the T5 slope print `nan`** in every run. The test
  labels enter at `e4_job19.py read` (`job19_test_truth.npz`), so the test clusters' `nan` is expected; whether the far
  probes' and T5's are has not been checked.
- **"of MB-pol's" in the calibrated runs' line is a label hard-coded in `scripts/e4_job18.py` (lines 528, 705)** from
  job 18. Job 19's calibration labels are ωB97M-V; confirm the 0.9999 is against those.
- **Out-of-memory history.** Job 11395180 (tasks 0–4) trained and saved every run, then was killed at 16 GB while
  reading in the same process (an XLA slow-operation alarm first in each). Tasks 0–1 were read again in 11395915
  (24 GB). Tasks 2–4 hung the same way in 11396256 (cancelled) and were read in 11396273 with
  `XLA_FLAGS=--xla_gpu_autotune_level=0` (24 GB, 3 min, 2.6 GB), as `no_gpu_autotune()` in `scripts/e4_job17.py`
  does for the harness. **The dagger's seed 1 is the one run of our arms trained with the autotuner off.**
- **Code.** Tasks 0–1 trained at 185fa4d, tasks 2–5 at c4ee2b6 (185fa4d rebased onto 5b16e5c; `scripts/e4_job18.py`
  is the same in both), each with the uncommitted changes in `code_state_niflheim_uncommitted.diff` (the `.fit.json`
  skips and the harness's autotuner switch).

## The MACE family

18 trainings, the registered settings unchanged (300 epochs, stage two from 200, batches of 16, EMA, float64; the
fine-tuning 60 epochs from 40). Where each runs: polarmace, polarmace1 and maceles s0–s1 on **hp** (RTX 4070 Laptop,
8 GB, driver 595.99.02, torch 2.5.1+cu121, mace-torch 0.3.18; the env rebuilt from Niflheim's `mace-polar` freeze);
lesdip, mace and maceles s2 on **Niflheim's devel RTX 3090s**; polar-1-m_ft on **Niflheim's xeon24el9 CPUs** (it did
not fit in hp's 8 GB at batch 16 in float64, with or without `expandable_segments`).

Finished, the final (stage-two) model's RMSE from MACE's error table:

| run | where | wall time | train E / meV/atom | train F / meV/Å | valid E / meV/atom | valid F / meV/Å |
|---|---|---|---|---|---|---|
| polarmace_job19_s0 | hp | 2 h 23 min | 0.2 | 2.2 | 0.2 | 2.6 |
| polarmace_job19_s1 | hp | 2 h 24 min | 0.1 | 2.1 | 0.2 | 2.5 |
| lesdip_job19_s0 | devel 3090 | 2 h 06 min | 0.3 | 6.1 | 0.3 | 4.0 |
| lesdip_job19_s1 | devel 3090 | 2 h 07 min | 0.3 | 6.2 | 0.3 | 3.8 |

Running at the snapshot: polarmace s2 (hp), lesdip s2, mace s0–s2, maceles s2 (devel), polar-1-m_ft s0–s2 (CPUs,
epoch ~28 of 60). Queued on hp: polarmace1 s0–s2, maceles s0–s1.

Files: `mace/logs/<run>_run-<seed>.log` (MACE's log of each finished run), `mace/logs/hp_queue.log` (hp's queue), and
`mace/read/polar-1-{s,m,l}.npz` (`baselines/mace/job19_read.py` on MACE-POLAR-1 as released, run 3 Dec 16:11–16:27).
The trained models have not been read yet.

- hp's runs used the GitHub clone at e4b39cd; Niflheim's MACE runs used c4ee2b6. `baselines/mace/train.sh`,
  `train_dipole.py`, `les.yaml`, `finetune.sh` and `finetune_data.py` are byte-identical in both.
- hp's GPU utilisation went from ~46 % to ~70–100 % after the power profile was switched from power-saver to
  performance (polarmace1: 45 → 33 s an epoch in the 2-epoch timing).
