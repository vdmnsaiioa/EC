# E4 job 19: intermediary results (updated 4 Dec 2026, 13:50 CET)

**All training is done**: the ten runs of our arms and the MACE family's 18 (the last, polar-1-m_ft s2, at 04:08).
The trained MACE family is not read yet: `run_e4_job19_read.sh` task 3 (job 11398517, submitted 13:46, pending for
CPUs). `scripts/e4_job19.py read` was last run on 4 Dec 00:32, on all ten runs of our arms and MACE-POLAR-1 S/M/L as
released, so the readings below are those; K19.3 is provisional and K19.5 pending until task 3 is read. T0 and the
test clusters by term (v0.0.50) have been computed for those arms (01:22–01:34, `ours/harness/t0__*`, `decomp__*`,
`mace/t0/`) but not yet passed through `read`. The model weights (`*.params.pkl`, `*_stagetwo.model`) stay on Niflheim
and hp (the laptop) and are not in git; this patch holds only readings, logs and summaries.

## The readings (`ours/read/`: `readings.json`, and `read_20261204_0032.txt`, the printed output; `read_20261203_2350.txt` is the first read, without the dagger's seed 1)

**T1**, job 17's pairs: relative rmse of the interaction, seed mean.

| arm | 9 Å | 12 Å | 16 Å | 20 Å | 25 Å | 30 Å |
|---|---|---|---|---|---|---|
| ours | 0.065 | 0.061 | 0.058 | 0.057 | 0.056 | 0.056 |
| ours calibrated | 0.044 | 0.041 | 0.039 | 0.039 | 0.038 | 0.038 |
| the dagger | 0.285 | 0.284 | 0.285 | 0.287 | 0.288 | 0.290 |
| learned charges | 0.275 | 0.267 | 0.265 | 0.265 | 0.266 | 0.267 |
| E₀ | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| MACE-POLAR-1 M, as released | 0.076 | 0.076 | 0.094 | 0.122 | 0.170 | 0.235 |
| MACE-POLAR-1 L, as released | 0.088 | 0.102 | 0.141 | 0.197 | 0.296 | 0.432 |
| MACE-POLAR-1 S, as released | 0.245 | 0.301 | 0.476 | 0.756 | 1.275 | 2.009 |

**T8**, the test clusters: error per molecule, rms (mean), kcal/mol. The reference's interaction per molecule: 6
−2.914, 16 −4.469, 32 −5.641.

| arm | 6 | 16 | 32 |
|---|---|---|---|
| ours | 0.071 (+0.012) | 0.262 (−0.241) | 0.465 (−0.457) |
| ours calibrated | 0.064 (+0.013) | 0.124 (−0.079) | 0.148 (−0.141) |
| the dagger | 0.048 (+0.026) | 0.052 (+0.024) | 0.164 (+0.138) |
| learned charges | 0.057 (+0.027) | 0.068 (+0.027) | 0.193 (+0.173) |
| E₀ | 0.080 (+0.027) | 0.114 (+0.059) | 0.268 (+0.238) |
| MACE-POLAR-1 M | 0.034 (−0.030) | 0.027 (−0.024) | 0.010 (−0.006) |
| MACE-POLAR-1 L | 0.023 (−0.016) | 0.024 (−0.020) | 0.017 (−0.014) |
| MACE-POLAR-1 S | 0.042 (−0.001) | 0.057 (−0.032) | 0.025 (−0.018) |

**T2**, the isotropic polarisability: relative rms error (model / reference, Å³ per molecule).

| arm | monomer | test 6 | test 16 | test 32 |
|---|---|---|---|---|
| ours | 0.097 (1.591/1.451) | 0.050 (1.477/1.457) | 0.058 (1.516/1.447) | 0.103 (1.581/1.441) |
| ours calibrated | 0.010 (1.466/1.451) | 0.004 (1.458/1.457) | 0.005 (1.453/1.447) | 0.010 (1.455/1.441) |
| MACE-POLAR-1 M | 0.721 (0.406) | 0.448 (0.804) | 0.411 (0.853) | 0.357 (0.926) |
| MACE-POLAR-1 L | 0.696 (0.441) | 0.438 (0.818) | 0.358 (0.930) | 0.283 (1.033) |
| MACE-POLAR-1 S | 1.004 (−0.006) | 1.030 (−0.044) | 1.040 (−0.058) | 1.055 (−0.079) |

The dagger, learned charges and E₀ have no response: 1.000 by construction.

**The registered readings**

| | result | |
|---|---|---|
| K19.1 | holds | ours' worst T1 0.065 over both seeds, 9–30 Å (≤ 0.10) |
| K19.2 | holds | the dagger's lowest 0.284 (≥ 0.15), both seeds (they agree to the third decimal in T1) |
| K19.3 | holds, provisional | ours below the best learned arm read (MACE-POLAR-1 M as released); the trained MACE family not read yet |
| K19.4 | **fails** | ours' worst T2 0.103 over groups and seeds (≤ 0.10), at the 32-molecule clusters |
| K19.5 | pending | its arms are not all read |
| K19.6 | holds | calibrated: T1 worst 0.044, T2 worst 0.010 |

- **Ours over-binds more with size** (T8 mean +0.01 → −0.46 kcal/mol per molecule from 6 to 32 molecules); at 32 it
  is behind the dagger, learned charges and E₀. MACE-POLAR-1 stays within 0.06 at every size.
- The harness outputs behind T1 and T2 are in `ours/harness/` (read job 11396364: task 1 on x176, 7 min, 10.9 GB;
  task 2 on x147, 4 min, 9.4 GB; both xeon24el9 CPUs, `JAX_PLATFORMS=cpu`); the dagger's seed 1 in 11396416 (x114,
  1 min 19 s, 9.0 GB). 11396418, the same task on `xeon24el9_test`, found it done and wrote nothing.

## Our arms (Niflheim, `sm3090el9_devel` RTX 3090s)

| arm | rung | seed 0 | seed 1 |
|---|---|---|---|
| ours | M_16C2pm_us_d20 (`results/e4_job19`) | trained (4075 s) and read; training E rms 0.0310 | trained (4267 s) and read; 0.0315 |
| ours calibrated | M_16C2pm_us_d20 (`results/e4_job19c`) | trained (4195 s) and read; 0.0298; calibration clusters' response 0.9999 (trace) | trained (4330 s) and read; 0.0295; 0.9999 |
| the dagger | M_16pm_us_d20 | trained (3081 s) and read; 0.0173 | trained (11396273_4, autotuner off; 3419 s with its training-time readings) and read; 0.0171 |
| learned charges | M_1w100 | trained and read; 0.0204 | trained and read; 0.0193 |
| E₀ alone | M_inf | trained and read; 0.0453 | trained and read; 0.0468 |

Training energy rms in kcal/mol per molecule. Files: `ours/e4_job19/*.json`, `ours/e4_job19c/*.json` (each run's
training-time readings), `ours/e4_job19/pins.json`, `ours/e4_job19/readings_released.json`, and the Slurm logs in
`ours/logs/`.

- **The training logs print `nan`** for the test clusters, the far probes' non-additivity and the T5 slope. The test
  clusters' `nan` is only the labels' absence at training time: `e4_job19.py read` gives T8 from the same energies
  (above). Whether the far probes' and T5's `nan` are expected has not been checked.
- **"of MB-pol's" in the calibrated runs' line** (the training logs) was a label hard-coded in `scripts/e4_job18.py`
  from job 18; v0.0.50 changed it to "of the truth's". Job 19's calibration labels are ωB97M-V.
- **Out-of-memory history.** Job 11395180 (tasks 0–4) trained and saved every run, then was killed at 16 GB while
  reading in the same process (an XLA slow-operation alarm first in each). Tasks 0–1 were read again in 11395915
  (24 GB). Tasks 2–4 hung the same way in 11396256 (cancelled) and were read in 11396273 with
  `XLA_FLAGS=--xla_gpu_autotune_level=0` (24 GB, 3 min, 2.6 GB), as `no_gpu_autotune()` in `scripts/e4_job17.py`
  does for the harness. **The dagger's seed 1 is the one run of our arms trained with the autotuner off.**
- **Code.** Tasks 0–1 trained at 185fa4d, tasks 2–5 at c4ee2b6 (185fa4d rebased onto 5b16e5c; `scripts/e4_job18.py`
  is the same in both), each with the uncommitted changes in `code_state_niflheim_uncommitted.diff`. The read used the
  same: on GitHub's e4b39cd, `load_arms()` in `scripts/e4_job19.py` stops on the `*.fit.json` checkpoints (its regex
  returns None); the uncommitted change skips them. **Those changes are committed since v0.0.50 (bbfa5e2)**, so the
  diff is history now.
- **T0 and the test clusters by term** (v0.0.50, read job 11396426 at 4881f78, 01:22–01:34 on x167): `t0__*.json` and
  `decomp__*.json` in `ours/harness/` for all ten runs, `mace/t0/polar-1-{s,m,l}.npz` for MACE-POLAR-1 as released;
  logs in `ours/logs/e4_job19_read_11396426_*.out`. Not yet in a `read`.

## The MACE family

18 trainings, **all finished** (the last at 4 Dec 04:08), the registered settings unchanged (300 epochs, stage two from
200, batches of 16, EMA, float64; the fine-tuning 60 epochs from 40). None timed out or was restarted. Where each ran:

- **hp** (RTX 4070 Laptop, 8 GB, driver 595.99.02, torch 2.5.1+cu121, mace-torch 0.3.18; the env rebuilt from
  Niflheim's `mace-polar` freeze): polarmace s0–s2. Copied to Niflheim's `results/e4_job19_mace/` on 4 Dec 13:45
  (without `checkpoints/`; the `_stagetwo.model` md5 sums match) for the read.
- **Niflheim's devel RTX 3090s**: lesdip s0–s2 (11396044), mace s0–s2 and maceles s2 (11396260), polarmace1 s0–s2 and
  maceles s0–s1 (11396356; moved from hp's queue at 23:32, as s004's reservation node is draining for maintenance).
- **Niflheim's xeon24el9 CPUs**: polar-1-m_ft s0–s2 (11395968); it did not fit in hp's 8 GB at batch 16 in float64,
  with or without `expandable_segments`.

Finished, the final (stage-two) model's RMSE from MACE's error table:

| run | where | wall time | train E / meV/atom | train F / meV/Å | valid E / meV/atom | valid F / meV/Å |
|---|---|---|---|---|---|---|
| polarmace_job19_s0 | hp | 2 h 23 min | 0.2 | 2.2 | 0.2 | 2.6 |
| polarmace_job19_s1 | hp | 2 h 24 min | 0.1 | 2.1 | 0.2 | 2.5 |
| lesdip_job19_s0 | devel 3090 | 2 h 06 min | 0.3 | 6.1 | 0.3 | 4.0 |
| lesdip_job19_s1 | devel 3090 | 2 h 07 min | 0.3 | 6.2 | 0.3 | 3.8 |
| mace_job19_s0 | devel 3090 | 1 h 03 min | 0.4 | 3.8 | 0.7 | 5.8 |
| mace_job19_s1 | devel 3090 | 1 h 03 min | 0.4 | 3.8 | 0.7 | 5.9 |
| mace_job19_s2 | devel 3090 | 1 h 03 min | 0.4 | 3.9 | 0.7 | 5.9 |
| lesdip_job19_s2 | devel 3090 | 2 h 08 min | 0.3 | 5.4 | 0.2 | 4.3 |
| polarmace_job19_s2 | hp | 2 h 24 min | 0.1 | 2.2 | 0.2 | 2.7 |
| maceles_job19_s0 | devel 3090 | 2 h 11 min | 0.2 | 2.0 | 0.3 | 2.5 |
| maceles_job19_s1 | devel 3090 | 2 h 10 min | 0.2 | 2.0 | 0.3 | 2.5 |
| maceles_job19_s2 | devel 3090 | 2 h 08 min | 0.2 | 2.0 | 0.3 | 2.5 |
| polarmace1_job19_s0 | devel 3090 | 2 h 47 min | 0.1 | 1.7 | 0.1 | 1.0 |
| polarmace1_job19_s1 | devel 3090 | 2 h 51 min | 0.1 | 1.7 | 0.1 | 1.1 |
| polarmace1_job19_s2 | devel 3090 | 2 h 52 min | 0.1 | 1.7 | 0.1 | 1.0 |
| polar-1-m_ft_job19_s0 | xeon24el9, 24 cores | 10 h 04 min | 0.1 | 1.2 | 0.1 | 0.8 |
| polar-1-m_ft_job19_s1 | xeon24el9, 24 cores | 9 h 59 min | 0.1 | 1.2 | 0.1 | 0.8 |
| polar-1-m_ft_job19_s2 | xeon24el9, 24 cores | 9 h 58 min | 0.1 | 1.2 | 0.1 | 0.8 |

These are training and validation errors on job 19's own split, not the registered readings: those come from task 3
and `read`.

Files: `mace/logs/<run>_run-<seed>.log` (MACE's log of each run, all 18), `mace/logs/hp_queue.log` (hp's queue),
`mace/slurm/` (the Niflheim runs' Slurm logs, with the commit, node, GPU and run time), `mace/read/polar-1-{s,m,l}.npz`
(`baselines/mace/job19_read.py` on MACE-POLAR-1 as released, run 3 Dec 16:11–16:27) and `mace/t0/` (its T0, 4 Dec
01:22–01:26). The trained models have not been read yet: `run_e4_job19_read.sh` task 3, job 11398517 (24 cores,
24 GB, 6 h; ~1.5–3 h expected from task 0's 2–14 min a model).

- hp's runs used the GitHub clone at e4b39cd; Niflheim's MACE runs all used c4ee2b6 (their Slurm logs). The training
  files are also unchanged from c4ee2b6 to 646e529 (v0.0.50). `baselines/mace/train.sh`,
  `train_dipole.py`, `les.yaml`, `finetune.sh` and `finetune_data.py` are byte-identical in both.
- hp's GPU utilisation went from ~46 % to ~70–100 % after the power profile was switched from power-saver to
  performance (polarmace1: 45 → 33 s an epoch in the 2-epoch timing).
