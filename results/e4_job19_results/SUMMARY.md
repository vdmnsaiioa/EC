# E4 job 19: results (4 Dec 2026)

Every arm is trained and read: the ten runs of our arms and the MACE family's 18, beside MACE-POLAR-1 S, M and L as
released. `scripts/e4_job19.py read` was run on 4 Dec 14:20 at 4881f78 (v0.0.50 with the timing job's script), on
Niflheim's login node; its output is `read/read_20261204_1420.txt` and `read/readings.json`. The registered readings
and their bands are `notes/e4-job19-preregistration.md` §5; the predictions quoted below are its table's. The model
weights (`*.params.pkl`, `*_stagetwo.model`) stay on Niflheim and are not in git.

MACE-POLAR-1 S and L as released are read beside (preregistration §2), not in the registered readings; they are
marked *beside* below.

## The registered readings

| | band | result | predicted |
|---|---|---|---|
| K19.0a | T0a ≤ 10⁻³, every arm, seed by seed | holds for ours, calibrated, the dagger, learned charges, E₀, lesdip, MACE, MACE-LES; **fails** for polarmace1, polarmace, MACE-POLAR-1 M (released and fine-tuned) | as predicted; MACE-LES (uncertain) holds |
| K19.0b | T0b ≤ 10⁻⁶, every arm, seed by seed | holds for ours, calibrated, the dagger, learned charges, E₀, lesdip, MACE, MACE-LES, polarmace; **fails** for polarmace1 and MACE-POLAR-1 M (released and fine-tuned) | as predicted |
| K19.1 | ours, T1 ≤ 0.10, every gap from 9 Å, both seeds | **holds**: worst 0.065 | holds (~60 %) |
| K19.2 | the dagger, T1 ≥ 0.15 | **holds**: lowest 0.284 | holds |
| K19.3 | ours below the best learned arm, every gap from 9 Å | **holds**: ours 0.065, 0.061, 0.058, 0.057, 0.056, 0.056 against 0.069 (polar-1-m_ft), 0.076, 0.094 (polar-1-m), 0.099, 0.106, 0.116 (lesdip) at 9, 12, 16, 20, 25, 30 Å | holds (~75 %) |
| K19.4 | ours, T2 ≤ 0.10, every group, both seeds | **fails**: worst 0.103 (the 32-molecule clusters) | holds (~65 %) |
| K19.5 | the better PolarMACE (polarmace1, the lower T1), T2 ≤ 0.10, every group | **fails**: worst 0.619 (the monomer) | fails |
| K19.6 | calibrated: T1 and T2 ≤ 0.10 | **holds**: T1 worst 0.044, T2 worst 0.010 | holds (~55 %) |

Beside: MACE-POLAR-1 L fails T0a and T0b; S fails T0a and holds T0b.

**The gate (§8), read as written.** K19.4 fails, so "Toward B" (K19.1 and K19.4 hold) is not met, and the branch is
"K19.1 or K19.4 fails". The pivot signal is not met: polarmace1 and the fine-tuned MACE-POLAR-1 fail T0.

## The readings

**T1**, job 17's pairs: relative rmse of the interaction by gap, seed mean. The reference's rms (kcal/mol): 7 Å 0.3955,
9 0.2900, 12 0.1704, 16 0.0956, 20 0.0592, 25 0.0357, 30 0.0232.

| arm | seeds | 7 Å | 9 Å | 12 Å | 16 Å | 20 Å | 25 Å | 30 Å |
|---|---|---|---|---|---|---|---|---|
| ours | 2 | 0.075 | 0.065 | 0.061 | 0.058 | 0.057 | 0.056 | 0.056 |
| ours calibrated | 2 | 0.058 | 0.044 | 0.041 | 0.039 | 0.039 | 0.038 | 0.038 |
| the dagger | 2 | 0.288 | 0.285 | 0.284 | 0.285 | 0.287 | 0.288 | 0.290 |
| learned charges | 2 | 0.245 | 0.275 | 0.267 | 0.265 | 0.265 | 0.266 | 0.267 |
| E₀ | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| MACE | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| MACE-LES | 3 | 0.260 | 0.278 | 0.269 | 0.270 | 0.275 | 0.288 | 0.305 |
| lesdip | 3 | 0.152 | 0.126 | 0.105 | 0.098 | 0.099 | 0.106 | 0.116 |
| polarmace | 3 | 0.270 | 0.744 | 1.156 | 2.037 | 3.352 | 5.720 | 9.032 |
| polarmace1 | 3 | 0.115 | 0.279 | 0.349 | 0.478 | 0.667 | 1.024 | 1.555 |
| MACE-POLAR-1 M, released | 1 | 0.080 | 0.076 | 0.076 | 0.094 | 0.122 | 0.170 | 0.235 |
| MACE-POLAR-1 M, fine-tuned | 3 | 0.074 | 0.069 | 0.081 | 0.126 | 0.200 | 0.335 | 0.526 |
| *beside:* MACE-POLAR-1 L | 1 | 0.069 | 0.088 | 0.102 | 0.141 | 0.197 | 0.296 | 0.432 |
| *beside:* MACE-POLAR-1 S | 1 | 0.182 | 0.245 | 0.301 | 0.476 | 0.756 | 1.275 | 2.009 |

**T8**, the test clusters: error per molecule, rms (mean), kcal/mol, seed mean. The reference's interaction per
molecule: 6 −2.914, 16 −4.469, 32 −5.641.

| arm | 6 | 16 | 32 |
|---|---|---|---|
| ours | 0.071 (+0.012) | 0.262 (−0.241) | 0.465 (−0.457) |
| ours calibrated | 0.064 (+0.013) | 0.124 (−0.079) | 0.148 (−0.141) |
| the dagger | 0.048 (+0.026) | 0.052 (+0.024) | 0.164 (+0.138) |
| learned charges | 0.057 (+0.027) | 0.068 (+0.027) | 0.193 (+0.173) |
| E₀ | 0.080 (+0.027) | 0.114 (+0.059) | 0.268 (+0.238) |
| MACE | 0.021 (+0.015) | 0.104 (+0.096) | 0.243 (+0.232) |
| MACE-LES | 0.016 (+0.010) | 0.056 (+0.052) | 0.105 (+0.100) |
| lesdip | 0.042 (+0.025) | 0.139 (+0.129) | 0.259 (+0.250) |
| polarmace | 0.023 (+0.018) | 0.291 (+0.288) | 0.731 (+0.725) |
| polarmace1 | 0.015 (+0.011) | 0.048 (+0.042) | 0.107 (+0.101) |
| MACE-POLAR-1 M, released | 0.034 (−0.030) | 0.027 (−0.024) | 0.010 (−0.006) |
| MACE-POLAR-1 M, fine-tuned | 0.012 (+0.010) | 0.038 (+0.038) | 0.067 (+0.067) |
| *beside:* MACE-POLAR-1 L | 0.023 (−0.016) | 0.024 (−0.020) | 0.017 (−0.014) |
| *beside:* MACE-POLAR-1 S | 0.042 (−0.001) | 0.057 (−0.032) | 0.025 (−0.018) |

**T2**, the isotropic polarisability: relative rms error by group, seed mean (per molecule, model / reference, Å³).
The dagger, learned charges, E₀, MACE, MACE-LES and lesdip have no response: 1.000 by construction.

| arm | monomer | test 6 | test 16 | test 32 |
|---|---|---|---|---|
| ours | 0.097 (1.591/1.451) | 0.050 (1.477/1.457) | 0.058 (1.516/1.447) | 0.103 (1.581/1.441) |
| ours calibrated | 0.010 (1.466/1.451) | 0.004 (1.458/1.457) | 0.005 (1.453/1.447) | 0.010 (1.455/1.441) |
| polarmace | 0.976 (0.035) | 0.675 (0.475) | 0.556 (0.927) | 0.878 (1.518) |
| polarmace1 | 0.619 (0.553) | 0.452 (0.800) | 0.373 (1.025) | 0.415 (1.234) |
| MACE-POLAR-1 M, released | 0.721 (0.406) | 0.448 (0.804) | 0.411 (0.853) | 0.357 (0.926) |
| MACE-POLAR-1 M, fine-tuned | 0.448 (0.801) | 0.173 (1.206) | 0.129 (1.261) | 0.079 (1.327) |
| *beside:* MACE-POLAR-1 L | 0.696 (0.441) | 0.438 (0.818) | 0.358 (0.930) | 0.283 (1.033) |
| *beside:* MACE-POLAR-1 S | 1.004 (−0.006) | 1.030 (−0.044) | 1.040 (−0.058) | 1.055 (−0.079) |

**T0**, label-free, kcal/mol, seed by seed: job 17's pairs at 1000 Å, the interaction's rms (band 10⁻³) / a lone
molecule in 8 orientations, its energy's spread (band 10⁻⁶).

| arm | T0a / T0b |
|---|---|
| ours | 1.2e-06 / 9.7e-13 (both seeds) |
| ours calibrated | 1.2e-06 / 9.7e-13, 9.1e-13 |
| the dagger | 9.3e-07 / 9.7e-13 (both) |
| learned charges | 1.0e-06, 9.6e-07 / 3.6e-13, 1.3e-13 |
| E₀ | 1.5e-14, 1.7e-14 / 4.2e-14, 2.2e-13 |
| MACE | 3.3e-14 – 4.1e-14 / 9.1e-15 – 1.0e-14 |
| MACE-LES | 3.5e-05, 4.7e-05, 1.6e-04 / 2.0e-14 – 3.1e-14 |
| lesdip | 7.6e-06, 4.6e-06, 1.3e-05 / 3.1e-14 – 6.1e-14 |
| polarmace | **4.4e-02, 5.9e-01, 1.2e-01** / 3.1e-14 – 6.1e-14 |
| polarmace1 | **2.1e-02, 5.4e-02, 5.3e-02** / **1.8e-02, 1.5e-02, 1.2e-02** |
| MACE-POLAR-1 M, released | **4.5e-03** / **6.0e-03** |
| MACE-POLAR-1 M, fine-tuned | **1.4e-02** (all three) / **6.5e-03 – 6.6e-03** |
| *beside:* MACE-POLAR-1 L | 1.0e-02 / 5.7e-03 |
| *beside:* MACE-POLAR-1 S | 5.6e-02 / 1.4e-07 |

**The test clusters by term** (ours and the arms that share its terms), per molecule, kcal/mol, seed mean: printed in
`read/read_20261204_1420.txt`. Ours' over-binding at 32 molecules (−0.457) sits with a response of −3.202 (mutual
−0.213); the calibrated arm's response there is −2.965 (mutual −0.167) and its error −0.141.

## Our arms (Niflheim, `sm3090el9_devel` RTX 3090s)

| arm | rung | seed 0 | seed 1 |
|---|---|---|---|
| ours | M_16C2pm_us_d20 (`results/e4_job19`) | 4075 s; training E rms 0.0310 | 4267 s; 0.0315 |
| ours calibrated | M_16C2pm_us_d20 (`results/e4_job19c`) | 4195 s; 0.0298; calibration clusters' response 0.9999 (trace) | 4330 s; 0.0295; 0.9999 |
| the dagger | M_16pm_us_d20 | 3081 s; 0.0173 | 3419 s (autotuner off); 0.0171 |
| learned charges | M_1w100 | 0.0204 | 0.0193 |
| E₀ alone | M_inf | 0.0453 | 0.0468 |

Training energy rms in kcal/mol per molecule. Files: `ours/e4_job19/*.json`, `ours/e4_job19c/*.json` (each run's
training-time readings), `ours/e4_job19/pins.json`, `ours/e4_job19/readings_released.json`, `ours/harness/` (the
harness outputs behind T1, T2, T0 and the terms), and the Slurm logs in `ours/logs/`.

- **The training logs print `nan`** for the test clusters, the far probes' non-additivity and the T5 slope. The test
  clusters' `nan` is only the labels' absence at training time (`read` gives T8 from the same energies). Whether the
  far probes' and T5's `nan` are expected has not been checked.
- **"of MB-pol's"** in the calibrated runs' training logs is job 18's label, changed to "of the truth's" in v0.0.50.
- **Out-of-memory history.** Job 11395180 (tasks 0–4) trained and saved every run, then was killed at 16 GB while
  reading in the same process. Tasks 0–1 were read again in 11395915 (24 GB); tasks 2–4 hung the same way in 11396256
  (cancelled) and were read in 11396273 with `XLA_FLAGS=--xla_gpu_autotune_level=0`. **The dagger's seed 1 is the one
  run of our arms trained with the autotuner off.**
- **Code.** Tasks 0–1 trained at 185fa4d, tasks 2–5 at c4ee2b6, each with the then-uncommitted changes in
  `code_state_niflheim_uncommitted.diff` (committed since in v0.0.50, bbfa5e2).
- **Harness runs** (all on xeon24el9 CPUs, `JAX_PLATFORMS=cpu`): T1 and T2 in 11396364 (tasks 1–2) and 11396416 (the
  dagger's seed 1); T0 and the terms in 11396426 (4881f78).

## The MACE family

18 trainings, the registered settings unchanged (300 epochs, stage two from 200, batches of 16, EMA, float64; the
fine-tuning 60 epochs from 40). None timed out or was restarted.

| run | where | wall time | train E / meV/atom | train F / meV/Å | valid E / meV/atom | valid F / meV/Å |
|---|---|---|---|---|---|---|
| mace s0, s1, s2 | devel 3090 | 1 h 03 min each | 0.4 | 3.8–3.9 | 0.7 | 5.8–5.9 |
| maceles s0, s1, s2 | devel 3090 | 2 h 08–2 h 11 min | 0.2 | 2.0 | 0.3 | 2.5 |
| lesdip s0, s1, s2 | devel 3090 | 2 h 06–2 h 08 min | 0.3 | 5.4–6.2 | 0.2–0.3 | 3.8–4.3 |
| polarmace s0, s1, s2 | hp (RTX 4070 Laptop) | 2 h 23–2 h 24 min | 0.1–0.2 | 2.1–2.2 | 0.2 | 2.5–2.7 |
| polarmace1 s0, s1, s2 | devel 3090 | 2 h 47–2 h 52 min | 0.1 | 1.7 | 0.1 | 1.0–1.1 |
| polar-1-m_ft s0, s1, s2 | xeon24el9, 24 cores | 9 h 58–10 h 04 min | 0.1 | 1.2 | 0.1 | 0.8 |

The final (stage-two) model's RMSE from MACE's error table, on job 19's own split; not the registered readings.

- **Where they ran.** hp (RTX 4070 Laptop, 8 GB, torch 2.5.1+cu121, mace-torch 0.3.18; the env rebuilt from
  Niflheim's `mace-polar` freeze) at the GitHub clone e4b39cd; everything else on Niflheim at c4ee2b6. The training
  files (`baselines/mace/train.sh`, `train_dipole.py`, `les.yaml`, `finetune.sh`, `finetune_data.py`) are
  byte-identical in e4b39cd, c4ee2b6 and 646e529. polar-1-m_ft did not fit in hp's 8 GB at batch 16 in float64, so ran
  on CPUs. The fixed epoch count means the hardware changes the wall time, not what each model is trained to.
- **The read.** MACE-POLAR-1 as released: 11395483 (xeon24el9, 3 Dec) and its T0 in 11396426. The trained models:
  11398576 on an RTX 3090 (`sm3090el9`, s004; `--device cuda`, float64 as on CPUs), 4 Dec 13:58–14:19, all 18 with
  their T0, ~40 s a model. hp's polarmace models were copied to Niflheim for it (md5 sums match).
- **Files.** `mace/logs/` (MACE's log of each run and hp's queue log), `mace/slurm/` (the Niflheim runs' and the
  read's Slurm logs), `mace/read/` and `mace/t0/` (`baselines/mace/job19_read.py`'s outputs for all 21 models).

## Scripts

`scripts/`: the batch scripts that produced these results (not tracked elsewhere in the repo; the mail address
removed). `run_e4_job19_train.sh` (our arms), `run_e4_job19_laptop.sh` (hp's queue), `run_e4_job19_lesdip_devel.sh`,
`run_e4_job19_mace_devel.sh`, `run_e4_job19_mace_devel2.sh`, `run_e4_job19_polar1m_ft.sh` (the MACE family on
Niflheim), `run_e4_job19_read.sh` (tasks 0–2: the released models and our arms) and `run_e4_job19_read_devel.sh` (the
trained MACE family, submitted with `-p sm3090el9 --reservation=vadim-review-jobs`).
