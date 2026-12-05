# E4 job 20: results (5 Dec 2026)

Both arms of the range-separated response, two seeds each, are trained and read. `scripts/e4_job20.py read` was run on
5 Dec 01:18 at 6b132ef (v0.0.51), on Niflheim's login node; its output is `read/read_20261205_0118.txt` and
`read/readings.json`. The registered readings and their bands are `notes/e4-job20-preregistration.md` §4; the
predictions quoted below are its table's. Job 19's arms and the MACE family are read from job 19's files, unchanged.
The model weights (`*.params.pkl`) stay on Niflheim and are not in git.

## The registered readings

| | band | result | predicted |
|---|---|---|---|
| K20.0 | T0a ≤ 10⁻³ and T0b ≤ 10⁻⁶, both RS arms, seed by seed | **holds**: rs and rs_calibrated, T0a 1.2e-06, T0b 9.7e-13 | holds |
| K20.1 | the training fit ≤ 0.022, each RS arm | **holds**: rs 0.0163, rs_calibrated 0.0164 | holds (~80 %); expected 0.017–0.021 |
| K20.2 | the leftover at 32 ≤ half the held arm's, in size | **holds**: rs −0.103 against ours' −0.594 (band 0.297); rs_calibrated −0.080 against calibrated's −0.279 (band 0.139) | holds (~60 %); rs expected −0.05 to −0.25 |
| K20.3 | rs, T8 rms at 32 ≤ 0.5 × ours' (0.233) | **holds**: 0.048 against ours' 0.465 | holds (~75 %) |
| K20.4 | rs, T8b rms at 16 ≤ 0.6 × ours' (0.154) | **holds**: 0.050 against ours' 0.257 | holds (~75 %) |
| K20.5 | T1 at every gap, T2 in every group, against the held arm, within 10⁻⁶ | **holds**: rs T1 3.0e-11, T2 3.5e-12; rs_calibrated T1 4.8e-11, T2 9.2e-14 | holds |
| K20.6 | the better RS arm, T8 rms at 32 ≤ 0.15 | **holds**: rs 0.048 (rs_calibrated 0.064) | holds (~55 %) |

**What follows (§4, read as written).** K20.1–K20.4 hold: "the range-separated response is the model's form from
here: Phase A's periodic part and Phase B". Whether Phase B also takes the calibrated matching is Vadic's decision,
read beside through rs_calibrated (below). K20.6: rs's T8 rms at 32 is below every trained MACE-family arm's (best
polar-1-m_ft 0.067, MACE-LES 0.105, polarmace1 0.107).

## The readings

**The training fit**: energy rmse per molecule (kcal/mol), seed mean [seeds].

| arm | fit |
|---|---|
| ours | 0.0312 [0.0310, 0.0315] |
| ours calibrated | 0.0297 [0.0298, 0.0295] |
| the dagger | 0.0172 [0.0173, 0.0171] |
| learned charges | 0.0198 [0.0204, 0.0193] |
| E₀ | 0.0461 [0.0453, 0.0468] |
| **rs** | **0.0163** [0.0162, 0.0164] |
| **rs_calibrated** | **0.0164** [0.0161, 0.0167] |

**T8**, job 18's test clusters: error per molecule, rms (mean), kcal/mol, seed mean. Job 19's arms and the MACE
family as in job 19's results.

| arm | 6 | 16 | 32 |
|---|---|---|---|
| ours | 0.071 (+0.012) | 0.262 (−0.241) | 0.465 (−0.457) |
| ours calibrated | 0.064 (+0.013) | 0.123 (−0.079) | 0.148 (−0.141) |
| the dagger | 0.048 (+0.026) | 0.051 (+0.024) | 0.164 (+0.138) |
| learned charges | 0.057 (+0.027) | 0.068 (+0.027) | 0.193 (+0.173) |
| E₀ | 0.080 (+0.027) | 0.114 (+0.059) | 0.268 (+0.238) |
| **rs** | **0.034 (+0.019)** | **0.049 (+0.021)** | **0.048 (+0.035)** |
| **rs_calibrated** | **0.034 (+0.019)** | **0.047 (+0.023)** | **0.064 (+0.057)** |
| MACE | 0.021 (+0.015) | 0.104 (+0.095) | 0.243 (+0.232) |
| MACE-LES | 0.016 (+0.010) | 0.056 (+0.052) | 0.105 (+0.100) |
| lesdip | 0.042 (+0.025) | 0.139 (+0.129) | 0.259 (+0.250) |
| polarmace | 0.023 (+0.018) | 0.290 (+0.288) | 0.731 (+0.725) |
| polarmace1 | 0.015 (+0.011) | 0.048 (+0.042) | 0.107 (+0.101) |
| MACE-POLAR-1 M, released | 0.034 (−0.030) | 0.027 (−0.024) | 0.010 (−0.006) |
| MACE-POLAR-1 M, fine-tuned | 0.012 (+0.010) | 0.038 (+0.038) | 0.067 (+0.067) |
| *beside:* MACE-POLAR-1 L | 0.023 (−0.016) | 0.024 (−0.020) | 0.017 (−0.014) |
| *beside:* MACE-POLAR-1 S | 0.042 (−0.001) | 0.057 (−0.032) | 0.025 (−0.018) |

**T8b**, job 17's single clusters (24 a size, A and B each once): error per molecule, rms (mean), kcal/mol, seed
mean. The first read of this set, for any arm.

| arm | 8 | 16 |
|---|---|---|
| ours | 0.092 (−0.026) | 0.257 (−0.238) |
| ours calibrated | 0.081 (+0.004) | 0.110 (−0.088) |
| the dagger | 0.043 (+0.012) | 0.091 (+0.057) |
| learned charges | 0.036 (−0.001) | 0.118 (+0.075) |
| E₀ | 0.073 (−0.007) | 0.168 (+0.093) |
| **rs** | **0.038 (+0.017)** | **0.050 (+0.035)** |
| **rs_calibrated** | **0.038 (+0.017)** | **0.054 (+0.039)** |
| MACE | 0.017 (+0.011) | 0.096 (+0.081) |
| MACE-LES | 0.018 (+0.013) | 0.053 (+0.047) |
| lesdip | 0.048 (+0.012) | 0.125 (+0.103) |
| polarmace | 0.063 (+0.059) | 0.278 (+0.273) |
| polarmace1 | 0.016 (+0.011) | 0.054 (+0.046) |
| MACE-POLAR-1 S, M, L, M fine-tuned | **not valid** (see below) | **not valid** |

- **MACE-POLAR-1's T8b is not valid.** The read prints ~47 963 kcal/mol per molecule for all four (released S, M, L
  and M fine-tuned). Their `baselines/mace/job19_read.py` files store **total** energies (`n8_E_A` ≈ −16 640 eV for 8
  molecules, i.e. −76.4 hartree a molecule), the trained MACE family's interaction energies (≈ −0.7 eV).
  `e4_job20.py`'s `t8b_arms` uses `E_A` and `E_B` alone, so nothing cancels for these four. T1 and T8 take
  differences (E_AB − E_A − E_B; the clusters' interaction) and are unaffected. No registered reading uses these arms'
  T8b. **Not fixed here**; `read/readings.json` carries the invalid values as computed.

**The leftover over the dagger** (interaction energy per molecule, kcal/mol, same seeds, seed mean; job 18's test
clusters):

| arm | 6 | 16 | 32 |
|---|---|---|---|
| ours | −0.014 | −0.265 | −0.594 |
| ours calibrated | −0.013 | −0.103 | −0.279 |
| learned charges | +0.001 | +0.002 | +0.035 |
| E₀ | +0.001 | +0.035 | +0.101 |
| **rs** | **−0.007** | **−0.004** | **−0.103** |
| **rs_calibrated** | **−0.007** | **−0.001** | **−0.080** |

**T1, T2, T0:** the RS arms' T1 and T2 equal their held arms' (job 19's ours and calibrated) to 3e-11 or better
(K20.5): the tables of job 19's results hold for them as written. T0: K20.0.

## Beside (preregistration §5, not registered)

**The RS arms' terms** on job 18's test clusters, per molecule, kcal/mol, seed mean: the whole response / the near
part taken off / E₀ with its field term.

| arm | 6 | 16 | 32 |
|---|---|---|---|
| rs | −1.373 / +1.347 / +0.919 | −2.323 / +2.269 / +1.273 | −3.202 / +3.016 / +1.294 |
| rs_calibrated | −1.392 / +1.367 / +0.919 | −2.238 / +2.188 / +1.271 | −2.965 / +2.804 / +1.293 |

The near term takes off 98 % of the response at 6 and 16 molecules and 94 % (rs) / 95 % (rs_calibrated) at 32.

**The training clusters by term** (`e4_job19.py read-diag`, seed 0; `read/read_diag_20261205.txt`): the share of
the response cancelled by E₀'s extra short range over the dagger's, by cluster size 2–6.

| arm | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| ours (job 19) | 1.012 | 1.001 | 0.998 | 1.000 | 0.997 |
| ours calibrated (job 19) | 1.007 | 0.998 | 0.997 | 0.998 | 1.000 |
| rs | 0.002 | 0.010 | 0.014 | 0.015 | 0.017 |
| rs_calibrated | 0.003 | 0.010 | 0.014 | 0.016 | 0.016 |

With the near response off the energy, E₀ no longer cancels it: E₀'s extra short range over the dagger's cancels at
most 2 % of the response. The response itself and its near/far split (part 2 of the read) are the held arms' to the printed
digits, as they must be (the same read-out).

**rs_calibrated against job 19's calibrated:** T8 at 32 0.064 against 0.148; T8b at 16 0.054 against 0.110. Against
rs: within 0.004 at 6, 8 and 16; at 32, 0.064 against 0.048 (mean +0.057 against +0.035).

**The far probes and trimers** (each run's json) print `nan`, as job 19's arms' do (job 19's results: "whether the far
probes' and T5's `nan` are expected has not been checked"). Still not checked.

## Our arms (Niflheim, `sm3090el9_devel` RTX 3090s)

| arm | rung | seed 0 | seed 1 |
|---|---|---|---|
| rs | M_16C2pm_us_d20_rs (`results/e4_job20`), read-out held from `results/e4_job19` | 4857 s; training E rms 0.0162 | 4650 s; 0.0164 |
| rs_calibrated | M_16C2pm_us_d20_rs (`results/e4_job20c`), read-out held from `results/e4_job19c` | 4897 s; 0.0161 | 4834 s; 0.0167 |

Training energy rms in kcal/mol per molecule. The held read-outs are job 19's caches
(`matched_M_16C2pm_us_d20_72b73e3aa6c7b53f.pkl`; the calibrated arm's `…_liqcl9af14fa6.pkl`), loaded and checked
(objective 9.458e-06, calibrated 1.525e-05). Files: `ours/e4_job20/*.json`, `ours/e4_job20c/*.json` (each run's
training-time readings), `ours/harness/` (the harness outputs behind T1, T2, T0, the terms and the training
clusters' terms), and the Slurm logs in `ours/logs/`.

- **Code.** Every training and reading job ran at 6b132ef with no uncommitted changes to tracked files.
- **The failed submissions.** 11401843 (4 Dec 17:43): every task stopped at the read-out cache's check
  (`readout_from: … was matched for another rung`), fixed in 6b132ef. 11402190 (17:57): the environment had no JAX
  (`ModuleNotFoundError`), seconds each. Nothing was trained in either.
- **Out of memory, then the autotuner.** 11402201 (4 Dec 18:06) trained and saved all four runs (`.params.pkl`,
  `.fit.json`, 19:24–19:28), then was killed at 16 GB while reading in the same process, as job 19's 11395180 was;
  the error logs show XLA's "Very slow compile". 11403017 (5 Dec, 24 GB) read again from the saved parameters and
  hung the same way (11 min, nothing printed; cancelled). **11403036** (24 GB, `XLA_FLAGS=--xla_gpu_autotune_level=0`)
  read all four in 3.5–3.7 min at 2.7–2.9 GB. All four runs were **trained** with the autotuner on and **read** with
  it off.
- **The training logs print `nan`** for the test clusters, as job 19's do: the labels' absence at training time
  (`read` gives T8 from the same energies).
- **Harness runs: on a GPU, not CPUs.** The registration (§6) put them on xeon24el9 CPUs; that queue's predicted start
  was 6 Dec 20:03 (43 h). They ran instead in **11403060** on `sm3090el9_devel` (one RTX 3090, 4 cores, 16 GB;
  `scripts/run_e4_job20_read_devel.sh`, `run_e4_job20_read.sh` with the partition, the GPU and the autotuner flag in
  place of `JAX_PLATFORMS=cpu`), 5 Dec 00:55–01:16: per run, pairs 51–54 s, response 64–65 s, T0 53 s, the terms
  74–76 s; the training clusters' terms 149 s. Every step in `e4_job17.py`, `e4_job17p.py` and `e4_job19.py` turns the
  autotuner off itself. Job 19's arms were read on CPUs; K20.5's agreement with them (≤ 5e-11) bounds the difference.

## Scripts

`scripts/`: the batch scripts that produced these results (not tracked elsewhere in the repo; the mail address
removed). `run_e4_job20_train.sh` (both arms; 11402201, then re-read in 11403036 with `--mem=24G --time=01:00:00
--export=ALL,XLA_FLAGS=--xla_gpu_autotune_level=0` on the command line), `run_e4_job20_read.sh` (as
registered, for CPUs; not run) and `run_e4_job20_read_devel.sh` (what ran, 11403060).
