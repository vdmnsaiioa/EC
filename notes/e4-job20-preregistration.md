# E4, job 20: the range-separated response — pre-registration

*Registered 4 Dec 2026, v0.0.51, before any arm of job 20 is trained or read. Vadic's go of 4 Dec: both arms, two
seeds each. Exploratory follow-up of job 19 (`e4-job19-results.md` §8 in the Project): it changes the model's form,
so it is registered on its own; job 19's registered readings stand as read.*

## 1. What job 20 asks

Job 19 found our model over-binding more as clusters grow: at 32 molecules ours is off by −0.46 kcal/mol per molecule
(8 % of the interaction), the calibrated arm by −0.14, against the dagger's +0.14 and the MACE family's +0.105–0.107
(trained on the same clusters of 1–6 molecules). The diagnosis (job 19 results §7–8, model outputs only):

- **The response carries half the interaction, and E₀ undoes it where it was trained.** In the 2–6-molecule training
  clusters ours' extra short range over the dagger's cancels 0.997–1.012 of the response at every size: there the
  response adds nothing to the energy, and E₀ fits the training clusters twice as badly as the dagger's (0.031 against
  0.017 kcal/mol per molecule).
- **It is local.** 98 % of the first-order response at 32 molecules comes from molecules within 6 Å O–O, all of it from
  within 12 Å. It grows as a count of hydrogen-bonded neighbours, about −0.9 kcal/mol per neighbour.
- **E₀'s cancellation does not extrapolate.** The test clusters' response per molecule lies beyond the training range
  (32 molecules: −3.20, 3.7 sd beyond the training 6-molecule clusters and past the most negative training cluster of
  any size), and the share cancelled falls with it: 99, 89, 82 % at 6, 16, 32.

What the response gives ours is its dipoles (the far field, T1) and its polarisability (T2), not its energy at
hydrogen-bond range. **Job 20 takes that energy off the model and leaves the short-range induction to E₀, as in the
dagger, while keeping every dipole.** The questions:

1. Does E₀ then fit the training clusters as well as the dagger's?
2. Does the size-dependent over-binding go, on job 18's test clusters (where it was found) and on a set no T8-type
   reading has used?
3. Are the far field, the polarisability and separability exactly what they were?

## 2. The form: what v0.0.51 adds

`sseft.model.Rung.bf_near_on / bf_near_off` (bohr). With `bf_near_off > 0` the energy is

E = E(as before) − E_resp[near sources alone]

where E_resp[near] is the same read-out (the same local polarisabilities C and orders ≥ 1, from the same environment)
on the band field of the other molecules' site-model charges, each molecule weighted whole by the product of its sites'
tapers over (bf_near_on, bf_near_off) (`bandfields.fragment_weights`: E₀'s field term's weights, v0.0.15); with the
mutual response, the induced dipoles' coupling tapered over the same distances (atom pairs), so that the term is local
(`model._near_response`). The term is reported as `E_bf_near` in the model's aux (`e4_job19.py decompose` reads it).

- **No external field enters the removed term,** so the dipole (−∂E/∂F) and the polarisability (−∂²E/∂F²) are the
  response's unchanged, to the last digit.
- **It vanishes between molecules farther apart than bf_near_off,** so two clusters that far apart interact exactly as
  before (T1 from 7 Å), and the model separates (T0).
- **Every source near:** the response is gone from the energy (the dagger's energy with the response's dipoles);
  **none near:** the model as before. `tests/test_job20.py` checks all five on a toy cluster.

**The rung:** `M_16C2pm_us_d20_rs` (`scripts/e4_water.py`), E4's model's rung with **(bf_near_on, bf_near_off) = (5.0,
6.0) Å**: exactly the molecules E₀'s field term reads, with its weights (`e3_water.E0_FIELD_TAPER_WHOLE` at r_c = 6 Å).
The taper is fixed by that construction, not tuned; nothing is selected in this job.

**The read-out is held from job 19's runs** (`job18.readout_from`, `e4_job18.held_matched`): the cache `matched()`
wrote for M_16C2pm_us_d20, loaded and checked against that rung, the probes, the calibration block and the energy
scale; nothing is matched. Each arm changes the training and nothing else.

## 3. The arms

| arm | rung | read-out held from | config | seeds |
|---|---|---|---|---|
| **rs** | M_16C2pm_us_d20_rs | job 19's "ours" (results/e4_job19: matched on the far probes) | `configs/e4_job20.yaml` | 0, 1 |
| **rs_calibrated** | M_16C2pm_us_d20_rs | job 19's "calibrated" (results/e4_job19c: then the 60 calibration clusters' polarisability) | `configs/e4_job20c.yaml` | 0, 1 |

Trained exactly as job 19's arms: job 19's clusters and labels (ωB97M-V/def2-TZVPPD, 1818 training clusters of 1–6
molecules, half compact and half sparse), Adam 3000 steps then L-BFGS 500, the rigid-body forces, the read-out frozen.
**Compared with job 19's runs, not retrained:** ours, calibrated, the dagger, learned charges, E₀ alone, and the MACE
family (`results/e4_job19_mace/`).

## 4. Registered

**Definitions** (seed means unless stated; kcal/mol):

- **T8** is job 19's: the error per molecule of the test clusters' interaction energy (rms and mean) on job 18's test
  clusters of 6, 16 and 32 molecules (16, 16 and 16).
- **T8b** is the same on **job 17's single clusters**: each cluster A and B of job 17's pairs alone, 24 of 8 molecules
  and 24 of 16 (compact, cut from liquid frames), the model's interaction energy per molecule against the
  reference's E_A, E_B. Their labels exist (job 19's test_small and test_medium) and enter T1 only through the
  interaction E_AB − E_A − E_B; no reading has compared a model's single-cluster energies with them, for any arm,
  before this registration.
- **The training fit** is the training clusters' energy rmse per molecule (each run's json).
- **The leftover** at a size is an arm's interaction energy less the dagger's (same seed) on job 18's test clusters,
  per molecule (`e4_job19.py decompose`, the same pins): what the response and E₀'s answer to it leave. Job 19's: ours
  −0.014 / −0.265 / −0.594 at 6 / 16 / 32.
- **The held arm** of rs is job 19's ours; of rs_calibrated, job 19's calibrated.

| | reading | band | prediction |
|---|---|---|---|
| **K20.0** | T0a and T0b, both RS arms, seed by seed (job 19's definitions) | at most 10⁻³ and 10⁻⁶ | holds |
| **K20.1** | the training fit, each RS arm | at most 0.022 | holds (about 80 %) |
| **K20.2** | the leftover at 32 molecules, each RS arm | at most half its held arm's, in size | holds (about 60 %) |
| **K20.3** | rs, T8 rms at 32 | at most half ours' (0.465 → 0.23) | holds (about 75 %) |
| **K20.4** | rs, T8b rms at 16 | at most 0.6 × ours' | holds (about 75 %) |
| **K20.5** | T1 at every gap and T2 in every group, each RS arm against its held arm, seed by seed | the relative errors within 10⁻⁶ | holds |
| **K20.6** | the better RS arm, T8 rms at 32 | at most 0.15 (within 1.5 × MACE-LES's 0.105) | holds (about 55 %) |

`python scripts/e4_job20.py read` prints these verdicts as written here.

**Why these bands and predictions:**

- **K20.0, K20.5** hold by construction (§2). E₀ contributes nothing across a gap wider than its cutoff, the response
  is the same read-out on the same pins, and the removed term vanishes beyond 6 Å; job 17's gaps start at 7 Å. A
  failure is a bug, and nothing else is read until it is fixed.
- **K20.1:** with the near response gone, E₀'s training target is the dagger's plus what the response leaves in the
  training clusters (the 5–6 Å taper and beyond: small in clusters of 1–6 molecules). The dagger reads 0.017, learned
  charges 0.020, ours 0.031. Expected 0.017–0.021.
- **K20.2, the mechanism.** RS ≈ the dagger plus the response's residual: the cross terms between the near and the
  farther fields and the farther fields' own, from molecules in the taper (about 4.5–6 Å O–O, partly weighted) and
  beyond. Job 19's restricted-field read put the part beyond 6 Å O–O at −0.050 at 32 molecules (first order); the
  taper zone adds an unknown share, cooperative where the fields align. E₀ learns to cancel the residual where the
  training clusters carry it. Expected leftover at 32: −0.05 to −0.25 for rs (band |0.297|), about 7 % less for
  rs_calibrated against a tighter band (half of about 0.28). Hence about 60 % for both.
- **K20.3:** rs's T8 mean at 32 is the dagger's +0.14 plus its leftover: −0.1 to +0.1, an rms well under 0.23.
- **K20.4, the fresh set.** Job 17's singles are compact clusters like job 18's test clusters, so ours should
  over-bind there by about as much (−0.24 at 16 on job 18's). rs at 16 is expected near the dagger's (+0.02 at 16).
- **K20.6, against the MACE family:** RS's error at 32 lies near the dagger's (0.164) less what the leftover takes off
  or adds; MACE-LES reads 0.105 and polarmace1 0.107. Even.

**What follows:**

- **K20.1–K20.4 hold:** the range-separated response is the model's form from here: Phase A's periodic part and
  Phase B. Whether Phase B also takes the calibrated matching (job 19's K19.6) is Vadic's decision, read beside here
  through rs_calibrated.
- **K20.1 holds, K20.2 or K20.3 fails:** the residual (the taper zone and beyond) carries the size drift. The next
  lever is the training set's coverage of dense environments (compact clusters of 8–12 molecules, or Phase A's bulk
  cells), not the form.
- **K20.1 fails:** the near response was not what burdened E₀; the read-out's own environment dependence is next.
- **K20.6** says whether our model matches the MACE family on cluster size extrapolation, with its far field and
  polarisability unchanged.

## 5. Read beside, not registered

- T8 at 6 and 16 and its means; T8b at 8; every arm of job 19 and the MACE family on T8b (the first read of it).
- The RS arms' terms by size (`decompose`): the whole response, the near part taken off, E₀ with its field term.
- The training clusters by term for the RS arms' seed 0 (`e4_job19.py diagnose`): what E₀ still cancels there.
- rs_calibrated against job 19's calibrated on T8 and T8b.
- T1 at 7 Å; the far probes and trimers (each run's json).

## 6. Where it runs, and what it costs

- **Training:** `run_e4_job20_train.sbatch`, 4 tasks (2 arms × 2 seeds), each one RTX 3090 (sm3090el9), 4 cores, 16 GB,
  2.5 h limit. Job 19's same training took 68–70 min a run. About 5–6 GPU-hours. On the GPU for job 19's reason: the
  L-BFGS stage stops at a 180-minute wall-clock limit that CPU runs would reach, so the arms would no longer be trained
  alike.
- **Reading:** `run_e4_job20_read.sbatch` on CPUs (xeon24el9, 8 cores, 12 GB, 1 h): job 17's pairs, the response set,
  T0 and the terms for every run, the training clusters' terms for both seeds 0 (beside). Job 19's took 2–4 min a run.
  Then `python scripts/e4_job20.py read` on the login node (NumPy).
- **No new labels.** Needs job 19's read-out caches in results/e4_job19 and results/e4_job19c (`matched_M_16C2pm_us_d20_*.pkl`).
