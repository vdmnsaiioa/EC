# Phase A, A3: the readings (15 Dec 2026)

`python scripts/e4_a3_read.py read` (NumPy, login node), run 15 Dec 13:50 on the label sets assembled so far,
again at 14:20 with PolarMACE's field fixed (below), and at 17:40 with T4 (every set now in). The full
report is `report.txt` and the numbers are `readings.json`. The truth is revPBE0-D3(zero): PySCF for the clusters and
VASP 6.5.1 for the cells. Each arm has 3 seeds; each value below is the seed mean, with the bands of
`notes/e4-a2-registration.md` §6 (A2a, registered 14 Dec, 3064c5d).

**T4 read at 17:40** (the 12 slabs, all labelled at 17:33). The revPBE seed stage only had to finish (Vadic, 15 Dec):
on units 2, 5, 6 and 10 it hit NELM 150 while both revPBE0 stages converged. The polar slabs ran under ALGO All
(Vadic, 15 Dec): units 2, 3, 5, 6, 8, 9 and 10 from f0, units 4 and 7 in f1 from a partial f1 stopped by STOPCAR
LABORT; units 0, 1 and 11 ran under ALGO Normal throughout.
Every revPBE0 stage converged with every occupation integral. The gaps are open but narrow on the most polar slabs:
0.73 eV at zero field (units 3 and 9) to 6.3 eV, and the field opens each by about 0.7 eV (unit 3: 1.47 eV).

## Labels

| set | structures | test |
| --- | --- | --- |
| test_small, test_medium, test_large (PySCF) | 522, 124, 88 | T0, T1, T2, T8, T8b |
| t3a (VASP, LCALCEPS) | 10 cells of 64 | T3a |
| t3b64 (VASP) | 30 cells of 64 | T3b (read beside, no band) |
| t5 (VASP, EFIELD_PEAD 0.03 V/A) | 10 cells of 64 | T5 |
| t4 (VASP, LDIPOL, EFIELD 0 and 0.1 V/A) | 12 slabs of 64 | T4a (units 2, 3 and 8-11), T4b (units 0-7) |

The T5 truth's torques from the field stand 105x above its zero-field noise (`results/e4_a2/t5_dry_all/read.json`),
so T5's errors are the models' own.

## Verdicts against the registered predictions (§6)

✓: the verdict matches the prediction. ✗: it does not. "qual.": qualitative failure, by construction where the arm has
no response or no field input.

| | ours, cal. | ours | dagger | learned q | MACE | LES | LES patched | LES + dipoles | PolarMACE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T0 | pass ✓ | pass ✓ | pass ✓ | pass ✓ | pass ✓ | pass ✓ | pass ✓ | pass ✓ | fail ✓ |
| T1 | pass ✓ | pass ✓ | fail ✓ | fail ✓ | qual. ✓ | qual. ✓ | fail ✓ | fail ✓ | qual. ✓ |
| T2 | pass ✓ | fail ✓ | qual. ✓ | qual. ✓ | qual. ✓ | qual. ✓ | qual. ✓ | qual. ✓ | qual. (predicted fail) |
| T3a | pass ✓ | fail ✓ | qual. ✓ | qual. ✓ | qual. ✓ | qual. ✓ | qual. ✓ | qual. ✓ | not read (open) |
| T4a | void | void | void | void | void | void | void | void | void |
| T4b | pass ✓ | pass ✓ | qual. ✓ | qual. ✓ | qual. ✓ | qual. ✓ | qual. ✓ | qual. ✓ | not read (open) |
| T5 | **fail ✗** | **fail ✗** | fail ✓ | fail ✓ | qual. ✓ | qual. ✓ | qual. ✓ | qual. ✓ | fail ✓ (field fixed after reading) |

Two of the 52 verdicts go against the predictions, both T5, both for our response arms (predicted pass at 60 % and
55 %). T4a is void for every arm by §2's rule (below), so its predictions are not scored.

## The numbers

**T0** (band 1e-3 kcal/mol at 1000 A; 1e-6 over 8 orientations). Every arm passes but PolarMACE: 0.073 kcal/mol at
1000 A (seed SD 0.042) and 0.024 over orientations.

**T1** (|relative error of the mean interaction| of job 17's pairs, band 0.10 at each gap, 12 to 30 A):

| | 12 A | 16 A | 20 A | 25 A | 30 A |
| --- | --- | --- | --- | --- | --- |
| ours, cal. | 0.030 | 0.042 | 0.048 | 0.048 | 0.049 |
| ours | 0.037 | 0.051 | 0.058 | 0.060 | 0.061 |
| dagger | 0.322 | 0.328 | 0.330 | 0.328 | 0.327 |
| learned q | 0.356 | 0.332 | 0.319 | 0.308 | 0.301 |
| MACE | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| LES | 0.361 | 0.378 | 0.425 | 0.508 | 0.615 |
| LES patched | 0.493 | 0.472 | 0.462 | 0.453 | 0.447 |
| LES + dipoles | 0.115 | 0.080 | 0.065 | 0.061 | 0.066 |
| PolarMACE | 0.561 | 1.047 | 1.684 | 2.750 | 4.151 |

LES is qualitative at 25 and 30 A (the ratio of means 0.49 and 0.39, outside 0.5-2x); PolarMACE at 25 and 30 A (2.4x and
3.3x). LES + dipoles fails at 12 A only.

**T2** (mean |relative error| of alpha_iso, band 0.05; 6 / 16 / 32 molecules): ours, cal. 0.002 / 0.002 / 0.003; ours
0.057 / 0.030 / 0.026 (fails at 6 only; signed -0.053, -0.024, +0.020); PolarMACE 0.42 / 0.54 / 0.65 with seed SDs
0.12-0.44; every arm without a response 1.000.

**T3a** (chi = eps_inf - 1 over the 10 cells, band 0.05): the truth is 0.7171. Ours, cal. 0.7233 (0.9 %); ours 0.846
(18.0 %, the predicted over-polarisation of dense water). The arms without a response give 0.

**T4a: void** (§2: void, reported and not banded, when DFT's own change with the gap exceeds a third of the band,
0.0033 kcal/mol per molecule). VASP's energy per molecule changes with the gap, against 15 A: -0.047 and -0.046 at
9 A, +0.037 at 24 A (frames 3 and 2), eleven to fourteen times the void line. It is revPBE0's own, not D3's: without D3
the changes are -0.044 and +0.036. Our four arms and MACE barely change (at most -0.008 at 9 A, +0.001 at 24 A), so
their readings, 0.040-0.047 kcal/mol (`report.txt`), are VASP's change alone. The three LES arms and PolarMACE change
in VASP's pattern and by more: -0.05 to -0.10 at 9 A, +0.04 to +0.09 at 24 A, the wrong boundary condition's
signature T4a was built to catch.

**T4b** (the slab's dipole change at 0.1 V/A, mean |relative error| over the 8 slabs, band 0.10): ours, cal. 0.040
(signed -0.010; mean change 0.458 against DFT's 0.465 e A), ours 0.078 (signed +0.062; 0.492). The arms without a
response give zero change: qualitative, as predicted. PolarMACE is not read (below).

**T5** (the field's torques on the molecules, rms relative error, band 0.10; and the rms ratio, model / DFT):

| | rms rel. error | rms ratio |
| --- | --- | --- |
| ours, cal. | 0.130 | 1.026 |
| ours | 0.274 | 1.113 |
| dagger | 0.286 | 0.813 |
| learned q | 0.260 | 0.836 |
| PolarMACE (field fixed after reading) | 0.232 | 0.973 |
| MACE, LES (3 arms) | 1.000 | 0 |

The calibrated arm has the torques' overall size right (ratio 1.03), but the error molecule by molecule is 13 %. The
dagger and the learned charges come out at 0.81-0.84x, not the 0.5-0.6x the registration's reasoning gave (their
verdict, fail, as predicted).

**PolarMACE's field went in reversed at first** (found on reading, fixed 15 Dec, Vadic's decision). Its T5 torques
fit DFT's with slope -0.98, -0.95, -0.91 on seeds 0-2. mace-polar adds `+ external_field . dipole` to the energy, so
its `external_field` is minus the physical field (`mace/modules/utils.py`, `compute_polarizability`). On one molecule,
external_field +0.03 V/A along z moves the dipole by -0.0028 e A. `baselines/mace/a3_periodic.py` had passed the
physical field. It now passes minus it, and its files carry `external_field_sign = -1`; the reading uses no PolarMACE
field output without that key. PolarMACE's periodic predictions were run again (job 11490948). The zero-field outputs
are the same to 1e-13. The reversed files are kept in `mace/periodic_field_reversed/`. With the field fixed, PolarMACE's
T5 is 0.191, 0.167, 0.338 on seeds 0-2 (slopes +0.98, +0.95, +0.90): fail, as predicted. The same fix applies to its
slab dipoles for T4b, which has not been read. T2 is not affected: job 19's reader takes PolarMACE's polarisability
output, with no field.

**T5, exploratory, after reading** (Vadic's question; no reading or verdict changes):
- The truth checks against VASP's own Born charges (T3a's LCALCEPS on the same 10 cells): the T5 forces against
  Z*.E have slope 1.011-1.013 and correlation 0.9998 in every cell, and the torques agree within 1.2 %.
- The calibrated arm's slope is 1.01-1.03 in each cell, and its per-molecule torque length ratio has median 1.02,
  with no trend with a molecule's hydrogen-bond count.
- Its 0.130 splits into the torques' direction (0.102; median 5.0 degrees, 10.8 at the 90th percentile) and their
  length (0.079). DFT's torque about the field (z), absent for a rigid dipole, is 20 % of the signal; the arm's is as
  large, but about half wrong molecule by molecule.
- What T5 tests is each molecule's rotational Born charge, which depends on its own environment; the collective
  response (T3a) is right to 0.9 %.
- The same measures on A1's 20 WP5 cells against VASP's Born charges there (ε_∞'s LCALCEPS; 18 training frames, 2
  validation; `scripts/e4_a3_born.py`, `run_e4_a3_born.sh`, `results/e4_a3_born/compare.txt`): ours, cal. 0.133,
  ours 0.282, dagger 0.296, learned q 0.275, as on T5's test cells. So the error is not the test cells'. It is there on
  frames from the training split too, because no field data was in training. The calibrated arm's Born charges,
  atom by atom: O 0.21 relative rms (isotropic -0.77 against VASP's -0.86), H 0.45.

**The read-out refitted with Born charges, exploratory, 15 Dec** (Vadic: "set up the born charge retraining test";
`scripts/e4_a3_born_fit.py`, `run_e4_a3_born_fit.sh`, `results/e4_a3_born/fit/`). In our arms only the read-out can
move the field's forces: the site charges are pinned, and neither E₀ nor the near response sees the field. So the
test refits ours, cal. seed 0's read-out alone, with E₀, the pins and the site model held. The objective is
0.1 × the torques' squared relative rms on 15 of the 20 WP5 cells, plus the read-out's own matching objective (the
328 far probes and the 60 calibration clusters, which start at their recorded 3.80e-6). It is read on the other 5
cells: 6, 8, 10, 14 and 17, drawn by `default_rng(15122026)`. Two variants were fitted: the output layers alone
(3,729 numbers) and the whole read-out (8,657). Both stopped on the clock (3.3 h on a 3090; 133 and 179 L-BFGS
steps) while still falling slowly. They end nearly the same, so the output layers suffice:

| held-out cells | start | output layers | whole read-out |
| --- | --- | --- | --- |
| torques, rms relative error | 0.130 | 0.023 | 0.023 |
| ... from direction / length | 0.099 / 0.083 | 0.018 / 0.014 | 0.018 / 0.014 |
| net force, rms relative error | 0.419 | 0.243 | 0.243 |
| Born charges, O / H relative rms | | 0.19 / 0.37 | 0.18 / 0.34 |
| matching: far probes (training) | 2.87e-6 | 3.79e-6 | 3.70e-6 |
| matching: calibration clusters | 9.27e-7 | 2.28e-6 | 2.06e-6 |
| calibration clusters' trace ratio | 0.9999 | 0.9999 | 0.9999 |

Every held-out cell and field direction ends at 0.020-0.027. So the read-out's form can carry the liquid's
rotational Born charges once it trains on them: T5's miss is missing data, not the form. Three things are open:
- The anchors give way: the far probes' error rises 30 % and the calibration clusters' 2.2x, though their whole
  polarisability is still exact.
- Changing the read-out changes the zero-field forces too, and those are untested. A real fix would retrain E₀ under
  the new read-out.
- The held-out cells come from the same distribution as the training cells. A test would need fresh field labels,
  for instance a T5′ registered anew.

The weight-1e-3 runs, which hold the anchors tighter, are running (11493707).

**T3b and T8, read beside** (no band). The energy error per molecule is at most 0.026 kcal/mol rms on the 30 cells for
every arm. The forces' rms is 4.3-6.2 kcal/mol/A for our arms, which never fit the intramolecular part, against
0.11-0.36 for the MACE family. T8's interaction error per molecule at 32 molecules: ours 0.046, ours, cal. 0.053,
PolarMACE 0.036, LES 0.037, MACE 0.100 kcal/mol (the full table in `report.txt`).

## Left to Vadic

- §1's top-up: seeds 3 and 4 where a seed mean lies within 2 SE of a band. That covers LES + dipoles on T1 at every
  gap, and PolarMACE on T0a, on T1 at every gap and on T2 at 16 and 32 molecules.
- The readings §6's text allows more than one way:
  - "mean relative error" read as the mean of |model/truth - 1| (signed beside);
  - T1's decay exponent (on the pairs' mean centre distance, by size; beside on the gap and pooled; left out of the
    verdicts and listed per arm in `report.txt`);
  - T5's qualitative ratio as the rms ratio.
- PolarMACE on T3a: it has no route for a field in a periodic cell here, so T3a is not read for it.
- T4a is void (§2's rule): VASP's revPBE0 energy per molecule moves 0.04 kcal/mol between 9, 15 and 24 A gaps with the
  dipole correction on. It has the sign pattern of the long-range MACE arms' (LES's three and PolarMACE: lower at 9 A, higher at 24 A) at
  about half their size, so it may be a boundary effect the dipole correction leaves on slabs this polar (M_z up to
  4.9 e A) rather than noise; the exchange's grid changing with the box is the other candidate. Not settled here.
- T4b: PolarMACE's slab "dipole" output under a field; mace-polar defines it for open structures only. With the
  field fixed, seeds 0 and 1 give dmu_z of +0.16 to +0.76 e A and seed 2 gives -2.0 to -2.5 e A. Read as T4b
  (exploratory, 15 Dec), that is a mean |relative error| of 0.40, 0.35 and 5.8 (seed mean 2.2). The ratio of the
  means to DFT's 0.465 e A is 0.91, 0.96 and -4.7. Either way it is a fail on every seed, as predicted (55 %), if its
  output is ruled valid on a slab. It has no slab boundary condition, so its response is under 3D-periodic (tin-foil)
  conditions, not VASP's dipole correction.
