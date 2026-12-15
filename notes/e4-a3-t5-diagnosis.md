# Phase A, A3: where T5's error comes from — exploratory

*15 Dec 2026, after A3's reading (c2123d0; PolarMACE's field fixed in ee0f3ed). Exploratory: it changes no verdict
and no band. T5 fails for both of our
response arms as read (calibrated 0.130, ours 0.274, band 0.10), against the registered predictions (pass, 60 % and
55 %). `scripts/e4_a3_t5_diag.py` (NumPy, committed files only) → `results/e4_a3_read/t5_diag.json`.*

## 1. The numbers split

Every molecule's field torque, model against DFT, over the 640 molecules of T5's 10 cells: the error split into a slope
(least squares through the origin) and the scatter about it, rel² = (1 − slope)² + scatter².

| arm | rel. error | rms ratio | slope | scatter |
| --- | --- | --- | --- | --- |
| ours, calibrated | 0.130 | 1.026 | 1.018 | 0.129 |
| ours | 0.274 | 1.113 | 1.081 | 0.261 |
| dagger | 0.286 | 0.813 | 0.790 | 0.193 |
| learned q (seed 0) | 0.265 | 0.837 | 0.815 | 0.190 |
| PolarMACE, field fixed (seeds 0, 1, 2) | 0.191, 0.167, 0.338 | 0.997, 0.962, 0.961 | 0.979, 0.948, 0.905 | 0.190, 0.159, 0.324 |

- **Not a scale error.** The calibrated arm's slope is 1.02: its whole error is scatter, molecule by molecule.
- **Not training.** Our arms' T5 is the same on every seed to the digit: the read-out is matched and held, and E₀ never
  sees the field, so F(E) − F(0) is the pins' and the response's alone. The failure belongs to the response's design
  and its calibration, not to a seed.
- **The response does most of its job.** The torque beyond the pins (DFT less the dagger, same pins, no response) is
  0.29 of the torque's rms. The calibrated response carries 79 % of its variance (slope 0.92); the uncalibrated one,
  over-polarising the liquid by 18 % (T3a), 8 %, and adds scatter (0.26 against the dagger's 0.19).
- **Diffuse, not outliers.** The worst tenth of the molecules carry 32 % of the squared error, as a smooth spread of
  vector errors would (the dagger's: 32 %); no split molecule, no cell apart. Nothing that looks like a reading bug.

## 2. In each molecule's frame

Torque components about the dipole axis b (the bisector), the in-plane axis p (H to H) and the normal n, as fractions
of the truth's total rms:

| axis | DFT | dagger: model, error | calibrated: model, error |
| --- | --- | --- | --- |
| b, a twist about the dipole | 0.137 | 0, 0.137 | 0.128, 0.078 |
| p, the plane tipping | 0.676 | 0.574, 0.137 | 0.678, 0.047 |
| n, a rotation in the plane | 0.724 | 0.576, 0.210 | 0.759, 0.094 |

- The twist about b is response alone: in-plane point charges cannot give it, so the dagger has none. The calibrated
  response gives about the right amount and carries 68 % of its variance.
- Half the calibrated arm's squared error is about n: 5 % too much torque there, against p's exact share.
- By H-bonds (donors plus acceptors): the calibrated arm's error rises from 0.10-0.12 (1-2 bonds) to 0.13-0.14 (4-5).
  The dagger's falls, 0.36 to 0.27.

## 3. A reading

The calibrated response has the integrated polarisation right: clusters' alpha to 0.3 % (T2), the liquid's chi to
0.9 % (T3a), the torques' overall size to 2 % (T5's slope). What it gets wrong, by about 13 %, is how the response is
shared out molecule by molecule and its anisotropy: in-plane rotation and twist about the dipole axis. Nothing in its
fit constrains that. The read-out's coefficients are by species pair alone, matched on far probes (no neighbours) and
calibrated on clusters' polarisabilities (sums over all molecules). The short-range induction is E₀'s (job 20's range
separation), and E₀ has no field input. Intermolecular charge transfer along H-bonds, which a field modulates, is in
none of our arms. The errors growing with the H-bond count fit either reading; this split cannot tell them apart.

## 4. Beside SUMMARY.md's checks (ee0f3ed)

The reading's own exploratory checks agree and add two things. The truth is VASP's Born charges times the field
(slope 1.011-1.013, correlation 0.9998 in every cell), so T5's labels are sound. Split by direction and length instead
of slope and scatter, the calibrated arm's 0.130 is 0.102 from the torques' direction (median 5.0 degrees) and 0.079
from their length; the length ratio's median is 1.02, with no trend in the H-bond count. Their torque about the
field's axis and this note's twist about the dipole axis are both what a rigid dipole cannot give, and both come out
about the right size, with a third (the twist) to a half (about the field) of their pattern wrong molecule by
molecule. PolarMACE, with its field fixed, splits the same
way: slope 0.91-0.98, all its error scatter, 0.16-0.32 of it. On T5 it is close to the calibrated arm on seeds 0
and 1.

## 5. If it is to be fixed (Phase A′ or B, not A2a)

- **Training data that constrains it already exists.** WP5's LCALCEPS runs on the 20 training cells hold the Born
  charges, the condensed-phase field response atom by atom; the T5 dry run checked F(E) − F(0) against them (slope
  1.01). A read-out calibrated on them as well as on the clusters' alpha is the obvious next arm, still species-pair
  coefficients first. Then, if it is not enough, coefficients from E₀'s features, with the far field kept by
  construction.
- **A fresh test, not these labels.** T5's 10 cells have now been seen, so a new arm's T5 on them is exploratory. The
  `test_n64` cells 10-19 have no field run. A registered T5′ on them (about 85 h of VASP, the dry run's settings),
  registered before they are labelled, would be a clean test of the fix.
