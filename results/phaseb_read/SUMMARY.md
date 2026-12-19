# Phase B, B2a: the first reading (19 Dec 2026)

The registration is `notes/phaseb-registration.md` (9b80984; addenda 78861eb, c60ff0a). The reading code is
`scripts/phaseb_read.py`, committed in a95ac6e before any test label was assembled. The numbers are in `report.txt`
and `readings.json` (80d2b6b). Verdicts are on seed means. ours_alpha (addendum 2) is still training and will be read
on these labels.

## Verdicts against the registered predictions

✓: the verdict matches §6's prediction. ✗: it does not.

| | ours | rigid recipe | MACE | MACE-LES | PolarMACE |
| --- | --- | --- | --- | --- | --- |
| T0 | pass ✓ | pass ✓ | pass ✓ | pass ✓ | fail ✓ |
| T1 | pass ✓ (0.092-0.098) | pass ✓ (0.067) | qual. ✓ | fail ✗ (0.19-0.31; qual. predicted) | fail ✗ (0.25-1.25; qual. predicted) |
| T2 | **fail ✗** (−5.4 to −6.5 %) | fail ✗ (ours' by construction) | qual. ✓ | qual. ✓ | qual. ✗ (+120-160 %; fail predicted) |
| T3a | **fail ✗** (−8.1 %) | fail ✗ (ours' by construction) | qual. ✓ | qual. ✓ | not read ✓ |
| T5a | **fail ✗** (0.116) | fail ✗ (0.108) | qual. ✓ | qual. ✓ | fail ✓ (0.277) |
| T5b | fail ✓ (0.601) | fail ✓ (0.377) | qual. ✓ | qual. ✓ | fail ✓ (0.271) |

21 of the 30 verdicts match the predictions. Nine do not. Six of the nine are our two arms on the response tests (T2,
T3a, T5a), which were predicted to pass at 55-75 %.

## The numbers that matter

- **The construction holds on flexible water.**
  - T0: ours separates to 6e-7 kcal/mol at 1000 A.
  - T1: ours' far field has DFT's exact decay exponent (−2.32 against −2.32). The size is 7 % low (slope 0.93),
    which passes the 10 % band by a hair.
  - The learned long range does worse:
    - MACE-LES reads 0.19-0.31.
    - PolarMACE grows with distance (0.25 / 0.56 / 1.25) and fails T0 (0.013 kcal/mol at 1000 A).
- **The response is too small on flexible water.**
  - χ: ours 0.692 against VASP's 0.753 (−8.1 %). On rigid cells, A3's calibrated read-out gave 0.723 against 0.717.
  - The flexible truth went up 5 %, as §7's +3.5 % in α predicted. The model went down about 4 %, if the Born
    step left the read-out's rigid χ near the calibrated arm's.
  - T2 is −5 to −7 % at every size.
- **T5a:** 0.116 for ours, 0.108 for the rigid recipe, against T5′'s 0.031 on rigid cells.
- **T5b: the Born charges.** VASP has O −0.948, H +0.478 (isotropic); ours has −0.565 / +0.283; PolarMACE has
  −0.903 / +0.452.
  - PolarMACE seeds 0 and 1 read 0.10-0.12 on T5a and T5b.
  - Seed 2's polarisability is 4-5x too large, so its readings are about 0.6.
- **T3b and T8, read beside:**
  - Cells: ours' atomic forces 1.40 kcal/mol/A against the MACE family's 0.21-0.27; energies 0.057 against
    0.008-0.011 kcal/mol per molecule.
  - Clusters of 32: forces 0.51 against 0.20-0.38.
  - The rigid recipe on flexible structures: 14.7 kcal/mol/A on cells.

## Exploratory, after the reading (`scripts/phaseb_diag.py`, `diag.json`; no verdict changes)

**1. T5b's whole deficit is one component: H's Born charge along its own O-H bond.**

| component (e) | VASP | ours | rigid recipe | PolarMACE s0 |
| --- | --- | --- | --- | --- |
| H along O-H | **+0.776** (sd 0.28) | **+0.187** (r 0.41) | +0.426 | +0.737 (r 0.97) |
| H perpendicular, in plane | +0.297 | +0.299 (r 0.89) | +0.384 | +0.305 |
| H out of plane | +0.360 | +0.363 (r 0.90) | +0.367 | +0.379 |
| O along the bisector | −0.846 | −0.229 (r −0.03) | −0.662 | −0.850 |
| O perpendicular, in plane | −1.024 | −0.546 | −0.760 | −0.993 |
| O out of plane | −0.973 | −0.920 (r 0.83) | −0.932 | −1.000 |

- Ours gets the rotational and out-of-plane parts right. It misses the stretch's.
- VASP's stretch charge is set by each H's hydrogen bond. Against r(H...O) of the nearest other O:

  | r(H...O) | Z* along O-H |
  | --- | --- |
  | 1.4-1.8 A | 1.12 |
  | 1.8-2.0 A | 0.79 |
  | 2.0-2.3 A | 0.58 |
  | 2.3-3.0 A | 0.39 |
  | beyond 3 A | 0.29 |

  The correlation with 1/r² is 0.90.
- That is the liquid's O-H stretch IR enhancement: (0.776 / 0.157)² is about 24 against the gas phase's charge flux.
  It is a short-range, H-bond charge-transfer effect.
- Ours has no channel for it:
  - its charges are the gas-phase surface's;
  - the read-out's induction adds about 0.03 e;
  - E₀ never sees the field.
- PolarMACE learns it from the flexible structures' dipoles.
- α(geometry) (ours_alpha) adds 0.14-0.29 e along O-H in a field of 0.02-0.04 au (registration §7). That is about a
  third of the gap. Its registered T5b of 0.15-0.35 now looks optimistic; it stands as registered.

**2. About half of ours' cell force error is a mismatch between the two codes' monomers, not the model.**
- Fitting each molecule's force residual on its internal coordinates, ours on the VASP cells has a constant stretch
  force of 0.0014 hartree/bohr on every O-H bond. With the surface's k_OH of 0.553 hartree/bohr², VASP's O-H
  equilibrium is about 0.0013 A longer than the PySCF fit's.
- On the PySCF clusters the offset is 3.6e-5. The MACE family, trained on VASP's totals, has none.
- Removing the linear internal-coordinate part takes ours' cell force error from 1.38 to 0.95 kcal/mol/A. That is 3.6x
  MACE-LES's 0.27, not 5x. On the clusters, ours is 1.75x MACE-LES (0.44 against 0.25).
- This is the open VASP-PySCF E1 question (`run_flex_vasp_check.sh`, never run).

## Next

1. ours_alpha (registered, training). This is the direct test of the α diagnosis.
   - If the read-out's own geometry extrapolation is what pulls χ down, its T2 and T3a should pass (registered 80 %
     and 75 %).
   - `flex_effect.py --readout` measures that extrapolation on training data.
2. `run_flex_vasp_check.sh` (31 geometries, about 5 h CPU) to confirm the E1 offset, then a VASP-shaped E1 for the
   cells.
3. The stretch charge needs a short-range channel that moves charge along H-bonds with the geometry, trained on the
   dipoles we already have (PySCF's cluster dipoles, the cells' Berry-phase dipoles) and Born charges on training
   cells. Any such arm comes after this reading, so it is exploratory here and needs fresh test seeds (102, 103) for a
   registered reading, as T5′ was.
