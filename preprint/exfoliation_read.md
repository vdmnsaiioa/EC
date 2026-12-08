# Preprint: exfoliation, read (8 Dec 2026)

Registered in `preprint/exfoliation_prereg.md` (d9ddb02) before any run on the registered systems. Run as Slurm
11427750 on sm3090el9_devel (Vadic, 8 Dec: "u can use the gpu devel partition"): MACE-POLAR-1 on one RTX 3090 in
float64, every other model on the CPUs; 8 min. The GPU's polar-1-s smoke test reproduces the CPU's (Sec. 0 of the
registration) to 7.6 × 10⁻⁷ eV in every energy and 3.5 × 10⁻¹¹ e in every charge. Results:
`results/preprint/exfoliation/*.json`; `python baselines/mace/preprint_exfoliation.py read` writes `read.json`.

E_int(D) = E(stack) − E(T alone) − E(R alone), per area, 2 × 2 lateral cell; D the extra separation of the top
fragment T. Exact: |E_int(40 Å)| ≤ 0.02 meV/Å². Graphite's exfoliation energy is about 20 meV/Å².

## Predictions

| | prediction | outcome |
|---|---|---|
| X1 | MACE-POLAR-1, different splits: \|E_int(40)\| ≥ 1 meV/Å² in all 30 (75 %); in ≥ 25 (90 %) | **holds**, 30/30: 44 to 2.6 × 10⁶ meV/Å² |
| X2 | their curves do not level off, \|E_int(40) − E_int(30)\| ≥ 0.5 in ≥ 25 of 30 (70 %) | **holds**, 30/30: 4.4 to 3.0 × 10⁶ meV/Å² |
| X3 | identical splits: \|Q_T\| ≤ 10⁻⁶ e (90 %); \|E_int(40)\| ≤ 0.05 in all 24 (50 %) | Q_T **holds** (≤ 5 × 10⁻¹¹ e); E_int **fails**, 16/24 |
| X4 | AIMNet2 family, different splits: > 0.05 in ≥ 4 of 5 per member (80 %); ≥ 1 in some split per member (80 %) | **holds**, both: 40/40 > 0.05, 37/40 ≥ 1; 0.18 to 6318 meV/Å² |
| X5 | AIMNet2 family: every curve levels off (85 %) | **holds**: E_int(40) − E_int(30) = 0 to all digits |
| X6 | AIMNet2 family: identical splits separate (85 %) | **holds** in the 2 × 2 cell (≤ 0.021 meV/Å²); flagged by X13 (NSE 0's B4 2+2) |
| X7 | MACE-Field separates every split (95 %) | **holds**: ≤ 5 × 10⁻¹² meV/Å² |
| X8 | MACELES-OFF: every graphite split > 0.05 (65 %); G2 and G4 2+2 do not level off (60 %) | **holds**, both |
| X9 | coronene dimer separates in every model (90 %) | **holds**: ≤ 3 × 10⁻⁴ kcal/mol |
| X10 | coronene off the trimer: > 10⁻³ kcal/mol in every global-sharing model (75 %); > 0.05 in an AIMNet2 member (75 %), in SpookyNet (55 %) | first **fails** (MACE-POLAR-1 M, 3.5 × 10⁻⁴); the other two **hold** |
| X11 | Proposition 1's prediction reproduces MACE-POLAR-1's coronene residual (90 %) | **holds** in S, M and L |
| X12 | MACELES-OFF separates both coronene splits at 10⁴ Å (90 %) | **holds**: ≤ 10⁻³ kcal/mol |
| X13 | replication check in every model (85 %) | **fails** in 7 of the 8 AIMNet2 members (up to 0.19 meV/Å²); holds in MACE-POLAR-1 (≤ 2 × 10⁻⁵), MACE-Field, MACELES-OFF |

## Numbers

**MACE-POLAR-1, different splits** (G3 1+2, G4 1+3, B3 1+2, B4 1+3, GB 1+1; 3d and slab modes). |E_int(40 Å)| from 44
(L, GB, 3d) to 2.6 × 10⁶ meV/Å² (S, G4 1+3, 3d). The top fragment carries up to 24 e per 2 × 2 cell (S, G4 1+3, 3d),
and its charge changes with D, so no curve levels off. Graphite, one layer off three (G3, 3d), the exfoliation energy
from separate calculations against that from the binding curve to 40 Å: L +19.1 against +2137 meV/Å²; S −400
against +5.5 × 10⁵; M −7.8 × 10⁴ against −7.7 × 10⁴ (M's three-layer stack itself lies 78 eV/Å² above its separated
layers).

**MACE-POLAR-1, identical splits.** Single-layer fragments (G2 1+1, B2 1+1) separate exactly (0 to 10⁻⁹ meV/Å²) in S,
M and L. Two-layer fragments (G4 2+2, B4 2+2) separate in S but not in M (−16.9 and −0.091 meV/Å²) or L (+0.61 and
−3.40 meV/Å²). These offsets are the same in both modes and constant in D (|E_int(40) − E_int(30)| ≤ 1.3 × 10⁻⁴), and
each fragment's net charge is zero (≤ 5 × 10⁻¹¹ e). This is not Proposition 1, which gives identical fragments equal
shares and so a zero residual. A candidate, not checked: each bilayer polarises in the stack, the two oppositely
(the total dipole vanishes by symmetry, so the slab correction is zero and the modes agree; two opposite dipole sheets
interact by a constant). Checking it needs the per-layer charges (exploratory).

**AIMNet2 and AIMNet2-NSE.** Different splits: offsets 0.18 to 6318 meV/Å² (37 of 40 at least 1 meV/Å²), each exactly
the same at 20, 30 and 40 Å (DSF cutoff 15 Å). Identical splits ≤ 0.021 meV/Å² in the 2 × 2 cell. Replication: energy
per area spreads over the 1 × 1, 2 × 2 and 3 × 3 cells by 0.0009 (wb97m-d3 0, passes) to 0.19 meV/Å² (NSE 2); flagged
as the registration says. The different-split offsets lie far above these spreads except NSE 1's GB (0.18 meV/Å²,
spread 0.003) — still above. X6 in the other lateral cells: the identical splits' E_int at 40 Å spreads by at most 0.008
meV/Å² over the three cells, except NSE 0's B4 2+2 (0.073), which may then exceed 0.05 in the 1 × 1 or 3 × 3 cell.

**MACE-Field** separates every split to 5 × 10⁻¹² meV/Å². **MACELES-OFF**, graphite: E_int(40) −0.38 (G2), +0.43 (G3),
−0.48 (G4 2+2), −0.76 meV/Å² (G4 1+3), each still changing by 0.10 to 0.16 meV/Å² per 10 Å.

**Coronene off the trimer, 10⁴ Å** (kcal/mol): MACE-POLAR-1 S −0.116, M −0.0003, L +0.030; AIMNet2 members +0.041 to
−2.07; AIMNet2-NSE +1.33 to +5.71; SpookyNet +0.48; MACELES-OFF +0.001. Proposition 1's prediction: S −0.1159 against
−0.1163 measured, M −0.000002 against −0.00035 (within the registered 0.004), L +0.02978 against +0.02978. The dimer
separates in every model.

**Reported beside, not judged** (G3, 3d, from separate calculations, meV/Å²; positive = bound): MACE-POLAR-1 L +19.1;
the AIMNet2 family from −1055 to +238; MACE-Field −3.8, −19.5 and −19.0 (its three heads: unbound); MACELES-OFF −36.9.
Published values are to be checked in `preprint/prior_art.md` before any is cited.

## Correction to the registration's Sec. 0

Sec. 0 gives MACE-Field's smoke-test exfoliation energies as 18.9 (G3abc) and 9.8 meV/Å² (B3ab), and says L's 18.9 is
"MACE-Field's" too. The smoke output has −18.9 and −9.8 (unbound) for MACE-Field; L's +18.9 is right. A sign slip in
the transcription, found while reading; it touches no criterion or prediction.
