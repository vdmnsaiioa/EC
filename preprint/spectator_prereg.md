# Preprint: does the spin misallocation change something that matters? (pre-registration)

*7 Dec 2026, registered before any run of these tests; to be committed before the job is submitted, so that the
commit's time is the registration's. Vadic's go of 7 Dec, after the literature check (`preprint/prior_art.md`): the
paper shows that MACE-POLAR-1 and AIMNet2-NSE misallocate the unpaired electrons of two different radicals pulled apart
(up to 40 kcal/mol), but not yet that this changes a quantity anyone computes. Nothing below has been run.*

## 1. Why

- **The failure so far.** Two different doublet radicals far apart in their triplet keep a nonzero interaction c₀,
  and the unpaired electrons are divided by the models' globally normalised weights, not one per radical (Table 2 of
  the paper). Proposition 1: the separated limit is set by the share of α and β electrons each fragment receives, which
  depends on every other fragment in the structure.
- **What follows, untested.** In any reactive simulation (combustion, pyrolysis, atmospheric chemistry, radical
  polymerisation) the box holds several radicals and closed-shell molecules, and the spin multiplicity is one number for
  the whole box. Then:
  - a radical reaction's energy and barrier change when an unrelated radical sits elsewhere in the box, because the
    reacting radical changes identity along the path (•OH → •CH₃) and its share against the spectator changes with it;
  - a single radical among closed-shell molecules may lose part of its unpaired electron to them, by the same sharing.
- **Rough expectation from Table 2** (not a criterion). For CH₄ + •OH → •CH₃ + H₂O with a spectator H atom, the shift
  of the reaction energy is roughly c₀(CH₃+H) − c₀(H+OH): about +9 (S), +13 (M) and −31 kcal/mol (L). With a spectator
  •OH or •CH₃ it is roughly c₀(CH₃+OH), between −1.4 and +0.9 kcal/mol, because the spectator and the reacting radical
  are the same species at one end of the path. These estimates ignore that CH₄, H₂O and HCl take part in the sharing and
  that the reacting radical sits in a complex.

## 2. What runs (`baselines/mace/preprint_spectator.py`, `run_preprint_spectator.sh`)

**Models.** MACE-POLAR-1 S, M and L as released (documented loader, float64); AIMNet2-NSE members 0–3, each read on its
own (float64, as in `preprint/aimnet2_tests.py`). AIMNet2 without NSE has no spin input and is not run.

**A. Spectator radical and a radical reaction.**
- Reactions: R1, CH₄ + •OH → •CH₃ + H₂O; R2, CH₄ + •Cl → •CH₃ + HCl. Both are doublets.
- Path: reactant complex and product complex optimised, and a climbing-image NEB of 9 images between them, all with
  MACE-POLAR-1 M in the doublet, from the hand-built starting geometries in the script. The same 9 geometries are used
  for every model: the test compares each model with itself on fixed geometries, so they need not be its own
  stationary points. Whether the NEB converged is recorded, not required.
- Each model's barrier is the energy of the highest image of its own profile without a spectator, minus image 0
  (reactant complex); its reaction energy is image 8 (product complex) minus image 0. The highest image is fixed from
  the profile without a spectator and kept for every spectator.
- Spectators: the doublets H, F, Cl, OH and CH₃ (geometries of `preprint_radicals.py`), and closed-shell H₂O. Each
  sits with its first atom at distance d from the reacting system's carbon (at the origin) along (1, 1, 1)/√3, at the
  same position for every image; d = 25, 1000 and 10⁴ Å. 25 Å is a realistic distance in a simulation box and lies
  beyond both models' local receptive fields.
- Multiplicity of the whole structure: triplet with a radical spectator (the high-spin case of the triplet test,
  unambiguous in OMol25), doublet with H₂O.
- **Quantities:** the shifts of the reaction energy and of the barrier caused by the spectator,
  δ_rxn(X, d) = [E(8+X) − E(0+X)] − [E(8) − E(0)] and δ‡(X, d) likewise for the highest image, in kcal/mol; the spin
  and charge on the spectator; the whole profile's shift.
- **Proposition 1's prediction (MACE-POLAR-1 only)** at 10³ and 10⁴ Å: each fragment alone given its pair share at every
  sharing step (`preprint_prop1.py`'s patched forward), for images 0, 8 and the highest image, so that the predicted
  δ_rxn and δ‡ are computed from fragments alone.

**B1. One radical among N closed-shell molecules.**
- Radical •OH, •CH₃ or H at the origin; N water molecules (G2 geometry, each turned at random, seed 0) at the N points
  of a cubic grid of spacing 100 Å nearest the origin (origin excluded, ties in a fixed order); N = 1, 2, 4, 8, 16, 32,
  64. The structure is a doublet.
- **Quantities:** the spin s_R on the radical (exact: 1), the charge on it (exact: 0), the total spin on the waters
  (exact: 0) and δE(N) = E(R + N W) − E(R) − Σ E(W_k), each fragment alone at its coordinates (exact: below
  0.01 kcal/mol, the waters' dipole–dipole energy at 100 Å and beyond).

**B2. N radicals.**
- H and •OH alternating on the same grid, N = 2, 4, 8, 16, all spins aligned (multiplicity N + 1).
- **Quantities:** each radical's spin (exact: 1), and δE(N)/N, the residual per radical against the radicals alone
  (exact: below 0.01 kcal/mol).

## 3. Criteria (fixed now)

| quantity | separates (exact within) | matters |
|---|---|---|
| δ_rxn, δ‡ (A) | ≤ 0.05 kcal/mol | ≥ 1 kcal/mol (chemical accuracy) |
| δE(N) (B1), δE(N)/N (B2) | ≤ 0.05 kcal/mol | ≥ 1 kcal/mol |
| spin on a radical (B1, B2) | within 0.01 of 1 | off by 0.1 or more |

- A plateau check, numerical only: δ at 10³ and 10⁴ Å agree within 0.05 kcal/mol.
- Barrier shifts are also given as rate factors, exp(|δ‡|/RT) at 300 and 1500 K (descriptive).
- Proposition 1's prediction counts as reproducing δ if, for each model, the rms difference between predicted and
  measured δ (both reactions, δ_rxn and δ‡, every spectator, at 10⁴ Å) is at most 1 % of the rms of the measured δ, or
  at most 0.01 kcal/mol (the standard of Fig. 3).

## 4. Predictions

- **A1.** Every radical spectator shifts the reaction energy of both reactions by more than 0.05 kcal/mol at 10³ and
  10⁴ Å, in all three MACE-POLAR-1 models and all four AIMNet2-NSE members.
- **A2.** With the spectator H, R1's reaction energy shifts by at least 1 kcal/mol in all three MACE-POLAR-1 models
  (the rough estimates of Sec. 1 are 9 to 31 kcal/mol).
- **A3.** Proposition 1's prediction reproduces δ_rxn and δ‡ at 10⁴ Å in all three MACE-POLAR-1 models.
- **A4.** No prediction for H₂O as the spectator, or for the barrier's size: Proposition 1 allows a shift in both.
- **B1.** Proposition 1 allows the radical to lose part of its unpaired electron to the waters, but gives no size. If
  s_R stays within 0.01 of 1 and |δE| ≤ 0.05 kcal/mol for every N in a model, the version of the failure with a radical
  among closed-shell molecules is not supported for that model, and the paper says so.
- **B2.** δE(N)/N is nonzero for every N (the pairs already fail). No prediction whether it grows, stays constant or
  falls with N.

## 5. Not changed after the run

The systems, distances, models, thresholds and the choice of the highest image. Every combination is reported,
including those that separate. Anything added after the first results (a compact water droplet around the radical,
singlet coupling, other models such as UMA) is labelled exploratory.
