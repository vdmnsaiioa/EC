# Preprint: SpookyNet and MACE-Field, each failing for its own reason (pre-registration)

*7 Dec 2026, written before any run on the registered systems; committed before the job is submitted, so that the
commit's time is the registration's. The supervisor's direction of 7 Dec: show the failure in every modern long-range
model, each for its own reason. He named MACE-Field (arXiv 2508.17870), SpookyNet (Nat. Commun. 2021) and CELLI (npj
Comput. Mater. 11, 287 (2025)); Vadic's go for the first two ("do the first two for now"). CELLI's trained models are
not released, so it is not here.*

## 0. What was seen before this was written

**SpookyNet** (github.com/OUnke/SpookyNet at d57b1fc, the released `parameters.pth`, sha256 604026ed…):
- The checkpoint: 64 features, 3 modules, cutoff 10 bohr (5.29 Å), no long-range cutoff, electrostatics, D4 and ZBL
  on, 550 482 parameters. Its element bias, zero at initialisation, is nonzero for Z = 1–86, so it was trained on data
  covering 86 elements. The repository does not say which data, or whether charged and open-shell structures were in it.
- Tiny checks (calculator, float32): CH₂ singlet and triplet at one geometry; H₂O, NH₃ and CH₄ alone, whose charges
  sum to zero (6×10⁻⁸ e).
- The smoke test of `preprint/spookynet_tests.py`, on systems not registered: CH₄–NH₃ (4 orientations, 30 to 10⁴ Å)
  keeps 0.0668 kcal/mol at any distance, with 0.0098 e on CH₄; its parts at 1000 Å are network −0.295, Coulomb
  +0.359 and D4 +0.003 kcal/mol, the same in every orientation. CH₃ + F in the triplet: limit −5.31 kcal/mol, 0.150 e
  on CH₃. CH₄'s energy over 8 orientations spreads by 2×10⁻¹³ kcal/mol.

**MACE-Field** (mace-field-torch 1.1.0; MACEField-MH-1 sha256 3e654f1c…, MACEField-MH-0 f92e043a…):
- Both checkpoints: r_max 6 Å, 2 interactions (receptive field 12 Å); MH-1's heads pt_head, MP-ferroelectric,
  MP-Dielectric and Pheasy-MP-Phonon-v1.1; MH-0's pt_head, mp-dielectric and mp-ferroelectric. Per the README, MH-1's
  energy, force and stress labels are zero-field pseudolabels from mace-mh-1.
- MgO's primitive cell at zero field (registered crystal, response only, no LO–TO run), MH-1: Z*(Mg) 1.994, 1.989 and
  1.790 and χ 2.139, 2.159 and 2.336 for the phonon, MP-Dielectric and pt heads.
- The smoke test of `preprint/macefield_tests.py` on KCl (not registered; MH-1 phonon head; N = 2, 4, 8): Z* 1.132,
  ε∞ 2.367; the LO–TO difference is 0.20, 0.25 and 0.087 of the value its own Z* and ε∞ require at q → 0; ω_TO 134,
  ω_LO from its energy 142, ω_LO from its own Z* and ε∞ 203 cm⁻¹; the rotation control 1×10⁻¹¹ eV.

The predictions below were written after seeing these.

## 1. Why

- **SpookyNet** normalises three things over every atom of the structure (read in its source):
  - the charge and spin embedding: softplus attention weights divided by their sum over the structure;
  - the nonlocal interaction: self-attention over all atoms, each row divided by its sum over the structure;
  - the partial charges: the leftover charge spread evenly, 1/N per atom.

  By Proposition 1's argument, different fragments far apart should keep an offset, and identical fragments should
  separate, since they receive equal shares by symmetry. The paper would then extend Proposition 1 from charge
  sharing to any operation normalised over the whole structure, attention included.
- **MACE-Field** has no charges and no Coulomb term. Its energy is local, with one uniform field as an extra input, and
  it predicts Born charges and ε∞ as derivatives of that energy. Exact electrostatics then fixes the extra cost of a
  longitudinal optical wave over a transverse one as q → 0 (the LO–TO splitting, from the model's own Z* and ε∞). A
  local energy cannot supply it. So the failure is that the energy is inconsistent with the model's own response,
  inside its stated scope: a bulk insulator at zero field.

## 2. What runs (`run_preprint_more_models.sh`)

- **SpookyNet** (`preprint/spookynet_tests.py`, float64, all pairs). Every test runs on the structures used for
  MACE-POLAR-1 and AIMNet2:
  - separability: job 17R's eight different and three identical pairs (4 orientations each), and job 17's water
    clusters (8 + 8, 16 + 16). Each at 30, 100, 1000 and 10⁴ Å, with the interaction by part (network, Coulomb, D4,
    ZBL), the net charge on A, and the limit c₀ and 1/R coefficient through 10³ and 10⁴ Å;
  - rotation: the eight molecules alone, 8 orientations;
  - triplet: `preprint_radicals.py`'s 5 identical and 8 different pairs (S = 2 against two S = 1), Na and Li included.
- **MACE-Field** (`preprint/macefield_tests.py`, float64):
  - systems: rocksalt MgO, LiF and NaCl at a = 4.212, 4.026 and 5.640 Å;
  - Z* and ε∞ = 1 + χ from the primitive cell at zero field;
  - the pattern: N conventional cells along x (N = 2, 4, 8, 16, 32), the optical pattern ±u/2 cos(qx) with u = 0.01 Å,
    along x (LO) and y (TO);
  - models: MH-1 (phonon head, MP-Dielectric head) and MH-0 (mp-dielectric head);
  - control: a cell, its atoms and a 0.02 V/Å field rotated together.

## 3. Criteria (fixed now)

| test | passes | fails qualitatively |
|---|---|---|
| separability, different molecules and water clusters (SpookyNet) | rms at 1000 Å ≤ 10⁻³ kcal/mol (as jobs 17Q, 17R) | — |
| separability, identical controls (SpookyNet) | each ≤ 10⁻⁴ kcal/mol | — |
| triplet (SpookyNet) | \|c₀\| ≤ 0.05 kcal/mol | — |
| rotation (SpookyNet) | spread ≤ 10⁻⁶ kcal/mol | — |
| LO–TO (MACE-Field): its difference at N = 32 over its own exact value | 0.9 to 1.1 | below 0.5 |
| rotation control (MACE-Field) | \|ΔE\| ≤ 10⁻⁸ eV, forces ≤ 10⁻⁶ eV/Å | — |

## 4. Predictions

- **S1.** SpookyNet fails separability for the different molecules (about 90 %). Every one of the eight pairs is above
  10⁻³ kcal/mol (about 70 %).
- **S2.** All three identical controls pass (about 75 %).
- **S3.** The water clusters fail, 8 + 8 and 16 + 16 pooled (about 75 %).
- **S4.** The residual of the different molecules is an offset, not only a tail: for each pair, |c₀| is at least half the
  rms at 1000 Å (about 80 %).
- **S5.** Triplet: at least 6 of the 8 different pairs have |c₀| > 0.05 (about 80 %); all 5 identical pairs have
  |c₀| ≤ 0.05 (about 70 %).
- **S6.** SpookyNet passes rotation for all eight molecules (about 70 %).
- **F1.** MACE-Field fails qualitatively, with a ratio below 0.5, for every crystal and every head (about 90 %).
- **F2.** The ratio is below 0.1 for every crystal and head (about 65 %).
- **F3.** The rotation control holds for every crystal and head (about 95 %).
- **No prediction** for the parts of SpookyNet's residual, the size of the triplet limits, or MACE-Field's Z*, ε∞ and
  frequencies, which are reported as they come.

## 5. Not changed after the run

The systems, distances, N, u, the models and heads, and every threshold. Every combination is reported. The following
are exploratory and will be labelled so: anything added later (CELLI, a Proposition 1-type exact check for SpookyNet,
SpookyNet trained on our data, other crystals, MACE-Field in MD), and any attempt to learn what SpookyNet's checkpoint
was trained on.
