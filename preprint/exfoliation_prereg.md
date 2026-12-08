# Preprint: does a layer pulled off a slab stop interacting? Exfoliation without a reference (pre-registration)

*8 Dec 2026, registered before any run on the registered systems; committed before the jobs are submitted, so that the
commit's time is the registration's. The supervisor's direction of 8 Dec: the exfoliation energy is important, and the
paper should show whether these models reproduce it. Vadic's go of 8 Dec ("yes, register it and run") for the
label-free form proposed the same day: no reference exfoliation energy, only the requirement that the binding curve
of a layer pulled off a slab level off at the energies of the two pieces computed alone.*

## 0. What was seen before this was written

The script was written, with the cell height, the gaps and the lateral cells of Sec. 2, before any run. It was then
checked on systems that are not registered: ABC-stacked trilayer graphene (G3abc 1+2) and an AB-stacked h-BN trilayer
(the middle layer's B over the hexagon's centre; B3ab 1+2), 2 × 2 cell, D = 0, 5, 20 and 40 Å; and a benzene trimer
stacked like the coronenes (Bz3 1+2), D = 0, 5, 20, 40 and 10⁴ Å. Models: MACE-POLAR-1 S, M and L (both modes),
AIMNet2 member 0, AIMNet2-NSE member 0, MACELES-OFF, MACE-Field MH-1 (phonon head) and SpookyNet (Slurm 11427620–2,
xeon24el9_test). Every number was looked at, and the predictions of Sec. 4 were written after seeing them:

- **MACE-POLAR-1**, E_int(40 Å) in meV/Å² (3d, slab), with Q_T in e per 2 × 2 cell:
  S: G3abc +553 376 (+10.9 e), +126 519 (+3.7 e); B3ab +1015 (+0.34 e), +5096 (+0.68 e).
  M: G3abc +1160 (+0.50 e), +9700 (+1.04 e); B3ab +205 (+0.17 e), +173 (+0.007 e).
  L: G3abc +2118 (+0.23 e), +2293 (+0.35 e); B3ab +3666 (−0.72 e), +269 (−0.26 e).
  Q_T changes with D (S, G3abc, 3d: −0.24 e at 5 Å, +5.2 e at 20 Å, +10.9 e at 40 Å; in the slab mode +109 e and
  5.7 × 10⁷ meV/Å² at 20 Å), so E_int does not level off. L's exfoliation energy of G3abc from separate calculations
  is 18.9 meV/Å² (MACE-Field's is 18.9); from its binding curve to 40 Å, 2136 (3d) and 2312 meV/Å² (slab). M's G3abc
  stack at D = 0 already carries +3.2 e on the top layer.
- **AIMNet2-NSE 0**: G3abc +82.4, B3ab −0.30 meV/Å²; **AIMNet2 0**: +17.3 and +7.8 meV/Å². In both, E_int and Q_T
  (0.27 to 0.56 e in magnitude per cell) are the same at 5, 20 and 40 Å: the curves level off, at a nonzero value. Exfoliation
  energies from separate calculations: −231 and −238 meV/Å² (NSE 0: the stacks lie above the separated layers),
  +85 and −202 meV/Å² (AIMNet2 0).
- **MACE-Field**: E_int = 0.0000 meV/Å² at 5, 20 and 40 Å; exfoliation energies 18.9 (G3abc) and 9.8 meV/Å² (B3ab).
- **MACELES-OFF**, G3abc: E_int +0.11 (20 Å) and +0.43 meV/Å² (40 Å); the top layer alone carries a latent charge of
  +0.0155 e per 2 × 2 cell, the bilayer alone −0.0170 e.
- **Benzene trimer** at 10⁴ Å, kcal/mol: MACE-POLAR-1 S +0.0103, M +0.0014, L −0.0042, each reproduced by
  Proposition 1's prediction to within 4 × 10⁻⁶ kcal/mol; AIMNet2-NSE 0 +0.054; AIMNet2 0 +0.123; SpookyNet +0.026;
  MACELES-OFF 0.0000.
- **Checks of the harness** (MACE-POLAR-1 S and M, G3abc, 3d, D = 0 and 40 Å, on the login node): the model called
  directly and through ASE's calculator agree to 10⁻⁶ eV; the 1 × 1 and 2 × 2 cells give the same energy per primitive
  cell to 10⁻⁶ eV; bulk ABC graphite without vacuum has zero charges. The large charges appear only once the slab has
  a vacuum gap.
- **Cost**: MACE-POLAR-1 L 6 s per system and mode (9 structures), peak 3.9 GB; every other model faster.

## 1. Why

- **The requirement.** The exfoliation energy is read from a binding curve: one layer (or several) of a slab is
  raised in one periodic cell until it no longer interacts with the rest. For neutral layers the curve must level off
  at E(layer alone) + E(rest alone), each computed alone in the same cell, so the exfoliation energy from the curve
  must equal the one from separate calculations. No reference calculation is needed; the requirement holds for any
  model, inside or outside its training domain. A model that fails it has no exfoliation energy: its value depends on
  how far the layer is pulled, and differs between the two ways of computing it.
- **Proposition 1.** In a periodic cell the structure whose total charge is shared is the cell. Pulling a layer off
  a slab splits the cell into two fragments, each infinite in the plane. If they are identical (a bilayer split into
  two monolayers, a four-layer slab into two bilayers), each takes an equal share, zero, and they separate. If they
  differ (one layer off a three-layer slab, graphene off h-BN), each keeps a share that depends on the other: a net
  charge +Q_T and −Q_T per cell, however far apart.
- **Why sheets are worse than molecules.** Two molecules with charges ±Q interact as −k_e Q²/R, which vanishes with R.
  Two infinite sheets with ±Q per cell of area A are a capacitor: with the slab dipole correction their energy grows as
  2π k_e Q² D / A with their separation D and never levels off; in a 3-D periodic sum over a cell of height L it is
  2π k_e Q² D (L − D) / (A L). In a model whose Coulomb term reaches the second sheet, the binding curve of different
  fragments should then grow without limit; in one with a finite Coulomb cutoff (AIMNet2's DSF, 15 Å) it should level
  off at a nonzero offset.
- **Controls.** MACE-Field's energy is local (receptive field 12 Å), so it separates by construction. MACELES-OFF has
  no constraint on a neutral fragment's latent charges (Proposition 2), so each layer can carry a net latent charge
  even when the two pieces are identical.
- **In the models' domain.** The layered crystals are outside the molecular models' training data; the requirement
  does not depend on that, but a referee may. A coronene molecule pulled off a stack of coronenes is the same test for
  molecules that are in their domain (π-stacked aromatics are in OMol25, SPICE and AIMNet2's data).

## 2. What runs (`baselines/mace/preprint_exfoliation.py`, `run_preprint_exfoliation.sh`)

**Quantity.** E_int(D) = E(stack with fragment T raised by D along z) − E(T alone, where it sits) − E(R alone), R the
rest of the stack; each fragment alone at the coordinates it has in the stack. Per area for the slabs (meV/Å²;
1 meV/Å² = 16.0 mJ/m²), in kcal/mol for the molecules. Also: the net charge on T in the stack, Q_T (the models with
charges); the exfoliation energy from the curve, [E(D_max) − E(0)]/A, and from separate calculations,
[E(T) + E(R) − E(0)]/A (they differ by E_int(D_max)/A).

**Slabs** (flat layers; hexagonal cell a₁ = (a, 0, 0), a₂ = (a/2, a√3/2, 0); in-plane sites s₀ = 0, s₁ = (a₁ + a₂)/3,
s₂ = 2(a₁ + a₂)/3; cell height 100 Å, the lowest layer at z = 10 Å):
- graphite: a = 2.464 Å, layers 3.35 Å apart, Bernal stacking (A: C at s₀, s₁; B: C at s₁, s₂; ABAB…);
- h-BN: a = 2.504 Å, 3.33 Å apart, AA′ stacking (B at s₀ and N at s₁, then N at s₀ and B at s₁, alternating);
- graphene/h-BN: a = 2.484 Å (both strained to the mean, 0.8 %), 3.35 Å apart; graphene below (C at s₀, s₁), h-BN on
  top with B over C (s₀) and N over the hexagon's centre (s₂).
- Splits, T first: **identical** G2 1+1, G4 2+2, B2 1+1, B4 2+2 (inversion maps the stack onto itself and T onto R);
  **different** G3 1+2, G4 1+3, B3 1+2, B4 1+3, GB 1+1 (h-BN off graphene).
- D = 0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 10, 15, 20, 30, 40 Å, in the 2 × 2 lateral cell; the 1 × 1 and 3 × 3 cells
  at D = 0 and 40 Å for the replication check.
- Exact behaviour: only dispersion remains between neutral layers. Bounding it by the full binding at contact,
  ~20 meV/Å² for graphite, falling as D⁻³ (graphene's slowest asymptotic form), gives |E_int| ≤ 0.02 meV/Å² at 30 and
  40 Å (gaps of 33 and 43 Å), and a change between them below 0.02 meV/Å².

**Coronene** (C₂₄H₁₂, D6h, C–C 1.4226 Å as in graphite, C–H 1.09 Å), stacked like graphite's layers (each molecule
shifted by one C–C bond, s₁), 3.40 Å apart: C2 1+1 (the dimer; inversion maps it onto itself, identical) and C3 1+2
(the top molecule off a trimer, different). D as for the slabs, then 100, 1000 and 10⁴ Å; open boundaries. Exact
behaviour at 10⁴ Å: E_int = 0.

**Models and modes.**
- MACE-POLAR-1 S, M and L as released (documented loader, float64, `pbc_handling="auto"`). Slabs twice: pbc
  (T, T, T), its 3-D k-space sum ("3d"), and pbc (T, T, F), for which "auto" adds its slab dipole correction ("slab",
  `graph_longrange.slabs`). Coronene with open boundaries; at 10⁴ Å also Proposition 1's prediction of the residual
  (each fragment alone given its share in the stack at every sharing step, `preprint_prop1.frame`).
- AIMNet2 (ωB97M-D3) and AIMNet2-NSE, members 0–3, each read on its own (float64; periodic cells with the
  calculator's default for a periodic input, DSF Coulomb with a 15 Å cutoff, as in the periodic-water test; open
  structures with the all-pairs Coulomb).
- MACE-Field (local control): MACEField-MH-1 with the Pheasy-MP-Phonon-v1.1 and MP-Dielectric heads, MACEField-MH-0
  with mp-dielectric; zero field; slabs only.
- MACELES-OFF (S) as released (Proposition 2): graphite slabs (it has no B) and coronene.
- SpookyNet as released: coronene only (its released model has no periodic Coulomb).

**Replication check.** A periodic model's energy per area at a given D does not depend on how many copies of the
primitive cell the lateral supercell holds: E(n × n)/n² equal for n = 1, 2, 3 to within 10⁻⁴ meV/Å² (float64; for
AIMNet2, 10⁻³). A model that fails it has its slab readings reported and flagged.

## 3. Criteria (fixed now)

| quantity | separates (exact within) | matters |
|---|---|---|
| slabs: \|E_int(40 Å)\| | ≤ 0.05 meV/Å² | ≥ 1 meV/Å² (≈ 5 % of graphite's exfoliation energy, 16 mJ/m²) |
| slabs: levels off, \|E_int(40) − E_int(30)\| | ≤ 0.05 meV/Å² | ≥ 0.5 meV/Å² |
| coronene: \|E_int(10⁴ Å)\| | ≤ 0.05 kcal/mol (the paper's tolerance) | ≥ 1 kcal/mol |
| Proposition 1's prediction (coronene, MACE-POLAR-1) | rms difference from the measured residual ≤ 1 % of its rms, or ≤ 0.004 kcal/mol | — |

## 4. Predictions (written after Sec. 0)

**MACE-POLAR-1** (S, M and L; 3d and slab modes):
- **X1.** Different splits (G3 1+2, G4 1+3, B3 1+2, B4 1+3, GB 1+1): |E_int(40 Å)| ≥ 1 meV/Å² in every model, mode
  and split, 30 combinations (about 75 %); in at least 25 of the 30 (about 90 %). The exfoliation energies from the
  curve and from separate calculations then differ by at least 1 meV/Å².
- **X2.** Their curves do not level off: |E_int(40) − E_int(30)| ≥ 0.5 meV/Å² in at least 25 of the 30 (about 70 %).
- **X3.** Identical splits (G2 1+1, G4 2+2, B2 1+1, B4 2+2): |Q_T| ≤ 10⁻⁶ e in every model, mode and split (about
  90 %); |E_int(40)| ≤ 0.05 meV/Å² in all 24 combinations (about 50 %: symmetry fixes each fragment's net charge at
  zero, but not its dipole).

**AIMNet2 and AIMNet2-NSE** (members 0–3 of each):
- **X4.** Different splits: |E_int(40)| > 0.05 meV/Å² in every member for at least 4 of the 5 splits (about 80 %);
  ≥ 1 meV/Å² in at least one split in every member (about 80 %).
- **X5.** Every curve levels off (DSF cutoff 15 Å): |E_int(40) − E_int(30)| ≤ 0.05 meV/Å² in every member and split
  (about 85 %).
- **X6.** Identical splits separate: |E_int(40)| ≤ 0.05 meV/Å² in every member and identical split (about 85 %).

**MACE-Field** (local control):
- **X7.** |E_int(40)| ≤ 0.05 meV/Å² for every split and head (about 95 %).

**MACELES-OFF** (graphite only):
- **X8.** |E_int(40)| > 0.05 meV/Å² for every graphite split, identical ones included (about 65 %); the identical
  splits G2 1+1 and G4 2+2 do not level off, |E_int(40) − E_int(30)| > 0.05 meV/Å² (about 60 %).

**Coronene** (10⁴ Å):
- **X9.** C2 1+1 separates (|E_int| ≤ 0.05 kcal/mol) in every model (about 90 %).
- **X10.** C3 1+2: |E_int| > 10⁻³ kcal/mol in every model with global sharing (MACE-POLAR-1 S, M and L, the eight
  AIMNet2 and AIMNet2-NSE members, SpookyNet) (about 75 %); > 0.05 kcal/mol in at least one AIMNet2 or AIMNet2-NSE
  member (about 75 %) and in SpookyNet (about 55 %).
- **X11.** Proposition 1's prediction reproduces the C3 residual in S, M and L (Sec. 3) (about 90 %).
- **X12.** MACELES-OFF separates both coronene splits at 10⁴ Å (|E_int| ≤ 0.05 kcal/mol) (about 90 %).

**Checks:**
- **X13.** The replication check holds in every model (about 85 %). Where it fails, that model's slab readings are
  reported and flagged.

**No prediction** for the sign of any E_int, the exfoliation energies' values, which of MACE-POLAR-1's modes fails
more, the slope of MACE-POLAR-1's curves (its Q_T changes with D, Sec. 0), the size of MACE-POLAR-1's coronene
residual, or MACELES-OFF's values at D ≤ 40 Å on coronene.

**Reported beside, not judged.** Each model's exfoliation energies of graphite and h-BN from separate calculations,
beside published values (exploratory context only: no reference value enters a criterion, and a published value is
cited in the paper only after it is checked in `preprint/prior_art.md`).

## 5. Not changed after the run

The structures, lattice constants, stackings, splits, distances, cell height, lateral cells, models, modes and every
threshold. Every combination is reported, including those that separate. Anything added after the first results
(other materials, other stackings, relaxed geometries, other cell heights, a reference exfoliation energy, other
models) is labelled exploratory.
