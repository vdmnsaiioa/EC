# Phase B, B3: flexible water's liquid–vapour interface against revPBE0-D3(0) — DRAFT

*Draft of 20 Dec 2026, Claude's, for Vadic ("the headline": one paper, the interface first); re-framed 21 Dec as the
identifiability paper's decisive transfer test (`notes/programme-plan.md` §5). **Not registered.** It is
registered by the commit that turns this line into "Registered <date>" after §11's list is done. From that commit
`scripts/phaseb_interface.py` writes and parses B3's VASP inputs; until then it refuses (`e4_a3.registration` on this
note). After it, nothing in §§2–8 changes, and anything added later is labelled exploratory, except an arm added by a
dated addendum before any B3 label exists (§5).*

*27 Dec 2026, Vadic: the question is whether our architecture beats the others on shapes no model was trained on. Films
of confined water join the slabs (§3). §§5, 6 and 8 still name the arms, bands and predictions of 20 Dec. They are
rewritten once our arm is chosen (`notes/interface-comparison.md` §11), before the registration (§11).*

## 1. Why

- **The paper's decisive transfer test** (`notes/programme-plan.md` §5): slabs no model trained on, read against DFT
  on the same positions. Phase A and B2a cover vacuum, the bulk and bulk fields.
  - The plan's proposition: a response local in the applied field cannot be right in both the bulk and a slab. A
    slab's interior feels E₀/ε∞; in our DFT labels its atoms feel 0.556 of the bulk's force per unit applied field
    (§7).
  - So a local response fed the vacuum field should read about 1.8 × in B3b, and a model with the depolarising
    coupling should read right.
- **The competition.** Park … Cheng, Nat. Commun. (19 Dec 2026), get water's Born charges, Raman and a qualitative
  water–air VSFG from a learned long range (MACELES-uiu, energies and forces alone). Their screening is a scalar ε_e
  set from the input ε∞, which they themselves call "not generally justified for heterogeneous systems such as
  interfaces". Nobody has checked a model's interfacial response against DFT on the same structures.
- **What it reads:** the dipole's response along the normal (the Born charges' rows for a field along z) and the
  in-plane polarisability. These are also what SFG is built from (Phase C).

## 2. The reference

VASP at A1's settings (`notes/e4-a2-registration.md` §2): revPBE0, O_h and H_h at 1000 eV, PRECFOCK Normal, Gamma,
EDIFF 1e-6. The hybrid stages run ALGO All (A3's choice for polar slabs). ALGO Normal is not used: on slabs it stops
with the dipole unconverged (26 Dec, `run_t4_all.sh`; A0d compared the two on the bulk cell only). D3 does not enter a
field difference. The zero-field energies and forces are read beside with D3(0)'s two-body term added, as B2a's cells.

## 3. The structures

- **Slabs of 64 flexible waters** in the flexible cells' in-plane box (12.42 Å square) with 15 Å of vacuum (A0's and
  A3's gap): 12.42 × 12.42 × 27.42 Å.
- **Sampled as slabs.** Ring-polymer MD of q-TIP4P/F in the slab box itself, with `flex_data.py`'s model and settings
  (32 beads, 300 K, 0.5 fs, the reciprocal space contracted). There are 20 ps for the interfaces to form, then a frame
  every 5 ps for 40 ps (`phaseb_interface.py sample`, `run_b3_sample.sh`).
- **Seeds 200 and 201,** B3's own. No model has trained on a slab; the training sets are bulk cells and clusters.
- **The cut** (`phaseb_interface.py cut`, rule fixed here; seed 20261220):
  - One bead a frame, drawn.
  - Every O wrapped into the box in the plane, molecules whole.
  - The slab's O centre moved to the box's middle along z.
- **A frame is kept** if every molecule is inside the monomer surfaces' range, no O is more than 3.5 Å from every
  other O, and every atom is at least 3 Å from the faces along z.
- **The units:** the first 4 kept frames of each seed, 8 slabs. Of each seed, the first 2 also get the in-plane set
  (units 0, 1, 4, 5).
- **Films of confined water** (added 27 Dec): one, two and three layers in the same square, 16, 32 and 48 molecules.
  - Two smooth walls hold a film flat while it is sampled, 6.7, 9.5 and 12.5 Å apart. They act on the O atoms alone,
    with the 10-4 potential of a sheet of carbon as dense as graphene (Werder et al., J. Phys. Chem. B 107, 1345, 2003).
  - The walls are gone from the labels and from every model. The films test confined water's own response. They do not
    test the walls', and they do not give the dielectric constant an experiment measures.
  - The numbers of molecules leave little sideways pressure in classical runs of the same model: −1.4 ± 0.4, −0.1 ± 0.5
    and +1.2 ± 0.3 kbar.
  - A film's box has 3.1 Å for each layer and 15 Å of vacuum. Seeds, beads and the cut are the slabs'. The first two
    kept frames of each seed are the units, 4 films of each thickness. The first of each seed also gets the in-plane set
    (units 0 and 2).
  - Why they are worth it, from our electrostatics on short trial samples with quantum nuclei: a molecule's
    polarisability across the film is 0.68 of a lone one's for one, two and three layers, and 1.27, 1.25 and 1.24 along
    it. A model that adds up its molecules gives the same number both ways.
- Positions only until the registration, as B2a's test seeds.

## 4. The labels

- **normal** (`run_b3_vasp.sh`; LDIPOL, IDIPOL = 3, DIPOL at the box's centre, A0's and A3's slab):
  - revPBE as a seed only;
  - revPBE0 at zero field (f0);
  - revPBE0 at +0.1 and −0.1 V/Å (fp, fm), both from f0's wavefunctions. EFIELD is the field in the vacuum.
  - Each run gives its energy, forces and the dipole correction's dipole.
- **inplane** (LCALCEPS, WP5's INCAR, no dipole correction, vasp_std at Γ): the cell's ε∞ and every atom's Born
  charges. Only the in-plane parts are read: ε_xx, ε_yy, and Z*'s rows for a field along x and y. Along x and y the
  slab is uniform and the tangential field continuous, so the 3D-periodic box's in-plane response is the slab's. The
  models are read in the same box under tin-foil, the same boundary condition.
- **The sign.** At EFIELD > 0 VASP pushes O along +z and H along −z (A3's t4: dF_z/E +0.48 for O, −0.24 for H), so the
  physical field in the slab points along −z. VASP's printed dipole rises along +z, so it counts electrons as positive.
  - The reader maps EFIELD = ±E to the model's E_ext = ∓E ẑ (a vacuum field, `Rung.slab_dipole_correction`).
  - It compares the model's physical dipole with VASP's printed one sign-flipped.
  - It checks on every unit that O moves along +z and H along −z at EFIELD > 0 before reading.
  - Phase A's T4b assumed the opposite convention on both sides, so its magnitudes and verdicts stand.

## 5. The arms

- **Ours: the frozen flexible model.** The registration names it, by config and commit: ours_v3, or ours_v3_ew10 if
  the energy-weight screen adopts it (`notes/phase-b-flex.md` §14). The field readings do not depend on E₀, so seed 0
  carries them (the reader checks seeds 0–2 agree to 1e-6). The zero-field readings beside are on seed means.
- **The MACE family as trained in Phase B** (`run_flex_mace.sh`):
  - MACE and MACE-LES have no field input, so B3a–B3d are qualitative failures by construction.
  - PolarMACE takes its field input in the 3D tin-foil box, with `external_field_sign` −1 as in B2a (it has no slab
    boundary condition). It is read on B3b and B3c with E = the vacuum field, and on B3d with the in-plane field.
    B3a is not read: it has no slab dipole route, as in A3.
- **MACELES-uiu** (Park et al.) only by a dated addendum before any B3 label exists, stating its field route in the
  slab. Its own route is Born charges × the macroscopic field with a scalar ε_e. Otherwise it is not an arm.
- **Label-supervised local arms** (`notes/programme-plan.md` §5.3, item 8): MACE-LES with Born-charge labels, and
  Stärk et al.'s uncoupled Born-charge model, trained on the flexible training cells' Born charges.
  - Each is an arm only if it is built before the registration, or enters by a dated addendum before any B3 label.
  - Its field route in the slab is stated with it. Fed the vacuum field, the proposition predicts a qualitative B3b
    failure (about 1.8 ×). Fed Park's macroscopic field E₀/ε∞, the interior can come out right, and B3c decides.

## 6. The tests

All read on seed means over the 8 slabs (B3d over 4), against VASP on the same positions.

| test | reading | band | qualitative failure |
| --- | --- | --- | --- |
| **B3a** | the slab's field-induced dipole Δμ_z = [μ(+E) − μ(−E)]/2: mean \|m/t − 1\| | 0.05 | no response, ratio of means outside 0.5–2, or > 25 % |
| **B3b** | every atom's normal-field force, [F(+E) − F(−E)]/2: rms(m − t)/rms(t) | 0.10 | rms ratio outside 0.5–2, no field dependence, or > 25 % |
| **B3c** | the free O–H's H atoms (below): their z field forces, rms(m − t)/rms(t), pooled over the slabs | 0.10 | as B3b |
| **B3d** | in plane: χ∥ = (ε_xx + ε_yy)/2 − 1 of the cell, mean \|m/t − 1\|; and the in-plane field forces (Z*'s x and y rows × E), rms(m − t)/rms(t) | 0.05; 0.10 | as T3a; as B3b |

**Definitions (model-free, from positions):**

- **The interfacial layer:** a molecule whose O is within 3.5 Å of the 95th (top) or 5th (bottom) percentile of the O
  heights.
- **A free O–H:**
  - its H has no other O within 2.6 Å (in-plane minimum image);
  - its molecule is in the outer 30 % of O heights on its side;
  - the bond points out of the slab, |u_z| > 0.7 outward.

**Read beside, no band:**

- B3b split into the interfacial layer and the interior;
- the zero-field energies (per molecule) and atomic forces against the model's;
- the slab's ε⊥,eff;
- the Born charges' z rows of the free O–H against the hydrogen-bonded H's.

## 7. Effect sizes, before registering

`python scripts/phaseb_interface.py effect-sizes`, on Phase A's rigid test slabs (A3's t4: 8 slabs of 64 at 15 Å, at 0
and 0.1 V/Å; read in A3, so no B3 label is looked at). Computed 20 Dec:

| quantity | measured | use |
| --- | --- | --- |
| the normal-field forces | rms 0.0208 eV/Å at 0.1 V/Å; noise (net field force) 6.8e-7: 3 × 10⁴ × | B3b kept |
| interfacial layer / interior, rms field force | 0.964 (sd 0.048, 8 slabs) | too weak at 64 molecules: beside only |
| the free O–H | 58 (7.2 a slab); \|dF_z\|/E 0.181 (sd 0.047) against H-bonded H's 0.268: −33 %, 12 SE | B3c kept |
| Δμ_z | 0.465 (sd 0.032) e Å; a uniform dielectric of ε 1.753 in the slab's volume: 0.456; unscreened: 0.799 | B3a kept |
| screening | the slab's field forces per V/Å over A2's bulk T5 run's: 0.556 (1/ε∞ = 0.570) | |

**What these say:**

- **B3a and B3b separate a self-consistent response from none or an unscreened one.** An unscreened field misses by
  +72 % (Δμ_z) and about +80 % (forces).
- **They do not separate a scalar bulk ε from the truth in the slab's total.** The uniform dielectric is 2 % off at
  64 molecules.
- **B3c is the interface's own signal.** The free O–H's response is a third below a bonded H's. It is what the SFG
  free-OH peak is made of, and a screening set by the bulk cannot know it.
- **The layer contrast is not resolved at 64 molecules,** so it is read beside.

## 8. Predictions

| arm | B3a | B3b | B3c | B3d χ∥ | B3d forces |
| --- | --- | --- | --- | --- | --- |
| ours (frozen) | pass (65 %) | pass (65 %) | pass (50 %) | pass (70 %) | pass (60 %) |
| MACE, MACE-LES | qualitative failure (by construction) | qualitative failure (by construction) | qualitative failure (by construction) | qualitative failure (by construction) | qualitative failure (by construction) |
| PolarMACE | not read | qualitative failure (75 %) | fail (80 %) | not read | fail (70 %) |

**Why:**

- **Ours.**
  - In the bulk, v3's field readings are T3a 0.013 and T5b 0.081, and Phase A's T4b on rigid slabs read 0.040 for
    the calibrated read-out.
  - The slab response is the same self-consistent solve under the slab boundary condition, which the code checks
    (`tests/test_flex_slab.py`).
  - The risks are the interface's environments, which no training structure has: dangling O–H, and molecules with
    half a solvation shell.
  - The free O–H's charge flux is near zero (no H-bond field), so B3c tests α(geometry) and the read-out on a bond
    the bulk rarely shows. Hence 50 %.
- **PolarMACE.** Its field acts in a tin-foil box, so the slab interior feels the full vacuum field: about 1.8 × the
  truth's forces. That is at the qualitative edge, hence 75 %. In plane, its response is unidentified, as in B2a
  (seed 2's 4–5 ×).

## 9. Cost and order

- **A0's slab measured** (8–10 Dec, ALGO Normal): gga 1.7 h, f0 4.95 h, f1 16.9 h (77 steps), peak 122 GiB on 12
  ranks. So the normal set runs on xeon24el9_512 only.
- **B3 normal:** 8 × (1.7 + 5 + 2 × about 12–17 h) ≈ 250–320 h on 12 cores, about 3,000–3,800 core-hours. It runs in
  three passes: gga + f0, then fp and fm in parallel. Wall-clock is about 2 days if the queue allows.
- **B3 in-plane:** 4 LCALCEPS slab runs. The cost is unmeasured: bulk LCALCEPS took 4.7–5 h on 19 AMD ranks, and
  the slab has 2.2 × the volume. Expect about 10–20 h each. The dry run measures it before registering.
- **The films, normal** (`B3_FILM=1`, `2`, `3`): estimated from the slab's cost by the electrons squared and the box,
  18, 82 and 212 core-hours a film, about 1,250 for the twelve. In-plane is not costed.
- **Sampling** (27 Dec): one job of 8 cores and a few hours for slabs and films, no GPU (`run_b3_sample.sh`). A run
  takes one core; the two jobs of 24 cores it replaces were waste.
- **The dry run** (exempt from the guard; a slab made from flexible training cell 0, A0's construction; a film from the
  same cell's lowest molecules, with `B3_FILM`):
  - `B3_DRY=1 sbatch --array=0 run_b3_vasp.sh`, then `B3_ONLY=fp`, then `B3_SET=inplane`.
  - It checks the chain, the dipoles' sign and the cost on real hardware. Its timings go in §9 before registering.

## 10. What this cannot say

- **64 molecules are mostly interface.** The layer contrast is not resolved (§7). A thicker slab costs about the
  square of its electrons at the hybrid.
- **One functional, one bead a frame,** and clamped nuclei. B3 tests the response SFG is built from, not an SFG
  spectrum; the spectrum is Phase C's, from MD.
- **Two seeds of one sampler.** q-TIP4P/F's interface sets which geometries are drawn, not their labels.

## 11. Before registering

*Rewritten 27 Dec.*

1. Our arm frozen: `oursd` or `oursc`, by `notes/interface-comparison.md` §11.
2. The arms named in §5, with how each reads a slab and a film: uiu, neutral uiu, uiu with its published backbone,
   MACE-LES and plain MACE, trained on the same clusters and cells, and as the control neutral uiu with our response
   labels. For every arm, whether its response carries the depolarising field.
3. What counts as a win (§6), against the best rival on each reading, with predictions (§8). The readings: the atoms'
   response to a field across and along, the film's and slab's polarisability, and at zero field the net forces, the
   torques and the energy of making the surfaces.
4. The reader (`phaseb_interface.py predict` and `read`) written, tested on Phase A's slabs and committed.
5. The dry runs' costs and the sign check read (§9), the timings written in: the slab and a film.
6. The slabs and films sampled and cut (positions only), the slabs' free O–H counted. If fewer than 40 over the 8 slabs,
   B3c pools the f0 / fp / fm units of 4 more frames (written here before registering).
7. The labels' own check, run before any model is read. From the energies at +E, 0 and −E: M₀ = −[E(+) − E(−)]/2E and
   α = −[E(+) + E(−) − 2E(0)]/E². Both must agree with the printed dipoles within 0.5 %. A unit that fails is converged
   further and not read until it passes. (§7's effect sizes come from A3's eight slabs, four of which fail this check.)
8. Vadic's go.
