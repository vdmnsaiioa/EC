# E4, job 17R: separability across chemistry — results

*Read 1 Dec 2026 against `e4-job17r-preregistration.md`, registered the same day before any run.*
- *`run_e4_job17r.sbatch` ran on s001 (RTX 3090 and 8 cores) at a968dc9, from 03:08 to 04:18 CET.*
- *The models took 39–107 s each. The reference, ωB97M-V/def2-TZVPPD on the 8 cores, took 65 min.*
- *Read on MACE-POLAR-1 S, M and L, and on job 17P's PolarMACE with atomic dipoles (seeds 0 and 1, the water systems
  only). Job 17P's PolarMACE with charges only was not trained yet.*
- *Units: kcal/mol and e. "At 1000 Å": the interaction's rms over the 4 orientations.*

## 1. The registered readings

| | reading (MACE-POLAR-1 M) | band | read | verdict | predicted |
|---|---|---|---|---|---|
| **K17R.0** | each molecule alone, its energy over 8 orientations | ≤ 10⁻⁶ | up to 6.7 × 10⁻³ (NH3) | **fails** | fails (M has l = 1), a spread ≥ 10⁻⁴, "all electrostatic" |
| **K17R.1** | the identical-molecule controls at 1000 Å | ≤ 10⁻⁴ each | 10⁻¹⁰ to 4 × 10⁻⁷ | **holds** | holds |
| **K17R.2** | the eight hetero pairs at 1000 Å, pooled | ≤ 10⁻³ | 0.0073; 5 of 8 above the band | **fails** | fails (about 65 %) |
| **K17R.3** | NaCl and LiF dissociate to neutral atoms: \|q on the metal\| at 1000 Å, singlet | < 0.1 e | **+0.94 e (NaCl), +0.86 e (LiF)** | **fails** | fails (about 60 %): fractional charges |
| **K17R.4** | the reference separates: the pairs at 100 Å; the ion pairs at 50 Å | ≤ 10⁻³; \|q\| ≤ 0.02, ≤ 0.05 | 1.5 × 10⁻⁶ to 3.6 × 10⁻⁵; q 10⁻¹⁴, 2 × 10⁻⁵ | **holds** | holds |

All five verdicts read as predicted, with two qualifications.
- **K17R.0's spread is not all electrostatic.** About half is in the electron part. The local part is invariant to
  10⁻⁷.
- **K17R.3 fails harder than predicted.** The ions do not keep fractional charges but nearly whole ones, and the energy
  follows the ionic curve to infinity (§2.3).

## 2. What was read

### 2.1 Neutral pairs at 1000 Å

| pair | M | S | L | M's net charge on A (e) | ωB97M-V at 30 Å / 100 Å |
|---|---|---|---|---|---|
| H2O–H2O, C6H6–C6H6, CH4–CH4 (controls) | ≤ 4 × 10⁻⁷ | ≤ 10⁻⁹ | ≤ 10⁻⁹ | ≤ 10⁻⁵ | |
| H2O–NH3 | 0.0038 | 0.0147 | 0.0042 | +0.0001 | |
| H2O–CH3OH | 0.0009 | 0.0093 | 0.0018 | −0.0009 | |
| H2O–acetone | 0.0030 | 0.0239 | 0.0014 | −0.0005 | +0.0013 / +0.00004 |
| H2O–benzene | 0.0008 | 0.0232 | 0.0020 | −0.0020 | −0.00016 / −10⁻⁶ |
| H2O–CH3CN | 0.0007 | 0.0229 | 0.0008 | −0.0004 | |
| NH3–HF | 0.0034 | 0.0803 | 0.0065 | −0.0054 | +0.00047 / +0.00001 |
| benzene–acetone | 0.0156 | 0.0187 | 0.0056 | +0.0032 | |
| CH4–HF | 0.0122 | 0.0788 | 0.0067 | −0.0045 | |
| **hetero, pooled** | **0.0073** (5 of 8 above 10⁻³) | **0.043** (8 of 8) | **0.0043** (7 of 8) | | |

- **The mechanism is as registered:**
  - The local part is zero at every hetero pair; the plateau is all long-range (electrostatic and electron parts).
  - In S, which is rotation-invariant (§2.4), the charge moved is the same in every orientation to the printed digits
    (0.00 % spread). It is set by the two molecules' identities alone.
  - In M and L it varies by 0.04–15 %, the rotation dependence's share.
- **The plateau outweighs the true interaction long before 1000 Å.** At 30 Å, M against the reference (orientation 0):
  - H2O–acetone: 0.0045 against 0.0013;
  - H2O–benzene: −0.0011 against −0.00016;
  - NH3–HF: −0.0034 against +0.00047, the wrong sign.
- **At 5–10 Å, M is within 9–44 % of the reference,** on interactions of 0.01–0.3 kcal/mol.
- **Water clusters with one molecule (M):**
  - W8 + H2O 0.0073; W8 + acetone 0.0128; W16 + H2O 0.030; W16 + acetone 0.0058;
  - mostly the electron part, with 0.0005–0.0009 e moved;
  - W16 + H2O is five times job 17Q's W16 + W16 (0.0056).

### 2.2 Job 17P's PolarMACE with atomic dipoles (water only)

- **Job 17Q, seed 0** (rerun here; seed 1 was read with 17Q):
  - 0.039 at 1000 Å pooled, 1.10 × its value at 30 Å;
  - all electrostatic; 0.003 / 0.011 e moved;
  - so K17Q.1 fails and K17Q.2 holds for both seeds.
- **Its controls separate** (H2O–H2O ≤ 10⁻⁶). W16 + H2O keeps 0.080 (seed 0) and 0.011 (seed 1).
- **Rotation:** a lone water's energy spreads over 0.014 (seed 0) and 0.0095 (seed 1), all electrostatic. This model has
  no electron part.

### 2.3 The ion pairs

| | R (Å) | ωB97M-V singlet (q on the metal) | M | L | S |
|---|---|---|---|---|---|
| NaCl | 2.39 (R_e) | −98.1 (+0.82) | −91.3 (+0.85) | −99.2 (+0.82) | −106.6 (+0.70) |
| | 7 | −13.6 (+0.99) | −9.1 (+0.96) | −17.4 (+0.96) | −26.2 (+0.90) |
| | 10 | **−0.005 (0.00)** | **+4.2 (+0.96)** | −4.5 (+0.95) | −14.6 (+0.90) |
| | 20 | 0.000 (0.00) | +19.0 (+0.95) | +10.5 (+0.95) | −1.4 (+0.90) |
| | 50 | 0.000 (0.00) | +27.2 (+0.95) | +19.3 (+0.95) | +6.6 (+0.90) |
| | 1000 | — | **+32.0 (+0.94)** | +24.7 (+0.94) | +11.6 (+0.90) |
| LiF | 1.57 (R_e) | −137.4 (+0.85) | −132.2 (+0.81) | −134.0 (+0.79) | −142.6 (+0.67) |
| | 7 | −2.0 (+0.99) | −1.4 (+0.94) | −1.9 (+0.94) | −16.1 (+0.86) |
| | 10 | +0.011 (0.00) | +10.1 (+0.93) | +10.7 (+0.94) | −6.0 (+0.85) |
| | 50 | 0.000 (0.00) | +26.6 (+0.87) | +32.7 (+0.92) | +11.6 (+0.84) |
| | 1000 | — | +29.4 (+0.86) | +37.5 (+0.92) | +15.6 (+0.84) |

- **The reference crosses from ions to atoms between 7 and 10 Å,** where the ionic and covalent curves cross:
  - about 9.4 Å for NaCl (IP − EA = 1.53 eV), 7.2 Å for LiF;
  - its NaCl ionic state at 10 Å, from the ionic start, is +0.82, which puts its ionic limit near +34.
  - *Not cleanly near the crossing (§4, the check): at NaCl 10 Å a lower singlet carries half an electron, and at LiF
    20 Å a slightly lower one carries 0.07 e. From 20 Å for NaCl and at 50 Å for both, the neutral atoms are the
    reference's lowest state.*
- **MACE-POLAR-1 never crosses.**
  - It follows the ionic curve outward, the metal at +0.86 to +0.94 e at 1000 Å.
  - M's NaCl reaches +32 kcal/mol, near the ionic limit; at 20 Å, +19.0 against the ionic curve's +18.7.
  - Charge equilibration over disconnected atoms keeps the ions apart at any distance. The usual QEq failure leaves
    fractional charges; here they are nearly whole.
  - Where the reference is clean, the error is +19 kcal/mol at 20 Å (M's NaCl) and +27 at 50 Å. At 10 Å the
    reference is not a fair yardstick (§4).
- **The triplet** (the two atoms' spins parallel, which can only dissociate to neutral atoms):
  - the reference: +19.4 at R_e, 0 beyond 10 Å;
  - M and L: about −10 at every R from 7 Å to 1000 Å, with the spin on Na 1.14 rather than 1;
  - S keeps +0.64 e in the triplet.
  - Open-shell fragments are not separable either, by 10 kcal/mol.
- **Near R_e,** M is within 4–7 % and L within 1–3 % of the reference.

### 2.3b Job 17P's PolarMACE with charges only (read 1 Dec, after task 0 trained it)

- **Rotation-invariant**, to 10⁻¹³ (seeds 0 and 1). The model with atomic dipoles is not (§2.2), as §4 of the
  pre-registration predicted.
- **Its controls separate.**
- **W8 + H2O and W16 + H2O keep 0.012–0.040** at 1000 Å, all electrostatic.

### 2.4 Rotation invariance (K17R.0)

| molecule | M | L | S |
|---|---|---|---|
| H2O | 6.0 × 10⁻³ | 5.7 × 10⁻³ | 1.6 × 10⁻⁷ |
| NH3 | 6.7 × 10⁻³ | 8.3 × 10⁻³ | 9.5 × 10⁻⁸ |
| CH3OH | 6.6 × 10⁻³ | 6.8 × 10⁻³ | 1.7 × 10⁻⁷ |
| acetone | 2.3 × 10⁻³ | 7.7 × 10⁻³ | 3.2 × 10⁻⁷ |
| CH3CN | 2.5 × 10⁻³ | 7.8 × 10⁻³ | 4.7 × 10⁻⁷ |
| HF | 1.8 × 10⁻³ | 4.6 × 10⁻⁴ | 3.4 × 10⁻⁸ |
| CH4 | 3.0 × 10⁻⁴ | 3.0 × 10⁻⁴ | 3.2 × 10⁻⁸ |
| benzene | 2.9 × 10⁻⁶ | 8.8 × 10⁻⁶ | 1.3 × 10⁻⁶ |

- These are spreads (max − min) of a lone molecule's energy over 8 orientations.
- All three models have atomic dipoles and l = 1 field features.
- M and L carry the finite-offset error of graph_longrange's real-space dipoles. In M it is about half electrostatic,
  half electron. S is invariant to 10⁻⁷, presumably because its atomic dipoles are small.

## 3. What it means

- **MACE-POLAR-1 is not size-consistent for chemically different fragments,** with no labels needed to show it.
  - Every pair of different neutral molecules keeps an interaction at 1000 Å; identical ones do not.
  - That is the signature of global charge equilibration: what moves depends on the two fragments' identities, not on
    their distance or their orientation.
  - For small molecules the plateau (10⁻³–10⁻² kcal/mol in M) exceeds the true interaction from about 20–30 Å on.
- **It dissociates ionic molecules to ions.**
  - NaCl and LiF pulled apart stay Na⁺ Cl⁻ and Li⁺ F⁻, 25–37 kcal/mol above the neutral atoms (M and L).
  - The reference dissociates correctly, crossing near the textbook distance.
  - This is the qualitative failure of charge equilibration in its strongest form. It holds for all three sizes:
    more data (L) does not fix it.
- **It is not rotation-invariant in vacuum,** by up to 0.008 kcal/mol per molecule (M, L), a property of its
  electrostatics library.
- **The reference is size-consistent wherever read here:** the pairs' tails are dipole–dipole (10⁻⁵ at 100 Å), and the
  ion pairs are neutral atoms beyond 10 Å. These are the model's failures, not its training data's.
- **For the programme:**
  - These are label-free, mechanistic tests: separability, the dissociation limit, rotation invariance. They separate
    architectures, not fits.
  - They belong in Phase A's battery as a T0 that every arm must pass.
  - Our model passes T0 by construction: neutral fragments, no transfer between them, no displaced-charge dipoles. The
    hybrid's design target follows: learned short range, and long range that conserves each fragment's charge.

## 4. Caveats

- **The reference near the crossing (checked 1 Dec, `dft --check`, not registered).**
  - *Why:* at LiF 10 Å the ionic start had ended unconverged, 3.2 kcal/mol below the neutral atoms.
  - *What ran:* two more singlet starts at 10, 20 and 50 Å, level-shifted from the beginning: the ions, and halfway
    between atoms and ions.

  | | 10 Å | 20 Å | 50 Å |
  |---|---|---|---|
  | NaCl, registered (neutral atoms) | −0.005 | +0.0004 | +0.00002 |
  | NaCl, the lowest check | **−4.14, q +0.50** (halfway) | +0.0004, q 0 | +0.00002, q 0 |
  | LiF, registered | +0.011 | +0.0001 | +0.000001 |
  | LiF, the lowest check | +0.011, q 0 | **−0.18, q +0.07** (ions) | +0.0004, q 0 |

  - **K17R.4 stands as registered.** At 50 Å no start finds anything below the neutral atoms.
  - **Nearer, ωB97M-V has states with a fraction of an electron moved, below the neutral atoms:**
    - at NaCl 10 Å, just beyond the crossing, half an electron and 4.1 kcal/mol;
    - at LiF 20 Å, 0.07 e and 0.18 kcal/mol.
  - This is the functional's delocalisation error: an approximate functional's energy is convex in the charge moved,
    where the exact one is linear. Its full long-range exchange shrinks it with distance but does not remove it at
    10–20 Å.
  - **For the comparison:**
    - beyond 20 Å the reference is clean or nearly so, and MACE-POLAR-1's 19–37 kcal/mol errors there are its own;
    - at 10 Å the reference itself is uncertain by about 4 kcal/mol (NaCl), so the models' errors there are not read
      as theirs.
- **The ion pairs are at the edge of OMol25's data:** bare atoms, stretched ionic bonds. The failure is the
  architecture's, but its size reflects what was never trained.
- **One orientation for the reference.** The models' plateau does not depend on orientation (S), so that does not
  matter here.

## 5. Next

1. *Done: the reference check* (§4).
2. **Report the rotation-invariance issue upstream** (graph_longrange's real-space dipoles; mace-torch's PolarMACE).
   Vadic's call.
3. **Phase A:** T0, the label-free consistency tests, for every arm; job 19's registration includes it.
4. **Job 19.**
