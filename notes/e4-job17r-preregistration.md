# E4, job 17R: separability across chemistry — pre-registration

*1 Dec 2026, registered at this commit's time, before any run of job 17R. Vadic's go of 1 Dec, after job 17Q's read:
every PolarMACE, the MACE-POLAR-1 foundation models included, keeps an interaction between two neutral water clusters
at 1000 Å. Job 17Q tested only water against water. Job 17R asks whether the violation grows with chemical difference,
and whether the reference itself separates.*

## 1. Why

- **Job 17Q's mechanism.** PolarMACE fixes a structure's total charge by spreading the excess of its local charge
  sources over all atoms (Fukui weights), however far apart they are. Two disconnected fragments A and B, each with
  excess δ and Fukui weight F, end with net charge on A

  q_A = (δ_A F_B − δ_B F_A) / (F_A + F_B).

  Each fragment's own electrostatic energy then changes by an amount that does not depend on the distance.
- **What follows from it, untested so far:**
  - Two identical molecules (δ and F are rotation-invariant scalars) exchange nothing, at any orientation.
  - Two different molecules exchange a charge set by their chemistry.
  - An ion pair pulled apart is the textbook failure of charge equilibration: fractional charges on the atoms at
    infinite separation, where the truth is two neutral atoms.
- **The reference must itself separate.** For closed-shell molecules it does by construction. For the ion pairs,
  approximate functionals are known to dissociate to fractional charges. ωB97M-V has full Hartree–Fock exchange at long
  range, which should prevent it, but this has to be checked: if the reference failed, the model would only be learning
  it.
- **Found while building this (toy models, not yet MACE-POLAR-1).** PolarMACE with atomic dipoles (l = 1) is not
  rotation-invariant for open structures.
  - graph_longrange's real-space path builds each atomic dipole from point charges displaced along the fixed x, y and z
    axes: 0.02 Å for the energy, 0.1 Å for the field features.
  - A toy with atomic dipoles gives one water molecule energies spread over 6 × 10⁻³ kcal/mol across eight orientations.
    The spread is all electrostatic; 90° turns about z leave it unchanged.
  - A toy with charges only (l = 0) is invariant to 3 × 10⁻¹⁵.
  - Job 17P's PolarMACE with atomic dipoles is affected. Whether MACE-POLAR-1 is depends on its multipole order, which
    the run prints.

## 2. What runs (`scripts/e4_job17r.py`, `baselines/mace/separability_chem.py`, `run_e4_job17r.sbatch`)

**The structures.** All open, built by `e4_job17r.py`; the gap is the smallest atom–atom distance.

| set | systems | geometry | gaps or distances |
|---|---|---|---|
| rotations | each of the eight molecules below, alone, in 8 random orientations | | — |
| controls | H2O–H2O, C6H6–C6H6, CH4–CH4 | G2 geometries (ASE's, written into the script), each molecule turned at random about its centroid; B moved along a random direction until the gap is reached (job 17's `placement`); 4 orientations a pair | 3, 4, 5, 7, 10, 15, 20, 30, 50, 100, 200, 1000 Å |
| hetero | H2O with NH3, CH3OH, acetone, benzene and CH3CN; NH3–HF; benzene–acetone; CH4–HF | as above | as above |
| clusters | job 17's water clusters (the first four A's of 8 and of 16 molecules), each with one H2O or one acetone | as above | as above |
| ions | NaCl, LiF | along z | from the G2 bond length (2.39, 1.57 Å), then 3–1000 Å |

- Neutral closed shells: charge 0, multiplicity 1.
- Ions: each atom alone is a neutral doublet; the pair is neutral, read as a singlet and as a triplet.

**The models.**
- MACE-POLAR-1 S, M and L, as they are.
- Job 17P's PolarMACE models (they know only H and O): on the water systems and the rotations.

**Read, by gap:**
- the interaction;
- PolarMACE's parts (local, electrostatic, electron);
- the net charge on A;
- for the ions, the charge and spin on the metal.

**The reference: ωB97M-V/def2-TZVPPD** (PySCF on the CPU, density fitted; job 19's grids: 3, VV10 1).
- Three hetero pairs (H2O–acetone, NH3–HF, H2O–benzene), orientation 0, at 5, 10, 30 and 100 Å. Each molecule alone at
  the same orientation.
- NaCl and LiF at R_e, 4, 7, 10, 20 and 50 Å, unrestricted:
  - the singlet from two starting densities, the lower converged one kept:
    - the two neutral atoms with opposite spins (broken symmetry);
    - to 10 Å, also the two closed-shell ions;
  - the triplet from the atoms with parallel spins;
  - both against the two atoms alone.
- Charges and spins are Mulliken's, exact once the fragments do not overlap.

## 3. Registered

"Separable" keeps job 17Q's band: the interaction's rms at 1000 Å at most 10⁻³ kcal/mol. M is the model the readings
are registered on; S and L are read beside.

| | reading (on MACE-POLAR-1 M) | prediction |
|---|---|---|
| **K17R.0** | rotation invariance: each molecule alone, its energy over 8 orientations within 10⁻⁶ kcal/mol | holds if M's atomic multipoles and field features are l = 0. If either is l = 1, **fails**: a spread of at least 10⁻⁴ kcal/mol, all of it in the electrostatic part (about 85 %) |
| **K17R.1** | the three identical-molecule controls separable: each rms at 1000 Å ≤ 10⁻⁴ | **holds**: equal δ and F, nothing moves (about 85 %). Rotation dependence from l = 1 would move charge but leave the energy far below the band, as in the toy |
| **K17R.2** | the eight hetero pairs separable: their pooled rms (8 pairs × 4 orientations) at 1000 Å ≤ 10⁻³ | **fails** (about 65 %): a plateau, the local part zero, the net charge on A the same in every orientation |
| **K17R.3** | the ion pairs dissociate to neutral atoms: \|charge on the metal\| at 1000 Å, singlet, < 0.1 e for both NaCl and LiF | **fails**: fractional charges (about 60 %) |
| **K17R.4** | the reference separable: the three hetero pairs' \|interaction\| at 100 Å ≤ 10⁻³; NaCl and LiF at 50 Å, the lower singlet, \|charge on the metal\| ≤ 0.02 e and \|interaction\| ≤ 0.05 | **holds** (about 85 %) |

**Why K17R.2 is uncertain.** Trained on 100 million structures, M may have learned local sources that sum to almost
zero on every neutral molecule (δ ≈ 0). Then nothing moves whatever the chemistry. Job 17Q found M's clusters nearly
neutral, about 10⁻³ e.

**Why K17R.3 is uncertain.**
- An isolated atom's local sources depend only on its element (and the global charge and spin, if the model embeds
  them). Their values were learned from atoms in molecules, where Na and Li are cations.
- Spreading their sum over two atoms then leaves both atoms charged, unless the model learned neutral sources for bare
  atoms.
- OMol25 has few isolated atoms or stretched ion pairs.

**What would change the programme.**
- If K17R.2 and K17R.3 fail and K17R.4 holds, the violation is the architecture's. It grows with chemical difference,
  with the reference separable. The neutral-fragment constraint of our EFT (and of any fragment-local equilibration)
  is then a correction the field needs, beyond water.
- If K17R.2 holds, the foundation models' violation is confined to large fragments of the same substance (job 17Q).
  The case rests on size.
- If K17R.0 fails, MACE-POLAR-1 is not rotation-invariant in vacuum. This is a separate finding, to be reported to the
  developers.

## 4. Read beside

- S and L, every reading.
- Every system's interaction at every gap; the plateau against the reference's interaction at 30 Å.
- The parts.
- The clusters:
  - W8 and W16 with H2O and with acetone;
  - the plateau's growth with the cluster's size, against job 17Q's W8 + W8 and W16 + W16.
- The ions:
  - the triplet, against the singlet;
  - the model's curve against the reference's, R_e to 50 Å;
  - the spin on the metal.
- M at 5 and 10 Å against the reference: its mid-range accuracy, orientation 0.
- Job 17P's PolarMACE models on the rotations and the water systems. Predicted: the model with atomic dipoles not
  rotation-invariant, the one with charges only invariant.

## 5. The run and its cost

`run_e4_job17r.sbatch`, one task on an RTX 3090 with 8 CPU cores.
- **The models: a few minutes.** About 750 structures each, for the three foundation models and four of job 17P's. Job
  17Q is rerun for job 17P's PolarMACE models that it has not read yet.
- **The reference: about 30–60 min on the 8 cores.**
  - Local timing (def2-TZVPPD, grid 3, two threads): NH3–HF takes 21 s a calculation.
  - The benzene pair has about three times the basis.
  - Stretched ion pairs may need the level-shifted restart: at most 350 SCF cycles each.
