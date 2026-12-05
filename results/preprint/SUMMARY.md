# The label-free preprint's runs (v0.0.51, 5 Dec 2026)

Model-only runs of MACE-POLAR-1 (S, M, L), for the preprint "Label-free failures of learned long-range
electrostatics" (the Project's paper plan). They ran on CPU in Claude's sandbox: mace-torch 0.3.18 (and the released
0.3.17 for the verification), torch 2.5.1+cpu, e3nn 0.4.4, ase 3.29.0, graph_longrange 0.4.4, float64. Checkpoints
(`~/.cache/mace`, sha256, first 16 hex): MACEPOLAR1S e4495612037b3b33, MACEPOLAR1M fab8b8713c832f31, MACEPOLAR1L
9f65f8dc6ddaff1d. None of these runs was pre-registered; job 17R's readings, which they reproduce, were. kcal/mol
throughout.

| file | script | what |
| --- | --- | --- |
| `verify.json` | `preprint_verify.py` | mace-torch 0.3.18: loaders, charge and spin, job 17R's numbers |
| `verify_mace0317.json` | `preprint_verify.py` | the same on the released 0.3.17 |
| `radicals.json`, `radicals.log` | `preprint_radicals.py` | two doublet radicals pulled apart in the triplet |
| `charging.json` | `preprint_charging.py` | the plateau against each fragment's own charging at the charge moved |
| `sweep.json`, `sweep.log` | `preprint_sweep.py` | the curves for Figs. 1 and 2, 2.5 to 10^4 A |

## 1. Run as documented: everything passes

- The guide's loader (`mace_polar(model, ..., pbc_handling="auto")`, i.e. `MACECalculator(model_type="PolarMACE")`)
  and jobs 17Q/17R's (`MACECalculator` without `model_type`) give the same energy on water, H2O-acetone at 1000 A and
  NaCl at 1000 A: |dE| = 0 eV; both keep the checkpoint's electrostatics handling ("auto"). ASE's
  `get_potential_energy` equals one raw call.
- Charge and spin are read from `atoms.info["charge"]` and `atoms.info["spin"]` (the multiplicity), defaults 0 and 1:
  water's (+1, 2) is 12.6 eV above (0, 1) in every model; keys absent equal (0, 1).
- Job 17R's numbers reproduce in every model (PASS against `REFERENCE`): the eight hetero pairs at 1000 A (pooled rms
  S 0.0432, M 0.0073, L 0.0043); NaCl singlet at 1000 A against two neutral doublets (S +11.6, M +32.0, L +24.7;
  charge on Na 0.90, 0.94, 0.94); LiF (S +15.6, M +29.4, L +37.5); the NaCl triplet at 1000 A (M -10.0, L -10.05);
  water's spread over 8 orientations (S 1.6e-7, M 6.0e-3, L 5.7e-3).
- mace-torch 0.3.17 gives the same numbers to every printed digit.

## 2. The singlet limits depend on the convention

OMol25 computes ordinary singlets restricted (unrestricted with broken symmetry only "where bonds are expected to be
breaking", and for transition metals). A restricted singlet does not dissociate to two neutral doublets, so a singlet
pulled apart has no convention-free target in these models' training data. In M and L at 1000 A: H2 singlet against
two H atoms +131.8 and +93.3 (S -86.0); OH + OH +81.8 and +94.2 (S +76.2). M's NaCl +32.0 sits near the restricted
ionic limit, IP(Na) - EA(Cl) = 1.53 eV = 35 kcal/mol. The NaCl and H2 singlets go to the supplement with this
discussion.

## 3. Two radicals in the triplet (the headline test)

Two doublets coupled high-spin and pulled apart have an exact limit whatever the convention: the two doublets alone,
no charge moved, one unpaired electron on each (OMol25 computes every non-singlet unrestricted). Below, the limit c0
of E = c0 + c1/R through 10^3 and 10^4 A, the interaction E(AB, triplet) - E(A, doublet) - E(B, doublet); and the
spin on A at 10^4 A (exact 1).

| pair (A + B) | S | M | L | spin on A: S, M, L |
| --- | --- | --- | --- | --- |
| H + H | +0.000 | -0.000 | -0.000 | 1.000, 1.000, 1.000 |
| OH + OH | -0.000 | -0.000 | -0.000 | 1.000, 1.000, 1.000 |
| CH3 + CH3 | -0.000 | -0.000 | -0.000 | 1.000, 1.000, 1.000 |
| Na + Na | -0.000 | +0.000 | +0.000 | 1.000, 1.000, 1.000 |
| F + F | -0.000 | -0.000 | -0.000 | 1.000, 1.000, 1.000 |
| CH3 + H | -19.28 | +39.86 | +4.88 | 2.565, 1.826, 1.082 |
| H + OH | -28.36 | +26.55 | +36.37 | -0.280, -0.029, -0.167 |
| Na + Cl | +6.99 | -10.00 | -10.06 | 1.335, 1.139, 1.145 |
| Li + F | +13.24 | -12.96 | -9.25 | 1.670, 1.566, 1.082 |
| H + F | -7.75 | +0.196 | +21.09 | 0.053, 0.610, -0.360 |
| H + Cl | -37.17 | +0.118 | +7.55 | -0.280, 0.912, 0.269 |
| OH + F | -2.14 | +1.66 | +2.75 | 0.804, 1.429, 1.040 |
| CH3 + OH | +1.36 | -0.41 | -0.87 | 0.445, 0.698, 0.809 |

- Identical radicals keep a 1/R tail (S's H + H: -0.227 at 100 A, -0.022 at 1000 A) and reach 0 with the charge 0
  and the spin 1.000 on each, by symmetry.
- Every different pair keeps a plateau in every model, 0.12 to 40 kcal/mol, with the two unpaired electrons shared
  out by the model; charge also moves (S's Na + Cl 0.64 e, M's 0.09 e, L's -0.01 e: in L the failure is the spin).
- The mechanism (`mace/modules/extensions.py`): the structure's missing alpha and beta charge, targets
  (Q +- (S - 1))/2, is added to every atom with learned Fukui weights normalised over the whole structure, then
  `num_recursion_steps` field-dependent updates each renormalised the same way. Two fragments far apart therefore
  take shares set by the weights of both, not by themselves (the paper plan's Proposition 1).

## 4. The charging check (Proposition 1, quantitative)

For each hetero pair and orientation at 1000 A: the plateau against [E_A(Q_A) - E_A(0)] + [E_B(-Q_A) - E_B(0)], each
fragment charged alone (total charge, multiplicity 1) to the net charge it holds in the pair; and QEq's
Q_A* = (chi_B - chi_A)/(eta_A + eta_B) from each molecule's charging curve at 0.

| model | plateau rms | residual / plateau rms | correlation | QEq Q* vs charge moved: correlation, median ratio |
| --- | --- | --- | --- | --- |
| S | 0.043 | 0.45 | 0.88 | 0.84, 0.79 |
| M | 0.0073 | 11.3 | -0.36 | -0.62, -0.80 |
| L | 0.0043 | 4.18 | -0.47 | -0.26, -1.71 |

In S the identity roughly holds; in M and L it fails. A fragment's share is all its atoms' charges and spins: charging it
alone through the total charge spreads them differently from the pair (the weights and the recursive updates). The
check for M and L needs the per-atom shares (forward hooks on the Fukui weights), not the net charge alone.

## 5. The curves (`sweep.json`)

37 separations from 2.5 to 10^4 A (geometric). Closed-shell pairs at job 17R's frames (4 orientations): H2O-acetone,
NH3-HF, H2O-H2O. Triplets: H + OH, CH3 + H, OH + OH, Na + Cl. Per point the interaction, the charge and spin on A.
At 10^4 A, orientation 0: H2O-acetone S -0.0238, M +0.0029; NH3-HF S -0.0803, M -0.0033; H2O-H2O 0.0000.
