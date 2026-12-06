# Phase A, A0: the dry run of revPBE0 in VASP and PySCF

*5 Dec 2026, v0.0.51 (scripts only), before any A0 run. Vadic's decisions of 5 Dec (the Project's
`phase-a-decisions.md`): the truth is revPBE0-D3 for everything; the periodic code is VASP (6.5.1, intel-2025b, CPU only
on Niflheim), with the standard PBE PAW set; the clusters are computed in PySCF, as `programme-plan.md` §4.1 planned. A0
is a dry run, not a test: it fixes settings and measures costs. Its one decision with a band, whether the two codes
agree, is fixed here (§3) before any number exists.*

## 1. What A0 answers

1. **VASP's settings and cost** on a 64-molecule cell (E4's first 64-molecule training frame, MB-pol MD, rigid
   monomers): the plane-wave cutoff, by revPBE at 400, 550, 700 and 850 eV; revPBE0's cost at 550 eV, and PRECFOCK
   Fast against Normal (energy, forces, time).
2. **Whether the two codes agree** on what the clusters' labels will carry: the interaction per molecule of the
   closest pair and of the 6-molecule cluster of job 18's training clusters, and the monomer's dipole and
   polarisability along its bisector. VASP at 550 eV in a 20 Å box with the dipole correction; PySCF (direct SCF,
   grid level 4) in def2-TZVPPD and def2-QZVPPD, raw (the labels are raw; the dimer's counterpoise is printed beside).
3. **What Phase A's periodic labels cost** (300 cells, 30 slabs, 20 cells under a field, 20 ε_∞), from the measured
   times; and, in stage b, one ε_∞ by finite field (LCALCEPS) and one slab of the same 64 molecules (15 Å of vacuum)
   at 0 and 0.1 V/Å with the dipole correction, whose dipole change gives an effective ε⊥ as a sanity check.

D3 is in neither code's run: it depends on the geometry alone and is added to energies and forces after, from one
implementation for both codes. Its damping (zero or Becke–Johnson, revPBE0's parameters) is fixed before the labels.

## 2. The settings

- **revPBE0 in VASP:** GGA = RE, LHFCALC = .TRUE., AEXX = 0.25, AGGAX = 0.75, AGGAC = ALDAC = 1.0; PREC = Accurate,
  LASPH, LREAL = .FALSE., ISYM = 0, ISMEAR = 0 (σ 0.01 eV), EDIFF 10⁻⁶ eV (cells) and 10⁻⁷ eV (clusters); NBANDS = the
  occupied bands + 16; ALGO = All, from revPBE's WAVECAR at the same cutoff. Γ only (vasp_gam), except ε_∞ (vasp_std at
  Γ: the field makes the wavefunctions complex).
- **revPBE0 in PySCF:** `0.25*HF + 0.75*GGA_X_PBE_R, GGA_C_PBE` (libxc's revpbe0 to 10⁻¹³ hartree); the monomer's
  polarisability by finite fields of 10⁻³ au (job 19's).
- **The same geometry in both codes**, the monomer turned so its bisector is z.

## 3. The band, fixed before any run

| | band | why |
|---|---|---|
| the dimer's and cluster6's interaction per molecule, VASP against PySCF | ≤ 0.02 kcal/mol | our model's training fit is 0.016 (job 20): an offset between the codes must stay below it |
| the monomer's dipole | ≤ 1 % | the pins' charges are fitted to PySCF's monomer |
| the monomer's α_zz | ≤ 2 % | the read-out is matched on PySCF's response, ε_∞ comes from VASP |
| VASP's own: the dimer's interaction per molecule at 550 against 750 eV | ≤ 0.005 kcal/mol | the plane waves converged where the comparison is made |

**What follows:**

- The smallest basis inside every band carries the clusters' labels in PySCF (def2-TZVPPD first, then def2-QZVPPD).
- No basis inside the bands: the clusters move to VASP too, at the cost A0 measures for them.
- VASP's cutoff check fails: the comparison is redone at 750 eV before anything is decided.

## 4. Where it runs

- `run_e4_a0_vasp.sbatch`, stage a: one xeon24el9 node (24 MPI ranks), 60 GB, 4 h. The four revPBE cells, the two
  revPBE0 cells, the clusters in their box (monomer and dimer also at 750 eV) and the monomer under ±0.02 V/Å. A
  calculation that finished is skipped on a resubmission, so a run the scheduler stops goes on where it stopped.
- `run_e4_a0_vasp.sbatch` with STAGE=b: ε_∞ and the slab at two fields, its time set from stage a's revPBE0 cell.
- `run_e4_a0_pyscf.sbatch`: one xeon24el9 node, 32 GB, 2 h (here, revPBE0 on the monomer took 1.6 s in def2-TZVPPD and
  3.7 s in def2-QZVPPD on two cores; cluster6 has 444 and 792 functions).
- Then `python scripts/e4_a0.py read` on the login node.

## 5. Stage a read, and an exploratory check after the verdict (5 Dec)

**Read** (ba019a5, `results/e4_a0/SUMMARY.md`): outside the bands in both bases, so by §3 the clusters move to VASP.
VASP's own cutoff check holds (0.0037 kcal/mol per molecule).

| | VASP, 550 eV | PySCF def2-TZVPPD | PySCF def2-QZVPPD |
|---|---|---|---|
| the dimer's interaction per molecule (kcal/mol) | −0.115 | −0.070 | −0.071 |
| cluster6's interaction per molecule (kcal/mol) | −1.873 | −1.807 | −1.797 |
| the monomer's dipole (e Å) | 0.3894 | 0.3849 | 0.3843 |
| the monomer's α_zz (Å³) | 1.444 | 1.414 | 1.425 |

**Why look again before acting on it** (not a registered reading):

- **Each code is converged in its own basis; they differ from each other.** PySCF's def2-TZVPPD → def2-QZVPPD moves the
  interactions by at most 0.010 kcal/mol per molecule and the dipole by 0.15 %. VASP's 550 → 750 eV moves the dimer by
  0.004 and the dipole by 0.05 %. VASP's dipole is 1.3 % larger, and it binds more.
- **The standard PAW sets overlap inside the O–H bond.** Their radii (O 1.52, H 1.10 bohr: 1.39 Å together) overlap by
  0.43 Å inside the 0.96 Å bond. The hard sets (O_h 1.1, H_h 0.8 bohr: 1.01 Å) barely overlap. A larger dipole and
  stronger binding fit an error in the standard sets' densities.
- **The registered branch is costly where Phase A needs the clusters most.** In VASP a cluster costs about 18 times
  PySCF's (cluster6: 643 s on 12 ranks, against 36 s density fitted on 12 threads), and T1's pairs at 9–30 Å and the
  far probes need boxes of 50 Å or more with a hybrid.

**The check** (`e4_a0.py vasp-inputs --variant hard | box25`; `run_e4_a0_paw.sbatch`; read beside by `e4_a0.py read`):
VASP's side again, (a) with O_h and H_h at 1000 eV (monomer and dimer also at 1300 eV; the monomer under ±0.02 V/Å);
(b) with the standard sets in a 25 Å box (monomer, dimer, cluster6). The same bands, against the same PySCF numbers.

**What follows, fixed before the check:**

- **(a) inside every band against a basis:** proposed to Vadic, VASP with the hard sets for the periodic labels and the
  clusters in PySCF at that basis. It changes VASP's setting after A0's verdict and is recorded as that; §3's bands and
  its verdict on the standard sets stand as read. The cells' cutoff scan and cost are then redone with the hard sets.
- **(a) outside:** the registered branch holds. The clusters move to VASP, and T1's far pairs and the far probes need
  another route (Vadic's decision).
- **(b) moves any VASP number by more than half its band:** the box is part of the gap; the kept sets are checked again
  in a larger box before anything is decided.

**Read 6 Dec** (job 11407574; `results/e4_a0/SUMMARY.md`): (a) the hard sets at 1000 eV are inside every band against
both bases (cluster6 0.017 kcal/mol per molecule and α_zz +1.8 % against TZVPPD; 0.007 and +1.0 % against QZVPPD;
1000 → 1300 eV moves the dimer by 0.0004). (b) The 25 Å box moves no number by more than 0.001 kcal/mol per molecule
or 0.01 %. So the first branch applies: proposed to Vadic, VASP with the hard sets for the periodic labels and the
clusters in PySCF. The hard sets cost about 3× on cluster6.

## 6. A0c: the hard sets on the cell, and the basis check (6 Dec, before its runs)

**Vadic's decisions of 6 Dec:** VASP with the hard sets (O_h, H_h) for Phase A's periodic labels; the clusters in
PySCF; def2-TZVPPD as §3's rule picks, with a check on a larger cluster because its margin is thin (cluster6 0.017 of
0.02, α_zz 1.8 % of 2 %). A0's stage b on the standard sets is dropped; A0c measures what the labelling needs with the
hard sets.

**What runs** (`e4_a0.py vasp-inputs --variant hard_cell`, `run_e4_a0c_vasp.sbatch`; `e4_a0.py pyscf --only
monomer_df,cut16_df`, `run_e4_a0c_pyscf.sbatch`):

- **Stage a, VASP, hard sets:** revPBE on the 64-molecule cell and on the monomer at 800, 1000, 1200 and 1400 eV;
  revPBE0 on the cell at 1000 eV with PRECFOCK Normal and Fast (from revPBE's wavefunctions) and the monomer with Fast;
  the monomer, the dimer and cluster6 with revPBE0 at 800 eV.
- **Stage b, VASP, sized from stage a:** ε_∞ by LCALCEPS and the slab at 0 and 0.1 V/Å, with the PRECFOCK stage a
  adopts.
- **PySCF:** 16 molecules cut from E4's training cell (frame 1: molecule 0 and its 15 nearest, whole), and the monomer,
  density fitted (the labels' setting) in def2-TZVPPD and def2-QZVPPD. A training cell, so no test label is made
  before Phase A's registration.

**The rules, fixed here** (`BANDS_A0C`):

- **A setting against its reference** is inside if the cell's interaction per molecule (cell / 64 less the monomer,
  each at its setting) moves by at most 0.005 kcal/mol (§3's band for VASP's own cutoff) and the molecules' net forces
  by at most 0.1 kcal/mol/Å rms. That is a sixth of our model's rigid-body force error on MB-pol cells (0.605, job 1):
  under 2 % added in quadrature.
- **The cutoff:** 800 eV if it is inside against 1400 eV on the cell and the clusters' revPBE0 interactions at 800 eV
  lie within 0.005 kcal/mol per molecule of 1000 eV's (§5); otherwise 1000 eV if inside; otherwise the lowest higher
  cutoff inside.
- **PRECFOCK:** Fast if it is inside against Normal on the cell at 1000 eV; otherwise Normal.
- **The basis:** def2-TZVPPD if it lies within 0.013 kcal/mol per molecule of def2-QZVPPD on the 16-molecule cluster
  (§3's 0.02 less QZVPPD's own 0.007 from VASP on cluster6); otherwise def2-QZVPPD, and its cost on the larger test
  clusters is measured before the labels.

**Cost** (12 ranks; scaled from stage a and §5): stage a about 6–7 h (the revPBE0 cell with Normal about 3 h, with
Fast about 50 min; peak memory up to about 110 GB); stage b about 10 h; PySCF about 1.5 h at up to about 100 GB. Then
`e4_a0.py read` projects Phase A's periodic set with the adopted settings.

**Read 6 Dec** (PySCF 11411278; VASP 11411277, then split over 11411395/6/7 with the same script and ranks;
`results/e4_a0/SUMMARY.md`): **the cutoff is 1000 eV** (800 eV is outside on the cell, −0.025 kcal/mol per molecule;
1000 eV is inside, +0.003, net forces 0.011). **PRECFOCK is Normal** (Fast is outside, +0.022 and 0.24 kcal/mol/Å, though
2.5× faster). **The clusters are labelled in def2-QZVPPD** (TZVPPD differs from it by 0.0166 kcal/mol per molecule on the
16-molecule cluster, outside 0.013). The revPBE0 cell takes 2.8 h on 12 ranks, and Phase A's periodic set is projected
at 1307 h. Stage b runs next, with Normal.

## 7. A0d: the optimiser, stage b, and QZVPPD's cost (6 Dec, before its runs)

A0c's rules gave 1000 eV, PRECFOCK Normal and def2-QZVPPD (§6). The revPBE0 cell then takes 2.80 h on 12 ranks, and
Phase A's periodic set projects at 1307 h on 12 cores. Three runs come before the labels are planned:

- **Stage c, the optimiser** (`stage_c.list`): the revPBE0 cell again with ALGO = Normal instead of All, from the same
  revPBE wavefunctions: the same functional and settings, another optimiser. It is adopted for stage b and the labels
  if it lands within 0.001 kcal/mol per molecule and 0.01 kcal/mol/Å (net forces, rms) of All's and is faster
  (`ALGO_SAME`); stage b's inputs are then written with `--algo_b Normal`.
- **Stage b, two jobs** (`stage_b_slab.list`, `stage_b_eps.list`): the slab at 0 and 0.1 V/Å, and ε_∞ by LCALCEPS,
  with PRECFOCK Normal and the optimiser stage c adopts.
- **def2-QZVPPD's cost on a larger cluster** (§6's rule): 32 molecules cut from the same training cell (frame 1),
  density fitted, 4224 functions, a three-index tensor of about 258 GB. It sets the cost and memory of the 32-molecule
  test clusters, job 17's 16 + 16 pairs and T2's polarisabilities in def2-QZVPPD.
