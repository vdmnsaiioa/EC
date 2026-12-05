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
