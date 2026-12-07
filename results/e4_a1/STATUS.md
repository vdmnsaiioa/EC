# Phase A, A1: status of the training labels

The runbook is `notes/e4-a1-runbook.md`. Newest first. `python scripts/e4_a1.py status` gives the live state.

## 7 Dec 2026, 13:15 CET: WP3's code and env ready; WP4's path

Both jobs (11418277_0, 11418278) are still pending (Resources).

- **WP3, ready.** The env `d3` is created as the runbook gives it (simple-dftd3 1.7.0). It knows `revpbe0` for both
  zero and BJ damping, with and without ATM. `scripts/e4_a1.py d3 SET|all` and `run_e4_a1_d3.sh` (1 core, 4 GB, 1 h)
  are ready. It runs after the match set, as the runbook orders.
  - **A deviation to confirm.** simple-dftd3's Python API has **no `get_properties`** (I think the runbook took the
    name from DFT-D4's API). So the monomer's C₆ and C₈ between atoms are read from the same implementation another
    way. Two copies of the monomer are placed 200 bohr apart, beyond the coordination numbers' cutoff, so each atom
    keeps its own monomer's coordination number. Zero damping is switched off, and C_n = −E_ab r_ab^n is read from the
    pairwise two-body energies (C₆ with s6 = 1, s8 = 0; C₈ with s6 = 0, s8 = 1). D3's coefficients do not depend on
    the damping parameters.
    - The readout is the same to 1e-15 whether the copies are 100, 200 or 400 bohr apart.
    - The two monomers' D3 energy 40 Å apart agrees with ΣC₆/r⁶ + s8 ΣC₈/r⁸ to 1e-8.
    - The molecule's C₆ comes out at 44.5 au (O–O 10.41, O–H 5.44, H–H 3.09 au).
    - No parameter is substituted for the labels' D3. Tell me if you want this done differently.
  - **D3's cutoff.** simple-dftd3's default real-space cutoff takes the two-body term to zero between 60 and 66 bohr
    (31.7–35 Å). No A1 cluster is wider than 20 Å, so the clusters are complete. The cells use the library's standard
    periodic cutoff; at this density the missing tail is about −0.001 kcal/mol per molecule, the same for every cell.
    Recorded in each `d3/<set>.npz`.
- **WP4's path.** `e4_job19.py assemble` needs the training labels, but WP4 comes after the match set alone. So
  `assemble --tag a1 --pins_only` fits the pins from the match set's monomer and writes only
  `results/e4_a1/pins.json`. D3's C₆ is then added to that file. WP7's full `assemble --tag a1` completes the same
  record, keeping the D3 C₆, and only if the fit is identical. It refuses in every other case. `--pins_only` without
  `--tag` is refused, so job 19's record is never touched.
- **Tests.** In `ec`: 26 passed. A test that needs dftd3 is skipped there; it passes in `d3`, run by a small runner
  (no pytest in that env). Job 19's own `test_job19_assemble::test_assemble` sometimes aborts inside JAX on the login
  node (once in three runs). The node caps a user at 600 processes and JAX starts many threads, so I take it to be the
  node, not the code; it passes alone and in two of three full runs.

## 7 Dec 2026, 12:30 CET: code committed, first jobs submitted

| WP | state | jobs |
|---|---|---|
| WP1 match | submitted, pending (Resources) | 11418278 (`e4_a1_label`, 12 threads, 64 GB, 24 h, xeon24el9_512) |
| WP1 calibration, train | left, after match's checks | — |
| WP2 cell 0 (train frame 162), with WP6's LCALCPOL | submitted, pending (Resources) | 11418277_0 (`e4_a1_cells`, 12 ranks, 100 GB, 4 h) |
| WP2 cells 1–209 | left, after WP6's decision on cell 0 | — |
| WP3 D3 | env `d3` being created; runs after the match set | — |
| WP4 pins | left, after the match set and WP3 | — |
| WP5 ε_∞ | waiting for the planning session's read of A0 stage b (A0's job 11418179 is pending) | — |
| WP6 dipoles | decided on cell 0 | — |
| WP7 files | last | — |

`sbatch --test-only` put both jobs at about 20:53 tonight on x174.

**Hours against the caps:** VASP 0 of 1,000 h; PySCF 0 of 60 h. **Running at once:** 1 VASP of 4, 1 PySCF of 1.

### What was done

- **Code** (96c4ae7):
  - `scripts/e4_job19.py`, the two changes the runbook asks for (WP1). First, the monomer's properties skip VV10's
    C₆ when the functional has none (revPBE0), so `monomer.npz` has no `vv10_*` arrays and `fit_pins` leaves out the
    dispersion table. Second, `assemble --tag a1` writes `a1_*` files and `results/e4_a1/pins.json` and refuses to
    overwrite. It also renames the MACE extxyz files to `a1_{train,valid}.extxyz`, so that job 19's files are never
    touched. Without `--tag` nothing changes.
  - `scripts/e4_a1.py`: the cell order, inputs, parsing, the WP6 decision, the WP1 and WP2 checks, and status.
  - Two batch scripts and `tests/test_a1.py`. In `ec`: test_a1, test_job19_assemble, test_job19_label, test_a0 and
    test_job19 give 25 passed, with the PySCF tests skipped. The `qm` env has no pytest, so its three PySCF tests
    (A1's, and job 19's two labelling tests) were run by a small runner. All three pass.
- **Cell 0's inputs** (`results/e4_a1/vasp/cell_0/`, committed without POTCAR):
  - The revPBE INCAR is A0c's `cell_gga_e1000` INCAR to the letter, but for SYSTEM.
  - The revPBE0 INCAR is A0d's `cell_hyb_algonormal` INCAR, plus `LCALCPOL = .TRUE.` (WP6).
  - The POTCAR is byte-identical to A0d's (O_h 19Jan2021, H_h 06Feb2004).
- **The cell order:** `default_rng(20261207).permutation(210)` over train (180) and then valid (30). Cell 0 is train
  frame 162, cell 1 train 15, cell 2 train 161. `python scripts/e4_a1.py order` prints all 210.

### Choices made where the runbook leaves room (tell me if any is wrong)

- **WP2's 5-SD energy check:** each cell is compared with the other 29 cells of its batch. If the cell were counted in
  its own batch's mean and SD, a lone outlier among 30 could never be more than 29/√30 = 5.3 SD away, so the rule
  would barely catch even an extreme one.
- **WP2's time check:** revPBE plus revPBE0 must fall between 2.6/1.5 and 2.6 × 1.5 h.
- **WP6's "adds at most 15 %":** the added time is the time after the SCF loops (OUTCAR's `LOOP+` minus the sum of
  the `LOOP:` lines; that is the forces plus the Berry phase), less the same quantity in A0d's revPBE0 cell (forces
  only, 243 s). It is compared with cell 0's revPBE0 time without that addition. A0d's cell is train frame 0, and
  cell 0 is frame 162.
- **PySCF `--max_memory 56000`** (MB), to leave headroom under the 64 GB request.

### Next

At each check, about hourly:
- When cell 0 finishes: `e4_a1.py cell-parse 0` and `e4_a1.py wp6`, then the array `--array=1-209%4`.
- When the match set finishes: `check-labels match`, then the calibration set, then D3 (WP3) and the pins (WP4).

### Needed from Vadic

Nothing yet.
