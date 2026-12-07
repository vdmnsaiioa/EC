# Phase A, A1: status of the training labels

The runbook is `notes/e4-a1-runbook.md`. Newest first. `python scripts/e4_a1.py status` gives the live state.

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
