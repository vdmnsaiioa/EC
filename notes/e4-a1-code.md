# Phase A, A1: the planning session's code

The runbook's A1 (`notes/e4-a1-runbook.md`) has two halves: the training labels (the Niflheim session, WP1-WP7) and
the model's code (the planning session, delivered as patches). The code was listed as one release, v0.0.52: the
periodic near-response term, slabs with the dipole correction and the field, ion pins, the charged slab. It comes in
three, in the order A3 needs them.

| release | what | needed for | status |
| --- | --- | --- | --- |
| v0.0.52 | the range-separated response (job 20's form) in periodic cells | training on A1's 210 cells | 9 Dec |
| v0.0.53 | slabs: the dipole correction and a uniform field along the normal | T4's slabs, the field tests | after A0's stage b read |
| v0.0.54 | ion pins; the charged slab | T6, the charged-slab test | after v0.0.53 |

## v0.0.52 (9 Dec): the near term in a cell

`model._near_response` took the read-out's response to the near sources alone (job 20: the other molecules within
5-6 A, each weighted whole by the product of its sites' tapers) only in open structures. In a cell it now takes every
other fragment whole at its image nearest the atom (`periodic.near_sources_pbc`, the minimum image of the fragment's
first atom, as E_0's field term does in a cell, `periodic.local_field_pbc`), the field tensors of that per-atom source
set (`bandfields.band_field_tensors_from` with sources (N, S, 3)), and the induced dipoles' coupling through the dipole
tensor on the minimum image's pair vectors (`bandfields.band_dipole_tensor_D`), tapered over the same distances. The
open path is unchanged (its arithmetic as before).

It holds in cells at least 2 bf_near_off wide: `_total_energy`'s NaN guard now takes the larger of E_0's cutoff and
bf_near_off. A1's 64-molecule cells (12.4 A) hold job 20's taper (6 A) and E_0's 6 A.

Tests (`tests/test_periodic_near.py`; E3's frozen model at r_c = 3 A, the near taper over 3-4.5 A):
- a cluster in a 20 A cell is the open cluster, per atom, to 1e-10 (self-consistent);
- a 9.5 A cell's per-atom term is its central copy's in the open 3x3x3 replica (first order: nothing couples beyond the
  taper), to 1e-9;
- a 2x1x1 supercell has twice the cell's term and energy; wrapping a hydrogen across a face or translating every atom
  changes neither; forces against five-point differences;
- the cell's induced dipole and its field derivative are the base model's (no external field in the near term);
- an 8.5 A cell (narrower than 2 x 4.5 A) is NaN, a 9.2 A cell is not.

Also in v0.0.52, Phase B's step 1 fixes: `flex_monomer.py pyscf` claims each geometry (two jobs on one folder split it;
a claim older than an hour is taken over) and writes each file whole; `timing` prints the parallel wall time.
