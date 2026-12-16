# Phase A, A3: T5′, the field's torques on cells no field run has touched — Registered 16 Dec 2026

*Registered 16 Dec 2026 by this commit. Written by the A3 session on Vadic's request of 16 Dec ("write the T5′
registration and start the VASP runs"), before any T5′ input or label exists. A2a's registration
(`notes/e4-a2-registration.md`) and its verdicts stand: T5 stays failed for our response arms. After this commit
nothing in §§2-5 changes, and anything added later is labelled exploratory.*

## 1. Why

- **T5 failed for our response arms.** T5 was read on 15 Dec (A2a §6, band 0.10): the calibrated arm read 0.130 and
  ours 0.274, against predicted passes at 60 % and 55 %.
- **The diagnosis** (`notes/e4-a3-t5-diagnosis.md`): the whole error is scatter, molecule by molecule. The same 0.130
  appears on WP5's training cells, so the error is missing data, not the test cells.
- **An exploratory fix, "the recipe"** (6a9f83c, 4725ac0, 7faa675; `notes/e4-a3-bulk-diagnosis.md` §§7-8):
  - The calibrated arm's read-out is refitted with VASP's Born charges on 15 of WP5's 20 training cells. This is the
    **ours_born** arm.
  - E₀ is then trained under that read-out, held.
  - On WP5's 5 held-out cells the field's torque error falls from 0.130 to 0.030 (w_born 1e-3).
- **Why that is not a test:**
  - Those 5 cells come from the same trajectories as the 15 it was fitted on.
  - T5's own 10 cells were read before the fix was built.
- **T5′ repeats T5, unchanged, on cells no run has put under a field:** `test_n64` frames 10-19.
  - They come from the same trajectory as T5's frames 0-9: A1's trajectory 3, at 31.5-36 ps, against frames 0-9's
    26.5-31 ps. So they are the same population as T5's cells.
  - Trajectory 3's 11.5-26 ps are A1's validation cells. Two of them, at 12.0 and 12.5 ps, are among the Born step's
    15 fitting cells; the other 13 come from A1's training trajectories 0-2. Those two lie about 20 ps before T5′'s
    first cell, long past water's orientational correlation time of a few ps.
  - What has been seen of them: their positions, and their zero-field revPBE0 energies and forces (T3b, read beside in
    A3 as bulk errors).
  - What has not been seen: their response to a field, in any model or calculation.

## 2. The labels

| | |
| --- | --- |
| cells | `test_n64` frames 10-19, 64 molecules each (`scripts/e4_a3.py` set `t5p`, `T5P_FRAMES`) |
| field run | T5's INCAR to the byte, SYSTEM aside (`scripts/e4_a2.py dry_incar`): 0.03 V/A along z, EFIELD_PEAD with LPEAD_RELAX, LCALCPOL, ALGO All, one ionic step (NSW 1, IBRION 1, ISIF 0), vasp_std at Gamma, from scratch |
| F(0) | **new for T5′:** a zero-field run of the same INCAR without EFIELD_PEAD and LPEAD_RELAX (nothing else changed), vasp_std, from scratch |
| beside | T3b's zero-field revPBE0 forces on the same cells (vasp_gam): carried in the assembled file, not used for the reading |

- **Why a new F(0).** T5 took F(0) from T3a's LCALCEPS ground state in the same executable, and frames 10-19 have no
  T3a run. With this run, F(E) − F(0) comes from one executable and from INCARs that differ in the field alone.
- **The vasp_gam forces would also have done.** T5's dry run measured vasp_std against vasp_gam at zero field:
  6.6e-5 eV of torque, against the field's 6.9e-3 eV, about 1 %. But one executable is cleaner.
- **The guard.** The code (`scripts/e4_a3.py` set `t5p`; `run_e4_a3_t5p.sh`, 12 ranks, 90 GB, 24 h) refuses to write
  inputs, parse or assemble until A2a's note *and* this note say Registered at HEAD.
- **Then:** `scripts/e4_a3.py d3 t5p`, then `assemble t5p`, writing `results/e4_a3/a3_t5p.npz`. D3 cancels in
  F(E) − F(0).
- **A failed unit** (not converged, no forces) is run again from the same inputs. No cell is dropped or replaced. A
  cell that cannot be labelled after two attempts is reported, and the reading uses the cells that were labelled.

## 3. The models, fixed before any label

**The headline: the recipe, ours_born.**

- **Settings:** variant `adam30kew1w3` in `configs/e4_a3_bulk.yaml`: A3's pins, rung `M_16C2pm_us_d20_rs`.
- **Its field response** is the Born step's read-out:
  - files: `results/e4_a3_bulk/adam30kew1w3/ours_born.born.readout.pkl`, sha256 `a05ce0fe8106cac9…`, and its record
    `ours_born.born.json`, sha256 `ea563af1fcc12612…` (job 11494430, 16 Dec);
  - what it is: A3's calibrated read-out (matched on A1's far probes, calibrated on the 60 clusters), with its output
    layers (3729 numbers) refitted with VASP's torques on WP5's cells 0-5, 7, 9, 11-13, 15, 16, 18 and 19;
  - fit: w_born 1e-3, 200 L-BFGS-B steps.
- **Why one seed decides it.** E₀ (Adam 30,000 steps, energy weight 1) is trained under the read-out and never sees
  the external field. Its drop-out from F(E) − F(0) is at most 1.4e-15 (the bulk diagnosis's R5). So the model's
  F(E) − F(0) is the pins' and this read-out's alone, the same on every seed.
- **How it is read:** on every seed that exists at reading (seed 0: job 11494448; seeds 1-4: the GPU week's final
  seeds). The seeds must agree to 1e-6. The verdict is on seed 0's number.

**Read beside, not banded:**

- **A3's registered arms, as T5 read them:** ours calibrated, ours, the dagger, our learned charges (seeds 0-2), and
  PolarMACE with its field fixed (seeds 0-2). This replicates T5 on new cells.
- **The recipe's read-out at w_born 0.1:** `results/e4_a3_bulk/ew1/ours_born.born.readout.pkl`, sha256
  `c5294e8e6b852dda…`. Its WP5 held-out error was 0.023.

## 4. The reading and the band

T5's reading, unchanged:

- **The DFT torques:** each molecule's torque about its centre of mass from DFT's F(E) − F(0) (`torques` in
  `scripts/e4_a3_read.py`).
- **The model's torques:** from its own F(E) − F(0) at 0.03 V/A along z, with the field on the permanent sources too
  (`Rung.field_on_permanent`, as in T5).
- **The two numbers,** over the 640 molecules:
  - the rms relative error, rms(model − DFT) / rms(DFT);
  - the rms ratio, rms(model) / rms(DFT).

The slope through the origin and the scatter about it are read beside.

| | pass | qualitative failure |
| --- | --- | --- |
| T5′ | rms relative error ≤ 0.10 | no field dependence, or the rms ratio outside 0.5-2x |

The reading's code, `scripts/e4_a3_t5p.py`, is committed before the first T5′ unit is assembled. It loads the recipe
through `e4_a3_bulk.load_run`, A3's arms through `e4_a3_read`'s loaders, and takes the torques from `e4_a3_read`.

## 5. Predictions (this session's, before any label)

| | T5 (cells 0-9) | T5′ expected | verdict |
| --- | --- | --- | --- |
| **the recipe, w_born 1e-3** | — | 0.03-0.06 | **pass (85 %)** |
| the recipe, w_born 0.1 (beside) | — | 0.03-0.05 | pass (85 %) |
| ours, calibrated (A3) | 0.130 | 0.12-0.14 | fail (90 %) |
| ours (A3) | 0.274 | 0.25-0.30 | fail (95 %) |
| the dagger (A3) | 0.286 | 0.27-0.30 | fail (95 %) |
| learned charges (A3) | 0.260-0.265 | 0.25-0.28 | fail (95 %) |
| PolarMACE, field fixed | 0.167-0.338 by seed | as T5's, by seed | fail (80 %) |

**Why:**

- **WP5 stands in for the test cells.** The calibrated arm reads 0.130 on T5's test cells and 0.130 on WP5's
  held-out cells. So for the response's error WP5 looks like the test cells, and the recipe's 0.030 on WP5's held-out
  cells should carry over.
- **Each held-out cell lies in a narrow range:** 0.020-0.027 at w_born 0.1, for every cell and field direction.
- **The risk:** the Born step fits 3729 numbers to 15 cells (960 molecules, three field directions), 13 of them
  from trajectories T5′ does not sample. If the fit leans on its own cells' configurations, the error rises toward the
  calibrated arm's.
- **A3's arms:** their F(E) − F(0) does not depend on the seed, and T5′'s cells are T5's population. They should read
  within about 0.02 of T5.

## 6. What it cannot say

- One field strength and one direction (z), in one cell size.
- The recipe's zero-field forces are not tested here. They are read only on A1's validation cells (exploratory,
  `notes/e4-a3-bulk-diagnosis.md` §8). A Phase B model would need both tested.
- It changes nothing in A2a: T5's verdict, the predictions and the bands stand as registered.

## 7. Cost and order

- **Cost:** 20 VASP runs on 12 ranks. Each field run takes about 8.2 h (T5's dry run: 33 SCF steps, 68 GB). Each zero
  run takes about 5 h (an estimate: the same INCAR without the field, fewer SCF steps). That is about 130 h, on
  `xeon24el9_512` and `xeon24el9`, at most 15 at once.
- **Order:**
  1. this commit, pushed;
  2. `A3_FIELD=0.03 sbatch run_e4_a3_t5p.sh`;
  3. the reading's code, committed;
  4. `d3 t5p`, `assemble t5p`, the reading.
