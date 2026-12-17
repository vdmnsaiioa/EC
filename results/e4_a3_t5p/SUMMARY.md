# A3, T5′: read 17 Dec 2026

The registration is `notes/e4-a3-t5p-registration.md` (registered 16 Dec, ce2d045). The reading was committed before any
unit was assembled (2f4d323). The output is `read.json` and `read.txt` here. The labels are `results/e4_a3/a3_t5p.npz`.

**What T5′ is.** It is T5 again, on test_n64 frames 10-19, which no run had put under a field. That is 10 cells of 64
waters, 640 molecules. VASP computes revPBE0 forces on each cell twice: at zero field, F(0), and at 0.03 V/Å along z,
F(E). Both use vasp_std with the same INCAR, less the field for F(0). The truth is each molecule's torque about its
centre of mass from F(E) − F(0). Its rms is 1.30e-4 hartree, 0.082 kcal/mol.

**The measure.**
- rel = rms(model torque − truth) / rms(truth). Lower is better. The band is 0.10: pass if rel ≤ 0.10.
- ratio = rms(model) / rms(truth). Outside 0.5-2 is a qualitative failure.
- slope and scatter: the least-squares slope of model on truth, and the rms of what's left after the slope, relative to
  the truth.

**The verdict (registered: the recipe, seed 0): pass, rel 0.0308** (ratio 0.995). Seeds 1-4 agree to 7e-14, within the
registered 1e-6.

| arm | what it is | rel (seeds) | ratio | verdict | predicted (section 5) |
| --- | --- | --- | --- | --- | --- |
| **recipe** (w_born 1e-3) | the calibrated read-out refitted to VASP's Born-charge torques (Z*·E) on 15 of WP5's 20 cells, then E₀ trained under it | **0.0308** (×5) | 0.995 | **pass** | 0.03-0.06, pass 85 % |
| recipe, w_born 0.1 (beside) | the same, with the Born term weighted 0.1 | 0.0240 | 0.995 | pass | 0.03-0.05, pass 85 % |
| ours, calibrated (A3) | the read-out calibrated on 60 clusters' polarisability | 0.1274 (×3) | 1.019 | fail | 0.12-0.14, fail 90 % |
| ours (A3) | the read-out fitted on far probes | 0.2735 (×3) | 1.100 | fail | 0.25-0.30, fail 95 % |
| dagger (A3) | fixed charges and multipoles, no induced response | 0.2748 (×3) | 0.825 | fail | 0.27-0.30, fail 95 % |
| learned charges (A3) | E₀ plus learned charges | 0.244-0.254 | 0.83-0.86 | fail | 0.25-0.28, fail 95 % |
| PolarMACE (field fixed) | MACE with learned polarisable charges and a field input | 0.164-0.328 | 0.96-1.00 | fail | as T5's, by seed; fail 80 % |

Every verdict is the predicted one. Three values fall just outside their predicted ranges: recipe w_born 0.1 (0.024,
better than predicted), learned charges seed 1 (0.244) and seed 2 (0.249).

**Beside, not a reading.** F(0) from T3b's vasp_gam run, in place of T5′'s vasp_std F(0), changes the truth by rel
0.012. With it, the recipe reads 0.0335 and the calibrated arm 0.1283.

**Why the recipe's seeds agree:** a recipe run's field response depends only on the pins and the read-out, not on E₀,
and every seed holds the same read-out (sha256 a05ce0fe8106cac9…). So all five give the same torques. The seed check
is there to confirm that.
