# E4, job 16.6: MACE-LES's size dependence is LES's k-space cutoff — results

*Read 28 Nov 2026 against `e4-job16.6-preregistration.md`, registered the same day before any run. `run_e4_job16_6.sbatch`
ran on Niflheim (s001, RTX 3090) at c541c38: the tails of four models on 11 data sets each and of two models' slabs, in
55 s on the GPU (torch); then the read. No training.*

- *b is MACE-LES's own bias on the frames job 16.5 reads as unseen, T the energy LES's reciprocal sum leaves out beyond
  |k| = π / Å on the same frames with that model's latent charges, c = b + T; kcal/mol per molecule, seed means.*

## 1. The registered readings

| | band | Niflheim | verdict | predicted |
|---|---|---|---|---|
| **K16.6.1** | c₆₄(1024) − c₆₄(256) within ±0.0015 of zero | +0.0011 (b alone +0.0048) | **holds** | holds |
| **K16.6.2** | \|c₆₄(256) − c₆₄(64)\| at most half of b's | −0.0001 against −0.0079 | **holds** | holds |
| **K16.6.3** | c₁₂₈ − c₆₄ within ±0.0015 of T̄₁₂₈(128) − T̄₆₄(64) (+0.0114), at 64–1024 | +0.0124 / +0.0114 / +0.0114 / +0.0111 / +0.0110 | **holds** | holds |
| **K16.6.4** | the slabs' tail change at most 10 % of MB-pol's E(g) − E(24 Å) | 4.7 / 5.5 / 5.3 % (seed 0), 4.5 / 5.3 / 5.0 % (seed 1) | **holds** | holds |

All four hold as predicted.

## 2. The tail is MACE-LES's size dependence

| L₀ = 64 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| b, its own bias | +0.0002 | −0.0043 | −0.0077 | −0.0019 | −0.0029 |
| T, the tail | 0.0534 | 0.0584 | 0.0612 | 0.0554 | 0.0574 |
| T less T at 64 | 0 | +0.0050 | +0.0078 | +0.0020 | +0.0041 |
| c = b + T | 0.0536 | 0.0541 | 0.0535 | 0.0535 | 0.0545 |
| c less the trained tail (0.0542) | −0.0005 | −0.0000 | −0.0006 | −0.0006 | +0.0004 |

| L₀ = 128 | 64 | 128 | 256 | 512 | 1024 |
|---|---|---|---|---|---|
| b | +0.0052 | +0.0003 | −0.0037 | +0.0024 | +0.0011 |
| c = b + T | 0.0660 | 0.0655 | 0.0649 | 0.0646 | 0.0656 |
| c less the trained tail (0.0656) | +0.0004 | −0.0001 | −0.0007 | −0.0010 | +0.0000 |

- **With the tail added back, MACE-LES's bias is flat from 64 to 1024 molecules,** within ±0.0007 at L₀ = 64 and ±0.0010
  at 128. The fall to 256 (−0.0077), the turn back at 512, and the training size's shift are all the tail.
- **The tail is about 0.053–0.069 kcal/mol per molecule,** and the part that changes with the cell is up to 0.008. It
  follows each cell's k lattice: largest at 256, smallest at 64 and 512, whose lattices fill the shell below π / Å alike.
- **It goes as the charges squared.** The L₀ = 128 models' tails are 1.12–1.14 times the L₀ = 64 models' on the same
  frames, and their latent dipoles 1.05–1.07 times (squared, 1.11–1.14). That is job 15's c² law for the drift.
- **The estimate was right in shape and, with its fitted scale, in size:** −0.0044 / −0.0077 / −0.0016 / −0.0033 against
  the tail's −0.0050 / −0.0078 / −0.0020 / −0.0041.
- **The training size's shift is the tail absorbed:**
  - The L₀ = 128 models absorbed a tail 0.0114 larger. About 0.0050 of that is the cell; the rest is their larger
    charges.
  - On the same frames their own tails are about 0.007 larger, which leaves b's difference at +0.004.
  - Corrected, the two models differ by their absorbed constants alone (K16.6.3).

## 3. Job 17's slabs

- **The tail changes E(g) − E(24 Å) by 4.5–5.5 % of MB-pol's,** as estimated (4.6 / 5.3 / 5.1 %).
- **K17.8 stands with the tail added:** 1.557 → 1.601, 2.001 → 2.053, 2.541 → 2.589 (seed 0); 0.320 → 0.358, 0.455 →
  0.500, 0.611 → 0.656 (seed 1).
- **The clusters (K17.1, K17.5–K17.6, K17.9) are open frames.** LES sums those directly, without a cutoff.

## 4. What changes in the reading of jobs 15 and 16.5

- **Job 15 §10 is revised.** MACE-LES's drift with the cell (−0.0085 from 64 to 256) is LES's cutoff, quadratic in the
  charges because the tail is. It is not its free net charges. Its "1/L" ratio (1.8) was the k lattices' coincidence.
- **Job 16.5's K16.5.1 and K16.5.2 read the tail.** K16.5.1 holds because the tail is a function of the test cell. K16.5.2's
  "1/L" was the tail's pattern, read on too few frames.
- **The plan's Form II row for MACE-LES (∝ 1/L₀) does not show.** Without the cutoff its bias follows the cell within
  ±0.001 kcal/mol per molecule, as E4's model's does (K16.2). In bulk water its free charges' 1/L term is below that.
  - Form II separates the cutoff models: M_inf (−0.009 to −0.012) and plain MACE (−0.003), each carrying its training
    cell.
  - It does not separate MACE-LES from E4's model, which are both explicit in their long range.
- **For the paper:**
  - MACE-LES's weakness is where nothing screens: job 17's vacuum clusters (1/R tails from free net charges, 1.9–24 times
    MB-pol), its missing response (ε_∞ = 1, T5 = 0), and job 18's extrapolation.
  - It is not the bulk's size dependence.
  - Beside that: LES's default dl = 2 Å with σ = 1 Å leaves out 0.05–0.07 kcal/mol per molecule of water, and up to 0.008
    of it changes with the cell. dl = 1 Å takes the tail to about 10⁻⁹.

## 5. Next

- **Job 18** (two of its three tasks done).
- **Job 17's completion** (`run_e4_job17m.sbatch`): K17.2–K17.3 with MACE-LES's isolated monomers subtracted.
- *Not needed now:* MACE-LES retrained at dl = 1 Å would show the same with a model. The tails already show it.
