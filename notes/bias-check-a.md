# Check (a): the bulk's learned charge scale, predicted from MB-pol's Born charges

*Written 22 Dec 2026, 17:56 UTC, by Claude for Vadic, before any of MB-pol's liquid Born charges are computed. It is
gate G1's first check (project note `headline-plan-2026-12-21.md` §2). The prediction and its bands below do not
change after the number exists; the reading is appended in §4, dated.*

## 1. What is predicted

Jobs 13–14 (MB-pol truth, 64-molecule cells, registered) trained a short-range network E₀ around fixed site charges
scaled by c, where c = 1 gives MB-pol's rigid-monomer dipole, μ₀ = 1.864 D. The student has no electronic response.
The profile's minimum was:

| reach | c* (registered construction) | c* (other constructions, job 14 §4) |
| --- | --- | --- |
| 12 Å (two layers of 6 Å) | 1.070 | up to 1.13 |
| 6 Å (one layer) | 1.054 | up to 1.12 |
| 4.5 Å (one layer) | 1.006 | up to 1.11 |

The question: does the bias theory predict this number from the truth alone, without training anything?

## 2. The prediction

**The argument.** The short-range network can produce only analytic, short-ranged couplings between molecules. The
long-range coupling between molecular motions is the dipolar, non-analytic term of lattice dynamics. For the truth,
whose electrons respond, it is (4π/Ω)(k·Z_i)(k·Z_j)/(k·ε∞·k), with Z the Born charges at zero macroscopic field. For
the student, with fixed charges and no response, it is (4π/Ω)c²(k·Z⁰_i)(k·Z⁰_j)/k², with Z⁰ the bare charges' Born
charges. The network cannot absorb this term, so training must match it through c:

  c Z⁰ ≈ Z / √ε∞.

This is the relation the LES papers use empirically (charges = Born charges / √ε∞). Here it is derived from the bias
formula's bulk case, where the omitted physics is nearly parallel to the student's own Coulomb term.

**For rigid molecules** the motions are rotations and translations about each molecule's centre of mass.

- A neutral molecule's bare translational Born charge is zero. So the student can match only the rotations, and the
  truth's translational Born charges are part of the remainder.
- For a rotation about lab axis b, the bare derivative is Z⁰_i[:, b] = e_b × μ₀,i.

**The predicted scale:**

  c_pred = s / √ε∞,   s = Σ_i ⟨Z⁰_i, Z_i⟩ / Σ_i ⟨Z⁰_i, Z⁰_i⟩   (Frobenius products, rotations only)

- Z_i[:, b] = ∂M/∂θ_i,b is the cell dipole's derivative (permanent sites plus induced dipoles) for a rigid rotation
  of molecule i about its centre of mass. It is computed by central differences under MBX's tin-foil Ewald sum, so
  the macroscopic field is zero.
- ε∞ = 1.6885 is MB-pol's (job 5). It is recomputed on the same frames as a check.

**Assumptions:**

1. The network absorbs everything within its reach (unlimited capacity).
2. What it leaves is the dipolar long-range term, at the cell's wavevectors (|k| ≥ 2π/12.4 Å).
3. The rotation–rotation block sets c; the translational part is left as remainder.
4. Linear response.

## 3. Bands, set before the number

The scale needed to hit the measured c* is s = c* × √1.6885 = 1.2994 c*.

- **Pass:** c_pred within [1.006, 1.13], the measured range over reaches and constructions. That needs s in [1.31, 1.47].
- **Near:** c_pred within 0.10 of that range.
- **Fail:** otherwise. Then the network's finite capacity within its reach matters. The bulk value has to come from
  the stacked linear computation with the trained network's own Jacobian, not from the long-wavelength limit, and G1
  is not passed on this check.

**Read beside, no band:**

- the part of Z not parallel to Z⁰, ‖Z − sZ⁰‖ / ‖Z‖ (anisotropic enhancement, also remainder);
- the translational Born charges' size against the rotational ones';
- ε∞ on the frames, against 1.6885 (a check of the set-up, expected within 1 %).

**The frames:** rigid MB-pol MD of 64 molecules at 0.997 g/cm³ and 300 K, by `scripts/e4_data.py md` (E4's own
sampler) with seeds not used by E4's data sets. No label of jobs 13–14 is read.

## 4. The reading (22 Dec 2026, 18:20 UTC)

`scripts/bias_check_a.py born`, 8 frames × 32 molecules (`results/bias_check_a/born_tip4pew_s902.json`).

**Verdict on the registered band: fail.** c_pred = 0.835 ± 0.005, against the measured 1.006–1.13. It lies 0.17 below
the range, outside the 0.10 margin.

| quantity | value |
| --- | --- |
| s, the rotational Born charge projected on the bare | 1.086 ± 0.006 (sd over frames 0.018) |
| c_pred, with job 5's ε∞ 1.6885 | 0.835 |
| c_pred, with these frames' ε∞ | 0.837 |
| by rotation axis (molecular frame) | 1.13 about the in-plane axis, 1.05 about the out-of-plane axis |
| Z's part not parallel to Z⁰, ‖Z − sZ⁰‖ / ‖Z‖ | 0.26 |
| translational Born charges, rms against the bare rotational | 0.70 |
| ε∞ on these frames | 1.681 (job 5: 1.6885; −0.4 %) |
| MB-pol's rigid-monomer dipole | 1.8639 D (c = 1 is 1.864 D) |
| self-check, the bare rotation derivative | error 1.8e-7 e Å |

**Deviation from §3: the frames.** They come from rigid TIP4P-Ew in OpenMM, with the harness's rigid geometry, not
from MB-pol MD. This session's MBX was built with its polynomials unoptimised, to have a library within the hour, and
that makes MB-pol MD too slow here. ε∞ on these frames is within 0.4 % of job 5's on MB-pol frames. A repeat on
E4's MB-pol frames is a few minutes on Niflheim.

**What it says:**

- The long-wavelength, unlimited-capacity form of the theory does not predict jobs 13–14's scale. It gives 0.84;
  training found 1.0–1.13.
- So G1 is not passed on this check. As registered, the bulk value must come from the stacked linear computation
  with the trained network's own Jacobian.
- "√ε∞ as the bulk's special case" describes the far field only. It is not where a student trained on 64-molecule
  cells lands.

**Exploratory, after the number (not registered):**

- **An energy-weighted fit** of the far-field term lets the student's rotations stand in for the truth's
  translational coupling. It gives 0.90: still below the range.
- **The near field's preference.** MB-pol's mean liquid dipole on these frames is 2.756 D, 1.478 μ₀. That is the
  scale a fixed-charge model takes to get near-field electrostatics right (fixed-charge water models sit at
  2.3–2.4 D). The measured c* lies between the far-field 0.84 and this 1.48, about a third of the way up.
- **Hypothesis:** the learned scale is a compromise between distance regimes, weighted by what the short-range
  network fails to absorb in each. It is the mixture mechanism of the headline plan, across distances instead of
  environments.
  - It is consistent with job 14's trend: c* is 1.07 at 12 Å reach and 1.006 at 4.5 Å. With less reach, more of the
    intermediate, partly screened range falls outside the network and pulls c down.
  - It predicts that, at a fixed short reach, larger training cells pull c* down toward 0.84. That is a cheap
    prospective test, not yet registered.
