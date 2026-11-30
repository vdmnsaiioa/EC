# E4, job 18: from a few molecules to many, MB-pol standing in for CCSD(T) — results

*Read 29 Nov 2026 against `e4-job18-preregistration.md`, registered 27 Nov before any run; its §12 records what was seen
before the second run (MACE's and MACE-LES's numbers, none of ours). The second run (`run_e4_job18.sbatch`, v0.0.47's
eight tasks; the log prints sseft 0.0.49) started 29 Nov at 03:43. Every harness run had been trained before it (1800–4200
s, parameters saved) and was read here without training: about 3.2 h each for the runs with a response, 2.2 h for the
dagger, 5 min for learned charges and E₀ alone. Nothing failed.*

- *The error per molecule is (model − MB-pol) / n in kcal/mol, rms over the 16 clusters of each size, seed means
  unless stated. "Ours" is E4's model with its read-out matched on the far probes and calibrated on the 60 clusters'
  response (`configs/e4_job18.yaml`).*

> **Correction, 30 Nov: the calibration matched the wrong quantity (a bug, mine).** Found by job 17P's harness test.
> - **What was compared.** `calibration_block` and `read_calibration` take `sseft.model.induced_response` on open
>   clusters. That differentiates `energy_single`, which subtracts each molecule alone *in the same external field*.
>   Its response is therefore the interaction's alone: a lone molecule's is exactly zero. The targets were MB-pol's
>   *whole* response, every molecule's own polarisability included.
> - **What it did.** The calibration drove the read-out's *intermolecular* response to about the clusters' whole
>   polarisability ("0.955 of MB-pol's", read the same wrong way), many times what it should be.
>   - That is the over-binding growing with size, the broken far probes and T5's flipped sign of §3. The mechanism §3
>     offers (the clusters' rows trading away the far field) is withdrawn.
>   - The zero-field induced dipoles were compared correctly: a lone molecule has none.
> - **What stands.**
>   - The probes-only read-out, the dagger, learned charges, E₀ alone, MACE and MACE-LES do not use the calibration.
>     Their numbers stand.
>   - So does K18.2's conclusion for the probes-only read-out (0.19 / 0.23 against MACE-LES's 0.094 / 0.141).
>   - K18.6 compared against a broken arm and reads nothing.
>   - **Calibrating on small clusters' response is not refuted: it was never tested.** Liquid cells (jobs 2 and 5) were
>     right: in a cell the molecules alone are taken at zero field, and the response is the whole.
> - **The fix (v0.0.49):** `sseft.model.whole_energy` and `whole_induced_dipole`, the open structure's energy with
>   nothing subtracted. Its field derivatives are the whole response. Job 17P reads with them. Job 17P's test shows the
>   whole response is the interaction's plus every molecule's alone.

## 1. The registered readings

| | band | Niflheim | verdict | predicted |
|---|---|---|---|---|
| **K18.1** | in distribution (6): MACE-LES at most ours | 0.0177 against 0.0773 | **holds** | holds |
| **K18.2** | at 128 and 256: ours below MACE-LES | 3.454 / 4.489 against 0.094 / 0.141 | **fails** | holds |
| **K18.3** | MACE-LES at 256 over at 6: at least 2 | 7.96 | **holds** | holds |
| **K18.4** | ours within 0.15 at every size and seed | worst 4.83 (seed 1, 256) | **fails** | holds |
| **K18.5** | the dagger at 256 over ours: at least 2 | 0.03 | **fails** | holds |
| **K18.6** | at 256, mean error: probes alone larger than calibrated | −0.227 against −4.485 | **fails** | holds |
| **K18.7** | at 128 and 256: our learned charges at most MACE-LES | 0.188 / 0.265 against 0.094 / 0.141 | **fails** | fails |

Three of the seven read as predicted: K18.1 and K18.3 hold, K18.7 fails. **The headline, K18.2,
fails**, and with it K18.4–K18.6. By the pre-registration's §7: from six molecules MACE-LES extrapolates at least as well
as our model, and the size-extrapolation case for the response does not stand on MB-pol.

## 2. Every model by size

| rms (mean) | 6 | 16 | 32 | 64 | 128 | 256 | 256 / 6 |
|---|---|---|---|---|---|---|---|
| ours, calibrated | 0.077 (+0.001) | 0.576 (−0.53) | 1.477 (−1.45) | 2.378 (−2.36) | 3.454 (−3.45) | 4.489 (−4.48) | 58 |
| ours, probes alone | 0.030 (+0.009) | 0.064 (−0.06) | 0.102 (−0.10) | 0.150 (−0.15) | 0.192 (−0.19) | 0.227 (−0.23) | 7.5 |
| the dagger | 0.038 (+0.018) | 0.049 (+0.02) | 0.125 (+0.09) | 0.097 (+0.07) | 0.092 (+0.08) | 0.148 (+0.14) | 3.9 |
| learned charges | 0.052 | 0.068 | 0.146 | 0.153 | 0.188 | 0.265 (+0.26) | 5.1 |
| E₀ alone (M_inf) | 0.077 | 0.123 | 0.224 | 0.257 | 0.285 | 0.429 (+0.42) | 5.6 |
| MACE-LES | 0.018 (+0.004) | 0.047 (+0.04) | 0.082 (+0.07) | 0.085 (+0.07) | 0.094 (+0.08) | 0.141 (+0.13) | 8.0 |
| MACE | 0.022 | 0.097 | 0.269 | 0.345 | 0.456 | 0.653 (+0.65) | 30 |
| *MB-pol's interaction per molecule* | −2.92 | −4.44 | −5.56 | −6.21 | −6.92 | −7.53 | |

- **Every model with a response over-binds the large clusters; every model without one under-binds.** At 256 molecules:
  the probes-only read-out by 3.0 % of the interaction, the calibrated one by 60 %; the dagger by −1.9 %, MACE-LES by
  −1.7 %, E₀ alone and MACE by more.
- **The dagger and MACE-LES tie.** 0.092 / 0.148 against 0.094 / 0.141 at 128 / 256, and the dagger's error grows the
  least of any model (×3.9 from 6 to 256).
- **The seeds differ in kind.**
  - The dagger's two seeds read 0.126 and 0.169 at 256.
  - MACE-LES's read 0.248 and 0.033. Seed 1's error barely grows (×1.8, under K18.3's band), seed 0's grows ×15.
  - K18.3 holds on the seed mean only.
- **Little is left for a response to win here.** MB-pol's induced share is 38 % at every size (−2.86 kcal/mol per
  molecule at 256). Its share beyond pairs grows only from 5.2 % to 7.9 % (6 to 64 molecules).
  - At 256 molecules the dagger's error is 5 % of MB-pol's induction energy, the probes-only read-out's 8 %. E₀ trained
    on clusters of up to six molecules carries nearly all of the induction of compact clusters to 256.
  - The cooperative induction that no small cluster shows (§1 of the pre-registration) is a few per cent of the
    interaction here, not the margin the registered bands assumed.

## 3. The calibration on the clusters' response failed — *a bug, see the correction above*

The calibrated read-out is the probes-only one with its order-zero columns moved on the 60 clusters' induced dipole and
field response (weight 0.1, job 2's second stage, on clusters instead of liquid cells). It fails before the test
clusters:

| | probes alone | calibrated |
|---|---|---|
| far probes, non-additive energy left (10 / 12 / 15 Å) | 2.4 / 2.1 / 2.1 % | 37.8 / 35.9 / 28.9 % |
| far trimers, T5 slope (1 is the truth's) | 1.043 | −0.258 |
| the calibration clusters' response (trace) | — | 0.955 of MB-pol's |
| the calibration clusters' zero-field induced dipole | — | 21 % off |
| the training clusters' energy rms | 0.017 / 0.018 | 0.030 / 0.033 |

- **The calibration traded the far field for the clusters' rows.** The probes it had matched to 2 % it now misses by
  30–38 %. The far trimers' three-body energy has the wrong sign. The clusters' own induced dipoles are still 21 % off.
- **E₀ could not absorb it even on the training clusters:** their energy error is twice the probes-only run's.
- **The error appears as soon as a cluster is larger than any calibration cluster** (−0.53 at 16 molecules) and grows
  without saturating by 256.
- **Not yet shown:** which columns moved, and whether the over-binding is in the response's induction energy or in what
  E₀ learned to offset it. Both are in the saved parameters and need no training (§6).
- **Job 2's second stage on liquid cells moved the same columns and worked** (job 5: ε_∞ 1.6893 against MB-pol's 1.69).
  What a cluster of 3–6 molecules shows of the response does not constrain those columns as the liquid's does. The
  registered weight (0.1, set for liquid cells) may also have been too strong for 60 clusters' rows.

## 4. What it means

- **For the paper:**
  - On MB-pol, from clusters of up to six molecules, our response does not help size extrapolation.
  - The pins without a response (the dagger) do as well as MACE-LES on the seed means, with consistent seeds. That is
    the most this job supports, and it is weaker than the registered claim.
  - It rests on MB-pol's own pins against MB-pol, which job 19 removes.
- **Where the response has shown its value:** job 17's vacuum far field. MACE-LES misses it 1.9–24 times, ours within
  0.6–0.8 %, and the dagger's error is the induced share. Where nothing screens, the response matters. In compact
  clusters a short-range model learns the local induction from small clusters.
- **The CCSD(T) version (§9), as designed, is not worth running.** The pre-registration's §7 says so for K18.2's
  failure. Nothing in this job asks for a larger truth.
- **For job 19:**
  - The calibrated read-out is not carried over. *(30 Nov: its failure was a bug. Whether job 19 calibrates on small
    clusters' whole response is decided at its registration.)*
  - The dagger, pins from the DFT monomer without a response, becomes one of the arms.
  - Our model's response is matched on the far probes alone, and its over-binding (here 3 %, job 1's 16 % in χ) is
    read, not assumed away.

## 5. Read beside

- **MACE-LES trained on clusters leaves 0.54–0.62 of the far probes' non-additive energy.** Job 17's MACE-LES, trained
  on the liquid, left 0.73–1.16. Its T5 is zero.
- **Learned charges leave 0.96; the cutoff model, MACE and the dagger leave all of it.**
- **The isolated monomers of MACE and MACE-LES trained on clusters** are −0.008 to −0.012 kcal/mol, against 0.07–1.8 in
  magnitude for those trained on the liquid (job 17). The training's isolated monomers pin them.

## 6. Next

1. **Job 18.5, read from the saved parameters, no training:** every harness run's energy on the test clusters split into
   its terms (E₀, the pinned electrostatics, the response's induction, dispersion), against MB-pol's components by
   size. It tells whether the calibrated run's over-binding is its induction and how much induction the dagger's E₀
   carries. One GPU task, about the reading's time.
2. **Job 19** with the arms of §4. Its plan (`e4-job19-plan.md`) records the change.
