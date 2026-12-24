# MACELES-uiu on the flexible water data: the test most likely to hurt our architecture — registration

*Read 24 Dec 2026: §8. The registered outcome is "stands".*

*Registered 24 Dec 2026, before either training ran. Vadic approved it on 23 Dec ("yes", to "Shall I set up the
MACELES-uiu test?"). It is read on B2a's test structures, which addendum 3 of `phaseb-registration.md` made validation
sets and whose labels were already read for other arms. So this is prospective for these arms and not a fresh test.
Code: `baselines/mace/les_uiu.yaml`, `baselines/mace/train_uiu.py`, `baselines/mace/phaseb_read.py`,
`scripts/phaseb_read.py`, `run_flex_uiu.sh`; tests in `tests/test_les_uiu.py` and `tests/test_phaseb_read.py`.*

## 1. Why

**The question.** Our architecture's claim is that it gets the far field, the polarisability and the forces under a
field right, where the MACE family does not. The family's members read so far are MACE, MACE-LES with charges only, and
PolarMACE. The strongest published rival is missing: MACE-LES with latent dipoles and induced dipoles, "uiu", of Kim et
al. (arXiv:2605.05746, Nat. Commun. 2026). B3, the interface test, costs 3,000 core-hours or more, so this runs first.

**What the published model does on its authors' own data, read with our code** (their trained water model with an
anisotropic α; `baselines/mace/uiu_control.py`, 24 Dec, CPU; `results/phaseb_read/uiu_control.json`):

| | measured here | published |
|---|---|---|
| Born charges, 10 cells of 64 | RMSE 0.022 e | 0.022 e |
| α of 100 snapshots of 32 molecules against PBE | −11.0 Å³ (−24.8 %), r = 0.84 | 11.0 Å³ (24.7 %) low, r = 0.86 |
| α after one scale fitted to the same snapshots | mean error 0.7 % | — |
| T5b's measure (atomic forces under a field) | **0.056** | — |
| T5a's measure (torques under a field) | **0.078** | — |

- The first two rows reproduce the paper, so the reader's index order, units and scaling are right.
- **The last two rows would pass our bands (0.10), and T5b's is lower than ours_v3's 0.081 on our data.** The published
  model learned that from energies and forces alone, given ε∞. Their charges-and-dipoles model without induced dipoles
  reads 0.081 on T5b and 0.106 on T5a (4 cells).
- So forces under a field are not, by themselves, something the published rival lacks. This corrects the impression
  the MACE-LES rows of B2a give.

## 2. The arms (seed 0)

| arm | backbone | training |
|---|---|---|
| **maceles_uiu_r45** | the published water model's: 1 layer, 4.5 Å, 128 channels, l ≤ 2, batch 4 | as the family's below |
| **maceles_uiu_r6** | our MACE family's: 2 layers, 6 Å, 64 channels, l ≤ 1, batch 16 | 300 epochs, stage two from 200, energy 10 to forces 1000, float64 |
| **maceles_z** | B2a's three MACE-LES models as they stand | none: their Born charges read, which B2a did not do |

- Both uiu arms use the published LES options (`les_uiu.yaml`) and the family's data files: 2,592 clusters and 189 cells,
  with a tenth held out.
- The published training was 1000 epochs of about 574 cells at batch 4, about 143,000 steps. r45 takes about 209,000.
- **maceles_z** is there because B2a calls MACE-LES "no field input, no response: qualitative by construction". Its
  authors read a field response from it through its Born charges. A referee will say so, and it needs no training.

**One difference from the published training, in the rival's favour.** The pinned mace-torch (0.3.18, 7215fad) leaves
the latent dipoles' and polarisabilities' read-outs out of the optimiser, and refuses to train the model for it.

- The released models were trained that way. Bulk-water u, uiq, uiqiu and uiu and the interfacial-water uiu have
  bit-identical dipole read-outs although they trained on two data sets, so those weights stayed at their random
  initial values. The same holds within each of their other systems. The rest of the network trained around them.
- The authors added these read-outs to the optimiser on 6 December (ACEsuit/mace ba5ea86).
- `train_uiu.py` does the same in the pinned version, so our arm trains what theirs held fixed.

## 3. How the arms are read

- **T0, T1, T3b, T8:** as every MACE arm, on totals.
- **T2, polarisability of the open clusters:** the sum of the latent polarisabilities, with ε_e = 1. The paper sets
  ε_e = 1 for isolated molecules; using it for clusters in vacuum is my inference.
- **T5a, T5b, forces under a field:** √ε_e · Z_latent · E, with ε_e = ε∞/(1 + χ_latent) in each cell, as the paper and
  its scripts do.
  - Each cell's mean Born charge is taken off, as MACE's calculator does.
  - The latent charges' overall sign is arbitrary, so oxygen's is taken negative.
  - MACE's shipped calculator also adds the field's part of LES's own energy. The paper applies Z·E alone. On their
    model and one frame the shipped total reads 0.068 on T5b against 0.057, so the paper's route is the better one for
    the rival and is the one used.
- **ε∞ is given to the model:** VASP's mean over our 20 LCALCEPS training cells
  (`phaseb_read.py eps-train`, `results/phaseb_read/eps_train.json`). So **T3a is "not read"** for these arms.
- **Beside every reading, "one scale":** T1's interactions, T2's polarisabilities and T5b's forces, each times the
  single number that serves it best on the test labels themselves. It bounds what recalibrating one constant could buy.
  It is not a pass.

Bands and qualitative lines are B2a's, unchanged: T1 0.10, T2 0.05, T5a 0.10, T5b 0.10.

## 4. What the comparison can and cannot show

- **The labels differ.** ours_v3's response part was fitted to responses: polarisabilities, and the Born charges of 15
  training cells. The uiu arms see energies and forces only, as published, plus ε∞.
- So a failure here says that **the published recipe** does not reach these observables on this data. It does not say
  that the architecture cannot. A uiu model trained on the same response labels is a different arm. mace-torch has no
  loss for it, and it is not built.
- It is one seed. The MACE-LES seeds of B2a spread from 0.22 to 0.43 on T1 at 30 Å.

## 5. Predicted (mine, 24 Dec, before either training ran)

| | maceles_uiu_r45 | maceles_uiu_r6 | maceles_z |
|---|---|---|---|
| T0 | pass (85 %) | pass (85 %) | pass (read already) |
| T1, worst gap | fail (pass 25 %): 0.10–0.30 | fail (pass 25 %): 0.10–0.30 | fail (read already: 0.31) |
| T2, worst size | qual. (55 %; pass 10 %): signed −40 to −10 % | qual. (50 %; pass 10 %) | qual. by construction |
| T5a | fail (pass 35 %): 0.08–0.22 | fail (pass 35 %) | fail (pass 10 %): 0.15–0.35 |
| T5b | fail (pass 40 %): 0.07–0.20 | fail (pass 40 %) | fail (pass 10 %): 0.15–0.35 |
| cell forces, kcal/mol/Å | 0.25–0.40 | 0.20–0.30 | 0.26 (read already) |

**Why:**

- **T5.** On its own data the published model passes. Three things are harder here:
  - 189 cells instead of 604;
  - zero-point geometries, with wider O–H stretches;
  - clusters and cells in one training set. A charge in vacuum should be learned at its full size and the same charge in
    the liquid at 1/√ε_e of it, about 0.86. One local network has to tell the two apart from the neighbourhood.
- **T1.** MACE-LES reads 0.19–0.31 with charges alone. Dipoles and induction should help near 12 Å. The far end is set
  by small net charges on the fragments, which nothing in the model forbids.
- **T2.** Energies and forces do not fix α well. The published offset is −25 % in the bulk with ε_e included, and −44 %
  without it. One scale should bring T2 under 0.05 (75 %).

## 6. The decision rule, fixed now

Read on the two uiu arms (`phaseb_read.uiu_outcome`). The better arm decides.

| outcome | condition | what follows | my odds |
|---|---|---|---|
| **finished** | an arm passes T1, T2 and T5b as trained | The architecture is finished as a headline: a rival with 3–4× smaller force errors does the same. B3 is not run for it. | 4 % |
| **contested** | an arm passes T1 and T5b as trained, or passes all three with one scale each | The remaining difference is α, or one constant. That is too thin for a headline alone. B3 goes back to Vadic before any core-hour is spent. | 28 % |
| **stands** | neither | B3 is worth paying for, with the better uiu arm in it from the start. | 68 % |

- On 23 Dec I described two outcomes, pass and fail. "Contested" splits the fail, because failing on polarisability
  alone would be a weak reason to spend B3's budget.
- "Stands" does not mean the headline is safe. §4's caveats remain, and ours_v3 is itself one seed, read as validation,
  with bulk forces of 0.81 kcal/mol/Å against the family's 0.21–0.27.
- An arm that crashes for a technical reason may be rerun unchanged. No setting is changed after a reading.

## 7. Cost and commands

- **GPU or CPU?** One training step on a 64-molecule cell takes 3.5 s for r45 and 6.2 s for r6 on 2 CPU cores (MACE-LES:
  6.6 s). r45's 300 epochs would be about 140 h there, or most of a day on a whole node, and r6 about twice that. So the
  two trainings go to one RTX 3090 each. r6 should take about as long as a MACE-LES seed did, r45 less per structure.
- **maceles_z needs no GPU:** predictions only, on a CPU node.

```bash
python scripts/phaseb_read.py eps-train                      # login node, env ec, once
sbatch --partition=xeon24el9 --gres=none --cpus-per-task=12 --time=04:00:00 --array=2 run_flex_uiu.sh   # maceles_z
sbatch --array=0,1 run_flex_uiu.sh                           # the two trainings, then their predictions
python scripts/phaseb_read.py read --tag uiu                 # login node, env ec, after all three
```

## 8. Read, 24 Dec 2026 (GitHub 9b42809; `results/phaseb_read/report_uiu.txt`, `readings_uiu.json`)

*§§1–7 are unchanged. Both trainings ran as registered (9.1 and 9.2 h on one 3090 each).*

### 8.1 The registered reading

| | maceles_uiu_r45 | maceles_uiu_r6 | maceles_z (3 seeds) | ours_v3 (validation) | band |
|---|---|---|---|---|---|
| T0 | pass | pass | pass | pass | |
| T1 at 12 / 20 / 30 Å | **fail** 0.19 / 0.31 / 0.47 | **fail** 0.22 / 0.36 / 0.54 | fail 0.19 / 0.23 / 0.31 | 0.014 / 0.007 / 0.007 | 0.10 |
| T2, worst size | **qual.** 0.47 | **qual.** 0.58 | qual. (none) | 0.006 | 0.05 |
| T5a | **pass** 0.083 | **pass** 0.077 | fail 0.149 | 0.058 | 0.10 |
| T5b | **pass** 0.096 | **pass** 0.078 | fail 0.151 | 0.081 | 0.10 |
| one scale: T1; T2; T5b | 0.31; 0.028; 0.062 | 0.32; 0.022; 0.061 | 0.27; —; 0.112 | | |
| cell forces, kcal/mol/Å | 0.418 | 0.276 | 0.257 | 0.805 | |

**The rule's outcome (§6): stands,** for both arms. B3 is worth paying for under it, with r6 as the arm.

**My predictions.** The verdicts of T0, T1 and T2 were right for both uiu arms. T5a and T5b were wrong for both: I had
them failing. The sizes were too kind to the rival on T1 (I gave 0.10–0.30) and on T2 (−40 to −10 %; read −47 and −58 %).

### 8.2 What it means (exploratory; written after the reading)

`scripts/phaseb_uiu_diag.py`, `results/phaseb_read/uiu_diag.json`, from the committed files.

- **Forces under a field no longer separate us from the rival.** r6 matches ours_v3 on T5b (0.078 against 0.081), with a
  third of its force error. It saw energies, forces and one number, ε∞. Ours was fitted to the Born charges of 15 cells.
- **B2a's "MACE-LES is qualitative by construction" on T5 was our reading route, not the model.** Through its Born
  charges it reads 0.15.
- **The far field fails because of leaked charge.**
  - An 8-molecule cluster carries about 0.018 e. That is measured from the pairs at 1000 Å, not fitted.
  - With the terms such charges make (1/R and 1/R²) taken out, the dipole–dipole part is within 4–5 % of DFT's, slope
    0.98–1.00. MACE-LES's is 19–24 % off, slope 0.76–0.82, so charges alone get the dipoles wrong and uiu does not.
  - The split is approximate: the positions are on Niflheim, so the clusters' separation is the gap plus an assumed
    offset. Two offsets agree.
  - **So this failure looks curable.** Latent charges held neutral in every molecule remove those terms, and
    `les_patch.py` already does that for MACE-LES. Whether the retrained dipoles stay right is open: Phase A's MACE-LES
    with neutral molecules read worse on T1 than without (0.46–0.49), but it had no latent dipoles.
- **The polarisability is not learned.** Latent α is 54 % (r45) and 43 % (r6) of DFT's in the clusters, and as far below
  in the cells (0.85 and 0.65 Å³ a molecule).
  - With the bulk's ε_e applied to the clusters it would be 70 % and 60 %.
  - The Born charges come out right in both arms although their α differ by a quarter. T5 does not see it.
  - The given ε∞ covers the gap in r6 (T5b 0.122 without it) and not in r45 (0.084 without it).
- **"Stands" is therefore weaker than §6 assumed.** §6 did not foresee a T1 failure with one simple cause. If neutral
  charges cure it, the arm passes T1 and T5b, which §6 calls "contested". The registered outcome is not changed by this.

### 8.3 Proposed before B3 is registered (Vadic decides)

1. **r6 with neutral molecules, seed 0,** everything else as registered: about 9 GPU-hours. Its rule would be §6's.
2. **The leak read exactly on the trained r6:** the test pairs' interaction with each cluster's latent charges made
   neutral, on Niflheim's CPU in minutes. It settles 8.2's split without a training.
