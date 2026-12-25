# Transfer: one short-range network on four electrostatics — registration

*The gate closed on 25 Dec 2026 (§9). §10 (26 Dec): a bug behind the clusters side's result, and the cells' energies
corrected before any transfer model was read.*

*Registered 24 Dec 2026, before any of its runs. Vadic asked for it the same day ("yes let's do that, maybe we should add
a fourth one too"), after the MACELES-uiu reading and the leak check (`phaseb-uiu-registration.md` §§8–9). It is read on
B2a's test structures, which are validation sets and were read before for other arms: prospective for these arms, not a
fresh test. Code: `scripts/transfer.py`, `sseft/flexible.py` v0.0.58, `run_transfer_prep.sh`, `run_transfer.sh`,
`tests/test_transfer.py`.*

## 1. The question

**Does physically constrained electrostatics carry a model outside its training conditions where learned electrostatics
does not?** Two moves matter in practice:

- **Bulk to vacuum.** Most models are trained on bulk cells and then used at surfaces, in clusters and in vapour.
- **Clusters to the liquid.** CCSD(T) labels are affordable for clusters only.

**What we have points both ways.**

| evidence | favours |
|---|---|
| the released uiu models, trained on bulk or slabs, give a lone molecule 1.45–1.60 D (ours by construction: 1.85) and about half its polarisability (exploratory, 24 Dec) | us |
| B2a at 32 molecules, twice the largest training cluster (both models also trained on cells of 64): ours 0.038 kcal/mol per molecule against 0.017 at 6; maceles_uiu_r6 0.011 against 0.020 | uiu |
| job 18 (MB-pol, up to 6 molecules, read to 256): our response did not help the energies | not us |

Our short-range network is much weaker than MACE. A comparison of the two whole models would mix that with the
electrostatics. Here the short-range network is the same in every arm.

## 2. The arms

| arm | electrostatics | response labels |
|---|---|---|
| **mace** | none | none |
| **uiu** | learned: latent charges, dipoles, induced dipoles | none |
| **uiun** | learned, every molecule neutral | none |
| **ours** | fixed before the training: one molecule's DFT surfaces, coupled self-consistently | yes, from the training side only |

- **The same in all four:** the backbone (2 layers, 6 Å, 64 channels, l ≤ 1), the schedule, the structures, the
  validation tenth, seed 0. "ours" trains MACE on the labels less our electrostatics, which are added back when it is
  read. Dispersion and the monomer's own energy are for MACE to learn in every arm.
- **ours differs from the others in two things at once,** the constraint and the response labels. A win cannot be
  credited to either alone. The arm that would separate them is uiun trained on the same response labels. It needs a new
  loss, so it is built only if ours wins.
- **This class is not new.** SCME-MACE (arXiv:2612.00567) puts MACE on physical electrostatics and goes from clusters to
  the liquid, against plain MACE. What is new here is the comparison with learned electrostatics.

## 3. Our electrostatics, by side

| | bulk side | clusters side |
|---|---|---|
| charges | the DFT monomer's dipole surface | the same |
| polarisability | the DFT monomer's surface alone, no fitted read-out | Phase A's read-out (probes and small clusters in vacuum, PySCF) with the monomer's α(geometry) |
| the hydrogen-bond charge flux's one number | fitted to VASP's Born charges on 15 training cells | fitted to the training clusters' dipoles |

ours_v3 is not used: its read-out saw both sides.

A sanity check, on two rigid TIP4P-Ew frames and no label: the one-molecule response gives ε∞ 1.65 and Born charges of
−0.69 (O) and +0.35 (H) without the flux. The flexible test cells' DFT values are 1.753, −0.95 and +0.48.

## 4. Data and training

- **bulk:** 189 cells of 64 molecules. **clusters:** 2,592 clusters of 2–16. Each side gets 200 isolated molecules drawn
  from its own structures, so that no arm fails for want of the monomer's energy.
- **One monomer surface.** The cells are VASP's and the clusters PySCF's, and their monomers' forces differ by
  0.7 kcal/mol/Å. Every total here is the interaction, with its own code's monomer off, plus the PySCF fit's monomer. The
  test cells' truth is put on the same surface. What is left of the two codes' difference counts against every arm alike.
- **Steps:** 500 epochs at batch 4 (about 48,500) and 300 at batch 16 (about 52,000), stage two in the last third. The
  full training had about 52,000.

## 5. The readings and the rule

**Read on the other side** (`scripts/transfer.py read`): energies and atomic forces, and B2a's tests with B2a's bands.
Trained on bulk: the clusters of 6, 16 and 32, T1 and T2. Trained on clusters: the 30 cells, T5a and T5b. The own side's
readings are reported beside.

- The uiu arms' T5 is given VASP's ε∞, on the clusters side too, where it is test-side information. The reading without
  it is beside.
- **Slabs** are not in this reading. They come by a dated addendum, before any slab number of these models is computed.

**The gate, before any training.** Our electrostatics' T1, T2, T5a and T5b do not depend on MACE: it is zero across 12 Å
and never sees a field. `transfer.py gate` reads them on a CPU. If ours fails T1 or T2 on the bulk side **and** T5a or
T5b on the clusters side, "headline" below is out of reach. Then nothing is trained and the question goes back to Vadic.

**By side:**

- *Energies and forces:* ours over the better uiu arm, each error the geometric mean over the other side's sets. **Win:**
  both ratios at most 0.9. **Lose:** either at least 1.1. Otherwise a tie.
- *Electrostatics:* ours passes the side's two tests, and neither uiu arm passes both.

| outcome | condition | what follows | my odds |
|---|---|---|---|
| **headline** | on one side ours wins both, and it loses energies and forces on neither | the paper's consequence: next, the arm that separates constraint from labels, then a second system | 13 % |
| **electrostatics only** | ours wins the electrostatics on a side, no headline | the architecture is done as a headline; the result supports a paper on what these models do not learn | 42 % |
| **none** | neither | the architecture is done as a headline | 45 % |

- **Close readings.** On a side where a ratio that decides lies in 0.8–1.2, seeds 1 and 2 are run for ours and for both
  uiu arms, and the rule is read on the means.
- **Does electrostatics matter here at all?** If plain MACE is within 10 % of the best arm on a side, that side's
  energies and forces say nothing about electrostatics, and the report says so.
- No setting changes after a reading.

## 6. Predicted (mine, before any run)

**The electrostatic tests:**

| | bulk side: T1, worst gap | bulk side: T2, worst size | clusters side: T5a | clusters side: T5b |
|---|---|---|---|---|
| ours | pass (80 %): 0.03–0.10 | pass (50 %): −2 to −8 % | pass (45 %): 0.07–0.15 | fail (pass 15 %): 0.10–0.25 |
| uiu | fail (90 %): 0.2–0.6 | qual. (85 %) | fail (75 %) | fail (75 %): 0.10–0.35 |
| uiun | fail (80 %): slope 0.65–0.85 | qual. (85 %) | fail (75 %) | fail (75 %): 0.10–0.35 |

**Energies and forces, ours over the better uiu arm:**

| trained on | win | tie | lose | why |
|---|---|---|---|---|
| bulk | 30 % | 45 % | 25 % | the wrong vacuum electrostatics costs uiu most in the larger clusters; much of it is short-ranged and local |
| clusters | 20 % | 45 % | 35 % | in job 18 a network trained on up to six molecules already carried nearly all of the larger clusters' induction, so little is left to win |

- Plain MACE is the worst of the four on both sides (65 %). On the bulk side its error grows from 6 to 32 molecules
  (75 %).
- On its own side ours is within 10 % of uiu in both errors (60 %).

**On 24 Dec I told Vadic 40 % for winning both.** With each side's response fitted on that side only, and T2's 5 % band,
I now give 13 %.

## 7. Cost and commands

- **Preparation:** one CPU job, no GPU, perhaps 3–8 h.
- **Training:** eight runs on one RTX 3090 each, about 5–6 h each, at most 50 GPU-hours. A step costs what
  maceles_uiu_r6's did (9.2 h for 52,000 steps with both sides' data). Seeds 1 and 2 on one side would add about 35.

```bash
sbatch run_transfer_prep.sh                          # then read results/transfer/gate.json
sbatch run_transfer.sh                               # only if the gate is open; tasks 0-3 bulk, 4-7 clusters
python scripts/transfer.py read                      # login node, env ec, after all eight
```

## 8. What it cannot say

- One liquid, one functional, one backbone, one seed.
- The test structures were in view when this was designed.
- A win over published recipes without response labels is not a win over the architecture (§2).

## 9. The gate, read 25 Dec 2026 (GitHub f43ba7e; `results/transfer/gate.json`)

*§§1–8 are unchanged.*

| our electrostatics alone | T1 | T2, at 6 / 16 / 32 | T3a, χ | T5a | T5b |
|---|---|---|---|---|---|
| bulk side | pass 0.07 | **fail** −3.6 / −4.9 / −5.35 % | −9.9 % | 0.149 | 0.138 |
| clusters side | 0.09 / 0.10 / 0.11 | pass, within 0.5 % | −0.5 % | **fail** 0.378 | **fail** 0.953 |

**Closed on both sides, so "headline" is out of reach and nothing is trained.** The bulk side misses T2's band by
0.35 points at one size. The band is not moved for that.

**What went wrong on the clusters side was a bug in the code** (corrected 26 Dec; this paragraph first blamed the
design). The charge flux's number came out at 17.2 against 4.9 from Born charges, which wrecked the field forces (0.95).
The fit left out the flux charges' own dipole (`transfer.interaction_dipoles`), so it saw 18 % of the term it was
fitting.

**What it says.** ours_v3's accuracy (T2 0.6 %, T5b 0.08) comes from response labels of both vacuum and bulk. With one
side's labels the physics carries over to about 5–15 %. That is useful, but it is not the exactness the headline needed.
*(26 Dec: this was read with the bug; see §10.)*

## 10. After the gate (26 Dec 2026): exploratory, on structures already seen

- **A bug and a wrong constant.** Besides §9's bug, the damping width of the induced dipoles' coupling was 2.0 Å, copied
  from MB-pol on 4 Nov and never checked for DFT. Clusters and liquid both want about 1.2 Å. With both fixed, the flux's
  number is 4.0–4.6 from the clusters and 4.0 from the liquid.
- **Clusters alone come close to the liquid's field forces.** With the environment-dependent part of the response (C)
  also fitted on clusters, T5a is 0.088 and T5b 0.098 on 10 cells. Without C they are 0.110 and 0.105.
- **C belongs to the architecture.** §3 left it out on the bulk side. The comparison is made with C in
  (`notes/interface-comparison.md` §2); leaving it out is an ablation.
- **The gate as read stays on record.** These numbers came after it and do not reopen it.
- **The cells' energies** were 0.249 kcal/mol per molecule too low (`scripts/fix_cell_energies.py`; confirmed by VASP
  with the exchange cut off, `results/flex_data/vasp_exx_check`). The bulk side is trained on the corrected files, and
  the cells' truth gets the same constant.
- **Status.** The trainings are exploratory. They were queued on 25 and 26 Dec, after the gate had closed, because ten
  GPUs were free.
