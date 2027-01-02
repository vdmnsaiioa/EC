# Films of HfO2: our electrostatics on a second material, read before any DFT of a film exists

*29 Dec 2026. The direction is Vadic's: "i want to run our existing architecture, not the learned one, on the HfO2
films". Not a registration, but everything below was written, and the files it quotes committed, before any DFT of a film
existed. Code: `scripts/ions_c.py` (ours), `scripts/hfo2_film.py` (the films and their DFT), `baselines/mace/hfo2_read.py`
(the published models), `scripts/hfo2_score.py`, `run_hfo2_vasp.sh`.*

*Read on 30 Dec, §10: ours is right inside a film and wrong on its outermost layer. Of the three bets that were to earn
"it works on a second material" one came in. §11, found afterwards: one smearing width decides it, and the bulk does not
fix that width. With the thinnest films in the calibration the same design is right on the thicker ones. That is evidence,
not a test. §1–9 stand as written before.*

*31 Dec, §14: the test. Eight films of four faces nobody has looked at, and four trainings of the learned model. The rule,
the odds and what every arm says so far were written before any of that DFT.*

*1 Jan: ours passes it, with the thin films in its calibration and not without them (end of §14). The learned models are
still training.*

*2 Jan: the learned models fail it, dipoles solved together or not. §15 says why: energies and forces leave one number open,
the bulk's ε∞. Given that number, the model with coupled dipoles and an edge in its training is right on the same films. That
was found after the score. Six trainings test it, and eight more give the learned models our response labels (§16).*

## 1. The question

**Our electrostatics is calibrated on 12 bulk cells of HfO2. Does it say how a thin film answers a field, along it and
across it, atom by atom?** The published models of uiu's authors, trained on 3,131 bulk cells, are read on the same films.

Why films of HfO2: DFT has a water film 1.8 times as polarisable along as across, and here that ratio should be above 5.
So a model whose dipoles do not see each other is far off here, not a little.

## 2. Our arm

The design is water's, with ions for molecules:

- **Fixed charges:** q on Hf, −q/2 on O. A Hf–O bond moves charge between its ends by its length alone, as the hydrogen
  bond does in water (8 numbers).
- **C**, how an atom's polarisability changes with its neighbours: the same function as water's, 66 numbers.
- **The induced dipoles are solved together,** with two smearing widths.
- 77 numbers in all, calibrated on the Born charges and ε∞ of 12 public bulk cells. No energy, force or film enters.

What is not water's: a lone water molecule keeps its own DFT polarisability whatever C is. A lone O²⁻ has none, so nothing
is pinned here. Pinning Hf⁴⁺ at its ionic value was tried on 8 cells and was worse.

**In the bulk** (`results/hfo2/check.txt`; rms errors):

| | Born charges, e | with one number fitted to DFT | ε∞, mean error and spread |
|---|---|---|---|
| ours, 40 held-out cells | 0.21 (10 % of DFT's) | | +0.10, 0.27 |
| every Hf and every O at its mean charge, the same cells | 0.46 | | given: 0.37 |
| ours, 16 of them | **0.19** | | −0.01, 0.28 |
| uiu by its authors' recipe, LES's Born charges in these cells | 0.22 | 0.10 | given |
| uiu by its authors' recipe, as in a large cell (§7) | 0.28 | **0.09** | given |

- Ours has the right size and the poorer pattern, as in water. uiu's charges have the better pattern and need a number.
- The 16 are those at least 9.8 Å across. In narrower ones LES's routine is far off (§7).
- ε∞ varies from cell to cell by 0.37. Ours leaves 0.27 of that unexplained, so it follows half of the variance.
- The dipoles are safe: 1 − αT has no eigenvalue below 0.05 on 783 of the public training cells, every fourth one.

## 3. The films

- **Two, three and four O–Hf–O layers of the polar phase Pca2₁, cut along (111):** 24, 36 and 48 atoms, whole layers on
  both faces, the bulk's in-plane cell at the public data's lattice, 20 Å of vacuum. A surface Hf has 6 O, one inside 7.
- **Four frames each, 300 K,** from the authors' short-range model, which favours neither uiu nor us.
- **Their dipoles were held by a weak spring.** That model knows nothing of the field a film makes in itself. Left alone
  it keeps the bulk's dipole, and four layers would then have more than 4 V across them, which closes the gap in DFT. So
  two frames a thickness were held near zero. The other two were held where a film's own field drops about 1.2 V across
  it, as in DFT's relaxed free-standing films (0.13 V/Å over 0.9 nm, Zhu et al., arXiv:2509.12952).

## 4. The DFT

The public data's settings: VASP, PBEsol, 500 eV, EDIFF 1e-8, k points 0.2 Å⁻¹ apart, Hf_sv and O. Fourteen jobs:

- **The bulk's unit cell:** energy, forces, ε∞, Born charges. It is the zero of the energy of making a film.
- **One public cell of 96 atoms:** energy and forces, which have to come out as published. The settings were read off the
  paper and its repository through page summaries, so this is checked first.
- **Twelve films,** each twice: energy and forces with the dipole correction, then ε and Born charges (LEPSILON) without
  it. The second is periodic, so (1 − 1/ε_zz)V/4π and Z/ε_zz are the film's answers to the field in the vacuum. Ours is
  read in the same box in the same way.

My guess is 300–450 core-hours in all, one 24-core node a job. The first three jobs will say.

## 5. What the arms say now (`results/hfo2/predicted.txt`)

Means of the four frames. Polarisabilities in Å³. "Outer Hf": the force that a field across the film puts on the Hf atoms of
the two outer layers, over that on the inner ones. No overall number changes it.

| | layers | along | across | ratio | outer Hf |
|---|---|---|---|---|---|
| **ours** | 2 | 115 | 19.5 | 5.9 | |
| | 3 | 155 | 27.6 | 5.6 | **1.28** |
| | 4 | 202 | 36.3 | 5.6 | **1.29** |
| a sheet of dielectric, by hand | 2 | 91 | 17.0 | 5.4 | |
| | 3 | 137 | 25.4 | 5.4 | 1 |
| | 4 | 182 | 33.9 | 5.4 | 1 |
| uiu, its authors' scaling | 2 | 41 | 41 (told the field inside: 7.7) | 1 | |
| | 3 | 59 | 59 (11.0) | 1 | **0.58** |
| | 4 | 77 | 77 (14.4) | 1 | **0.52** |

- **The sheet by hand** has ε∞ = 5.365 as uiu's authors give it, the layers' own thickness and the calibration cells' mean
  charges. It is the arm to beat on the totals: in water it gives them to 4 %.
- **Ours has more than the sheet,** by 19–24 Å³ along and 2.2–2.5 Å³ across whatever the thickness. That is a surface's
  share, as if each face were 0.4–0.8 Å thicker. Nothing in the calibration has seen a surface.
- **Along a film ours and uiu agree atom by atom** to 5 % once uiu's charges are divided by 1.18. So there is no contest in
  that direction except for the size.
- **Across it they disagree on which atoms respond.** In ours the outer Hf respond more than the inner ones, in uiu half as
  much. Two other calibrations of ours give 1.17 and 1.25.

## 6. What counts, and my odds

1. **It carries over:** the mean error of our polarisability over the films is within 15 % along and across, and the two
   errors are at most 15 points apart. *75 %.*
2. **Atom by atom ours beats the sheet by hand,** along and across. *80 %.*
3. **DFT's outer Hf respond more than the inner ones,** as ours says and uiu does not. *80 %.*
4. **Told the field inside, uiu is still at least 1.25 times as wrong as ours across.** *75 %.* Told nothing it is off by more
   than 0.8 of DFT's rms (*95 %*).
5. **Along, uiu's error is 0.13–0.25** (*65 %*) and ours at most 0.13 (*70 %*).
6. **The public cell comes out as published:** 1 meV an atom, 5 meV/Å. *75 %.*

1–3 together are "our electrostatics works on a second material". If 1 fails and the sheet by hand is right, the surface's
share in §5 is ours and not DFT's, and C does not carry to a surface it has not seen.

**Not counted, but read:** the published models' forces and energies at zero field. Their latent charges do not add up to
zero, since nothing makes them: −1.1 e in two layers and −2.1 e in four for uiu, +0.9 and +1.6 e for MACE-LES. In the bulk
a uniform background hides that. In a film it does not, and the energy of making a film grows with every Å of vacuum
more, by 33–104 mJ/m² for uiu. So as released they cannot be used on a film, and beating them there would prove nothing.

## 7. Two corrections to what I said of the published HfO2 model

**It does not underrate the pull of a film's own field on the ions.** On 28 and 29 Dec I put that at 0.62–0.63 of DFT's and
concluded that its plain forces should fail on a polar film. That came from LES's own Born charges, which depend on the
cell. With them as in a large cell the number is 0.98 (0.84–0.87 for the published MAPbI3 model, not 0.76), as in water. So
that reason for doing HfO2 is gone. What is left is §1.

**LES's Born charges depend on the size of the cell.** A charge that passes from one atom to another a distance d away is
counted with (L/2π) sin(2πd/L), L being the cell. The published water model against its authors' own DFT, with their code:

| cell along x | 12.4 Å | 24.9 Å | 37.3 Å | the limit (`large_cell.born`) |
|---|---|---|---|---|
| Born charges along x, rms error in e | 0.022 | 0.032 | 0.036 | 0.040 |
| too large by | 1.00 | 1.07 | 1.08 | 1.09 |

In the 10 Å cells of HfO2 they are 0.91 of DFT's and in a large cell 1.12. In the films' 7 Å cells LES's routine gives
little more than half of what a large cell does. So `baselines/mace/large_cell.py`'s `born` takes the distance itself.

*For water:* across slabs and films the models were read by the dipole's own slope, which has no such error. In the
liquid and along the films the learned charges were read by LES's routine in 12.4 Å cells (the control was not). For
uiu and the published backbone, whose charges pass between molecules, those readings are probably too good. They have to
be done again: `run_large_cell.sh`, and `notes/phaseb-b3-registration.md` §12 has my guess (done 30 Dec: they move by
0.004–0.006, much less than I guessed). The neutral arms' charges
stay within a molecule, so little should change. Ours is not touched.

## 8. What this step cannot show, and the next one

Ours has no energies or forces of HfO2 yet. For those MACE has to learn what is left of DFT's 3,131 public cells once our
electrostatics and a pair repulsion are taken off. A trial fit leaves 0.5–0.6 of DFT's 1.55 eV/Å. That is one training
with the published backbone, by my guess one to two days on one RTX 3090. No DFT is missing for it. A fair rival for
energies and forces of films is a uiu whose charges are made to add up, one more such training. Neither is worth starting
before §6 is read.

## 9. How to run it

```
sbatch run_hfo2_vasp.sh                             # bulk, public cell, one film of 4 layers
python scripts/hfo2_film.py status                  # do the settings match, what does a film cost
sbatch --array=2-9,11-13 run_hfo2_vasp.sh           # then the other eleven films
python scripts/hfo2_score.py                        # results/hfo2/score.txt, any time after the first film
```

Ours again from the start: `python scripts/ions_c.py fit` (an hour on two cores) and `films`. The published models: a clone
of `ChengUCB/extended_les_fit`, then `baselines/mace/hfo2_read.py films` and `cells` (ten minutes, env mace-polar).

The bulk cells, their DFT and the published models are Park et al.'s (arXiv:2605.05746), CC BY-NC 4.0; `results/hfo2/cells.npz`,
`bulk.npz` and `check_cell.npz` are taken from them.

## 10. Read, 30 Dec: right inside a film, wrong on its outermost layer

*All twelve films (14ac713; `results/hfo2/score.txt`). The public check cell came out as published, to 0.00 meV an atom and
0.00 meV/Å. A film took 38 core-hours.*

| | ours | sheet by hand | uiu | MACE-LES |
|---|---|---|---|---|
| polarisability, along / across | +12 / +4 % | **−4 / −6 %** | −58 / +121 % | none |
| the same, told the field inside | | | −58 / −59 % | |
| force on the atoms, field along | 0.061 | 0.196 | 0.157 | **0.047** |
| field across, told nothing | 0.319 | **0.171** | 1.73 | 3.61 |
| field across, told the field inside | | | 0.239 | 0.223 |
| outer Hf over inner (DFT 0.92) | 1.28 | **1** | 0.55 | 0.69 |

| §6 | said | came out |
|---|---|---|
| 1 | ours within 15 % along and across, at most 15 points apart (75 %) | **yes:** +12, +4, 9 apart |
| 2 | atom by atom better than the sheet, both ways (80 %) | **no:** along yes, across no |
| 3 | DFT's outer Hf respond more than the inner ones (80 %) | **no:** less, 0.92 |
| 4 | told the field inside, uiu at least 1.25 times as wrong as ours across (75 %) | **no:** 0.75 times. Told nothing it is off by more than 0.8, as said (95 %) |
| 5 | along, uiu 0.13–0.25 (65 %) and ours at most 0.13 (70 %) | **yes, yes** |
| 6 | the public cell as published (75 %) | **yes** |

**So "our electrostatics works on a second material" is not earned.** It works along a film, and inside one.

**Where it fails** ("where" in `score.txt`):

- **Inside it is right.** One layer more adds 43.1 Å³ along and 8.4 across, DFT 43.4 and 8.4. A field across pulls the inner
  Hf with 1.01 e, DFT 1.02 (force over the field in the vacuum).
- **The outermost layer is not.** The two faces have 28.0 Å³ along beside their layers, DFT 11.2. The outer Hf are pulled
  with 1.29 e instead of 0.94, the outermost O with −0.73 instead of −0.46. These two kinds hold 96 % of the squared error
  across.
- **The sheet wins across because DFT's outer atoms respond nearly like the inner ones.** Its polarisability is this good
  partly by luck: with DFT's own ε∞ for this phase, 5.05 in place of the 5.365 that uiu's authors give, it would be 11 and
  7 % low.

**The published models at zero field** (not counted, §6). Of the field that a film makes in itself their forces miss 44 %
(MACE), 29 % (MACE-LES) and 9 % (uiu). So latent charges do bring in what plain MACE lacks. Yet their forces get worse in
that order, 0.26, 0.44 and 0.70 eV/Å. The likely reason is §6's: in a film their charges do not add up to zero.

## 11. It was the calibration, not the design

*30 Dec, after the score, so exploratory. The finding is the Niflheim session's, checked and taken further here:
`python scripts/ions_width.py`, `results/hfo2/width.txt`. §10 stays the blind result.*

**The finding.** Our electrostatics has two smearing widths, one for the charges' field at the dipoles and one for the
dipoles' field at each other. The fit had put them at 2.055 and 1.104 Å. With the first at 1.85 Å and the nine charge
numbers refitted on the same 12 bulk cells, the error on the films' atoms across falls from 0.319 to 0.126. The
polarisabilities do not change. Every number of theirs comes out again.

| charges' width, Å | 1.5 | 1.6 | 1.7 | 1.8 | 1.85 | 1.9 | 2.0 | **2.055** | 2.2 |
|---|---|---|---|---|---|---|---|---|---|
| bulk: Born charges, 40 held-out cells, e | 0.322 | 0.296 | 0.268 | 0.242 | 0.232 | 0.223 | 0.213 | 0.211 | 0.214 |
| films: atoms, field across | 0.233 | 0.178 | 0.116 | 0.098 | 0.126 | 0.169 | 0.265 | 0.319 | 0.442 |
| outer Hf over inner (DFT 0.92) | 0.71 | 0.76 | 0.84 | 0.94 | 1.00 | 1.07 | 1.20 | 1.28 | 1.48 |

**Why a film sees it.** A charge smeared over 2 Å at the outermost atoms hangs out of the film, into a field five times as
strong as inside. At 2.055 Å the outermost O feel 0.27 of the field in the vacuum and the O inside 0.19. At 1.8 Å both feel
0.20–0.21.

**Why the bulk does not.** It has no outside. With this width held at 1.85 Å and the other 76 numbers refitted on the 12
cells, the held-out Born charges are as good as before (0.213 e against 0.211), and the films' atoms across are at 0.151.
So two calibrations that 12 bulk cells cannot tell apart differ by a factor of two on a surface.

**My mistake.** In water both widths are given (0.75 and 1.225 Å), and the calibration has clusters, which are all surface.
Here I let the bulk alone fit both.

**So: with a surface in the calibration.** All 77 numbers refitted on the 12 bulk cells and the four films of two layers
(24 atoms each). The films of three and four layers stay out:

| | bulk, held out: Born charges, e | 3 / 4 layers: polarisability along | across | atoms, field along | field across | outer Hf over inner |
|---|---|---|---|---|---|---|
| ours, bulk alone (§10) | 0.211 | +10 / +9 % | +3 / +3 % | 0.060 / 0.058 | 0.323 / 0.264 | 1.28 / 1.29 |
| ours, with the two-layer films | **0.193** | **−1 / 0 %** | +5 / +4 % | **0.053 / 0.051** | **0.074 / 0.078** | **0.89 / 0.92** |
| sheet by hand | 0.46 | −3 / −1 % | −5 / −4 % | 0.188 / 0.194 | 0.157 / 0.177 | 1 |
| uiu, told the field inside | | −58 / −58 % | −59 / −59 % | 0.156 / 0.161 | 0.225 / 0.269 | 0.58 / 0.52 |
| MACE-LES, told the field inside | | none | none | 0.048 / 0.039 | 0.217 / 0.217 | 0.68 / 0.70 |

- **The same design is then right in the bulk, inside a film and on its outermost layer.** The two faces' share of the
  polarisability along becomes 12.8 Å³ (DFT 11.2, before 28.0), and the bulk gets better, not worse.
- **The fit moves the width to 1.81 Å by itself.** Nobody has to pick it.
- **What it is not:** a prediction. It was made after all twelve films had been seen. And I changed one thing after a first
  try. With absolute errors the across part hardly counts, because its Born charges are 4.5 times smaller, and the atoms
  across were still at 0.25 when I stopped that fit. Now along and across count alike.

## 12. What follows

- **The second material is not lost, but the claim needs a new test:** films that nobody has looked at, of another cut or
  phase, with the calibration of §11 frozen and everything said before their DFT. Eight films are about 300 core-hours, no
  GPU.
- **The same films would test the learned model with coupled dipoles** (`uiunsc`, which did in water what ours does,
  `interface-comparison.md` §14), once it is trained on the public bulk cells. This section is a warning for it: bulk cells
  may leave its outermost layer open too. The twelve films' energies and forces are there to train on if so.
- **A number that the training data cannot fix has to be given or looked for.** Two good fits in the bulk said opposite
  things about a surface, and nothing in the bulk's errors showed it.

## 13. Would a polarisability that knows its coordination mend the films? (Vadic's idea)

*30 Dec, evening. Exploratory: quick fits after all twelve films were seen (`scripts/ions_coord.py`,
`results/hfo2/coord.txt`).*

**The diagnosis holds.** The error sits on atoms that lack neighbours, inside the bulk too. On the 40 held-out bulk cells the
Born charges of Hf with 6 O or fewer are wrong by 0.40 e, with 8 or more by 0.23. O with 2 Hf: 0.26, with 4 or more: 0.15.
On the films' outermost layer 46 % of the O have 2 neighbours. In the 12 calibration cells 2 % do.

**The terms tried,** on top of the 77 numbers. N counts the unlike neighbours, 1 below 2.6 Å and 0 above 3.2 Å; v is the sum
of their directions. C already depends on N to first order, since every neighbour adds its own term.

| calibrated on the 12 bulk cells alone | new numbers | polarisability along | atoms across, 3 / 4 layers | held-out bulk, e |
|---|---|---|---|---|
| C as it is | | +12 % | 0.32 / 0.26 | 0.211 |
| γ (N − N_ref)² in C | 2 | **+2 %** | 0.40 / 0.34 | 0.215 |
| (N − N_ref) w¹(r) in C | 64 | +2 % | 0.40 / 0.34 | 0.209 |
| β v vᵀ in C | 2 | +12 % | 0.36 / 0.30 | 0.212 |
| N in the charge transfer | 16 | +12 % | 0.32 / 0.26 | 0.209 |
| no new term, bulk atoms that lack neighbours counted 16 times | | +15 % | 0.31 / 0.26 | 0.197 |
| **no new term, the two-layer films in (§11)** | | **0 %** | **0.07 / 0.08** | **0.193** |
| all 84, the two-layer films in | 84 | +1 % | 0.07 / 0.08 | 0.190 |

- **Coordination in C mends one of the two errors,** the polarisability along, and learns that from the bulk alone. Two
  numbers do as much as 64. The 64 are worse on held-out O with 2 neighbours (0.33 e against 0.26).
- **It does not touch the larger one,** the atoms across. That is the charges' width (§11): not how many neighbours an atom
  has, but whether there is vacuum beside it. No bulk cell shows that, however its atoms are weighted.
- **β comes out near zero** (0.1 Å³).
- **With the thinnest films in the calibration the present C is enough.**

So C stays as it is. If the new films fail on faces with still fewer neighbours, the two-number term is the first to add.
The new films should therefore include such faces.

*1 Jan: on such faces it is β v vᵀ that helps, and γ that hurts. End of §14.*

## 14. What does a surface take? Eight new films, written before their DFT

*31 Dec. Everything here, and the files it quotes, was committed before any of this DFT existed.*

**The question is now the paper's: what does a machine-learned potential need to get the electrical response of a surface
right that it has never seen?** Two things, by what we have so far: its induced dipoles feel each other, and its training
holds an edge (a cluster, a very thin film). In HfO₂ §11 showed the second for ours, but after all twelve films had been
seen. No learned model has been through either.

**The arms.** Two things vary:

| | trained on bulk cells alone | with films of two (111) layers too |
|---|---|---|
| neutral uiu, one step | `hf_bulk_one` | `hf_thin_one` |
| the same, dipoles solved together | `hf_bulk_sc` | `hf_thin_sc` |
| ours, dipoles solved together | `ours_bulk` (§2) | `ours_thin` (§11), frozen |

- **The learned ones train on energies and forces at zero field,** as the published models did, on the same 3,131 bulk
  cells (one in twenty held out). "Thin" adds 40 films of two layers, 24 atoms each, a tenth of the forces' loss. Reach and
  depth as published (5 Å, two layers); 64 channels, 240 epochs, and charges that add up to zero in every cell and film.
- **Ours has seen other data:** Born charges and ε∞ of 12 bulk cells, or of these and four of the thin films. So the columns
  compare within a row. Across rows the data differ in kind: many energies and forces, or a few responses.
- **Beside them:** the published uiu and MACE-LES, and the sheet by hand (§5).
- Solving together needs a bound on the atoms' polarisabilities. Water's would cut into HfO₂'s, so it has its own
  (`baselines/mace/les_sc.py`).

**The films** (`results/hfo2/faces.npz`), made as in §3, about 10 Å thick. Every face is cut where the fewest Hf–O bonds
break and has no dipole by nominal charges. Two frames each: the film's dipole held near zero, and near what drops about
1.2 V across it.

| | atoms | outermost Hf have |
|---|---|---|
| polar phase, (100) | 24 | 5 or 6 O |
| polar phase, (110) | 36 | 5 or 6 O |
| monoclinic phase, (001) | 24 | 4 O |
| monoclinic phase, (101) | 36 | 5 or 6 O |
| *for comparison: (111), the one trained on* | *24* | *6 O* |

So every face lacks more neighbours than the one in the training, which is what §13 asked for. The 40 thin films are four
runs, at 300 and 600 K, each without and with a dipole. In the one at 600 K without, the film turned into another structure
by itself: 1 of its 8 Hf has 7 O in the first frame, 7 or 8 have in the last three. That stays in, it is more variety.

**The rule** (`scripts/hfo2_blind.py`; over the eight films, means of the seeds):

- ***Right*** is all of this, told nothing: the polarisability within 10 % along and across; the force on the atoms in a
  field off by at most 0.15 of DFT's, along and across; and that force better than the sheet's by hand, both ways. The
  polarisabilities alone are easy: a slab of dielectric with the right ε∞ gets them.
- ***Needs the edge*** is: not right from bulk alone, and there at least 1.5 times as wrong on the atoms across as with the
  thin films.
- **One step is wrong** if neither of its trainings is right and its errors along and across are more than 50 points apart.
  It is also judged its authors' way, with the field inside handed over. Its atoms' polarisabilities are read as the
  tensors they are, so it may answer differently along and across if it has learned to.

The (111) films of three and four layers are read too. For the learned models they are new, for ours they are not.

**What ours says already** (`results/hfo2/blind_predicted.txt`). The two calibrations part on the atoms that lack
neighbours. Pull on those Hf, field across, e:

| | (100) | (110) | (001) | (101) |
|---|---|---|---|---|
| ours, bulk alone | 1.34 | 1.50 | 1.56 | 1.29 |
| ours, with the thin films | 0.96 | 1.05 | 1.26 | 1.00 |
| sheet by hand | 0.96 | 0.96 | 0.96 | 0.96 |

**My odds.** Lower than I would have put them a week ago: of my last 15 bets, at 74 % on average, 7 came in.

| | | |
|---|---|---|
| 1 | one step is wrong, with an edge and without | 85 % |
| 2 | and when told the field inside | 90 % |
| 3 | ours needs the edge | 80 % |
| 4 | **ours is right with it** | 45 % |
| 5 | the learned model needs the edge | 50 % |
| 6 | **the learned model, solved together, is right with it** | 25 % |

What could break 4: the (001) face, whose outermost Hf have 4 O. Nothing like them is in the calibration, and there ours
already leaves the sheet. What could break 6: the bulk cells are 10 Å across and the network sees 10 Å. It can take over
much of the long-range part, and then nothing says how large its charges and polarisabilities have to be. In water it came
out right with clusters in the training. Whether the liquid alone would do is not known yet (`run_fs.sh uiunscf 0 bulk`).

**What each outcome means:**

- **4 and 6 yes:** the answer holds in a second material, for a physical and for a learned model. That is the paper.
- **4 yes, 6 no:** solving together and an edge are not enough for a model that sees energies and forces only. Then response
  labels, or physics put in by hand, are the third thing it takes, and ours leads.
- **Both no:** one kind of edge is not enough. Next come more faces in the training, and §13's two-number term in ours.
- **5 no:** the learned model does not need an edge here. Then ours needs one because of its fitted width (§11), and the
  claim shrinks to the dipoles.

**What it costs.** About 290 core-hours for the eight films (24 to 47 each) and about 70 for the 40 thin ones. I had not
counted those 70 when I said 300: a network needs more than the four thin films that were enough for ours. Four trainings
of 8 to 10 h each on one RTX 3090, by the water runs' times.

```bash
cd ~/EC && git pull --ff-only
# 1. the DFT, CPU nodes: 11 tasks of 24 cores, 1 to 2 h each
sbatch --array=14-24 run_hfo2_vasp.sh
# 2. at the same time the two trainings on bulk cells alone
[ -d ~/extended_les_fit ] || git clone --depth 1 https://github.com/ChengUCB/extended_les_fit ~/extended_les_fit
python scripts/hfo2_train.py bulk --public ~/extended_les_fit                        # env ec
mkdir -p queue/todo
for a in one sc; do echo "bash run_hf.sh $a bulk 0" > queue/t && mv queue/t queue/todo/hf_bulk_${a}_s0.sh; done
#    if no worker of run_gpu_queue.sh is running: two GPUs
QUEUE_IDLE_HOURS=1 sbatch --array=0-1 --time=16:00:00 run_gpu_queue.sh
# 3. once `python scripts/hfo2_film.py status` says thin: 40 of 40
python scripts/hfo2_train.py thin --public ~/extended_les_fit
for a in one sc; do echo "bash run_hf.sh $a thin 0" > queue/t && mv queue/t queue/todo/hf_thin_${a}_s0.sh; done
#    again two GPUs if no worker is running
# 4. the score, any time after the first new film
python scripts/hfo2_blind.py                                        # results/hfo2/blind.txt
```

### Read, 1 Jan: ours passes, the learned models are still training

*All eight films (a7fe133; `results/hfo2/blind.txt`), 28 core-hours each. Rows 1, 2, 5 and 6 of the odds wait for the four
trainings.*

| the eight new films | polarisability along / across | atoms, field along | field across | the same, atoms that lack neighbours |
|---|---|---|---|---|
| ours, bulk alone | +8 / +1 % | 0.085 | 0.324 | 0.506 |
| **ours, with the thin films** | **+2 / +2 %** | **0.074** | **0.136** | 0.196 |
| sheet by hand | +3 / −7 % | 0.247 | 0.191 | 0.186 |
| published uiu, told nothing | −56 / +111 % | 0.148 | 1.79 | 0.94 |
| the same, told the field inside | −56 / −61 % | | 0.289 | |
| published MACE-LES, told the field inside | none | 0.048 | 0.270 | |

- **Ours needs the edge: yes** (I gave 80 %). Without it the atoms across are 2.4 times as wrong.
- **Ours is right with it: yes** (45 %). It also is with any one of the four faces left out: across 0.113 to 0.148.
- So "our electrostatics works on a second material" (§6) is earned now: on faces and in a phase it had not seen, said before
  the DFT. It took twelve bulk cells and four films of 24 atoms.

**Its weak spot is the one I named.** On the (001) face alone it fails, 0.205. Force across, e:

| | atoms | DFT | ours | off by | sheet, off by |
|---|---|---|---|---|---|
| Hf with 4 O | 4 | 0.87 | 1.26 | 0.40 | 0.11 |
| Hf with 5 O | 15 | 0.95 | 1.07 | 0.13 | 0.07 |
| Hf with 6 O | 15 | 0.97 | 0.94 | 0.15 | 0.10 |
| Hf with 7 O | 44 | 1.02 | 0.98 | 0.07 | 0.08 |
| O with 2, 3 and 4 Hf | 160 | −0.49 | −0.50 | 0.03–0.05 | 0.06–0.11 |

DFT pulls a Hf less the fewer O it has, ours more. On O ours is twice as good as the sheet. On Hf that lack O the sheet is
better, and on all atoms that lack neighbours together the two are level.

**Vadic's coordination terms on these films** (`scripts/ions_coord.py new`, `results/hfo2/coord_new.txt`). §13's numbers were
committed before this DFT, so each row is blind. Which row to pick is not: there were six.

| calibrated with the thin films | new numbers | atoms across | that lack neighbours | (001) |
|---|---|---|---|---|
| C as it is | | 0.134 | 0.192 | 0.201 |
| **β v vᵀ in C** | 2 | **0.113** | **0.147** | **0.136** |
| N in the charge transfer | 16 | 0.118 | 0.164 | 0.176 |
| γ (N − N_ref)² in C | 2 | 0.151 | 0.226 | 0.253 |
| (N − N_ref) w¹(r) in C | 64 | 0.158 | 0.237 | 0.254 |
| sheet by hand | | 0.191 | 0.186 | 0.246 |

- **β v vᵀ takes most of the weak spot away:** Hf with 4 O at 1.04 e, every face within 0.14, and better than the sheet on
  the atoms that lack neighbours too.
- **I had it the wrong way round.** β did nothing on (111), so I dropped it, and named γ as the first term to add. On faces
  with fewer neighbours γ makes things worse.
- Four atoms carry most of this. Ours stays as it was scored. If C is ever changed, this is the term.

**Both materials, so far:**

| | no edge in the training | an edge in it |
|---|---|---|
| one step | water: clusters −61 to −69 %. HfO₂, published uiu: −56 / +111 % | water: liquid −57 % (−43 % by its authors' scaling), films across −28 %. HfO₂: training |
| learned, solved together | water: not run (`run_fs.sh uiunscf 0 bulk`). HfO₂: training | **water: +2 to +4 % everywhere** (`interface-comparison.md` §15). HfO₂: training |
| ours, solved together | water: −2 to 0 %, a lone molecule being built in. **HfO₂: atoms across 0.32, wrong** | water: 0 to +1 %. **HfO₂: 2 %, atoms across 0.14, right** |

Nothing read so far contradicts the answer. Three boxes are open. *(2 Jan: they are read, below; the whole grid is in
`results/grid.txt`.)*

### Read, 2 Jan: the learned models fail it

*All twelve trainings, three seeds a box (69f676f; `results/hfo2/blind.txt`). The Niflheim session corrected my reader: a
model's charges may come out with either sign, and I had not turned those of the coupled arms round.*

| the eight new films | polarisability along / across | atoms, field along | field across | told the field inside | plain forces, eV/Å | surface energy, mJ/m² |
|---|---|---|---|---|---|---|
| one step, bulk | −57 / +107 % | 0.166 | 1.88 | 0.163 | 0.099 | −50 |
| one step, with the thin films | −59 / +96 % | 0.167 | 2.06 | 0.121 | 0.061 | −28 |
| solved together, bulk | −55 / −21 % | 0.259 | 0.247 | | 0.109 | −46 |
| **solved together, with the thin films** | **−63 / −27 %** | **0.283** | **0.353** | | 0.061 | −24 |
| ours, with the thin films | +2 / +2 % | 0.074 | 0.136 | | | |

- Rows 1 and 2: yes, one step is wrong (85 and 90 %).
- Row 5: no, the learned model does not do better with an edge (50 %). Row 6: **no, it is not right with it** (I gave "right"
  25 %).
- So it is "4 yes, 6 no". Solving the dipoles together and an edge are not enough in HfO₂ for a model that sees energies and
  forces only.
- As in water, the two kinds of model have the same plain forces and surface energies. The thin films make the forces of both
  1.6 to 1.8 times better.

## 15. Energies and forces leave one number open

*2 Jan. Found after the score, so exploratory. `scripts/grid.py` (`results/grid.txt`); the last tables of `hfo2_blind.py`.*

**What they see.** Forces show how charges pull on each other through the material. At a distance that is Z²/ε∞: a model with
charges twice as large and four times the ε∞ has the same forces. So they should fix the screened charge Z/√ε∞ and nothing
else. For a model with one step I had this in `uiu-self-consistency-check.md` (project). It holds for coupled dipoles too:

| 30 trainings, in the bulk | trainings | the model's ε∞ | DFT's | Z over DFT's | **Z/√ε∞ over DFT's** |
|---|---|---|---|---|---|
| water, one step | 9 | 1.20–1.35 | 1.75 | 0.85–0.95 | **1.01–1.05** |
| water, solved together | 9 | 1.66–1.83 | 1.75 | 0.98–1.02 | **1.00–1.01** |
| HfO₂, one step | 6 | 1.45–1.49 | 5.43 | 0.58–0.60 | **1.00–1.01** |
| HfO₂, solved together | 6 | 2.49–2.93 | 5.43 | 0.70–0.74 | **1.01–1.03** |

(One step: Z√(1 − χ), what its energy has in place of Z/√ε∞.)

- **Every training has the screened charges right, to 5 %,** and which atom has how much (4 to 7 % left once one factor is taken
  off).
- **ε∞ is another matter.** In water coupled dipoles find it by themselves, χ within 12 %. In HfO₂ they stop half way. Why water
  fixes it I do not know. My guess is the near fields of whole molecules.
- **An edge does not give it either.** With the thin films it is lower still, 2.55 against 2.87. The network sees a film of 6 Å
  whole, and can learn it without any electrostatics.
- From cell to cell its ε∞ hardly follows DFT's (correlation 0.2; ours 0.8).

**So give it that one number.** uiu's recipe has always had the bulk's ε∞, 5.365. I had given it to the one-step arms and not to
the coupled ones, which was not an even test. Here every learned arm gets it, after the training, and nothing else
(`given()` in `hfo2_blind.py`):

| told the bulk's ε∞ | polarisability along / across | atoms, field along | field across | the same, atoms that lack neighbours | right by §14's rule |
|---|---|---|---|---|---|
| one step, bulk | +11 / +430 % | 0.051 | 1.55 | 1.12 | no |
| one step, with the thin films | +9 / +417 % | 0.060 | 1.74 | 1.43 | no; told the field inside too, 0.142: yes |
| solved together, bulk | +4 / −4 % | 0.038 | 0.194 | 0.304 | no |
| **solved together, with the thin films** | **+4 / −5 %** | **0.057** | **0.130** | 0.203 | **yes** |
| ours, with the thin films | +2 / +2 % | 0.074 | 0.136 | 0.196 | yes |
| sheet by hand | +3 / −7 % | 0.247 | 0.191 | 0.186 | |

With DFT's own ε∞ of each phase's unit cell (5.05 and 4.86) the coupled model with the films is at −6 / −7 %, 0.036, 0.112 and
0.175, and right too.

- **Solved together, a model needs one number of the bulk. In one step it needs that and the field inside the film,** which
  nobody knows at a surface.
- **Then the edge counts:** without it the atoms across are 1.5 times as wrong.
- **The learned model is then as good as ours,** without any response label. Ours still knows how ε∞ changes with the structure.

**What the paper can say, if it holds:** *energies and forces teach a potential how charges pull on each other, not how they
answer a field. One number is missing, and no usual error shows it. With dipoles solved together that number is enough, on
surfaces never seen; in water not even that is needed.*

**The test.** So far the number was put in by hand, after the training, by an argument about the bulk. It has to go into the
training: `run_hf.sh sce` is `sc` with one term more in its loss, the error of the mean χ of a batch's bulk cells against
5.365 − 1. It costs no extra pass and no label. If the number really is free, the forces will not notice. Same films, so this is
a check and not a blind test. `run_fs.sh uiunscfe` is the same for water (1.753), where it should only narrow the seeds'
spread in χ, now −10 to +10 %.

**A small trial on the CPU first** (64 bulk cells, 16 channels, 40 epochs, one run each; thrown away):

| | forces on held-out bulk cells | ε∞ over the 40 cells | blind films: polarisability along / across | atoms, field along / across | plain forces on the films |
|---|---|---|---|---|---|
| `sc` | 0.122 eV/Å | 1.78 | −82 / −48 % | 0.43 / 0.58 | 0.194 eV/Å |
| `sce` | 0.123 | **5.20** | **−1 / +1 %** | 0.17 / 0.39 | 0.293 |

In the bulk the number is free: the same forces to 1 %, with ε∞ three times as large. The polarisability of films then comes out
right as it is. But without an edge in the training the stronger electrostatics makes the plain forces on the films worse, by
half. So the edge may count twice.

Predicted for the full runs, three seeds each, after this trial:

| | | |
|---|---|---|
| 1 | `sce` with the thin films is right by §14's rule, as it comes | 60 % |
| 2 | `sce` on bulk alone is not: atoms across above 0.15 | 75 % |
| 3 | forces on held-out bulk cells at most 1.05 times `sc`'s | 90 % |
| 4 | plain forces on the blind films at most 1.1 times `sc`'s: with the thin films / on bulk alone | 60 / 30 % |
| 5 | its ε∞ over the 40 held-out cells within 5 % of the number given | 90 % |
| 6 | water: χ within 4 % in every seed | 75 % |

If 3 fails, the number is not free, and the argument above is wrong somewhere. If 4 fails with the thin films in, giving the
number costs accuracy at surfaces, and that has to be said beside 1.

```bash
# Niflheim, ~/EC; about 9 h each on one GPU, the water ones 12 h
mkdir -p queue/todo
q () { compgen -G "queue/*/*$2.sh" > /dev/null && { echo "$2: there already"; return; }; echo "bash $3" > queue/t && mv queue/t "queue/todo/$1_$2.sh"; }
for s in 0 1 2; do q 1$s hf_thin_sce_s$s "run_hf.sh sce thin $s"; q 2$s hf_bulk_sce_s$s "run_hf.sh sce bulk $s"; done
for s in 0 1 2; do q 3$s uiunscfe_both_s$s "run_fs.sh uiunscfe $s both"; done
# as many workers as GPUs are free, at most nine
QUEUE_IDLE_HOURS=1 sbatch --array=0-8 --time=16:00:00 run_gpu_queue.sh
# when they are read: python scripts/hfo2_blind.py && python scripts/grid.py
```

## 16. The same labels as ours (Vadic's question)

*2 Jan, evening: "what about running the self consistent uiu with E, F, and response label supervision too to see if this
helps the architecture and its not only ours that extrapolates well in the hfo2 experiments". Written before the runs.*

**Why it is worth it.** Ours has seen responses, the learned models have not. So in HfO₂ nobody can tell yet whether ours passes
because of its physics or because of its labels. With the same labels the learned model is a fair rival. And its one-step twin
with the same labels is the control that water has already (`uiunr`: right in the liquid, 43 % off across surfaces).

**The arms** (`run_hf.sh`; `baselines/mace/train_resp.py`'s Ions):

| | energies and forces of | Born charges and ε∞ of |
|---|---|---|
| `scr bulk`, solved together | the public bulk cells | 12 other public cells, those ours is calibrated on |
| `scr thin` | and 40 films of two layers | and four of these films |
| `oner bulk`, `oner thin`: one step | the same | the same |

Every second step one structure, one direction and one atom are drawn. The error of the Born charges of that atom and its
neighbours and the error of ε∞ go into the loss, along and across a film alike, as in our calibration.

**With `sce` (§15) this makes three amounts of help for the same model:** nothing, one number, 16 labelled structures. If §15 is
right, the one number does most of it.

**A short trial on the CPU** (64 bulk cells, 16 channels; 14 epochs, `sc` and `sce` 40; one run each, thrown away):

| trained on bulk alone | ε∞ over the 40 cells, DFT 5.43 | Born charges, error over DFT's | blind films: polarisability along / across | atoms, along / across |
|---|---|---|---|---|
| `sc` | 1.78 | 0.43 | −82 / −48 % | 0.43 / 0.58 |
| `sce` | 5.20 | 0.15 | −1 / +1 % | 0.17 / 0.39 |
| `scr` | 5.05 | 0.14 | −4 / 0 % | 0.14 / 0.32 |
| `oner` | **1.89** | 0.19 | −78 / +5 % | 0.20 / 0.41 |

- **One step cannot have it all.** Its charges pull on each other with Z√(1 − χ). With DFT's Z that is DFT's pull only at
  χ = 1 − 1/5.43, so at ε∞ = 1 + χ = 1.82. At 2 they no longer pull, and beyond it like charges attract. The trial stopped at
  1.89. The full runs push 800 times longer and may go over. Then the forces pay, and across a film nothing holds its dipoles
  back.
- **The labels cost force accuracy at first.** After 10 epochs the held-out bulk forces were 0.177, 0.200, 0.201 and 0.207 eV/Å,
  in the table's order. `sce` had caught up by 40. In water the same labels cost one step 14 % for good.

Predicted for the full runs (`scr` three seeds, `oner` one):

| | | |
|---|---|---|
| 1 | `scr thin` is right by §14's rule | 75 % |
| 2 | and better than ours on the atoms across that lack neighbours (0.196) | 65 % |
| 3 | `scr bulk` is not right: atoms across above 0.15 | 65 % |
| 4 | `scr`'s ε∞ follows DFT's from cell to cell, correlation above 0.5 (now 0.2, ours 0.8) | 55 % |
| 5 | `oner` is wrong, both | 95 % |
| 6 | in one of two ways: ε∞ stays below 2.05 and along a film it is −70 % or worse, or ε∞ is right within 15 % and across it is +100 % or worse | 85 % |
| 7 | `scr`'s forces on held-out bulk cells are at most 1.1 times `sc`'s | 65 % |

**What each outcome means.**

- 1 yes, 5 yes: it is not only ours. Two unlike models carry over once their dipoles are solved together and their response is
  pinned, and one step with the same labels does not. That is the stronger paper, and ours is then one of its two examples.
- 1 yes, but `sce thin` (§15) no: one number is not enough, and the labels are needed.
- 1 no: our fixed physics does something that a network with the same labels does not, and that has to be found out.

```bash
# Niflheim, ~/EC; about 10 h each on one GPU
mkdir -p queue/todo
q () { compgen -G "queue/*/*$2.sh" > /dev/null && { echo "$2: there already"; return; }; echo "bash $3" > queue/t && mv queue/t "queue/todo/$1_$2.sh"; }
for s in 0 1 2; do q 1$s hf_thin_scr_s$s "run_hf.sh scr thin $s"; q 2$s hf_bulk_scr_s$s "run_hf.sh scr bulk $s"; done
for d in thin bulk; do q 25 hf_${d}_oner_s0 "run_hf.sh oner $d 0"; done
# as many workers as GPUs are free, if those already running are not enough
QUEUE_IDLE_HOURS=1 sbatch --array=0-7 --time=16:00:00 run_gpu_queue.sh
# when they are read: python scripts/hfo2_blind.py && python scripts/grid.py
```
