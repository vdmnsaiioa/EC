# Films of HfO2: our electrostatics on a second material, read before any DFT of a film exists

*29 Dec 2026. The direction is Vadic's: "i want to run our existing architecture, not the learned one, on the HfO2
films". Not a registration, but everything below was written, and the files it quotes committed, before any DFT of a film
existed. Code: `scripts/ions_c.py` (ours), `scripts/hfo2_film.py` (the films and their DFT), `baselines/mace/hfo2_read.py`
(the published models), `scripts/hfo2_score.py`, `run_hfo2_vasp.sh`.*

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
be done again: `run_large_cell.sh`, and `notes/phaseb-b3-registration.md` §12 has my guess. The neutral arms' charges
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
