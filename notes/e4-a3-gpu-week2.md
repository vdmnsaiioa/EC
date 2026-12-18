# Phase A, A3: the second GPU week — runbook

*16 Dec 2026. Vadic: "Next week we will have a 10 node gpu all to us. We need to push heavy use on it"; one node of 10
RTX 3090s (24 GB each), 80 threads, 186.5 GB: about 1,680 GPU-h in a week. Everything here is exploratory. It is
trained and read on training data (A1's clusters and cells, training and validation splits; new ion clusters). No test
structure is read, and no registered band moves.*

**17 Dec: the order changed (Vadic: "push heavy for phase B").** T5′ passed for the recipe (0.031, band 0.10), and
the recipe's seeds 1-4 are trained (T5′ read them). The week now goes, in this order:

1. **Phase B's flexible cluster labels** (`run_flex_label.sh`, about 45 GPU-h; `notes/phase-b-flex.md` section 7),
   as soon as the sampler and the cut are done. Before Monday, on CPU: `sbatch run_flex_sample.sh`, then
   `python scripts/flex_data.py cut`, then the flexible cells' VASP on CPU, the long pole (`run_flex_cells.sh`,
   about 550 node-h). With a GPU free before Monday, the sampler takes minutes there (the script's
   header has the line).
2. **The MD, the recipe's runs only:** `sbatch --reservation=R --array=0,2,4,12 run_a3_md.sh` (born tin-foil,
   D = 0.8 and D = 0, and 256 molecules). That is what Phase B uses from it: single precision's stability over
   nanoseconds, how fast each ε_s estimator converges, and the speed at 256 molecules.
3. **The ion labels and the speed bench,** as in section 2.
4. **Phase B's first training runs** (18 Dec; `notes/phase-b-flex.md` section 8): ours, `run_flex_train.sh` (3
   seeds); the MACE family, `run_flex_mace.sh` (9 tasks). Ahead of the ions and the speed bench.
5. **If the GPUs are free:** the learning curves, the calibrated arm's and the dagger's MD and seeds 1-4, and the MACE
   family's MD. These serve the Phase A paper, not Phase B.

The plan as written on 16 Dec follows; where it disagrees with this list, this list wins.

What the week buys, in order of value:

1. **The final models**: seeds 1-4 of the bulk sweep's winner, so each arm's numbers carry a seed spread.
2. **MD and ε_s**: stability, g_OO and the static dielectric constant under two boundaries (tin-foil and fixed D).
   The paper's "electrostatics correct by construction" claim gets its first condensed-phase observable.
3. **The learning curves**: ours against the MACE family at 10, 25, 50 and 100 % of the data.
4. **The ion data**: Na⁺/Cl⁻ with water at A1's settings on gpu4pyscf, for A2b and Phase C.
5. **The speed benchmark**: which system sizes Phase C can afford.

Two facts shape everything:

- **Double precision is slow on these cards.** A 3090 does double precision at 1/64 of single. sseft runs in double, so
  the MD (the biggest consumer) runs our models in single precision, after the check in §1.
- **Memory.** 10 tasks share 186.5 GB, so every GPU script asks for `--mem=18G` (changed 16 Dec: run_a3_bulk,
  run_a3_train, run_a3_mace, run_speed_bench, run_gpu4pyscf_probe; the new scripts have it).

## 0. Before Monday (login node and CPU partitions)

```
cd ~/EC && git pull --ff-only
pytest -q tests/test_precision.py tests/test_e4_a3_md.py tests/test_e4_a3_bulk.py tests/test_e4_ions.py
```

Check that the two runs the MD starts from exist (jobs 11494429 and 11494448):

```
ls results/e4_a3_bulk/adam30kew1/ours_calibrated_seed0* results/e4_a3_bulk/adam30kew1w3/ours_born_seed0*
```

- **The ion sampling (CPU, §5)**: start it now; it takes about 2 h.
  ```
  conda create -y -n omm -c conda-forge openmm numpy
  sbatch run_e4_ions_sample.sh
  ```
  When it is done: `python scripts/e4_ions.py cut`.
- **The learning curves' inputs.** The MACE files for each fraction, and the read-out's matching cache copied into each
  lc directory (it is solved once; without the copy each lc run solves it again):
  ```
  for P in 10 25 50; do python scripts/e4_a3_bulk.py export-lc --fraction $P; done
  for v in lc10 lc25 lc50; do mkdir -p results/e4_a3_bulk/$v; cp -n results/e4_a3_train/matched_M_16C2pm_us_d20_*.pkl results/e4_a3_bulk/$v/; done
  ```
- **ε∞ for the MD's ε_s readings** (NumPy and JAX on CPU; minutes):
  ```
  python scripts/e4_a3_md.py epsinf --model born
  python scripts/e4_a3_md.py epsinf --model cal
  ```

## 1. Monday, first hour: the checks (all GPUs, minutes each)

With `R` the reservation's name:

```
sbatch --reservation=R run_precision_check.sh                                   # 3 tasks: born, cal, dagger
MD_SMOKE=1 sbatch --reservation=R --array=0,2,5,6,7 --time=00:30:00 run_a3_md.sh  # 10 steps each, written apart
```

- **Precision** (`results/precision/*.json`). "Fit for MD" means a force rms relative difference ≤ 1e-4 and a largest
  difference ≤ 1e-3 of the largest force. A model that fails gets `x32: false` in `configs/e4_a3_md.yaml`. Note each
  model's speedup; it sets the MD's length (§2).
- **The MD smoke** checks that every engine starts and the fixed-D rung builds: a tin-foil born run, a fixed-D born
  run, cal, dagger and one MACE run (`results/e4_a3_md/smoke/`). Read it with
  `python scripts/e4_a3_md.py read --smoke`.

## 2. Then: submit everything, in priority order

Slurm fills free GPUs in submission order, so submit in the order below and leave the node to it. Every array is safe
to send again:

- a finished task exits at once;
- an MD run continues from its checkpoint;
- an ion shard skips what is labelled.

```
sbatch --reservation=R run_a3_md.sh                                              # 13 runs
A3B_TASKS="adam30kew1w3:ours_born:1 adam30kew1w3:ours_born:2 adam30kew1w3:ours_born:3 adam30kew1w3:ours_born:4 \
adam30kew1:ours_calibrated:1 adam30kew1:ours_calibrated:2 adam30kew1:ours_calibrated:3 adam30kew1:ours_calibrated:4 \
adam30kew1:dagger:1 adam30kew1:dagger:2 adam30kew1:dagger:3 adam30kew1:dagger:4" \
    sbatch --reservation=R --array=0-11 run_a3_bulk.sh                           # the final seeds
sbatch --reservation=R run_e4_ions_label.sh                                      # after cut; 10 shards
sbatch --reservation=R run_speed_bench.sh                                        # 5 models
A3B_TASKS="lc10:ours_born:0 lc10:ours_born:1 lc10:ours_born:2 lc10:dagger:0 lc10:dagger:1 lc10:dagger:2 \
lc25:ours_born:0 lc25:ours_born:1 lc25:ours_born:2 lc25:dagger:0 lc25:dagger:1 lc25:dagger:2 \
lc50:ours_born:0 lc50:ours_born:1 lc50:ours_born:2 lc50:dagger:0 lc50:dagger:1 lc50:dagger:2" \
    sbatch --reservation=R --array=0-17 run_a3_bulk.sh                           # our learning curves
sbatch --reservation=R run_a3_lc_mace.sh                                         # MACE's: 27 trainings, 9 scores
```

The 100 % points of the learning curves are the final seeds (ours) and A3's registered runs (the MACE family; tasks
27-35 score them on the same validation cells).

| block | tasks | GPU-h each | GPU-h |
| --- | --- | --- | --- |
| precision, MD smoke | 8 | < 0.5 | 2 |
| MD, our arms (born ×5, cal, dagger, born n256) | 8 | up to 46 (the clock; 500-1000 ps) | ≤ 370 |
| MD, the MACE family (200 ps, float32) | 5 | unmeasured; ~ 5-20 | ~ 75 |
| final seeds 1-4: dagger | 4 | 2.1 (adam30kew1: 7,555 s) | 8 |
| final seeds 1-4: ours_born, ours_calibrated | 8 | ~ 12 (estimated, below) | ~ 100 |
| ion labels | 10 | 2-3 | 25 |
| speed bench | 5 | ≤ 12 | ≤ 60 |
| learning curves, ours (Adam keeps 30,000 steps at each size): 9 ours_born, 9 dagger | 18 | ~ 12 and ~ 2 | ~ 125 |
| learning curves, MACE (epochs × 100/P: the same number of steps) | 36 | 3-5 (scores minutes) | ~ 110 |
| **total** | | | **~ 875 of 1,680** |

Ours at 30,000 Adam steps has not finished yet: jobs 11494429 and 11494448 will tell. The estimate comes from the
sweep's other runs. The dagger took 1,897 s at 3,000 steps and 7,555 s at 30,000, so 0.21 s an Adam step plus about
1,270 s of L-BFGS. Ours took 8,346-8,611 s at 3,000 steps, which is about 5.8 times the dagger's cost a step: about
12 h at 30,000. The batch script's 48 h clock covers that, so the arrays above leave `--time` alone. If the two jobs
come in far above 12 h, send the learning curves' ours_born tasks after everything else.

**What fills the rest**, in this order, when a block frees its GPUs:

1. **Longer MD.** Longer runs are where ε_s's error bars come from, so the first spare GPU-h go here. To extend a run,
   raise its `sample_ps` in the config and send its task again; it continues where it stopped.
2. **More fixed-D points.** For example D = 0.4 and 1.6 V/Å, which test linearity. Add runs to the config (new labels),
   then send their indices.
3. **More ion data.** Raise `SETS["large"]["per"]`, or add 24 waters, then `cut` (a new `--seed` keeps nothing; the old
   labels belong to the old file). Only if A2b wants it.
4. **Learning-curve seeds 3-4.** Add them where the spread between seeds is as large as the gap between sizes.

## 3. Reading (login node, NumPy)

```
python scripts/e4_a3_md.py read                    # results/e4_a3_md/read.json: T, drift, constraints, g_OO, eps_s
python scripts/e4_a3_bulk.py report                # the final seeds and the lc runs beside the sweep
conda activate d3; python scripts/e4_ions.py assemble    # data/e4/ions/ions_a1.npz, with D3 (zero and BJ)
```

Commit `results/e4_a3_md/read.json`, `results/precision/`, `results/e4_a3_bulk/` (jsons), `results/e4_a3_lc/scores/`,
`results/e4_ions/refs.json` and the speed bench's jsons. The trajectories and labels stay on Niflheim.

## 4. The MD campaign (`scripts/e4_a3_md.py`, `configs/e4_a3_md.yaml`)

64 rigid waters (A1's training cells) at 300 K, 2 fs, Bussi, SHAKE/RATTLE. ε_s comes from two boundaries on one model:

- **tin-foil**: the fluctuation formula, ε = ε∞ + 4π⟨δM²⟩/(3VkT);
- **fixed D**: the response, ε = D/⟨E_z⟩. This needs no ε∞ and converges far faster
  (Stengel–Souza–Vanderbilt; Zhang–Sprik).

The fixed-D Hamiltonian is our slab rung on the bulk cell, H = U_tf + (2π/V)M_z² − D·M_z. Nothing is retrained, and
the test suite checks the identity to 1e-10. For a model whose response is the energy's derivative, the two estimates
must agree; a MACE model has no M to read, so its runs give stability and g_OO only.

## 5. The ion data (`scripts/e4_ions.py`)

A2b's training-side set (its design, §4):

| set | contents | number |
| --- | --- | --- |
| single | Na⁺ or Cl⁻ with 1-6 waters, half compact, half sparse (within 9 Å) | 200 a size and ion |
| pair | Na⁺Cl⁻ at 2.2-7 Å with 0-4 waters | 100 a size |
| calibration | 3-6 waters, with α by finite field | 20 an ion |
| large (this week's extension) | 8, 12 and 16 waters, compact | 100 a size and ion |

That is about 3,500 clusters. Every tenth is validation.

**The labels** are A1's settings on gpu4pyscf (s004's probe matched A1's CPU labels to 3e-4 kcal/mol a molecule and
2e-6 hartree/bohr). They give energies, forces, dipoles about the ion (Na for pairs) and α for the calibration set. The
interaction energy is the cluster's less the rigid monomer's and the bare ions' energies. D3 is kept separately:
two-body, zero and BJ damping, the cluster's less its waters'. D3 knows no charge (it gives Na⁺ a neutral Na's C6), so
whether to add D3 for the ions is the training's choice.

**Decision for Vadic: the sampler.** The design names MB-nrg in MBX, and as its fallback a classical ion with MB-pol water.
The repo's MBX wrapper is water-only and cannot add an ion, so this goes one step further: OpenMM's TIP4P-Ew water with
Joung–Cheatham ions.

- 256 waters plus one Na⁺Cl⁻ (the design's box), NPT;
- the pair part holds Na–Cl with a flat-bottom well, one run at 2.2-7 Å and one at 2.2-4.5 Å (a 0.3 ns smoke at
  2.2-7 Å never reached contact), and cut deals the pairs evenly over 0.5 Å bins of distance;
- the single part holds them beyond 10 Å, so the other ion is always more than 9 Å away.

TIP4P-Ew's water is rigid at 0.9572 Å and 104.52°, which is the harness's monomer exactly (cut checks it to 1e-4 Å).
The sampler only chooses which configurations get labelled, not their labels. A2b's *test* clusters (T6) should keep
the design's sampler, or be registered with this one.

**The design's check** (job 17R's) covers each bare pair beyond 5 Å (about 40). It compares the ionic RKS against a
broken-symmetry singlet started from the neutral atoms, on CPU (`run_e4_ions_check.sh`), and assemble drops a pair
whose broken-symmetry state is lower. Expect some drops: at def2-SVP (the test) the 5.5 Å pair already has a state with
half an electron moved, 4.7 kcal/mol below the ionic one. That is revPBE0's delocalisation error; job 17R found the
same in ωB97M-V at 10 Å. The bare pairs themselves are a scan, as the design says: Na–Cl uniform over 2.2-7 Å in random
directions, not cut from frames.

**Order:**

1. `sample` ×4 (CPU);
2. `cut`;
3. smoke: `ION_LIMIT=2 sbatch --reservation=R --array=0 --time=01:00:00 run_e4_ions_label.sh`. This runs the refs and
   shard 0's two largest clusters (16 waters; every shard labels its largest first). Check the time and host peak in
   the log against the 18G limit;
4. the full array, and `sbatch run_e4_ions_check.sh` (CPU) beside it;
5. `assemble` (env d3).

## 6. Beside the GPUs (CPU)

- **T5′.** A fresh T5 on `test_n64` cells 10-19, which have no field run yet (notes/e4-a3-t5-diagnosis.md). It is about
  85 h of VASP, and only after Vadic registers it.
- **The T4a check** (notes/e4-a3-t5-diagnosis.md; 16 Dec): grep the slab OUTCARs for "dipol+quadrupol energy
  correction". It tests whether VASP's revPBE0 energy lacks most of the dipole-correction term.
