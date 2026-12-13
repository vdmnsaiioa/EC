# Phase A, A3: the GPU week (13-26 Dec) — runbook

*13 Dec 2026, the planning session. Vadic: "for the next week or so we have a lot of gpu"; the s004 reservation's 10
RTX 3090s, to 26 Dec. His choices (13 Dec): register A2a first, then train; seeds 0-2 with the top-up; besides A3, the
PySCF test labels and Phase B's labels on GPUs. Nothing here labels or reads a test structure before the registration;
the probes are exploratory and run on training data.*

## 1. Today: the probes (all 10 GPUs, before the registration)

On the login node, after `git pull --ff-only`:

```
python scripts/e4_a3_train.py data                   # the training set's counts (NumPy)
python scripts/e4_a3_train.py export-mace            # data/e4/a3_{train,valid}.extxyz for the MACE arms
pytest -q tests/test_d3_pins.py tests/test_e4_a3_train.py
```

Then, with `R` the reservation's name:

| job | GPUs | what it reads | decides |
| --- | --- | --- | --- |
| `PROBE=1 sbatch --reservation=R --array=0-3 --time=03:00:00 run_a3_train.sh` | 4 | our four arms: 20 timed Adam steps and 4 L-BFGS steps on A1's clusters and cells; peak memory; the read-out's matching time | each arm's `--time`; whether 3 cells a step and 6 a chunk fit 24 GB (`a3.cell_batch`, `a3.cell_chunk` in `configs/e4_a3.yaml`) |
| `PROBE=1 sbatch --reservation=R --array=0,3,6,9,12 --time=02:00:00 run_a3_mace.sh` | 5 | the five MACE arms: 2 epochs each on the A3 files | their `--time`; whether batch 16 with 64-molecule cells fits 24 GB |
| `sbatch --reservation=R run_gpu4pyscf_probe.sh` | 1 | gpu4pyscf on a 3090 at A1's settings: 4 training clusters against A1's CPU labels, a 16-molecule cluster's time | whether the PySCF test labels and Phase B's labels can use the 3090s |

Results: `results/e4_a3_train/probe_<arm>.json`, the MACE logs (`logs/e4_a3_mace_*`: an epoch's time),
`results/gpu_probe/gpu4pyscf_<node>_gpu.json`. Paste them, or commit the three result folders.

**What could go wrong, and the fix:**
- Our arms out of memory in a cell: halve `cell_chunk` (6 to 3, then 1), then `cell_batch` (3 to 2). Neither changes
  the objective, only how it is summed (§4 of the registration states the batch; a change goes in before
  registering).
- The read-out's matching is solved once per arm pair and cached (`results/e4_a3_train/matched_*.pkl`); ours and ours
  calibrated may both solve it in the first round.
- gpu4pyscf missing or failing on the 3090 (sm_86): the env is `A3_GPU_ENV` (default `qm`, job 19's).

## 2. Then: the registration

Waits on T5's dry-run read (`python scripts/e4_a2.py t5-dry-read`) and Vadic's go. The probes' numbers go into §9
(training hours) and, if a batch changes, §4, before the commit that registers.

## 3. After the registration: the training (27 runs)

```
sbatch --reservation=R --time=<from the probe> run_a3_train.sh        # 12 tasks: 4 arms x seeds 0-2
sbatch --reservation=R --time=<from the probe> run_a3_mace.sh         # 15 tasks: 5 arms x seeds 0-2
```

On 10 GPUs that is three rounds. A task whose result exists exits at once; a MACE run continues from its checkpoint;
so resending an array is safe. The top-up (A2a §1: seeds 3 and 4 for an arm whose seed mean lies within 2 standard
errors of a band's edge) is decided on the readings and sent with `A3_SEEDS="3 4"`.

## 4. Beside the training, on what the GPUs leave

- **The PySCF test labels** (after the registration): `test_large` on the A100 as registered (D4,
  `run_e4_a3_gpu.sh`); `test_small` and `test_medium` on the 3090s only if the gpu4pyscf probe shows them exact
  against A1's labels and clearly faster than 12 CPU threads. Otherwise on CPUs as registered.
- **Phase B's labels:** they need the flexible MB-pol sampler first (MBX under i-PI, CPU; `notes/phase-b-flex.md` §6,
  not built yet). Its clusters then go to gpu4pyscf on the same terms as above; its cells are VASP's (CPU).

## 5. Budget

10 GPUs for about 13 days is about 3,100 GPU-hours. The 27 training runs were estimated at 115-175 GPU-hours
under the old clock cap (`notes/e4-a2-new-decisions.md` §3); the stopping rule and the cells will move that, and the
probes measure it.
