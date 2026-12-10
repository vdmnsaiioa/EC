# Phase A, A1: the build — a runbook for a Claude session on Niflheim

*7 Dec 2026. Written in Claude's planning session at Vadic's request, so that a Claude session on Niflheim, with his
account, can carry A1's data generation on its own, including overnight. Vadic's decisions of 7 Dec are in §1. Read
this whole file before acting; when it and anything else disagree, this file and CLAUDE.md's cluster rules win, and
when this file is silent, stop and ask (§8).*

## 0. What A1 is, and where it ends

Phase A tests our water model against the MACE family on one DFT reference, revPBE0-D3, across boundary conditions
(vacuum, bulk, interfaces, fields, ions). Its stages:

| stage | what | who |
|---|---|---|
| A0 | the dry run: reference, codes, settings, cost (`notes/e4-a0-plan.md`) | done, but for stage b (ε_∞ and the slab; running) |
| **A1** | **the build: the model's code (v0.0.52) and the training labels** | **the code: the planning session; the labels: you** |
| A2 | the registration: tests, bands, predictions, after the training labels and before any test label | the planning session and Vadic |
| A3 | the test labels, and training every arm with five seeds | later |
| A4 | the reading, and the gate to Phase B | later |

**Your part of A1 is the training labels** (§4, work packages WP1–WP7): the clusters in PySCF, the bulk cells in VASP,
D3 for everything, the monomer pins' inputs, ε_∞ on 20 training cells, and the assembled training files. The harness
code (v0.0.52: the periodic near-response term, slabs with the dipole correction and the field, ion pins, the charged
slab) comes from the planning session as patches that Vadic applies; do not write it.

**A1 ends when** WP1–WP7 are done and pushed, `results/e4_a1/STATUS.md` says so, and nothing is left running. Then
stop: A2 is not yours.

**Never label a test structure** (§5). The registration comes after the training labels and before any test label;
labelling a test structure now would void that order for the whole of Phase A.

## 1. Vadic's standing authorisation for A1 (7 Dec 2026)

This section overrides CLAUDE.md's "ask before sbatch" **for A1's jobs only**. Everything else in CLAUDE.md's cluster
rules stands.

**You may, without asking:**

- **Submit the jobs of §4** (WP1–WP7), with the resources written there, and resubmit a job the scheduler stopped
  (time, node failure, preemption) or that failed for a reason you have fixed, **once per item**.
- **Run at most 4 VASP jobs and 1 PySCF job at once** (array tasks count one each; throttle arrays with `%4`). Every
  A1 job together within **1,000 h of 12-rank VASP jobs and 60 h of 12-thread PySCF jobs**; past 80 % of either,
  stop submitting and ask.
- **Per job:** VASP 12 MPI ranks, at most 140 GB and 6 h for a cell (ε_∞: at most 300 GB and the time §4 WP5 gives);
  PySCF 12 threads, at most 64 GB, 24 h. Partition `xeon24el9_512` (it starts 12-rank jobs far sooner than
  `xeon24el9`; both allow 2 days 2 h). No GPU partitions.
- **Write code for the labelling** (§4 lists what), with tests that pass, in `scripts/e4_a1.py`, the A1 batch scripts,
  and the small changes to `scripts/e4_job19.py` that §4 names (defaults unchanged for job 19).
- **Create a conda env `d3`** for D3 (§4 WP3). Nothing else is installed into Vadic's existing envs.
- **Commit and push A1's files** to `main`: `results/e4_a1/`, `notes/e4-a1-runbook.md` (only its §9 log),
  `scripts/e4_a1.py`, A1's tests and batch scripts, the `e4_job19.py` changes. `git pull --ff-only` first; never
  force; on any conflict or rejected push, stop and report. Commit messages end with the `Co-Authored-By` line this
  repository's commits use.

**You may not, without Vadic:**

- Delete, move or overwrite anything you did not create in A1: job 19's labels and data files, A0's results, anything
  under `data/e4/` except the new `a1_*` files, the preprint's files (another session works on those).
- `scancel` a job you did not submit.
- Label any test structure (§5), or any structure not listed in §4.
- Change a setting of §2, a registered note or band, or the cluster rules in CLAUDE.md.
- Run heavy compute on the login node (imports, tiny tests, file inspection and `python scripts/e4_a1.py status` only).
- Spend beyond the caps above, or use more nodes or ranks than written.

**Vadic's decisions after the start** (the details and numbers are in `results/e4_a1/STATUS.md` under each date):

- **7 Dec, WP2's check** (replacing §4's every-30-cells rule): against MB-pol on the same frame, the interaction per
  molecule and the rms force difference; a cell beyond 5 robust SD (1.4826 MAD) from the median of all cells so far
  is flagged, the queue held and Vadic asked. The absolute checks stay.
- **8 Dec, after cell 2's flag: cell 2 kept, the hold released.** It was flagged at 18 cells (z 5.2, robust SD
  0.035) and was at z 4.0 at 22 cells. The excess is already in the revPBE stage (z 5.7), its forces are ordinary,
  its trajectory neighbours are high, and it is the 3rd most dispersion-heavy frame of the 210. With D3: z 0.94
  (zero), 2.38 (BJ).
- **8 Dec: WP2's checks against MB-pol include D3.** The energy and force checks use revPBE0 + two-body D3 (WP3's
  cells file; ATM is constant across cells and left out). A cell beyond 5 robust SD under either zero or BJ damping
  is flagged. The versions without D3 are printed for information only and no longer hold the queue. The reason: the
  gap without D3 tracks D3 (r = −0.66 zero, −0.82 BJ, over 22 cells). The absolute checks (convergence, largest
  force, time) are unchanged.
- **8 Dec: WP5 may use all four VASP slots once the cells are done.** While any WP2 cell runs or waits, WP5 runs 1
  at a time, as §4 says. When no cell is left, up to 4 ε_∞ jobs at once. Never more than 4 VASP jobs in all. WP5's gate
  (the planning session's "Stage b read") is unchanged.
- **8 Dec: fit A1's jobs into the cracks.** Scout CPU openings continuously and use them. Done within the 4-VASP cap
  so far: the cells may also run on `xeon24el9`, the same E5-2650 v4 nodes as `xeon24el9_512`. The cap and the move to
  other node types are open (STATUS, 8 Dec 15:10).
- **8 Dec: the cracks may go beyond the 4-VASP cap, and onto other node types.** Extra cells run as a second array
  ("crack array") on low-priority partitions, so they start only in gaps, at most 4 at once. That makes at most 8 VASP
  jobs in all. Each crack array takes a block of cells whose tasks are held in the first array, so no cell runs twice.
  On a CPU model other than E5-2650 v4, the time check's band is 1.5× of that model's own median once it has 3 cells;
  before that, only the upper bound of 3.9 h applies. The caps of 1,000 h VASP and the 80 % stop are unchanged.
  `xeon40el9` and `xeon56el9` accept only whole nodes (40 or 56 tasks), not a 12-rank cell, so for now the crack array
  runs on `xeon24el9` only (STATUS, 8 Dec 16:15).
- **8 Dec: four cells side by side on whole `xeon56el9`/`xeon40el9` nodes** (`run_e4_a1_cells_node.sh`, job name
  `e4_a1_cnode`): 4 × 14 ranks (or 4 × 10), each cell on its own cores, two a socket, 300 GB. The budget counts the
  job's hours × cores / 12. Each node job takes 4 cells from a block held in the first array. One test job first,
  then at most 2 node jobs at once (beyond the 8 cell jobs). The time class is CPU model plus rank count.
- **8 Dec, after cell 174's flag: a cell above the 50 kcal/mol/Å force limit is kept when MB-pol agrees.**
  - **The case:** cell 174 (train frame 64) had 50.3 on atom 135, one of the most compressed frames. MB-pol gives the
    same atom 44.0, its largest force in any frame so far. Its checks against MB-pol: z ≤ 0.57.
  - **Vadic's decision:** keep cell 174 and release the holds. From now on, a cell above 50 passes if MB-pol's largest
    |F| on the same frame is on the same atom and the cell passes the checks against MB-pol (option (b)).
  - **Otherwise it still flags.** `check-cells` lists the cells it passed this way under `force_max_passed`.
- **8 Dec (late): at most 10 node jobs at once**, in place of 2, after the 512 GB partition filled with another user's
  higher-priority jobs. The 8 cell jobs (first array and crack array) stay as they were. The sum of the node arrays'
  throttles (`scontrol update JobId=<array> ArrayTaskThrottle=N`) is kept at 10 or less.
  - `xeon40el9` (4 × 10 ranks) stays untested: its free nodes are reserved for maintenance. If it is used, one test
    job goes first.
- **9 Dec: WP5 starts now, on A0's ε_∞ run (11419079), without waiting for the planning session's stage b read.**
  That run answers what the read was to say: LCALCEPS works at Γ (vasp_std), 9.82 h on 12 ranks, peak 68.1 GiB,
  ε_∞ 1.717.
  - **Settings:** A0's cell_eps exactly (the INCAR is identical but for SYSTEM): revPBE0 with LCALCEPS from scratch,
    `vasp_std` at Γ, 12 ranks.
  - **Request:** 90 GB and 12 h 44 min (1.3 × 9.82 h), the first 20 cells of WP2's order, 1 at a time while cells run
    (`run_e4_a1_eps.sh`, `e4_a1.py eps-inputs / eps-parse`).
  - **9 Dec, 14:35: the limit is 16 h** (Vadic, after cell 0 timed out at 12.7 h on a shared node): for cell 0's one
    rerun and every pending task.
- **9 Dec, 15:40: squeeze WP5 into the openings** (Vadic: "constantly scout if there are cpu openings where we can
  squeeze in our pending jobs").
  - **Up to 12 ε_∞ jobs at once**, in place of 4, across every lane. Total hours are unchanged; the 1,000 h cap and the
    80 % stop stand.
  - **A node lane:** 4 cells side by side on a whole xeon56el9 node, 4 × 14 ranks, 400G, 16 h
    (`run_e4_a1_eps_node.sh`, job name `e4_a1_enode`). One test job goes first. A node job counts as 4 of the 12, and
    the budget counts its hours × 56 / 12.
  - **The scout** (`a1_scout_eps.sh`, detached from any terminal, log `logs/a1_scout_eps.log`) keeps the main array's
    throttle at 12 − cell 0's rerun − 4 × node jobs not finished.
  - **A0's slab_f1** may be moved by the scout to xeon24el9 (cancelled and resubmitted, once) when Slurm says it would
    start there within 10 min.

- **9 Dec, 16:25: WP7's assemble on the login node** (Vadic). The full fit must reproduce the pins-only record
  exactly (7 Dec). WP4 wrote that record on the login node (Xeon Gold 6348). On xeon24el9_test's E5-2650 v4 BLAS
  rounds differently: the monomer's dipole and quadrupoles move by 1e-16, q_H and γ do not, and the check stopped
  (11439402). On a 6348 it reproduces bit for bit, and xeon56el9 (the only 6348 nodes) gave a start 35 h away. So
  `e4_a1.py assemble` ran once on the login node, 4 cores, 6 s. The rule is unchanged. Any rerun of the fit uses a
  6348 (`run_e4_a1_assemble.sh` asks for one).

- **10 Dec, 00:50: fit in all that fits** (Vadic: "if we can fit more stuff do it, you can also use the 3090 devel
  partition even tho gpu is not used"). WP5's cap is lifted to the cells left (17: 12 running, cells 11–15
  waiting). The scout keeps the main array's throttle at 17 − cell 0's rerun − 4 × node jobs, so cells 11–15 start in
  any opening. Total hours are unchanged; the 1,000 h cap and the 80 % stop stand. sm3090el9_devel is allowed for A1
  (CPUs only), but its 4 h limit is shorter than one ε_∞ cell (10–14 h), so WP5 does not use it; splitting a cell's
  run across jobs is not in this runbook. No second node job: xeon56el9's earliest start was 11 Dec 03:10.

## 2. The reference, fixed by A0 (never change)

| | setting | fixed by |
|---|---|---|
| functional | revPBE0: 25 % exact exchange, 75 % revPBE exchange, PBE correlation | Vadic, 5 Dec |
| dispersion | D3, added after the DFT, one implementation (simple-dftd3) for both codes; zero and Becke–Johnson damping both computed, the choice made at A2 | A0 note |
| VASP | 6.5.1-intel-2025b; PAW sets **O_h, H_h** (`/home/energy/modules/software/VASP/vasp-potpaw-64/potpaw_PBE`) | A0 §5 |
| VASP cutoff | ENCUT = 1000 eV, PREC = Accurate | A0c |
| VASP exact exchange | PRECFOCK = Normal (Fast is outside the bands) | A0c |
| VASP optimiser | ALGO = Normal (the same result as All, 1.36× faster) | A0d |
| VASP other | GGA = RE, LHFCALC, AEXX = 0.25, AGGAX = 0.75, AGGAC = ALDAC = 1.0; LASPH; LREAL = .FALSE.; ISYM = 0; ISMEAR = 0, SIGMA = 0.01; EDIFF = 1E-06; NELM = 150; NBANDS = 4 × molecules + 16; Γ only (`vasp_gam`) | A0 |
| PySCF | `0.25*HF + 0.75*GGA_X_PBE_R, GGA_C_PBE`, **def2-QZVPPD**, density fitted with def2-universal-jkfit, grid level 4, conv_tol 1e-9 | A0c |
| monomer | E4's rigid monomer, the same geometry in every structure | E4 |

`scripts/e4_a0.py` already writes these inputs: `incar()`, `poscar()`, `potcar(dir, "_h")`, `vasp_order()`,
`parse_outcar()`. Use them; do not re-type INCARs. A cell's two INCARs, as `incar()` writes them:

- **revPBE start:** `incar(name, False, 1000, 64, extra={"LWAVE": ".TRUE."})`
- **revPBE0:** `incar(name, True, 1000, 64, extra={"PRECFOCK": "Normal", "ISTART": 1, "ALGO": "Normal"})`

## 3. Workspace

- **Work in your own clone, `~/EC-a1`** (`git clone` of GitHub `main`), not in `~/EC`: the preprint session works
  there. Link the data for read-only use: `ln -s ~/EC/data ~/EC-a1/data` (the link stays untracked: never
  commit it; add files by path, never `git add -A`). Batch scripts `cd "$SLURM_SUBMIT_DIR"`; submit from `~/EC-a1`.
- **Envs:** `ec` (NumPy, the harness), `qm` (PySCF 2.15.1), `d3` (yours, WP3). `export PYTHONNOUSERSITE=1`.
- **VASP:** `module purge; module use /home/modules/energy/modules/all; module load VASP/6.5.1-intel-2025b`; run with
  `mpiexec -n "$SLURM_NTASKS" vasp_gam > vasp.log 2>&1 < /dev/null` (without `< /dev/null` Intel MPI eats a loop's
  stdin).
- **Logs:** `logs/` and `logs_error/` in the clone, `#SBATCH --mail-user` as in Vadic's scripts.
- **Outputs:** `results/e4_a1/` (committed: summaries, parsed labels, inputs of a few cells, logs); the VASP run
  directories under `results/e4_a1/vasp/` stay on Niflheim, uncommitted beyond what §4 says.

## 4. The work packages

Order: WP2's first cell and WP1 start at once; WP3 and WP4 follow WP1's match set; WP5 waits for the planning
session's read of A0 stage b; WP6 is decided by WP2's first cell; WP7 last.

`scripts/e4_a1.py` is yours to write, NumPy only outside the PySCF and D3 steps, with subcommands along the lines of
`cell-inputs K`, `cell-parse K` (WP2), `d3 SET` (WP3), `assemble` (WP7) and `status` (§6), importing `e4_a0`'s
helpers. `tests/test_a1.py` covers it, as `tests/test_a0.py` covers A0 (synthetic OUTCARs, no VASP).

### WP1 — the cluster labels (PySCF)

**What:** job 19's three training-side sets, at §2's PySCF settings, with job 19's labeller:

| set | structures | quantities | estimate (12 threads, QZVPPD) |
|---|---|---|---|
| `match` | the monomer (ESP, α, dipole), a turned copy, 12 dimers at 6–20 Å, the 384 far probes' training split and their cores | E, F, μ; the monomer's properties | about 13 h |
| `calibration` | job 18's 60 calibration clusters | E, μ, α (finite fields) | about 5 h |
| `train` | job 18's 2020 training clusters of 1–6 molecules | E, F, μ | about 11 h |

Estimates are scaled from A0 (16 molecules 748 s, 32 molecules 0.92 h, density fitted).

**Code changes first (in `scripts/e4_job19.py`, defaults unchanged so job 19 reproduces):**

1. `monomer_properties` calls VV10's atomic C₆ (`vv10_atomic`), which a functional without VV10 does not have: skip it
   when `libxc.is_nlc(xc)` is false and record `vv10_c6 = None`. The pins' C₆ come from D3 (WP3).
2. `assemble` writes fixed names (`data/e4/job19_clusters.npz`, `probes_wb97mv.npz`, `results/e4_job19/pins.json`):
   add `--tag`; with `--tag a1` it writes `data/e4/a1_clusters.npz`, `data/e4/a1_probes.npz`,
   `results/e4_a1/pins.json`, and refuses to overwrite an existing file. Without `--tag`, exactly as now.
3. A test (`tests/test_a1.py`) that both hold, in STO-3G on a toy cluster as `tests/test_job19_label.py` does.

**Run:** one job at a time (the PySCF cap), sets in the order match, calibration, train:

```
python -u scripts/e4_job19.py label --set match --xc "0.25*HF + 0.75*GGA_X_PBE_R, GGA_C_PBE" \
    --basis def2-qzvppd --grid 4 --out_dir results/e4_a1/labels
```

(`qm` env, 12 threads, 64 GB, 24 h; the labeller resumes chunk by chunk, so a stopped job is sent again unchanged.)

**Checks before moving on:** no failed structure (the labeller records them); the monomer's dipole within 0.1 % of
A0's PySCF def2-QZVPPD value (0.3843 e Å, `results/e4_a0/pyscf.json`) and its isotropic polarisability within 1 % of
1.4298 Å³; after the train set, the interaction per molecule of `train/1620` (A0's cluster6, its index in
`results/e4_a0/structures.npz`'s meta) within 0.005 kcal/mol of A0's −1.7973 (direct SCF there, density fitted here).
Report a failed check; do not go on.

### WP2 — the bulk training cells (VASP)

**Which:** E4's 64-molecule frames from rigid MB-pol MD, the training and validation splits:
`data/e4/train_n64.npz` (180 frames) and `data/e4/valid_n64.npz` (30): **210 cells**. Not `test_n64.npz` (§5).
Label them in a fixed random order (`numpy.random.default_rng(20261207).permutation(210)` over train then valid), so
that any prefix is a random subset if the budget runs short. The plan's "about 300" cells is Vadic's later decision;
A1 labels these 210.

**One cell = one array task** (`run_e4_a1_cells.sh`, `#SBATCH --array=0-209%4`, 12 ranks, `--cpus-per-task=1`,
100 GB, 4 h, `xeon24el9_512`):

1. Write POSCAR (`poscar`, O then H; keep `vasp_order` for the forces), KPOINTS Γ, POTCAR (`potcar(dir, "_h")`) and
   the revPBE INCAR (§2) in `results/e4_a1/vasp/cell_<k>/`.
2. Run `vasp_gam` (about 0.5 h). Keep `OUTCAR` as `OUTCAR.revpbe`.
3. Write the revPBE0 INCAR (§2) and run `vasp_gam` again in the same directory (reads the WAVECAR; about 2.1 h).
4. Parse (`parse_outcar` with the order): the energy, forces, elapsed time, SCF steps; check "General timing" and that
   the last electronic loop converged before NELM. Write `results/e4_a1/cells/cell_<k>.npz` (energy eV, forces eV/Å in
   our atom order, frame source and index, times, the INCARs' hash).
5. On success, delete that cell's WAVECAR (it is A1's own scratch, 0.3 GB a cell). Keep OUTCARs on Niflheim.

The task skips a cell whose `cell_<k>.npz` exists, so a resubmitted array finishes the rest. 210 cells × 2.6 h ≈
550 h; at 4 at once about 6 days if the queue lets them run.

**The monomer reference for the interaction energy:** VASP's monomer at the same settings,
`results/e4_a0/vasp_hard/monomer/OUTCAR` (1000 eV, hard sets, PRECFOCK Normal, 20 Å box, dipole correction). A cell's
label is E_cell − 64 E_monomer.

**Checks, every 30 cells:** each cell converged; energy per molecule (interaction) within 5 standard deviations of the
batch's; no force above 50 kcal/mol/Å; times within 1.5× of 2.6 h. A failed check: stop that batch's submissions,
report, ask. *(Replaced: Vadic's decisions of 7 and 8 Dec, end of §1.)*

**First cell first:** send cell 0 alone (`--array=0`) with WP6's check before the array (below).

### WP3 — D3 for every labelled structure

**Env:** `conda create -n d3 -c conda-forge python=3.11 dftd3-python numpy` (simple-dftd3's Python API).
**For every structure of WP1 and WP2 and the monomer:** D3 energy and gradient with revPBE0's parameters, zero damping
(`ZeroDampingParam(method="revpbe0")`) and Becke–Johnson (`RationalDampingParam(method="revpbe0")`), each with and
without the three-body (ATM) term: four variants, the choice made at A2. Cells periodic (the lattice passed). Store
`results/e4_a1/d3/<set>.npz`: per structure the four energies (hartree) and gradients (hartree/bohr), and for the
monomer the C₆ per atom pair from `get_properties` at its own geometry (and C₈ if the API gives it): the pins'
dispersion. If simple-dftd3 does not know `revpbe0` for either
damping, stop and report; do not substitute parameters. Login-node cost is seconds per structure, but run it as a
small CPU job (1 core, 4 GB, 1 h) all the same.

### WP4 — the pins' inputs

From WP1's match set: `e4_job19.py assemble --tag a1 …` fits the monomer's site charges to its electrostatic potential
and records its polarisability (job 19's `fit_pins`); add the D3 C₆ of WP3 to `results/e4_a1/pins.json`. NumPy only,
login node. Check: the fit's ESP rms and the charges against job 19's ωB97M-V pins (q_H = +0.5577 e): report both;
a q_H outside 0.50–0.62 e is a stop.

### WP5 — ε_∞ on 20 training cells (gated)

*(Gate lifted by Vadic on 9 Dec: WP5 runs on A0's ε_∞ run, end of §1.)* **Wait for** a commit from the planning session that reads A0 stage b (`results/e4_a0/SUMMARY.md`, "Stage b read")
and says LCALCEPS works at Γ, with its time and memory. Then: the first 20 cells of WP2's order, revPBE0 with
`LCALCEPS = .TRUE.`, `vasp_std` with a Γ-centred 1×1×1 mesh, the time and memory that read gives (at most 300 GB,
at most 1.3× its measured time), 1 at a time *(up to 4 once the cells are done: §1, 8 Dec)*. If the read says LCALCEPS does not work, skip WP5 and report.

### WP6 — the cells' dipoles (decided on cell 0)

The arms trained with dipoles (MACE-LES with dipoles, PolarMACE) use each training structure's dipole; a cell's is its
Berry-phase polarisation. On cell 0 only, add `LCALCPOL = .TRUE.` to the revPBE0 INCAR. Then:

- it runs in `vasp_gam` and adds at most 15 % to the time: add it to every cell (WP2's script), record the dipole;
- it fails in `vasp_gam` or costs more: label the cells without it, write that into STATUS.md, and ask Vadic whether
  to pay `vasp_std` (about 2×) for dipoles. Do not switch to `vasp_std` yourself.

### WP7 — the assembled training files

- **Clusters:** `data/e4/a1_clusters.npz` and `a1_probes.npz` from `assemble --tag a1` (job 18's and job 19's formats),
  with the D3 energies and gradients of WP3 as extra arrays (`d3zero_energy`, `d3bj_energy`, and gradients), the
  revPBE0 energy without D3 in the usual field.
- **Cells:** `results/e4_a1/a1_cells_n64.npz` in E4's frame format (`scripts/e4_data.py`'s docstring): positions (F,
  192, 3) Å, cell, energy (hartree, interaction, revPBE0 without D3), forces (hartree/bohr), source and time from the
  E4 frame, plus `d3zero_*`, `d3bj_*`, `dipole` (if WP6), and a meta json with every setting and the commit. Not the
  MB-pol site model's keys.
- A test that the files load (`sseft.water.e4_structures` for the cells) and that the arrays agree with the per-item
  files.

## 5. Test structures: never label in A1

Job 18's test clusters (`test_positions` in `data/e4/job18_clusters.npz`, all sizes); job 17's pairs
(`job17_mbpol.npz`); the far probes' test split and the trimers; `data/e4/test_n64.npz` and every cell of 128 or more
molecules; slabs and cells under a field (they are transfer tests); any ion or charged-slab structure (not yet
designed). `e4_job19.py label --set test_*` must not be run.

## 6. Monitoring, status and reporting

- **The arrays run without you.** Slurm throttles them (`%4`); your checks only read, resubmit and push. If this
  session can wake itself (a loop, a scheduled check), look every 1–2 hours; otherwise at every start.
- **At every check:** `squeue -u $USER`, `sacct -X -S today --format=JobID,JobName%30,State,Elapsed,MaxRSS,ExitCode`;
  parse finished items; update `results/e4_a1/STATUS.md`; commit and push.
- **STATUS.md** (newest first): per WP done / running / failed / left; hours used against the caps; the last checks'
  results; anything stopped and why; what you will do next; what you need from Vadic.

## 7. Stop and report (write STATUS.md, push, then wait)

- an item fails twice, or SCF reaches NELM;
- any §4 check fails, or a number is far from A0's (energy per molecule, times, memory 1.5× off);
- 80 % of a cap is reached;
- a git conflict, a rejected push, or a file you would overwrite;
- anything this file does not cover.

Never work around a stop by changing a setting, a structure list or a cap.

## 8. Who does what meanwhile

- **The planning session:** v0.0.52 (the periodic near-response term, slabs with the dipole correction and the field,
  then ion pins and the charged slab) as patches; the read of A0 stage b; the D3 damping proposal; A2's registration.
- **Vadic:** applies the planning session's patches; confirms the Phase C target with his supervisor (it decides the
  ion and charged-slab tests); decides the number of training cells beyond 210.

## 9. Log (newest first; the Niflheim session appends one line per check)

- 10 Dec 2026 19:05: A1 done: WP5 20 of 20 (eps_inf mean 1.7168, 1.7136-1.7193; ground states vs WP2 <= 1.4e-6 eV; 10.0-13.9 h); 11-15 parsed 14:01-15:02 (no checks 09:20-18:50, session stopped); held 11429915_16-19 cancelled (Vadic); queue empty; slab_f1 converged step 77; VASP 677.3 h, PySCF 33.1 h.
- 10 Dec 2026 08:20: WP5 15 of 20 (10 1.7176, 13.7 h); 11-15 response steps 6-11, on course for 13:40-14:30; slab_f1 step 74, 2.0e-6; VASP 646.4 h.
- 10 Dec 2026 07:20: WP5 14 of 20 (8 1.7182, 9 1.7172); 10 ~07:40; 11-15 ground state done in 39-43 steps, response steps match cell 4's (6.66 h), end 13:40-14:30 (15 margin 2.6 h); A1 ~14:30; slab_f1 step 69, 5.2e-6; VASP 641.2 h.
- 10 Dec 2026 06:20: WP5 12 of 20 (0's rerun 1.7148 13.75 h, 6 1.7193, 7 1.7177; ground states vs WP2 <= 8e-7 eV); 9 ~06:40, 8 and 10 ~07:15; 11-15 1-6 steps from the ground state's EDIFF, end 14:15-15:40; slab_f1 step 64, 1.0e-5; VASP 634.0 h.
- 10 Dec 2026 05:20: 6 and 7 past their last step, 0 at 37/38 (ends ~05:50); 8-10 ~06:30-07:00; 11-15 ground state 29-31, EDIFF in 9-13 steps, then 38 response steps at ~1.3x -> end 14:15-15:40 (cell 15 margin 1.4 h); VASP 625.3 h.
- 10 Dec 2026 04:20: no change (9 of 20, 11 running, none failed); 6/7/0 ~05:15-05:35, 8-10 ~06:15-06:50, 11-15 ~13:40-15:35; slab_f1 step 55, 2.6e-5, EDIFF ~12:00; cancel of held 16-19 awaits Vadic.
- 10 Dec 2026 03:20: WP5 9 of 20 (4, 5, 16-19 parsed, eps 1.7150-1.7177; node job 16-19 completed 10.0-10.8 h); 11 running, none failed; eps json's energy_minus_cell is the last field step's energy (ground state matches WP2 to 1.4e-6 eV); held 11429915_16-19 redundant, cancel asked; VASP 603.4 h.
- 10 Dec 2026 02:20: none ended yet; 4 and 17 at all 38 response steps, 16/19 3 left, 18 6 left, 5 4 left (all ~03:00); cell 0 ~05:10 (2.7 h margin); 11-15 ~14:00-15:20; VASP 591.1 h; slab_f1 step 46, 5.7e-5, EDIFF ~13:00.
- 10 Dec 2026 01:20: cells 11-15 started 01:01-01:06 (cap lifted); all 17 left running, none waiting; 3 of 20 parsed; cell 4 step 75/82, cell 16 69/80; WP5 end ~13:00-15:00; VASP 578.0 h.
- 10 Dec 2026 00:55: Vadic: fit in all that fits; scout restarted with cap 17 (pid 1500912), throttle 7 -> 12, cells 11-15 now on Resources; devel (4 h limit) and a second node job (start 11 Dec) not usable for a 10-14 h cell.
- 10 Dec 2026 00:15: no change since 22:55 (3 of 20, 12 running, 11-15 on the cap); hourly loop started (cron :07); STATUS updated; VASP 568.2 h (~690 projected).
- 9 Dec 2026 22:55: WP5 3 of 20; 12 running (cap full; 11-15 wait on the cap); each run = ground state 37-48 steps + ~38 response steps; projected ends Thu 02:30 (node 16-19, cell 4) to 07:10 (cells 8, 10), cell 0 ~05:40 at 81 steps (2.2 h margin), all >= 2 h inside 16 h; 11-15 then ~03:00 to ~16:30; slab_f1 step 30 (1.8e-4 eV, ratio 0.94 and falling).
- 9 Dec 2026 17:40: WP5 3 of 20 parsed (eps_inf 1.7136-1.7173, 10.5-11.0 h); 11 running (0, 4-9 at 12 ranks, projected 11.8-14.5 h, slower than cells 1-3 by x1.1-1.3; node test 16-19 at x0.95, ~10.3 h for all four); 10-15 waiting on resources; scout alive; VASP 515.6 h.
- 9 Dec 2026 16:35: WP7 done: `e4_a1.py assemble` (fb7dc62) on the login node (Vadic; the 6348 that wrote the pins-only record; on x007's E5-2650 v4 the fit moved by 1e-16 in the dipole and stopped, 11439402): pins.json complete and identical (q_H 0.5532, γ 0.4072), a1_clusters 2020 + a1_probes 384 with D3 (~/EC/data/e4), a1_cells_n64.npz 210 cells (-5.890 kcal/mol per molecule without D3; dipoles worst 0.078 L), verify and tests pass; WP5 8 running.
- 9 Dec 2026 15:45: Vadic: WP5 up to 12 at once, node lane (test 11438900_16, cells 16-19 held in 11429915), scout a1_scout_eps.sh (setsid, pid 477288 on surt) keeps the throttle (now 7) and may move A0's slab; cell 0's rerun's dependency cleared; flex read pushed in ~/EC (70e3f5d).
- 9 Dec 2026 14:40: session restarted (tmux killed after 09:00; its background watcher and scout died); WP5 cell 0 TIMEOUT at 12.7 h in z's response, rerun once with 16 h (Vadic) as 11438293_0 after 11429915_1, throttle 4 -> 3; 188 held cell tasks cancelled (Vadic); A0's slab_f1 killed at step 60 without WAVECAR, rerun 11438296 with the STOPCAR in the job (Vadic); VASP 496.4 h.
- 9 Dec 2026 09:00: correction: WP2's D3 means left in the monomer's own D3; now zero -0.001, BJ +0.507 kcal/mol per molecule vs MB-pol (z and flags unchanged); check_cells fixed, test added.
- 9 Dec 2026 08:35: WP2 done, all 210 cells pass (cells 122-133 last); WP5 cells 0-3 running; VASP 472.2 h; slab_f1 step 34; WP7 next.
- 9 Dec 2026 07:35: cells 206-209 pass, 198 pass; last 12 in 3 node jobs; WP5 cells 0-3 running, cell 0 ~12.4 h of its 12.7 h; VASP 464.4 h; slab_f1 step 29.
- 9 Dec 2026 06:35: 36 more cells, 194 pass; the last 16 running, none waiting; WP5 throttle 1 -> 4, cell 0 in its response steps (~12.2 h projected); VASP 443.7 h; slab_f1 step 25.
- 9 Dec 2026 05:35: cells 59, 64, 202-205 pass, 158 pass; 40 running, 12 not started; WP5 cell 0 step 36, ~12.0 h projected; VASP 405.0 h; slab_f1 step 20, dE falling ~linearly (converges ~11:00 if it holds).
- 9 Dec 2026 04:35: 38 more cells, 152 pass; 38 running, 20 not started; WP5 cell 0 step 29 (may exceed 12.7 h), pending eps tasks' limit raised to 16 h; VASP 357.8 h (~690 h projected); slab_f1 step 16, slower.
- 9 Dec 2026 03:35: cells 35, 36, 38, 44, 67-69, 79, 199 pass, 114 pass; 44 running (10 node jobs, crack 202-205); WP5 cell 0 step 23 (11.3 h projected); VASP 306.1 h (~700 h projected); slab_f1 slow (step 12, 4.3e-4).
- 9 Dec 2026 02:35: 32 more cells, 105 pass (cell 37 at 50.4 passes by rule b); 11427748 done, node throttles 11428101 5 + 11429771 5; WP5 cell 0 running; VASP 254.6 h; slab_f1 step 7.
- 9 Dec 2026 01:35: cells 150, 151, 153, 155-157 pass, 73 pass; 10 node jobs + first array 67-69 + crack 198-201 running (39 cells); WP5 cell 0 running; VASP 212.9 h (projected ~710 h); A0 slab_f0 converged, slab_f1 running.
- 9 Dec 2026 00:35: no new cell (67 pass); 24 cells running (5 node jobs, crack 198-201); WP5 cell 0 running; VASP 163.5 h.
- 9 Dec 2026 00:20: Vadic: WP5 now on A0's eps run (gate lifted): eps-inputs/eps-parse + run_e4_a1_eps.sh (A0's cell_eps INCAR, vasp_std, 12 ranks, 90G, 12:44), tests 11 passed; array 11429915 (0-19%1) pending; A0's slab_f1 INCAR LWAVE on (Vadic), STOPCAR watcher for 13:10.
- 8 Dec 2026 23:55: Vadic: node cap 10; first array's 35-66 and crack array's 182-197 held, node array 11429771 (35-63:4, 182-194:4) submitted; 11428101's dependency lifted; throttles 11427748 4, 11428101 3, 11429771 3; node jobs 150 (d004) and 154 (d056) running.
- 8 Dec 2026 23:50: Vadic: keep cell 174, release the holds, option (b) for cells above 50 kcal/mol/A (MB-pol's largest force on the same atom and the checks against MB-pol pass); 83 tasks released; check-cells updated, tests 10 passed; cell 180 done, 67 cells pass (174 by the new rule).
- 8 Dec 2026 23:45: cells 34, 146-148, 178, 179, 181 pass, 66 parsed; 174's flag still waits (83 held), only 180 runs; xeon24el9_512 filling with higher-priority jobs; A0's slab_f0 at step 16, 800 s a step (shared node), slab_f1 may time out; VASP 151.3 h.
- 8 Dec 2026 22:35: WP1 done: train 2020 of 2020 (11423005, 23.6 h), check-labels train passes (cluster6 off by 0.0031), committed; cells 31-33, 142-145, 149 pass, 59 parsed; cell 174's flag still waits (83 held); VASP 145.7 h, PySCF 33.1 h.
- 8 Dec 2026 21:40: FLAG: cell 174's largest |F| 50.3 kcal/mol/A (limit 50; MB-pol 44.0 on the same atom, the largest of 51 frames; relative z <= 0.57); 83 pending cell tasks held (logs/held_for_cell174_flag.txt), Vadic asked; 51 cells parsed; train 1960 of 2020; VASP 130.5 h, PySCF 32.4 h.
- 8 Dec 2026 20:35: cells 28, 29, 135-137 pass, 41 pass; train 1920 of 2020; VASP 113.2 h, PySCF 31.4 h; no stage b read; A0's slab revPBE converged in 35 steps, revPBE0 running.
- 8 Dec 2026 19:35: cells 26, 27, 172, 173 pass, 36 pass; both node jobs run (16 cells at once); 70-133 held in 11419757 and sent as node array 11428101 (70-130:4%2, afterany 11427748); train 1880 of 2020; VASP 95.8 h, PySCF 30.4 h; no stage b read.
- 8 Dec 2026 18:50: test node job done (1.86 h, 4 cells, 2.17 equivalent h a cell, peak 260 GiB of 300G), cells 166-171 pass, 32 pass; node array 11427748 started (134-137); train 1840 of 2020; VASP 84.5 h, PySCF 29.7 h; A0's eps half finished 00:48 (1.717, 9.8 h, 68 GiB), WP5 still waits for the read (Vadic asked).
- 8 Dec 2026 17:50: Vadic: A0's slab again with a revPBE start: ~/EC run_e4_a0_slab2.sh (slab_f0_gga -> slab_f0 -> slab_f1, seeded WAVECARs kept), 11427772 (xeon24el9_512, 12 ranks, 150G, 20 h, est. start 9 Dec 06:00); timed-out outputs in slab_f0/timeout_11419080/.
- 8 Dec 2026 17:30: test node job on d006 runs as designed (pinned 4 x 14; revPBE0 268 s a step vs E5's 342; ~2.2 equivalent h a cell); 134-165 held, node array 11427748 (134-165:4%2, afterok the test) queued; cells 22, 24, 25 done, 26 pass; train 1800 of 2020; VASP 68.8 h, PySCF 28.4 h.
- 8 Dec 2026 16:50: Vadic: node jobs (4 cells a whole node), test first, then at most 2; run_e4_a1_cells_node.sh, time class with ranks, tests 10 passed; first array's 166-169 held, test node job 11427460 (cells 166-169, xeon56el9) pending; cell 23 done (1.98 h), 23 cells pass.
- 8 Dec 2026 16:30: crack array 11427119 runs cells 170-173 (xeon24el9) within 13 min; 8 A1 cells running; guard held 11419757_170; train 1760 of 2020; VASP 57.8 h, PySCF 27.4 h.
- 8 Dec 2026 16:15: Vadic: cracks beyond the cap and on other node types; time band per CPU model (code, tests 10 passed); first array's 170-209 held, crack array 11427119 (170-209%4, xeon24el9, 3:15 h) pending; xeon40el9/xeon56el9 take whole nodes only (asked); scout log-only.
- 8 Dec 2026 15:30: no change; cells 22-25 running, scout finds no openings; train 1720 of 2020; VASP 53.1 h, PySCF 26.4 h.
- 8 Dec 2026 15:10: crack scout started (logs/a1_scout.log, every 5 min); queued jobs cannot change partition (site policy), so the array stays on xeon24el9_512; the cells script now asks for xeon24el9_512,xeon24el9; cells 22-25 running.
- 8 Dec 2026 15:00: Vadic's decision: WP5 may use all four VASP slots once the cells are done (1 at a time while any cell runs or waits; gate unchanged); recorded in section 1, WP5 and STATUS.
- 8 Dec 2026 14:30 (check): released cells pending (all 16 xeon24el9_512 nodes allocated); 22 cells pass with D3; train 1680 of 2020; VASP 50.6 h, PySCF 25.4 h.
- 8 Dec 2026 14:30: Vadic's decisions of 8 Dec: cell 2 kept, hold released (tasks 22-209); WP2's checks against MB-pol now with two-body D3, flag under zero or BJ (no-D3 for information); recorded in section 1 and STATUS; 22 cells pass; tests 10 passed; train 1640 of 2020.
- 8 Dec 2026 13:30: no change; hold stands; train 1600 of 2020; VASP 50.6 h, PySCF 24.4 h.
- 8 Dec 2026 12:30: no change; hold stands; train 1560 of 2020; VASP 50.6 h, PySCF 23.4 h.
- 8 Dec 2026 11:30: no change; hold stands; train 1520 of 2020; VASP 50.6 h, PySCF 22.4 h.
- 8 Dec 2026 10:30: no change; hold stands; train 1440 of 2020; VASP 50.6 h, PySCF 21.4 h.
- 8 Dec 2026 09:30: WP3 done: D3 cells 11423276 completed in 6 h 44 min, cells.npz verified and committed; cell 2 with D3 z 0.9-2.4; hold stands; train 1360 of 2020; VASP 50.6 h, PySCF 20.4 h.
- 8 Dec 2026 08:30: no change; hold stands; train 1320 of 2020; VASP 50.6 h, PySCF 19.4 h.
- 8 Dec 2026 07:30: no change; hold stands; train 1240 of 2020, projected ~25 h (PySCF ~35 h of 60); VASP 50.6 h, PySCF 18.4 h.
- 8 Dec 2026 06:30: cell 21 done, 22 cells pass; hold stands, VASP idle; train 1200 of 2020; VASP 50.6 h, PySCF 17.4 h.
- 8 Dec 2026 05:30: cells 18-20 done; 21 cells pass as written (cell 2 back to z 4.15); hold kept for Vadic's answer; train 1080 of 2020; VASP 50.4 h, PySCF 16.4 h.
- 8 Dec 2026 04:30: hold stands, no answer yet; no new cell; A0's b_slab 11419080 TIMEOUT at 14 h in slab_f0 (97 SCF steps, ~10 to go), not resubmitted, reported; train 1000 of 2020; VASP 49.0 h, PySCF 15.4 h.
- 8 Dec 2026 03:30: FLAG: cell 2's revPBE0 - MB-pol at 5.2 robust SD (18 cells); pending tasks 22-209 held, 18-21 run on; diagnosis: dispersion (with two-body D3, z 0.9 zero / 2.4 BJ); asked Vadic; train 880 of 2020; VASP 45.0 h, PySCF 14.4 h.
- 8 Dec 2026 02:30: cells 14-15 done, 0-15 pass (cell 2's energy z 4.04, rising as the SD narrows); D3 cells 11422307 TIMEOUT at 6 h, rerun 11423276 (12 h) running; train 800 of 2020; VASP 41.0 h, PySCF 13.4 h.
- 8 Dec 2026 01:30: cell 13 done, 0-13 pass; D3 cells likely past 6 h (slower nodes): cells-only rerun 11423276 queued afternotok, 12 h; force check now uses an atom's |F|; train 640 of 2020; VASP 37.0 h, PySCF 12.4 h.
- 8 Dec 2026 00:30: cells 10-12 done, 0-12 pass; train 480 of 2020, projected ~28.5 h (24 h limit): continuation 11423222 queued afternotok; PySCF projected ~38 h of 60; VASP 33.0 h, PySCF 11.4 h.
- 7 Dec 2026 23:30: cell 9 done, cells 0-9 pass (largest |z| 3.1); train 280 of 2020; VASP 29.0 h, PySCF 10.4 h.
- 7 Dec 2026 22:30: calibration done and passed (1.8 h); train submitted (11423005); cells 0-8 pass; VASP 25.0 h, PySCF 9.5 h.
- 7 Dec 2026 21:30: no change to act on: calibration 40 of 60; cells 6-9 running; D3 cells running; VASP 21.0 h, PySCF 8.6 h.
- 7 Dec 2026 20:45: match done and passed (7.7 h); calibration submitted (11422306); WP3 D3 running (11422307, 6 h: a cell takes 73 s); WP4 done, q_H 0.5532 e, pass; cells 0-5 pass; VASP 17.1 h, PySCF 7.7 h.
- 7 Dec 2026 19:30: cell 3 done (2.47 h), WP2 check pass at 3 cells but z 4.6 / 4.1 (MAD of 3 values); asked Vadic to start the robust flags at 10 cells; match 360 of 446; VASP 13.3 h, PySCF 6.8 h.
- 7 Dec 2026 18:30: cell 1 done (2.17 h), WP2 check on cells 0-1 pass; cells 2-5 running; match 320 of 446; VASP 9.3 h, PySCF 5.8 h.
- 7 Dec 2026 17:30: no change to act on: cells 1-4 running; match 280 of 446; VASP 5.3 h, PySCF 4.8 h.
- 7 Dec 2026 16:30: no change to act on: cell 1 running, 2-209 pending; match 240 of 446; VASP 3.0 h, PySCF 3.8 h.
- 7 Dec 2026 15:30: cell 0 done (2.47 h, peak 58.8 GB), WP2 check pass; WP6: LCALCPOL kept (adds 0.76 %); cells 1-209 submitted (11419757, %4, 80 GB); match 200 of 446.
- 7 Dec 2026 14:30: no change to act on: cell 0's revPBE0 at step 13, match 120 of 446, VASP 1.8 h, PySCF 1.8 h.
- 7 Dec 2026 13:35: cell 0's revPBE done (23 steps, 1741 s), revPBE0 running; match 80 of 446, none failed; VASP 0.9 h, PySCF 0.9 h; no stage b read yet (WP5 waits). Slurm's mem-per-CPU trap noted for WP5 (STATUS).
- 7 Dec 2026 13:00: both jobs running on x174 since 12:40 (match's monomer: dipole 0.38426 e A, alpha 1.4301 A^3); Vadic's decisions of 7 Dec in (D3 C6/C8 per pair from the far pair, with s6/s8 per damping; --pins_only, identical fit or stop; WP2's check against MB-pol, 5 robust SD over all cells).
- 7 Dec 2026 12:45: WP3's code and env d3 ready (no get_properties in simple-dftd3 1.7: the monomer's C6/C8 read from pairwise energies, to confirm); WP4 via assemble --pins_only; both jobs pending.
- 7 Dec 2026 12:30: code 96c4ae7 (tests pass); WP2 cell 0 with LCALCPOL (11418277_0) and WP1 match (11418278) submitted, both pending; d3 env being created.
- 7 Dec 2026: runbook written; nothing submitted.
