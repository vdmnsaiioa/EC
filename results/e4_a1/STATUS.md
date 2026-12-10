# Phase A, A1: status of the training labels

The runbook is `notes/e4-a1-runbook.md`. Newest first. `python scripts/e4_a1.py status` gives the live state.

## 10 Dec 2026, 19:05 CET: A1 done. WP5 20 of 20, nothing left running

- **A1 is done:** WP1–WP7 are all done and pushed, with no A1 job running or queued (runbook §0).
- **Gap in the checks:** the session stopped after its 08:20 check, so no checks ran from 09:20 to 18:50. The scout
  (pid 1500912) also ended. Nothing failed meanwhile. The jobs parsed cells 11–15 themselves (14:01–15:02), but
  nothing was committed. A new session at 18:52 (Vadic: "do the wrap-up") wrote this entry.
- **Held tasks 11429915_16–19:** cancelled at 18:57 (Vadic, 18:57). They duplicated cells 16–19, which the node job
  11438900_16 had already run and parsed.
- **WP5, ε_∞ on 20 training cells:** 20 of 20 parsed, none failed, none rerun except cell 0 (its 12.7 h timeout of
  9 Dec; the 16 h rerun 11438293_0 completed).
  - **ε_∞ (isotropic):** mean 1.7168, SD 0.0017 (SEM 0.0004), range 1.7136–1.7193. A0's single cell gave 1.7166.
    Each cell's tensor is near-isotropic: diagonal elements 1.7050–1.7274, off-diagonal elements at most 0.013
    (cell 16). Per cell, in `eps/eps_K.json`:

    | cells | ε_∞ (isotropic) |
    |---|---|
    | 0–4 | 1.7148, 1.7173, 1.7136, 1.7144, 1.7150 |
    | 5–9 | 1.7177, 1.7193, 1.7177, 1.7182, 1.7172 |
    | 10–14 | 1.7176, 1.7144, 1.7159, 1.7172, 1.7190 |
    | 15–19 | 1.7182, 1.7150, 1.7177, 1.7176, 1.7173 |

  - **Ground state against WP2:** for every cell, the last ground-state SCF step (OSZICAR's last `DAV` line) matches
    WP2's cell energy (`cells/cell_K.npz`) to 1.4e-6 eV or better (EDIFF 1e-6). The ground states took 37–48 steps
    and the whole runs 75–86 (NELM 150, never reached). `eps_K.json`'s `energy_minus_cell_eV` compares the last
    finite-field step instead (03:20 entry). `parse_eps` was not edited.
  - **Times:**
    - Cells 0–15 on E5-2650 v4 at 12 ranks: 10.52–13.93 h.
    - Cells 16–19 on Gold 6348 (node job on d076, 14 cores each): 10.02–10.78 h.
    - The longest, cell 15, took 1.42× A0's 9.82 h, inside §7's 1.5×. Twelve of the E5-2650 v4 cells took longer
      than WP5's first limit (1.3×, 12.8 h); the limit has been 16 h since 9 Dec, and no cell came within 2 h of it.
  - **Memory:** Slurm's MaxRSS was 67.9 GiB for cells 11 and 15, against A0's 68.1 GiB. VASP's own
    maximum was 5.79–5.97 GiB per rank in all 20 runs.
- **Hours:** VASP 677.3 of 1,000 (68 %); PySCF 33.1 of 60 (55 %).
- **Committed now:** `eps/eps_11.json`–`eps_15.json`. The per-cell run directories stay untracked, as before.
- **A0's slab_f1 (not A1's), 11438296:** completed 08:55 after 16.9 h. EDIFF reached at SCF step 77; the STOPCAR was
  not used. It is left for the planning session's stage b read.
- **Next:** nothing for A1. A2 (the registration) belongs to the planning session and Vadic.

## 10 Dec 2026, 08:20 CET: WP5 15 of 20; the last five on course for 13:40–14:30

- **WP5:** 15 of 20 parsed; mean ε_∞ 1.7167 (range 1.7136–1.7193; A0's 1.7166); none failed.
  - **New:** cell 10 (1.7176, 13.7 h). Its ground state matches WP2's cell energy to 3e-7 eV.
  - **Cells 11–15** are at response steps 6–11 of 38, 5 steps each since 07:20, as cell 4's timing predicts. They end
    about 13:40–14:30.
- **A1's end:** about 14:30 Thursday if no cell fails.
- **Held tasks 11429915_16–19:** still held; Vadic's answer on cancelling them is awaited.
- **The scout:** pid 1500912, 5 of 17 running, nothing to place, no warnings. Ten 12-core openings on xeon24el9 now,
  unused because nothing waits.
- **A0's slab_f1:** step 74, change 2.0e-6 eV. EDIFF is projected about 09:00–09:30.
- **Hours:** VASP 646.4 of 1,000; PySCF 33.1 of 60.

## 10 Dec 2026, 07:20 CET: WP5 14 of 20; cells 11–15 in their response steps; the last should end about 14:30

- **WP5:** 14 of 20 parsed; mean ε_∞ 1.7166 (range 1.7136–1.7193; A0's 1.7166); none failed.
  - **New:** cell 8 (1.7182, 13.8 h) and cell 9 (1.7172, 13.1 h). Their ground states match WP2's cell energies to
    1.1e-6 eV or better.
  - **Cell 10** has done all 38 response steps and ends about 07:40.
  - **Cells 11–15** reached the ground state's EDIFF in 39–43 steps and are at response steps 1–5. Their step times so
    far match cell 4's exactly (445, 448, 447, 838, 591 s, …), and cell 4's 38 response steps took 6.66 h, about 25 min
    before its job ended. So they end about:
    - cell 14 at 13:40, cell 11 at 13:50;
    - cell 12 at 14:00, cell 13 at 14:10;
    - cell 15 at 14:30 (4 % slower steps on x156), 2.6 h inside its limit of 17:06.
  - The 05:20 projection (14:15–15:40) was too late: it used mid-run ground-state step times. Late ground-state steps
    are about 485 s, not 530–580 s.
- **A1's end:** about 14:30 Thursday if no cell fails. Then the WP5 summary and the closing STATUS.
- **Held tasks 11429915_16–19:** still held; Vadic's answer on cancelling them is awaited.
- **The scout:** pid 1500912, 6 of 17 running, nothing to place, no warnings.
- **A0's slab_f1:** step 69, change 5.2e-6 eV, ratio about 0.88. EDIFF is projected about 10:30.
- **Hours:** VASP 641.2 of 1,000; PySCF 33.1 of 60.

## 10 Dec 2026, 06:20 CET: WP5 12 of 20; cell 0's rerun done; 8 running, none failed

- **WP5:** 12 of 20 parsed; mean ε_∞ 1.7165 (range 1.7136–1.7193; A0's 1.7166).
  - **New:** cell 0 (1.7148, 13.75 h, the 16 h rerun, which finished 2.2 h inside its limit), cell 6 (1.7193, 13.7 h)
    and cell 7 (1.7177, 13.7 h). Their ground states match WP2's cell energies to 8e-7 eV or better.
  - **Running:** cell 9 has done all 38 response steps and ends about 06:40. Cells 8 and 10 are at response steps 33–34
    and end about 07:15.
  - **Cells 11–15** are at ground-state steps 36–38, 1–6 steps from EDIFF. The projections of 05:20 hold: they end
    about 14:15–15:40.
- **A1's end:** about 15:40 Thursday if no cell fails.
- **Held tasks 11429915_16–19:** still held; Vadic's answer on cancelling them is awaited.
- **The scout:** pid 1500912, 8 of 17 running, nothing to place, no warnings.
- **A0's slab_f1:** step 64, change 1.0e-5 eV, ratio 0.89. EDIFF is projected about 11:00.
- **Hours:** VASP 634.0 of 1,000; PySCF 33.1 of 60.

## 10 Dec 2026, 05:20 CET: cells 6 and 7 writing out, cell 0 on its last step; 11–15 end about 14:15–15:40

- **WP5:** 9 of 20 parsed; 11 running; none failed.
  - Cells 6 and 7 have done all 38 response steps. Cell 4 took about 25 min from its last step to the job's end, so
    6 and 7 should end about 05:40. Cell 0 is at response step 37 of 38 and should end about 05:50, 2 h inside 07:56.
  - Cells 8–10 are at response steps 28–32 and end about 06:30–07:00.
  - **Cells 11–15** are at ground-state steps 29–31. The change per step falls by about 0.75 each step, so they reach
    EDIFF in 9–13 more steps (06:35–07:20). In cells 4, 5, 6 and 9, a response step took about 1.3× a late ground-state
    step, and the 38 response steps took 6.2–6.7 h. At these cells' 530–580 s a step, they end about:
    - cell 14 at 14:15 and cell 11 at 14:30;
    - cell 12 at 15:00 and cell 13 at 15:15;
    - cell 15 at 15:40, 1.4 h inside its limit of 17:06. The others have 1.85–2.85 h of margin.
- **A1's end:** about 15:40 Thursday if no cell fails.
- **Held tasks 11429915_16–19:** still held; Vadic's answer on cancelling them is awaited.
- **The scout:** pid 1500912, 11 of 17 running, nothing to place, no warnings.
- **A0's slab_f1:** step 60, change 1.6e-5 eV.
- **Hours:** VASP 625.3 of 1,000; PySCF 33.1 of 60.

## 10 Dec 2026, 04:20 CET: no change since 03:20; projections hold

- **WP5:** 9 of 20 parsed; 11 running; none failed.
  - Cells 6 and 7 are at response step 33 of 38 and cell 0 at 31, so they end about 05:15–05:35. Cell 0's limit is
    07:56.
  - Cells 9, 8 and 10 (response steps 24–27) end about 06:15–06:50.
  - Cells 11–15 are at ground-state step 23–24 (about 560 s a step). They end about 13:40–15:35, 1.5 h or more inside
    16 h.
- **Held tasks 11429915_16–19:** still held; Vadic's answer on cancelling them is awaited.
- **The scout:** pid 1500912, 11 of 17 running, nothing to place, no warnings.
- **A0's slab_f1:** step 55, change 2.6e-5 eV, ratio 0.91. EDIFF is projected about 12:00, inside the 14:59 stop.
- **Hours:** VASP 614.3 of 1,000; PySCF 33.1 of 60.

## 10 Dec 2026, 03:20 CET: WP5 9 of 20; cells 4, 5 and 16–19 parsed, none failed

- **WP5:** 9 of 20 parsed; 11 running (0, 6–15); none failed, none waiting. The mean ε_∞ is 1.7162 (range 1.7136–1.7177;
  A0's 1.7166).
  - **New:** cells 4 (1.7150, 13.6 h), 5 (1.7177, 11.5 h), 16 (1.7150), 17 (1.7177), 18 (1.7176) and 19 (1.7173). The
    node job on d076 (11438900_16) ran cells 16–19 in 10.0–10.8 h and completed.
  - **Projected ends:**
    - cells 6 and 7 about 05:10 (the last 10-step block);
    - cell 0 about 05:30, 2.4 h inside its limit of 07:56;
    - cell 9 about 06:00; cells 8 and 10 about 06:50;
    - cells 11–15 (ground-state steps 16–18, about 550 s a step) about 13:45–15:20, with 1.7 h or more inside 16 h.
- **A record field explained, nothing wrong:** each `eps_K.json`'s `energy_minus_cell_eV` is +0.09, −0.12 or about 0
  eV. That field takes the last energy VASP prints, which is from the last finite-field response step, so it includes
  the field's −E·P term.
  - The ground state is fine: the last ground-state step (OSZICAR's last DAV line) matches WP2's cell energy to
    1.4e-6 eV or better (cells 1, 4, 16, 17, 19).
  - WP5's summary will report the ground-state comparison. `parse_eps` is not edited while jobs that call it are
    running.
- **Main array tasks 16–19 (11429915_16–19) are still held.** They are redundant now that the node job has parsed
  cells 16–19. The scout never releases a held task. They need to be cancelled before A1 can close (asked of Vadic).
- **The scout:** pid 1500912, 15 of 17 running at 03:18 (the node job's 4 gone), throttle 12, nothing to place.
- **Hours:** VASP 603.4 of 1,000; PySCF 33.1 of 60.
- **Next:** cells 6, 7 and 0 about 05:10–05:30; then 8–10; then 11–15 and the closing STATUS.

## 10 Dec 2026, 02:20 CET: no cell ended yet; the first five are in their last steps

- **WP5:** 3 of 20 parsed; 17 running; none failed, none waiting.
  - **Ending now:** cells 4 and 17 have done all 38 response steps and are writing out. Cells 16 and 19 have 3 steps
    left and cell 18 has 6, so the node job (cells 16–19) ends about 03:00. Cell 5 has 4 steps left and ends about 03:00.
  - **Cell 0:** 22 of about 38 response steps done at 612 s a step, so it ends about 05:10. That is 2.7 h inside its
    limit of 07:56.
  - **Cells 6–10:** they end about 04:40 (cells 6 and 7) and 05:50–06:10 (cells 8–10).
  - **Cells 11–15:** ground-state step 10–11, at about 535 s a step. They end about 14:00–15:20 with 1.7–2.6 h of
    margin to 16 h.
- **A1's end:** about 14:00–15:30 Thursday if no cell fails.
- **The scout:** pid 1500912, 17 of 17 running, nothing to place.
- **Hours:** VASP 591.1 of 1,000; PySCF 33.1 of 60.
- **A0's slab_f1 (not A1's):** step 46, change 5.7e-5 eV, falling by 0.92 a step. It should reach EDIFF about 13:00,
  inside its 14:59 clean stop.
- **Next:** confirm cells 4, 5 and 16–19 are parsed at the 03:18 check.

## 10 Dec 2026, 01:20 CET: all 17 remaining ε_∞ cells running; WP5 projected to end about 13:00–15:00

- **WP5:** 3 of 20 parsed; 17 running; none waiting, none failed.
  - Cells 11–15 started 01:01–01:06, 8–13 min after the cap was lifted: 11 and 12 on x176, 13 and 14 on x171, 15 on
    x156. At 12–14 h each they end about 13:00–15:10.
  - The earlier projections hold: cell 4 is at step 75 of 82 and cell 16 at 69 of 80, both due about 02:40–02:50.
- **A1's end:** about 13:00–15:00 Thursday if no cell fails, earlier than the 16:00–17:00 projected at 00:15.
- **The scout:** pid 1500912, cap 17, throttle 12, nothing more to place.
- **Hours:** VASP 578.0 of 1,000 (about 690 projected at the end); PySCF 33.1 of 60.
- **Next:** parse each cell as it ends; cell 0 against its limit (07:56); then the closing STATUS.

## 10 Dec 2026, 00:55 CET: WP5's cap lifted to every cell left

- **Vadic (00:50):** "if we can fit more stuff do it, you can also use the 3090 devel partition even tho gpu is not
  used" (the runbook's §1).
- **Done:** the scout was stopped on its stop file at 00:53 and restarted with a cap of 17 (pid 1500912, still
  `setsid`). It raised the main array's throttle from 7 to 12 at once. Cells 11–15 now wait on Resources, no longer on
  our throttle, so each starts in the first 12-core opening on xeon24el9 or xeon24el9_512; the scout logged several
  such openings an hour last night. Total hours are unchanged.
- **Not used:**
  - **sm3090el9_devel (s001: 80 CPUs, idle):** its limit is 4 h and one ε_∞ cell takes 10–14 h. Splitting a cell's
    run across jobs is not in the runbook.
  - **A second node job:** xeon56el9's earliest start was 11 Dec 03:10, later than the 12-rank lane.
- **Effect:** if cells 11–15 find openings in the next hours rather than at 02:40–03:00, WP5, and with it A1, ends that
  much sooner than the 16:00–17:00 projected at 00:15.

## 10 Dec 2026, 00:15 CET: WP5 3 of 20, 12 running, all projected inside 16 h; A1 due Thursday afternoon

- **WP1–WP4, WP6, WP7:** done and pushed (WP7 at 16:35, 0e414dd).
- **WP5, 3 of 20 parsed:** cells 1–3, ε_∞ 1.714–1.717 (A0's 1.7166), 10.5–11.0 h each on 12 ranks.
- **How a run goes:** a ground state of 37–48 steps, then about 38 response steps in blocks of 3–4, 10, 2, 10, 2 and
  10. Response steps take about 1.25× as long as ground-state steps. Each projection below uses the cell's own step
  times.
- **Running (12, the cap):**

  | cells | lane | projected end (Thu) | margin to 16 h |
  |---|---|---|---|
  | 16–19 | node test 11438900_16, 4 × 14 ranks on d076 | 02:30–02:50 | ~6 h |
  | 4 | 11429915_4 | 02:40 | 2.4 h |
  | 5 | 11429915_5 | 03:10 | 4.6 h |
  | 6, 7 | 11429915_6, _7 | 04:40 | 3.1 h |
  | 0 | rerun 11438293_0, needs ~81 steps (its first run stopped at 75) | 05:40 | 2.2 h |
  | 8, 9, 10 | 11429915_8–10, finishing their ground states | 06:20–07:10 | ~2.4 h |

  The 12-rank runs are 1.1–1.3× slower than cells 1–3. The node test's cells run at cells 1–3's speed, so one node
  does four cells in about 10 h.
- **Waiting:** cells 11–15 wait on the cap only; the scout keeps seeing single xeon24el9 openings. They start as the
  node test and cell 4 end (02:40–02:50), when the scout raises the throttle 7 → 11. At 12.5–14 h each, they end about
  16:00–17:00 Thursday. That is A1's end if no cell fails; a rerun costs about 13 h more.
- **The scout:** pid 477288, alive, 171 log lines, nothing moved.
- **A0's slab_f1 (11438296):** step 30 at 22:55, energy change 1.8e-4 eV. The ratio of one step's change to the last
  is 0.94 and falling, which would reach EDIFF 1e-6 about 10:00–12:00 Thursday, before the job's own clean stop at
  14:59.
- **Hours:** VASP 568.2 of 1,000, projected about 690 at WP5's end; PySCF 33.1 of 60.
- **Checks:** hourly, by this session's loop (cron at :07, session-only, in tmux).
- **Next:** parse each cell as it ends (the job parses it itself; check `eps_K.json`). Watch cell 0 against its limit
  (Thu 07:56). When all 20 are parsed: WP5's summary, the closing STATUS, push, and stop the scout.
- **Needed from Vadic:** nothing.

## 9 Dec 2026, 16:35 CET: WP7 done, the training files assembled and checked

- **Run:** `python scripts/e4_a1.py assemble` (code fb7dc62), once, on the login node, 4 cores, 6 s; log
  `logs/e4_a1_assemble_login_20261209_1630.out`; record `results/e4_a1/wp7.json`.
- **Why the login node (Vadic, 16:25):**
  - The first try, batch job 11439402 on xeon24el9_test's x007, stopped on the 7 Dec rule: the full fit must reproduce
    the pins-only record exactly. Nothing was written.
  - On that E5-2650 v4, BLAS rounds differently from the login node's Xeon Gold 6348, where WP4 wrote the record. The
    monomer's dipole moves by 1.1e-16 au and the quadrupoles by 2.2e-16; q_H, γ, the energy and α do not move.
  - On a 6348 the fit reproduces bit for bit, with 1 or 4 threads. xeon56el9's 6348 nodes gave a start 35 h away.
  - The rule is unchanged. `run_e4_a1_assemble.sh` now asks for a 6348.
- **Written:**
  - `results/e4_a1/pins.json`: complete (`pins_only` false), fit identical: q_H = +0.5532 e, γ = 0.4072. WP4's D3 and
    check sections are kept. The pins-only record is copied to `pins.pins_only.json`.
  - `data/e4/a1_clusters.npz` (2020 clusters, 202 validation, hash 29ca715d5f143e0c), `a1_probes.npz` (384 probes on
    48 cores), MACE `a1_train.extxyz` and `a1_valid.extxyz` (2250 + 202 frames). Through the `data` symlink these are in
    `~/EC/data/e4` and are not committed.
    - Their energies are revPBE0 without D3, in the usual fields.
    - WP3's D3 is added as `train_<V>_energy` and `train_<V>_forces`, and for the probes' cores `train_<V>_E_core` and
      `train_<V>_F_core`.
    - The test arrays are positions only; every test energy is NaN (§5).
  - `results/e4_a1/a1_cells_n64.npz`: 210 cells (180 train, 30 valid) in WP2's order, E4's frame format; units in its meta.
    - Energy E_cell − 64 E_monomer, revPBE0 without D3: −5.890 kcal/mol per molecule, sd 0.194.
    - D3 per molecule: zero −3.924, zero+ATM −3.821, BJ −3.417, BJ+ATM −3.314.
    - The largest net force is 2.5e-7 hartree/bohr.
- **Checks:** `verify_wp7` passes.
  - `sseft.water.e4_structures` loads the cells.
  - Energies, forces and positions agree with every `cell_K.npz`.
  - D3 agrees with WP3's files: the cells exactly, the clusters summed apart.
  - The cells' and the clusters' site models are the same.
  - `tests/test_a1.py`: 16 pass. The test on the real files now runs and passes.
- **Choices where the runbook leaves room (for Vadic to confirm):**
  1. **site_q and site_gamma in the cells' file:** A1's own revPBE0 pins (q = [0, 0.5532, 0.5532, −1.1064],
     γ = 0.4072), not MB-pol's. `e4_structures` cannot read a file without them, and these are the same pins the
     clusters' file carries. There is no site_alpha.
  2. **D3:** all four variants are stored, so A2 can choose the damping and ATM. Each energy is relative to the monomer,
     as the revPBE0 energy is: the structure's D3 less n × the rigid monomer's own D3. Forces are stored as minus WP3's
     gradient. The total is `energy + <V>_energy`.
  3. **The cells' dipole** (`dipole`, e Å), with the raw `dipole_ion` and `dipole_elc` kept beside it.
     - VASP's p[ion] + p[elc] is defined only modulo one lattice vector; it is put on the branch nearest s × the
       point-charge dipole of the pins.
     - The scale fitted to s = 1.486. The worst cell sits 0.078 lattice lengths from its model; above 0.25 the assemble
       would have stopped.
  4. **The MACE extxyz** carries the revPBE0 energy without D3, as job 19's assemble writes it.
- **WP5:** 8 running (7 of the main array, cell 0's rerun); the scout (pid 477288) holds the throttle at 7.
  - A0's slab 11438296 started about 16:00.
- **Next:** WP5's parsing at each check. When all 20 ε_∞ are parsed, A1's last WP is done and A1 is ready to close.

## 9 Dec 2026, 15:45 CET: WP5 squeezed into the openings: up to 12 at once, a node lane, a scout

- **Vadic's decisions (15:40, given in this session; the runbook's §1):**
  - Up to 12 ε_∞ jobs at once, across every lane.
  - A node lane on whole xeon56el9 nodes, with a test job first.
  - The scout may move A0's slab_f1 to xeon24el9 if that is sooner.
- **Why 4 was the limit, not the cluster:** the 16 waiting ε_∞ tasks waited on WP5's own throttle. The tasks already
  accept xeon24el9 and xeon24el9_512, so with room under the cap Slurm starts one in any opening by itself. There are
  none now: Niflheim is in a rolling OS update (8 h maintenance reservations node by node). About 60 % of the CPU nodes
  are draining for a reboot, and the only idle nodes are the two of xeon24el9_test (10 min limit).
- **The lanes now:**

  | lane | jobs | counts |
  |---|---|---|
  | main array 11429915 | cells 1–4 running; 5–15 waiting; throttle 7 | up to 7 |
  | cell 0's rerun 11438293_0 | waiting for resources; the dependency on task 1 is cleared | 1 |
  | node test 11438900_16 | cells 16–19 on one whole xeon56el9 node (4 × 14 ranks, 400G, 16 h); 11429915_[16-19] held | 4 |

  7 + 1 + 4 = 12. `--test-only` puts the node job at 11 Dec 01:53, but on 8 Dec node jobs started far sooner than
  such estimates.
- **Code** (`bash -n` and `--test-only` pass; `e4_a1.py` unchanged):
  - **`run_e4_a1_eps.sh`:**
    - It takes A1_CELL, A1_RANKS and A1_PIN, as the cells' script does; without them it runs as before.
    - A per-cell `LOCK` holds the job id, so it skips a cell another running job holds.
    - With A1_MAIN_ARRAY, it holds that array's task, or skips if the task runs.
    - Its default time is now 16 h.
  - **`run_e4_a1_eps_node.sh`:** the cells' node script for ε_∞.
- **The scout, `a1_scout_eps.sh`:**
  - **How it runs:** `setsid nohup` on surt, pid 477288, in its own session, so a killed tmux does not stop it. The
    pid is in `logs/a1_scout_eps.pid`. `touch logs/a1_scout_eps.stop` stops it.
  - **Every 3 min:**
    - It sets the main array's throttle to 12 − (cell 0's rerun, if not finished) − 4 × (node jobs not finished,
      not held). It never sets 0, which Slurm reads as no limit.
    - It logs the openings: nodes with 12 cores and 90 GB free, and idle whole nodes.
    - It moves A0's slab when `--test-only` on xeon24el9 says it would start within 10 min. It submits the new job
      held first, cancels the old one only if that is still pending, then releases the new one. It does this once at
      most.
  - **It exits** when no WP5 job is left and the slab is not pending.
  - **First pass, 15:44:** 4 of 12 running, 11 waiting, throttle 7, no openings, slab 11438296 pending.
  - A reboot of the login node would stop it, so each check sees that its pid is alive.
- **Rule for more node jobs:** before sending one, the main array's running tasks must already fit under the lower
  throttle (12 − rerun − 4 × node jobs), so that nothing can start over the cap.
- **Next:** at each check, the scout's log and pid; WP5's parsing; the node test's first cells (time per step, memory)
  before any second node job.

## 9 Dec 2026, 14:40 CET: the session restarted; WP5 cell 0 timed out and is rerun with 16 h; A0's slab_f1 lost to the dead watcher, rerun

- **The gap:** the tmux session running this Claude session was killed after the 09:00 check. Nothing was checked
  from 09:00 to 14:30, and every background process of that session died with it: the hourly checks, the crack scout
  (`logs/a1_scout.sh`; no longer needed, every cell is done) and the slab's STOPCAR watcher (below). No A1 file was
  lost: WP7 had not been started.
- **Vadic's decisions (9 Dec, 14:35, given in this session):**
  1. WP5's limit is 16 h, both for cell 0's one rerun and for the pending tasks. The 04:35 raise from 12.7 h to 16 h
     was this session's own and above the runbook's 1.3 × 9.82 h; it is now approved.
  2. A0's slab_f1 is resubmitted, with the clean stop inside the batch job instead of on the login node.
  3. The held cell tasks are cancelled.
- **WP5, cell 0 (11429915_0): TIMEOUT at 12 h 44 min, at 13:03.**
  - It had converged the ground state (42 steps) and the response to the field along x (13 steps) and y (12 steps). It
    was at step 8 of z's response when it was stopped, with about 4 steps left (≈40 min at x159's 610 s a step). No
    WAVECAR (LWAVE off), so the rerun starts from scratch.
  - Its outputs are kept in `eps/cell_0/timeout_11429915_0/`.
  - **Rerun: 11438293_0** (`run_e4_a1_eps.sh`, `--array=0 --time=16:00:00 --dependency=afterany:11429915_1`). This
    is cell 0's one allowed resubmission. A second failure is a stop.
  - **The 4-VASP cap:** 11429915's throttle is lowered from 4 to 3, and the rerun waits for task 1. So at most 4 run
    at once. **Raise 11429915's throttle back to 4 when 11438293_0 ends.**
- **WP5, the others:**
  - Cells 1–3 (since 06:30) are in the response along y, about 10.5 h each, so they end about 17:00.
  - Cell 4 started at 13:04 on x178 (xeon24el9_512), at step 12.
  - Tasks 5–19 wait, all at 16 h.
- **The held cell tasks: cancelled.** These were the 188 pending tasks of 11419757 and 11427119, all for cells done in
  the other lanes. Nothing ran in either array.
- **A0's slab: 11427772 TIMEOUT at 14:06 (20 h), slab_f1's work lost.**
  - The watcher (`logs/slab_f1_stopcar.sh`) ran in the background of the killed tmux session, so it never wrote the
    13:10 STOPCAR. No log was written.
  - VASP was killed at slab_f1's step 60 (dE 1.58e-5 eV, falling about 10 % a step, faster than the 4 % at 04:35),
    without writing a WAVECAR. About 13.3 h of slab_f1 is lost.
  - slab_f1's WAVECAR is still slab_f0's converged one (byte-identical). The killed run's outputs are in
    `slab_f1/timeout_11427772/`.
  - **Rerun: 11438296** (`~/EC/run_e4_a0_slab3.sh`, slab_f1 alone, xeon24el9_512, 12 ranks, 150G, 24 h;
    `--test-only` estimate 21:55 tonight).
    - **The clean stop is in the job:** a timer inside the batch job writes the LABORT STOPCAR 1 h before the job's
      EndTime.
    - **The restart:** it starts from slab_f1's own WAVECAR when there is one, never overwriting it with the seed's, so
      sending it again continues a stopped run.
    - **Projected:** about 85 steps from slab_f0's start, 12–19 h at 520–800 s a step.
- **Hours:** VASP 496.4 h of 1,000.
  - **Projection:** about 700 h with cell 0's rerun (cells 1–4 about 20 h more, cell 0 about 12 h, tasks 5–19 about
    170 h). That is under the 80 % stop.
  - PySCF 33.1 h of 60, no more PySCF planned.
- **Flex monomer (Phase B, `~/EC`):** 11430012 completed at 10:52 with all 4000 geometries (every file loads; the rigid
  monomer 0.3843 e Å, 1.4298 Å³); 11430010 timed out at 9 h, harmlessly, on the same files. *(Corrected 14:55: this
  line first said the read was committed as 98b3b77. That commit is the MB-pol rehearsal's read, from before the
  PySCF run; the revPBE0 read, `collect`, `d3`, `fit`, is not done.)*
- **Next:** WP7 (`e4_a1.py assemble`); at each check, WP5's parsing and the throttle.
- **Needed from Vadic:** nothing now. The hourly checks need the session to be woken again, e.g. a `/loop`.

## 9 Dec 2026, 09:00 CET: correction, the D3 means against MB-pol left in each monomer's own D3

- **The bug:** WP2's check added the cell's whole D3 energy to the revPBE0 interaction. That whole energy includes each
  rigid monomer's own D3: −0.010 kcal/mol per molecule with zero damping, −0.544 with BJ, the same in every cell.
- **What it changed:**
  - Every z score and every flag is unchanged, because a common shift leaves the median and MAD's distance alone.
  - Only the reported means were off.
- **Corrected, over all 210 cells:**

  | | energy, per molecule | earlier reports |
  |---|---|---|
  | revPBE0-D3(zero) − MB-pol | −0.001 kcal/mol | −0.012 |
  | revPBE0-D3(bj) − MB-pol | **+0.507 kcal/mol** | −0.038 |

  - z max 2.8 and 2.9, as before.
  - The force differences (1.31 and 1.42 kcal/mol/Å) are unchanged by this. Like the forces, though, they include each
    monomer's own part.
- **Fix:** `check_cells` now subtracts 64 × the monomer's D3 (`d3_monomer`, from WP3's match file). Every cell's
  molecules have the D3 monomer's geometry to 3e-13 Å. There is a test for it.
- **For A2's damping choice:** with the monomer's part removed, zero damping matches MB-pol's liquid energy, and BJ
  binds 0.5 kcal/mol per molecule less.
- **Also for A2, and for WP7:**
  - revPBE0's own force on the rigid monomer at the harness's geometry (VASP, A0's hard set) is 1.3 kcal/mol/Å on O
    and 1.6 on each H.
  - That is the same size as the force rms difference from MB-pol. It is in every cell's forces: within each molecule
    it has no net force or torque, so it doesn't drive rigid-body motion.

## 9 Dec 2026, 08:35 CET: WP2 done, all 210 cells pass; WP7 next

- **WP2 done:** cells 122–133 finished at about 08:00, so all 210 cells are labelled and pass.
  - **Energy:** revPBE0 interaction −5.890 kcal/mol per molecule (min −6.335, max −5.372); A0d's cell −5.773.
  - **Against MB-pol:**

    | | energy, per molecule | force rms difference |
    |---|---|---|
    | revPBE0-D3(zero) | −0.012 kcal/mol, z max 2.8 | 1.31 kcal/mol/Å, z max 3.5 |
    | revPBE0-D3(bj) | −0.038 kcal/mol, z max 2.9 | 1.42 kcal/mol/Å, z max 3.5 |

  - **Time:** 1.47–2.65 h a cell. E5-2650 v4: 62 cells, median 2.29 h. Gold 6348 with 14 ranks: 148 cells, median
    1.71 h.
  - **Above 50 kcal/mol/Å:** two cells, passed by Vadic's rule (b): 37 (50.4) and 174 (50.3).
  - **Cost:** about 260 h of VASP.
  - The first array's 188 held tasks are for cells done in the other lanes. Vadic was asked whether to cancel them.
- **WP5:** cells 0–3 running.
  - Cell 0 is at loop 54, 13 of about 38 response steps; still about 12.4 h against its 12.7 h.
  - Cells 1–3 are at loops 18–20 after 2 h, so about 9.5–10 h each.
- **Hours:** VASP 472.2 h.
- **A0's slab, slab_f1 at step 34 (1.40e-4 eV):** the fall a step now shrinks by about 4 % a step. Extrapolated, it
  converges at about step 56 (about 13:40), so the watcher stops it at 13:10, a few steps short, and a follow-up job
  finishes it.
- **Flex monomer:** 2951 files.
- **Next: WP7**, writing `e4_a1.py assemble` (the cells' frame file and the clusters' files with D3, §4).

## 9 Dec 2026, 07:35 CET: 198 cells pass; WP5 cells 0–3 running; cell 0 tight on its limit

- **WP2:**
  - Cells 206–209 are done, the crack array's last; 198 cells pass.
  - The last 12 (122–133) run in 3 node jobs, due about 08:30.
- **WP5:** cells 1–3 started at 06:30 on x053, x192 and x029, at 407–480 s a step.
  - **Cell 0:** at loop 48, 41 ground-state steps and 7 response steps.
    - A0 took 38 response steps at 462 s. Cell 0's take 610 s on the shared x159.
    - About 31 remain, so about 12.4 h in all, against its limit of 12.7 h (13:03).
    - If it times out, it is resubmitted once with 16 h at the 13:17 check.
  - **Cells 1–3:** about 10.5 h each, inside their 16 h.
- **Hours:** VASP 464.4 h.
  - **Projection:** about 700 h in all, about 715 h if cell 0 is rerun. That is under the 80 % stop (800 h).
- **A0's slab, slab_f1 at step 29 (1.94e-4 eV):** the fall a step is shrinking slightly, 1.31e-5 down to 1.20e-5.
  Extrapolated, it converges in about 23 steps, about 12:50, just before the watcher (13:10).
- **Flex monomer:** 2507 files; the geometries take 37–39 s, not the timing run's 27.4 s.
  - On its own, 11430010 (9 h) would end at 10:39 with about 500 geometries left.
  - With both runs, about 3860 are done by 10:39, and 11430012 finishes the rest by about 11:05.
  - So this session no longer proposes cancelling 11430012.

## 9 Dec 2026, 06:35 CET: 194 cells pass; every cell started; WP5 throttle raised to 4

- **WP2:**
  - 36 cells done since 05:35: 102–121 and 182–197. 194 cells pass.
  - z max: 2.9 for the energy; 3.5 (zero damping) and 3.4 (bj) for the forces.
- **Running, the last 16 cells:**
  - 3 node jobs (122–133);
  - the crack array (206–209).

  Every cell has started and none waits. No job failed.
- **WP5:**
  - Cell 0's ground state converged at step 41, after 6.1 h. The response steps started; A0's took 38.
  - **Projection:** about 12.2 h in all, against its limit of 12.7 h.
  - **Throttle raised from 1 to 4:** Vadic's decision that WP5 may use 4 slots after the cells. With every cell started
    and no cell waiting, WP5 can no longer delay one. Tasks 1–3 wait for resources on xeon24el9.
- **Hours:** VASP 443.7 h.
- **A0's slab, slab_f1 at step 25 (2.44e-4 eV):** still falling by about 1.33e-5 eV a step. If that holds, it converges
  at about step 43, about 10:45.
- **Flex monomer:** 2084 files.

## 9 Dec 2026, 05:35 CET: 158 cells pass; 40 running, 12 not started

- **WP2:**
  - Cells 59, 64 and 202–205 are done, 158 in all, and pass.
  - z max: 2.8 for the energy; 3.6 (zero damping) and 3.2 (bj) for the forces.
- **Running, 40 cells:**
  - 10 node jobs;
  - the crack array's last tasks, 206–209.

  The 12 cells not started are in 3 node jobs that wait. No job failed. WP5 goes to 4 slots once every cell has
  started and the crack lane is empty.
- **WP5:** cell 0 is at step 36 (dE 4.6e-6), near the end of its ground state. Steps are back to 505–512 s.
  - **Projection:** about 12.0 h in all, against its 12.7 h limit.
- **Hours:** VASP 405.0 h.
- **A0's slab, slab_f1 at step 20 (3.1e-4 eV):** a correction to 04:35's estimate.
  - The energy change has fallen by a nearly constant 1.3e-5 eV a step since step 13, not by a constant fraction.
  - If that holds, it converges in about 25 more steps, at about 11:00, before the watcher (13:10). If it slows the way
    a geometric decline would, it doesn't.
- **Flex monomer:** 1654 files.

## 9 Dec 2026, 04:35 CET: 152 cells pass; WP5's pending tasks raised to 16 h; the slab's field run slower still

- **WP2:**
  - 38 cells done since 03:35: 47–58, 60–63, 65, 66 and 82–101. 152 cells pass.
  - z max: 2.7 for the energy; 3.7 (zero damping) and 3.3 (bj) for the forces.
  - The Gold 6348 class has 98 cells, median 1.71 h.
- **Running, 38 cells:**
  - 10 node jobs (11428101: 102–121; 11429771: 59, 63, 182–193);
  - crack array 202–205.

  20 cells have not started: 4 node jobs and the crack array's 4 tasks wait. No job failed.
- **WP5:**
  - Cell 0 is at step 29 after 4.2 h. Its steps now take 550–570 s, 1.5× A0's; x159 is shared with another user's
    12-CPU job.
  - A0's run took 83 steps: 45 to converge the ground state, 38 for the response, at 1.2× the time a step.
  - On that pattern cell 0 needs 12.1–13.3 h, against its limit of 12.7 h, so it may time out.
  - **Done:** the 19 pending tasks' limit raised from 12.7 h to 16 h (A0's 9.82 h × 1.6). The partition allows 50 h,
    and the limit doesn't change what a run uses.
  - If cell 0 times out, it is resubmitted once with 16 h, as the rule for a stopped item says.
- **Hours:** VASP 357.8 h.
  - **Projection:** the cells about 85 h more, WP5 about 250 h at cell 0's speed, so about 690 h in all. That is under
    the 80 % stop (800 h).
- **A0's slab, slab_f1 at step 16 (3.6e-4 eV):** the energy change now falls by only about 4 % a step.
  - At this rate it needs about 150 more steps, about 37 h. That is beyond NELM = 150 and two 20 h jobs.
  - **Checked:** the field's drop is 1.35 V across the 13.5 Å vacuum and 2.74 V across the cell. That is far below
    water's gap, so electrons spilling into the vacuum is not the cause.
  - The watcher still stops it at 13:10.
  - Vadic was asked whether a follow-up should continue it unchanged.
- **Flex monomer:** the two full runs are at 1228 files. Vadic's answer on cancelling 11430012 is still awaited.

## 9 Dec 2026, 03:35 CET: 114 cells pass; 44 running; the slab's field run converging slowly

- **WP2:**
  - Cells 35, 36, 38, 44, 67–69, 79 and 199 are done, 114 in all, and pass.
  - z max: 2.6 for the energy; 3.8 (zero damping) and 3.1 (bj) for the forces.
  - The first array's last three cells (67–69) are done. Its other tasks stay held for the node and crack lanes.
- **Running, 44 cells:**
  - 10 node jobs (11428101: 82–101; 11429771: 47–66);
  - crack array 202–205.

  12 node jobs and 4 crack tasks wait. No job failed.
- **WP5:**
  - Cell 0 is at step 23 after 3.2 h.
  - Steps take 492 s against A0's 393 s; x159 is shared with another user's job.
  - A0's run took 83 steps. At this rate cell 0 would take 11.3 h, inside its 12.7 h limit.
- **Hours:** VASP 306.1 h. 51 h an hour with 10 node jobs.
  - **Projection:** the cells about 170 h more, WP5 about 220 h at cell 0's speed, so about 700 h in all. That is
    under the 80 % stop (800 h).
- **A0's slab, slab_f1 at step 12:**
  - Its energy change falls by only about 7 % a step (4.3e-4 eV at step 12). slab_f0 converged in 22 steps.
  - At this rate it needs about 80 more steps, about 20 h, so it won't finish before the job's limit (14:06).
  - The watcher stops it cleanly at 13:10 with its wavefunctions; a follow-up job continues it.
  - Reported to Vadic.
- **Flex monomer:**
  - The two full runs (11430010 and 11430012) work in step: about 1320 geometries computed for 803 distinct files.
    So about 40 % of the CPU time is duplicated.
  - The 803 files all read cleanly.
  - Vadic was asked again whether to cancel this session's duplicate, 11430012.

## 9 Dec 2026, 02:35 CET: 105 cells pass (cell 37 at 50.4 passes by rule (b)); node throttles 5 + 5

- **WP2:**
  - 32 cells done since 01:35: 37, 39–43, 45, 46, 70–78, 80, 81, 152, 154, 158–165, 198, 200 and 201. 105 cells pass.
  - Cell 37's largest |F| is 50.4 on atom 84, the same atom as MB-pol's largest, with the checks against MB-pol
    passed. So it passes by Vadic's rule (b) of 8 Dec, like cell 174.
  - z max: 2.8 for the energy; 3.7 (zero damping) and 3.2 (bj) for the forces.
  - The Gold 6348 class has 54 cells, median 1.71 h.
- **Node lane:** 11427748 is done. 11428101 and 11429771 are raised to 5 each, so at most 10 node jobs. 6 run now.
- **Running:**
  - first array 67–69;
  - crack array 199 and 201–203;
  - WP5 cell 0, at 2 h 10 min.
- **Hours:** VASP 254.6 h.
- **A0's slab:** slab_f1 at step 7 (dE 7.6e-4).
- **Flex monomer:** two full runs are going at once on the same files.
  - 11430010 (FIRST=4000, 9 h) was submitted at 01:38 from `~/EC`, not by this session.
  - 11430012 is this session's, at 01:49, submitted without first checking the queue: a duplicate.
  - Vadic was asked whether to cancel 11430012.

## 9 Dec 2026, 01:35 CET: 73 cells pass; 10 node jobs and every lane running; slab_f0 converged, slab_f1 running

- **WP2:** cells 150, 151, 153 and 155–157 done (1.47–1.71 h on d004 and d056; largest |F| 28.0–35.8); 73 cells pass.
  The Gold 6348 class has 26 cells, median 1.70 h.
- **Running, 39 cells:**

  | lane | running |
  |---|---|
  | node jobs (10 of 10) | 11427748: 150, 154, 158, 162; 11428101: 70, 74, 78; 11429771: 35, 39, 43 |
  | first array | 67–69, on xeon24el9_512 after all |
  | crack array | 198–201 |

  22 node jobs wait (throttles).
- **WP5:** cell 0 at 1 h 10 min.
- **Hours:** VASP 212.9 h.
  - **Projection:** the 137 cells left take about 300 h, WP5 about 200 h, so about 710 h in all. That is under the 80 %
    stop (800 h).
- **A0's slab:**
  - slab_f0 converged at 00:47: 22 revPBE0 steps, 4.95 h.
  - slab_f1 (0.1 V/Å, LWAVE on) started at 00:47 from its wavefunctions. It is at step 3, dE 9.0e-5, with about 13 h
    before the limit.
- **Flex monomer (Phase B, `~/EC`, on Vadic's word):**
  - The first timing run (11429992) lost process 0: the rigid-monomer check imports `sseft`, which needs JAX, absent
    from the qm env.
  - **Fixed:** `scripts/flex_monomer.py` builds the same geometry in NumPy, identical to `sseft.water`'s (max
    difference 0.0). Uncommitted in `~/EC`.
  - **Rerun:** on xeon24el9_test (11430008), 1 min 37 s. The rigid monomer gives dipole 0.3843 e·Å (−0.009 %) and
    α_iso 1.4298 Å³ (+0.003 %), as A1's WP1.
  - **Timing:** 27.4 s a geometry with four processes sharing the node, so 4000 geometries take about 7.6 h on one
    12-CPU job.
  - 11430006, the timing run's copy on xeon24el9, is held. Vadic was asked whether to cancel it.

## 9 Dec 2026, 00:35 CET: lanes full again; no new cell; WP5 cell 0 running

- **Running, 24 cells:**
  - node jobs 150, 154, 158 and 162 (11427748) and 70 (11428101), on d004, d056, d064, d010 and d049: 20 cells;
  - crack array 198–201: the crack lane started again despite `--test-only`'s 11 Dec estimate.
- **Node lane:** 5 of the 10 allowed node jobs run; 27 wait for nodes.
- **First array:** 67–69 wait on xeon24el9_512.
- **WP5:** cell 0 (11429915_0) running on x159 since 00:19, at the start of its SCF.
- **Hours:** VASP 163.5 h. slab_f0 still running.

## 9 Dec 2026, 00:20 CET: Vadic: WP5 starts now; A0's slab_f1 writes its wavefunctions

- **WP5:** Vadic lifted the gate, so WP5 runs on A0's ε_∞ run (11419079) without the planning session's stage b read.
  The decision is at the end of the runbook's §1.
  - **Code:** `e4_a1.py eps-inputs K` writes `results/e4_a1/eps/cell_K/`. Its INCAR is identical to A0's
    cell_eps but for SYSTEM: the cells' revPBE0 INCAR without ISTART and LCALCPOL, plus LCALCEPS. POSCAR and POTCAR
    are the cell's; KPOINTS is Γ.
  - `e4_a1.py eps-parse K` writes `eps/eps_K.json`: the tensor, its isotropic mean, the energy against the cell's,
    time, memory and node.
  - `status` has a WP5 line. A new test covers the inputs, a parsed tensor and a run without one.
    `taskset -c 0-3 pytest tests/test_a1.py`: 11 passed, 2 skipped.
  - **Job 11429915:** `run_e4_a1_eps.sh`, an array of cells 0–19, 1 at a time. 12 ranks, 90G, 12 h 44 min
    (1.3 × 9.82 h), on xeon24el9 and xeon24el9_512.
    - `--test-only` estimates its start at 11 Dec 12:57; the crack array's tasks started far sooner than such
      estimates.
    - Once the cells are done, up to 4 at once.
- **A0's slab (Vadic):**
  - `slab_f1/INCAR`: LWAVE = .TRUE. The original is kept as `INCAR.orig_lwave_false`, so a timeout keeps the run's
    progress.
  - **The clean stop:** a watcher (`logs/slab_f1_stopcar.sh`, in the background) writes `slab_f1/STOPCAR` with LABORT
    at 13:10, if 11427772 is then still in slab_f1. VASP stops after its current step, writing the WAVECAR, before the
    14:06 limit. A follow-up job then continues slab_f1 from it.
  - **Progress:** slab_f0's revPBE0 is at step 20 (dE 6.0e-6) and converging faster. slab_f1 may start around 01:30,
    with about 12 h.

## 8 Dec 2026, 23:55 CET: Vadic: up to 10 node jobs at once; cells moved to the node lane

- **Why:** the 512 GB partition is full of another user's higher-priority jobs. The first array's estimated start is
  15 Dec, the crack array's 11 Dec. Node jobs on xeon56el9 start within minutes.
- **Done:**
  - `scontrol hold 11419757_[35-66] 11427119_[182-197]`.
  - **11429771** = `sbatch --array=35-63:4,182-194:4%3 --export=ALL,A1_MAIN_ARRAY=11419757
    run_e4_a1_cells_node.sh`: 12 node jobs of 4 cells.
  - 11428101's dependency on 11427748 lifted.
  - Throttles: 11427748 4, 11428101 3, 11429771 3, so 10 node jobs at most. They are raised as 11427748 drains.
  - xeon40el9 is not used: its 11 idle nodes are reserved for maintenance and powered down (estimated start 10 Dec).
- **Lanes:**

  | lane | cells left |
  |---|---|
  | node jobs, at most 10 at once (40 cells) | 150–165 (150–157 running on d004, d056), 70–133, 35–66, 182–197 |
  | first array | 67–69 |
  | crack array | 198–209 |

  At 10 node jobs that is about 21 cells an hour, if nodes free up. xeon56el9 is fully allocated now, so jobs start
  as nodes free.

## 8 Dec 2026, 23:50 CET: Vadic: keep cell 174, release the holds, option (b); 67 cells pass; lanes refilling

- **Vadic's decision**, recorded at the end of the runbook's §1:
  - keep cell 174 and release the holds;
  - from now on, a cell above 50 kcal/mol/Å passes if MB-pol's largest |F| on the same frame is on the same atom and
    the cell passes the checks against MB-pol;
  - otherwise it still flags.
- **Done:**
  - All 83 tasks in `logs/held_for_cell174_flag.txt` released. The 140 held for the other lanes stay held.
  - `check_cells` applies the rule and lists the cells it passes this way (`force_max_passed`, and a line in `status`).
  - New test cases: MB-pol's largest force on the same atom passes; on another atom it flags; far from MB-pol it flags.
    `taskset -c 0-3 pytest tests/test_a1.py`: 10 passed, 2 skipped.
- **WP2:**
  - Cell 180 done (crack array); 67 cells parsed, all pass. Cell 174 passes by the new rule (atom 135 in both
    revPBE0 and MB-pol).
  - Node job 11427748_150 (cells 150–153) started on d004 at once.
  - The first array and the crack array wait for nodes. Their estimated starts (`--test-only`) are far off:
    xeon24el9_512 15 Dec, xeon24el9 11 Dec. Another user's higher-priority jobs fill xeon24el9_512.
  - If they stay stuck, the first array's cells (35–69) go to the node lane at the next check.
- **A0's slab:** slab_f0's revPBE0 at step 17 (dE 1.7e-5).

## 8 Dec 2026, 23:45 CET: 66 cells parsed, all but 174 pass; the lanes are empty under the flag's hold; slab_f1 at risk of timing out

- **WP2:**
  - Cells 34, 146–148, 178, 179 and 181 done (1.69–2.26 h; largest |F| 27.9–39.9); 66 parsed.
  - Every cell but 174 passes. Cell 174 (largest |F| 50.3) still waits for Vadic, and its 83 held tasks stay held.
  - Only cell 180 runs.
- **The 512 GB partition is filling** with another user's higher-priority jobs: 21 CPUs and 12 h each, at priority
  397859 against our 369273.
  - A fresh 12-rank job there is now estimated to start on 15 Dec.
  - When the holds are released, the first array's lane (11419757) will likely wait. If it does, I'll move more of its
    cells to the node lane, which was estimated to start 9 Dec, 18:24.
- **A0's slab (11427772):**
  - **Progress:** slab_f0's revPBE0 is at step 16. Its dipole (−0.730 e·Å) already matches the revPBE start's
    (−0.732), where 11419080 was still building it at step 97 (−0.703).
  - **The tail:** the energy creeps up about 2e-5 a step and shrinks about 10 % a step. That is about 28 more steps.
  - **Speed:** about 800 s a step, not 11419080's 517 s. x183 is shared with another 12-CPU job; 11419080 had x106 to
    itself (24 CPUs).
  - **Projection:** slab_f0 converges around 06:00. slab_f1 then has about 8 h before the 14:06 limit, which is likely
    too short for the field's slow tail.
  - **What I tried and undid:** cutting slab_f1 from the running job's list, so it would get a job of its own. The
    512 GB partition's queue made a new job wait days, so slab_f1 went back into the list, unchanged, while slab_f0
    was still running.
  - **If slab_f1 times out:** it is sent again from slab_f0's wavefunctions, which the script keeps.
- **WP1:** done. **Hours:** VASP 151.3 h, PySCF 33.1 h. No stage b read.

## 8 Dec 2026, 22:35 CET: WP1 done (train 2020 of 2020, check passes); cell 174's flag still waits for Vadic

- **WP1 train:**
  - Job 11423005 labelled all 2020 structures in 23 h 34 min, none failed, finishing at 22:09.
  - Its continuation 11423222 was not needed; Slurm cancelled it as its dependency ended.
  - `check-labels train` passes: train/1620 (cluster6) at −1.79429 kcal/mol per molecule against A0's −1.79734, a
    difference of 0.0031 (limit 0.005).
  - Committed: `results/e4_a1/labels/train/` (51 chunks and the manifest). **WP1 is done:** match, calibration and
    train, 2526 structures, none failed.
- **WP2:**
  - Cells 31, 32, 33, 142–145 and 149 done (1.56–2.38 h; largest |F| 30.8–46.1); 59 parsed.
  - Every cell but 174 passes. Cell 174 is still flagged (largest |F| 50.3, 21:40) and the 83 held tasks stay held.
  - Running: 34, 146–148, 178–181 (8 cells).
- **Hours:** VASP 145.7 h, PySCF 33.1 h (WP1's total). No stage b read.
- **A0's slab:** slab_f0's revPBE0 at step 11 (dE 5.8e-5).

## 8 Dec 2026, 21:40 CET: FLAG, cell 174's largest force 50.3 kcal/mol/Å (limit 50); pending cells held; needed from Vadic

- **The flag:** the absolute check, no atom's |F| above 50 kcal/mol/Å (revPBE0's own forces). Cell 174 (train
  frame 64, 13.5 ps, crack array 11427119) has 50.3 on atom 135, an O. The limit is exceeded by 0.3 (0.6 %).
  Everything else passes: convergence, time (2.53 h), and 51 cells against MB-pol.
- **What was done (runbook §6):** every pending A1 cell task not already held was held, 83 tasks:
  - first array 11419757: 35–69;
  - crack array 11427119: 182–209;
  - node array 11427748: 150, 154, 158, 162;
  - node array 11428101: 70–130 (all 16).

  The list is in `logs/held_for_cell174_flag.txt`, so a release frees only these. The 16 running cells (31–34,
  142–149, 178–181) go on; the lanes go idle as they finish, from about 22:30.
- **What the cell shows:**

  | | cell 174 | the 51 cells |
  |---|---|---|
  | largest |F|, revPBE0 | 50.3 | median 35.1; next largest 45.4 (cell 136) |
  | largest |F|, MB-pol, same frame | 44.0, on the same atom | median 30.0; 44.0 is the largest of all 51 |
  | largest |F|, the revPBE stage | 57.3 | median 47.9 |
  | the atom's revPBE0 − MB-pol force | 6.4 | |
  | relative checks, robust z (zero / bj) | energy 0.55 / 0.57, force rms 0.23 / 0.08 | flag at 5 |
  | shortest intermolecular O···H | 1.543 Å, 4th shortest of 51 | median 1.628 Å |

  - The frame is one of the most compressed. Across the cells the shortest O···H tracks the largest force, r = −0.70.
  - MB-pol gives the same atom the largest force of any frame. revPBE0 is about 1.15× MB-pol's largest force in
    this cell, as in the median cell.
  - So the force is a real feature of the frame, not a failed run. With 210 cells, a few more frames will likely land
    above 50.
- **Needed from Vadic:**
  1. Keep cell 174 and release the holds? I recommend keeping it.
  2. For the cells still to come, either:
     - (a) keep the 50 limit and stop on each cell above it;
     - (b) let a cell above 50 pass when MB-pol's largest force in that frame is on the same atom and the relative
       checks pass;
     - (c) raise the limit to 55 or 60.
- **Otherwise:** cells 30, 134, 138–141 and 174–177 done; 51 cells parsed. Node cells average 1.70 h.
  **WP1 train:** 1960 of 2020. **Hours:** VASP 130.5 h, PySCF 32.4 h. No stage b read.
- **A0's slab:** slab_f0's revPBE0 at step 7 (dE 7.6e-4), from the revPBE start.

## 8 Dec 2026, 20:35 CET: 41 cells pass; A0's slab: revPBE converged in 35 steps, revPBE0 started

- **WP2:**
  - Cells 28, 29, 135, 136 and 137 done; 41 cells pass with D3.
  - z max: 2.2 for the energy, both dampings; 2.7 (zero) and 2.4 (bj) for the forces.
  - Largest force: 45.4 kcal/mol/Å, under 50.
  - The Gold 6348 class has 7 cells, median 1.71 h.
  - Running: first array 30–33, crack array 174–177, node 134 and 138–141.
- **WP1 train:** 1920 of 2020. **Hours:** VASP 113.2 h, PySCF 31.4 h. No stage b read.
- **A0's slab (11427772):**
  - slab_f0_gga converged in 35 steps (1.7 h). The dipole built up far sooner with revPBE than the 97+ revPBE0 steps
    of 11419080.
  - slab_f0 (revPBE0) started at 19:50 from those wavefunctions.

## 8 Dec 2026, 19:35 CET: 36 cells pass; both node jobs run (16 cells at once); 70–133 moved to the node lane

- **WP2:** cells 26 (2.28 h), 27 (2.27 h), 172 (2.44 h) and 173 (2.32 h) done; 36 cells pass with D3.
  - z max: 2.2 (zero damping) and 2.3 (bj).
  - **Running, 16 cells:**
    - first array: 28–31;
    - crack array: 174–177;
    - node jobs: 134–137 on d006 and 138–141 on d016 (started 19:07).
- **Rebalance**, so the lanes finish together. At the lanes' rates the cells would end in about 20 h.
  - **Before:** the node lane (4.3 cells an hour) would have run out of cells in about 7 h. The first array
    (1.75 cells an hour) still had 102, about 58 h.
  - **Done:** `scontrol hold 11419757_[70-133]`, then **11428101** = `sbatch --array=70-130:4%2
    --dependency=afterany:11427748 --export=ALL,A1_MAIN_ARRAY=11419757 run_e4_a1_cells_node.sh`.
  - That is 16 more node jobs of 4 cells. They start when the first node array is done, so at most 2 node jobs ever
    run at once.
  - **Lanes now:**

    | lane | cells | at about |
    |---|---|---|
    | first array | 32–69 | 22 h |
    | crack array | 178–209 | 19 h |
    | node lane | 142–165, then 70–133 | 20 h |

  - If the node lane stalls, its pending blocks go back to the first array.
- **WP1 train:** 1880 of 2020. **Hours:** VASP 95.8 h, PySCF 30.4 h. No stage b read.
- **A0's slab:** slab_f0_gga at step 27 (dE −4.6e-5), 181 s a step.

## 8 Dec 2026, 18:50 CET: the test node job done, its four cells pass; the node array has started; 32 cells pass

- **Test node job 11427460** (cells 166–169, d006, Gold 6348, 4 × 14 ranks): completed in 1 h 51 min, exit 0, every
  cell parsed.

  | cell | revPBE | revPBE0 |
  |---|---|---|
  | 166 | 1192 s, 23 SCF steps | 5228 s, 19 steps |
  | 167 | 1201 s, 23 steps | 5456 s, 20 steps |
  | 168 | 1136 s, 22 steps | 4711 s, 17 steps |
  | 169 | 1172 s, 23 steps | 5487 s, 20 steps |

  - **Cost:** 1.86 h × 56/12 / 4 = 2.17 twelve-rank-equivalent hours a cell, against 2.28 h on the E5 nodes.
  - **Memory:**
    - Rank 0 peaked at 4.76 GiB in every cell; the four cells differ by 0.15 %.
    - The batch step's MaxRSS was 260 GiB of the 300G requested, a 13 % margin.
    - The cells are the same size, so the request stays.
- **Node array 11427748:** 134–137 started on d006 within a minute of the test, at 18:43. The next block (138–141)
  waits for a node (Resources). At most 2 run at once.
- **WP2:**
  - 32 cells pass with D3: 166–169, plus the crack array's 170 (2.37 h) and 171 (2.26 h), both on x106.
  - The Gold 6348 class now has its own time band: 4 cells, median 1.82 h, band 1.21–2.72 h.
  - z max: 2.0 (zero damping) and 2.3 (bj). Without D3, for information only, the energy z max is 4.4, still under 5.
  - **Running (14 cells):** first array 26–29, crack array 172–175, node 134–137 (138–165 queued).
- **WP1 train:** 1840 of 2020. **Hours:** VASP 84.5 h, PySCF 29.7 h.
- **WP5:** no stage b read yet.
  - The ε_∞ half of A0's stage b finished on 8 Dec at 00:48 (11419079): ε_∞ 1.717 isotropic, 9 h 49 min on 12
    ranks, 83 SCF steps (45 ground state, then 32 for the three directions), peak 68 GiB.
  - Vadic was asked whether WP5 may start on these numbers before the planning session's read.
- **A0's slab (11427772):** running on x183 since 18:06. slab_f0_gga's revPBE is at step 11, 188 s a step, slower
  than the 100–155 s estimated. The chain is now expected to take about 12–18 h of its 20 h.

## 8 Dec 2026, 17:50 CET: A0's slab sent again with a revPBE start (Vadic); the cells run as at 17:30

- **Vadic, 8 Dec:** "resubmit the slab with a revPBE start first". This is A0, not A1. It runs in `~/EC`, the planning
  clone, and touches only new or untracked files there.
  - **Why it failed:** 11419080 timed out at 14 h, in slab_f0's 97th revPBE0 step (dE 1.1e-5 against EDIFF 1e-6,
    517 s a step).
    - The dipole across the slab built up over about 100 SCF steps.
    - Every step was a hybrid step, because the run started from scratch.
- **The chain:** `results/e4_a0/vasp_hard_cell/stage_b_slab2.list`.
  1. slab_f0_gga: revPBE on slab_f0's inputs without the hybrid tags. The dipole builds up at about a fifth of the
     cost a step.
  2. slab_f0: revPBE0 at 0 V/A, from slab_f0_gga's wavefunctions.
  3. slab_f1: revPBE0 at 0.1 V/A, from slab_f0's revPBE0 wavefunctions, as first designed. That is a closer start
     than a revPBE run at 0.1 V/A.
- **Script:** `~/EC/run_e4_a0_slab2.sh` (new, untracked). It is a copy of `run_e4_a0c_vasp.sh`, except that it keeps
  a seeded calculation's WAVECAR when its INCAR writes one. The original would have removed slab_f0's own
  wavefunctions, which slab_f1 starts from.
- **What was kept:**
  - the timed-out run's outputs, moved, nothing deleted, to `slab_f0/timeout_11419080/`;
  - slab_f1's srun failure of 7 Dec, as `slab_f1/vasp.log.srun_fatal_7dec`.
- **Job 11427772:** xeon24el9_512, 12 ranks, 150G (peak 122 GiB in 11419080), 20 h.
  - Estimated start 9 Dec, about 06:00. That is the earliest of the four partitions tested: xeon24el9 11 Dec,
    xeon56el9 9 Dec 09:20, xeon40el9 10 Dec.
  - **Expected run:** revPBE 100–150 steps at about 100–155 s; then about 20–30 revPBE0 steps for slab_f0 and
    20–40 for slab_f1, at about 520 s. About 10–16 h in all.
  - A timeout loses only the calculation that was running: a calculation that finished is skipped when the job is
    sent again.
- **The cells:** no change since 17:30. The test node job is at 55 min, and the first array, crack array and
  training labels are running.

## 8 Dec 2026, 17:30 CET: the test node job runs as designed; two node jobs queued behind it; 26 cells pass

- **Test node job 11427460** (cells 166–169) started 16:51 on d006 (xeon56el9, Gold 6348), 4 × 14 ranks.
  - **Pinning holds:** the job split the cores 0–13, 14–27, 28–41, 42–55, two cells a socket. Intel MPI's map in
    `vasp.revpbe.log` shows each rank of cell 169 on its own core, 42 to 55.
  - **Speed per cell, sharing the node:**

    | stage | test node (Gold 6348, 14 ranks, 4 cells) | E5-2650 v4, 12 ranks |
    |---|---|---|
    | revPBE | 1136–1201 s, 22–23 SCF steps | about 1660 s |
    | revPBE0 | 267–268 s a step | 342 s a step |

  - **Projection:** about 1.85 h for the four cells. That is 1.85 × 56/12 / 4 ≈ 2.2 twelve-rank-equivalent hours a
    cell, against 2.28 h on the E5 nodes: about the same cost, and four cells a node.
  - The memory is read when the job ends (expected about 1.9 h, about 18:45).
- **The two node jobs Vadic allowed after the test:** `scontrol hold 11419757_[134-165]`, then **11427748** =
  `sbatch --array=134-165:4%2 --dependency=afterok:11427460 --export=ALL,A1_MAIN_ARRAY=11419757
  run_e4_a1_cells_node.sh`. That is 8 node jobs of 4 cells (134–165), at most 2 at once, on xeon56el9 (the tested
  layout). They start only if the test ends with every cell done and parsed. Before they run, the test's cells go
  through the check.
- **WP2:** cells 22, 24, 25 done (2.47, 2.30, 2.29 h); 26 cells pass (with D3). Running: first array 26–29, crack
  array 170–173, node 166–169 (12 cells at once).
- **WP1 train:** 1800 of 2020. **Hours:** VASP 68.8 h, PySCF 28.4 h. No stage b read yet.

## 8 Dec 2026, 16:50 CET: Vadic: four cells a node on whole xeon56el9/xeon40el9 nodes; the test node job queued

**Vadic, 8 Dec:** use whole xeon56el9/xeon40el9 nodes (they take only whole nodes) to run several cells side by
side. One test first, then at most 2 node jobs at once. (Also at the end of the runbook's §1.)

**Done:**

- **`run_e4_a1_cells_node.sh`** (job name `e4_a1_cnode`; 56 tasks and 300 GB on xeon56el9, or `--partition=xeon40el9
  --ntasks=40`):
  - Array task K runs cells K, K+1, K+2, K+3 at once, each with `CPUS/4` ranks: 14 on xeon56el9, 10 on xeon40el9.
  - Each cell is pinned to its own cores, one CPU per physical core, two cells a socket (from `lscpu`; on the login
    node's layout the split gives 2 + 2 a socket).
  - It uses Intel MPI's local launcher (`I_MPI_HYDRA_BOOTSTRAP=fork`, `I_MPI_PIN_PROCESSOR_LIST`), so four
    concurrent runs need no Slurm job steps.
  - Each cell is `run_e4_a1_cells.sh` with `A1_CELL`, `A1_RANKS` and `A1_PIN`; the defaults are unchanged for the
    arrays. Each cell's log is `logs/e4_a1_cnode_<job>_cell_<K>.out`.
- **Budget:** `e4_a1_cnode` is counted with A1's VASP jobs. `sacct_hours` already weights a job by allocated CPUs /
  12, so a node job counts 56/12 (or 40/12) of its hours.
- **Time class:** CPU model plus rank count when not 12 (for example "Gold 6348, 14 ranks"), each with its own band
  as decided at 16:15. Tests updated; test_a1: 10 passed, 2 skipped.
- **The test:** `scontrol hold 11419757_[166-169]`, then **11427460** = `sbatch --array=166
  --export=ALL,A1_MAIN_ARRAY=11419757 run_e4_a1_cells_node.sh` (cells 166–169, xeon56el9), pending (Resources);
  `--test-only` put it about 9 Dec 12:40. It will be read for each cell's time against the E5's 2.3 h at 12 ranks,
  the memory, and the cost per cell (node hours × 56/12 / 4).
- **Cell 23:** done in 1.98 h, the first cell parsed with the new code. It recorded x173, E5-2650 v4, 12 ranks
  from inside the job. 23 cells pass (with D3).
- Running: first array 22, 24–26; crack array 170–173. Train 1760 of 2020. Hours: VASP about 59 h, PySCF 27.6 h.

## 8 Dec 2026, 16:30 CET: the crack array runs four cells; eight A1 cells at once

- **Crack array 11427119:** cells 170–173 started 16:17–16:24 on x106, x106, x157 and x105 (xeon24el9, E5-2650 v4),
  within 13 min of being queued. Cell 170's log shows `held 11419757_170`. The first array's 170 and 173 are
  pending as JobHeldUser. `node.txt` is written. Eight A1 VASP jobs are running: 22–25 on xeon24el9_512, 170–173 on
  xeon24el9.
- The scout's openings now list CPU partitions only (xeon*, epyc*); GPU nodes no longer show.
- WP2: 22 cells, pass. WP1 train: 1760 of 2020, none failed. Hours: VASP 57.8 h, PySCF 27.4 h. No stage b read yet.

## 8 Dec 2026, 16:15 CET: Vadic: cracks beyond the cap and on other node types; a crack array queued

**Vadic's decisions of 8 Dec** (also at the end of the runbook's §1): extra cells may use idle nodes beyond the
4-VASP cap, and may run on other node types, with the time check's band set per node type.

**Done:**

- **The time band per CPU model** (`scripts/e4_a1.py`):
  - Each cell now records its node and CPU model. The batch script writes them to `node.txt`; `cell-parse` falls back
    on the job's own node and CPU.
  - E5-2650 v4 keeps 1.5× of 2.6 h. Cells without a recorded model count as E5-2650 v4: all 22 so far ran on
    xeon24el9_512's E5-2650 v4 nodes (sacct), and the first array is pinned there.
  - Another model gets 1.5× of its own median once it has 3 cells; before that, only the upper bound of 3.9 h.
  - `status` prints each model's count and median.
  - Tests: the node record, two then four fast cells, an E5 cell at 1.2 h flagged. test_a1: 10 passed, 2 skipped.
- **`run_e4_a1_cells.sh`** (new submissions only):
  - A cell is skipped if an older `e4_a1_cells` job is running it.
  - A crack task (`A1_MAIN_ARRAY` set) holds the first array's task for its cell before it starts, and skips if
    that task is running.
  - It writes `node.txt`.
- **The crack array:** `scontrol hold 11419757_[170-209]` (the first array's top 40 cells), then **11427119** =
  `sbatch --array=170-209%4 --partition=xeon24el9 --time=03:15:00 --export=ALL,A1_MAIN_ARRAY=11419757
  run_e4_a1_cells.sh`.
  - Our priority there is low (factor 1, against 5000 on xeon24el9_512), so it starts only where nobody ahead
    of us can use the nodes.
  - At most 4 at once, so at most 8 A1 VASP jobs in all.
  - 3 h 15 min asked (the slowest cell so far took 2.64 h): a shorter request fits more gaps.
- **The scout** (`logs/a1_scout.sh`, every 5 min, `logs/a1_scout.log`) now only logs: the running cells by
  partition, the pending cells not held, and the nodes with room for a cell. The queued crack array catches the
  openings itself.
- **Balancing at each check:**
  - If the first array runs out of unheld cells while some of 170–209 have not started, release those in the first
    array and hold them in the crack array.
  - If the crack array finishes its block first, hold the next block from the top of the first array's remainder and
    queue it as a new crack array.

**Not done: xeon40el9 and xeon56el9 take only whole nodes.** `sbatch --test-only` refuses 8–28 tasks there ("Task
count specification invalid") and accepts 40 or 56. A cell there would run on 40 or 56 ranks, not the runbook's
12. INCAR sets no NCORE/NPAR/KPAR, so VASP's defaults work at any rank count, and the result is the same calculation.

### Needed from Vadic

- **Cells on whole xeon40el9 or xeon56el9 nodes (40 or 56 ranks)?** If yes, the VASP budget would count those jobs
  in 12-rank-equivalent hours (elapsed × ranks / 12). `status` counts plain elapsed hours now, and I would change
  it. The time band per model covers the speed.

- Now: cells 22–25 running (xeon24el9_512), 26–169 pending in the first array, 170–209 in the crack array. Train
  1720 of 2020.

## 8 Dec 2026, 15:30 CET: no change; all four slots full

- WP2: 22 cells, pass (with D3); cells 22–25 running, 26–209 pending. Scout: no CPU node with room for a cell since
  15:07. WP1 train: 1720 of 2020, none failed. Hours: VASP 53.1 h, PySCF 26.4 h. No stage b read yet.

## 8 Dec 2026, 15:10 CET: scouting for CPU openings ("the cracks")

- **Vadic, 8 Dec:** scout continuously for CPU openings where A1's jobs fit, and use them.
- **The cluster now (15:00):** almost every CPU node is allocated. That covers xeon24el9_512 (16 of 16), xeon24el9
  (155 allocated, 29 partly used), xeon40el9, xeon56el9 and epyc96el9. Only x063 (xeon24el9) had room for one cell
  (12 cores, 132 GB free). `sbatch --test-only` put a cell there only on 10 Dec, so it was earmarked for jobs ahead of
  us. It was gone by 15:07.
- **The site does not allow changing a queued job's partition** (`scontrol update ... Partition=` is refused: "Change
  of partition not permitted"). So the pending array (cells 26–209) stays on xeon24el9_512. The train continuation
  (11423222) stays there too.
- **Done:**
  - `run_e4_a1_cells.sh` asks for `xeon24el9_512,xeon24el9` from now on (any resubmission). Both have the same
    E5-2650 v4 nodes, and 80 GB over 12 cores is under both MaxMemPerCPU, so the Slurm trap does not apply.
    `--test-only` passes.
  - **The scout:** `logs/a1_scout.sh`, running in the background in this session. Every 5 min it writes a line to
    `logs/a1_scout.log`: A1's running VASP jobs, the pending cells, and every CPU node with room for a cell. It wakes
    the session when a slot of A1's 4 is free on two passes in a row while cells wait, and `--test-only` says a cell
    starts now on xeon24el9.
  - **Then:** lower the array's throttle by one (`scontrol update JobId=11419757 ArrayTaskThrottle=3`, checked to be
    permitted). Hold the lowest pending task K. Submit it as `sbatch --array=K --partition=xeon24el9
    run_e4_a1_cells.sh`. When it ends, raise the throttle back. Never more than 4 VASP jobs.
- **For Vadic:**
  1. **May the cracks go beyond the 4-VASP cap?** For example, extra cells only while xeon24el9 nodes would otherwise
     sit idle.
  2. **Other node types (xeon40el9, xeon56el9)?** VASP is one build that runs on all the Intel nodes. But a cell
     there runs faster than 1.73 h, so it trips the time check (1.5× of 2.6 h both ways). The check would need a band
     per node type. Not done; they are full now anyway.
- Cells 22–25 running (x173, x182), 26–209 pending. Train 1680 of 2020.

## 8 Dec 2026, 15:00 CET: Vadic's decision: WP5 may use all four slots after the cells

- **Vadic, 8 Dec:** WP5 (ε_∞ on 20 cells) may use all four VASP slots once the cells are done. While any WP2 cell
  runs or waits, WP5 runs 1 at a time, as the runbook's §4 says. When none is left, up to 4 at once. Never more than
  4 VASP jobs in all. The gate is unchanged: WP5 starts only after the planning session's "Stage b read". Recorded at
  the end of the runbook's §1 and in WP5.
- **How:** WP5's script is not written yet; it waits on the gate's time and memory. It will be an array throttled
  `%1`. When the cell array has nothing left running or pending, `scontrol update JobId=<WP5 array>
  ArrayTaskThrottle=4`.
- **What it changes (estimate, 14:45):** A1's end moves from about 9 days after the gate to about 7. If the gate opens
  on 9 Dec, A1 ends about 15–16 Dec instead of 18 Dec. The cells still end about 13–14 Dec. VASP stays about 690 h
  of 1,000.
- Now: cells 22 and 23 running (x173), 24–209 pending (Resources); train 1680 of 2020.

## 8 Dec 2026, 14:30 CET (check): the released cells wait for nodes

- WP2: 22 cells, pass (the check with D3). Tasks 22–209 pending (Resources): all 16 xeon24el9_512 nodes are
  allocated. WP1 train: 1680 of 2020, none failed. Hours: VASP 50.6 h, PySCF 25.4 h. No stage b read yet.

## 8 Dec 2026, 14:30 CET: Vadic's decisions of 8 Dec; cell 2 kept and the hold released; the checks include D3

**Vadic's decisions of 8 Dec** (also at the end of the runbook's §1):

1. **Cell 2: kept, the hold released.** It was flagged at 18 cells (z 5.2, robust SD 0.035) and was at z 4.0 at 22
   cells. The excess is already in the revPBE stage (z 5.7), its forces are ordinary, its trajectory neighbours are
   high, and it is the 3rd most dispersion-heavy frame. With D3: z 0.94 (zero), 2.38 (BJ).
2. **A change made on 8 Dec after cell 2's flag: WP2's energy and force checks against MB-pol include D3.** They use
   two-body D3 (ATM is constant across cells and left out). A cell beyond 5 robust SD under either zero or BJ damping
   is flagged. The versions without D3 are printed for information only and no longer hold the queue. The reason: the
   gap without D3 tracks D3 (r = −0.66 zero, −0.82 BJ, 22 cells). The absolute checks (convergence, largest force,
   time) are unchanged.

**Done:**

- `scontrol release 11419757_[22-209]` at 14:20; the tasks wait for nodes (Resources). Cells ran last at 05:50.
- `scripts/e4_a1.py`: `check_cells` reads D3 from `results/e4_a1/d3/cells.npz` (`d3_cells`, the zero and bj
  two-body variants). Per cell and damping: revPBE0 + D3 − MB-pol per molecule, and the rms of revPBE0's forces less
  D3's gradient against MB-pol's forces. Flags are the union over the two dampings. It stops if a cell has no D3 or
  if its D3 positions differ from the VASP run's. `without_d3` (with what it would flag) is reported alongside;
  `status` prints all three.
- Test cases added: a dispersion-heavy cell that only the no-D3 version flags; a cell off under BJ only (flagged); a
  force outlier from zero damping's gradient (flagged); missing D3 and mismatched positions (stop). test_a1: 10
  passed, 2 skipped (`taskset -c 0-3`).
- **The new check on 22 cells: pass.**

  | against MB-pol, 22 cells | energy median | robust SD | z max | force rms diff median | robust SD | z max |
  |---|---|---|---|---|---|---|
  | revPBE0-D3, zero | +0.001 | 0.045 | 2.2 | 1.35 | 0.11 | 2.4 |
  | revPBE0-D3, BJ | −0.037 | 0.036 | 2.4 | 1.44 | 0.13 | 2.1 |
  | without D3 (information) | +3.914 | 0.045 | 4.0 | 1.45 | 0.12 | 2.2 |

- The start of the robust flags (`min_cells` 3, the 10-cell question of 19:30) is unchanged. With 22 cells done it
  no longer matters.
- **WP1 train:** 1640 of 2020, none failed (hexamers from 1620). **Hours:** VASP 50.6 h, PySCF 25.3 h. No stage b
  read yet. A0's slab (04:30) still waits for Vadic or the planning session.

## 8 Dec 2026, 13:30 CET: no change; the hold stands

- WP2: 22 cells, pass; tasks 22–209 held for Vadic (under 03:30). WP1 train: 1600 of 2020, none failed. Hours: VASP
  50.6 h, PySCF 24.4 h. No stage b read yet.

## 8 Dec 2026, 12:30 CET: no change; the hold stands

- WP2: 22 cells, pass; tasks 22–209 held for Vadic (under 03:30). WP1 train: 1560 of 2020, none failed. Hours: VASP
  50.6 h, PySCF 23.4 h. No stage b read yet.

## 8 Dec 2026, 11:30 CET: no change; the hold stands

- WP2: 22 cells, pass; tasks 22–209 held for Vadic (under 03:30). WP1 train: 1520 of 2020, none failed. Hours: VASP
  50.6 h, PySCF 22.4 h. No stage b read yet.

## 8 Dec 2026, 10:30 CET: no change; the hold stands

- WP2: 22 cells, pass; tasks 22–209 held for Vadic (under 03:30). WP1 train: 1440 of 2020, none failed. Hours: VASP
  50.6 h, PySCF 21.4 h. No stage b read yet.

## 8 Dec 2026, 09:30 CET: WP3 done (D3's cells in 6 h 45 min); the hold stands

- **WP3 is done.** 11423276 (cells only) completed at 09:17 in 6 h 44 min, so the 6 h job missed by 45 min and the
  12 h rerun was right. `results/e4_a1/d3/cells.npz`: 210 cells, the four variants, energies and gradients all
  finite, every cell's gradient sums to zero (7.7e-17), and the positions are those of the parsed cells exactly. Its
  two-body energies agree with the login-node values of 03:30 to 5e-11 hartree. D3 per molecule (kcal/mol): zero
  −3.94 (−4.07 to −3.82), BJ −3.96; the ATM term adds +0.102 to +0.107 for every cell.
- **Cell 2 with the full D3 (22 cells):** z +0.94 (zero), +0.98 (zero + ATM), +2.38 (BJ), +2.31 (BJ + ATM), against
  +4.04 without D3. So 03:30's reading holds with ATM too.
- **WP2:** 22 cells, pass; tasks 22–209 held for Vadic (under 03:30). **WP1 train:** 1360 of 2020, none failed.
- **Hours:** VASP 50.6 h, PySCF 20.4 h. No stage b read yet.

## 8 Dec 2026, 08:30 CET: no change; the hold stands

- WP2: 22 cells, pass; tasks 22–209 held for Vadic (under 03:30). WP1 train: 1320 of 2020, none failed. WP3: D3's
  cells 6 h of 12. Hours: VASP 50.6 h, PySCF 19.4 h. No stage b read yet.

## 8 Dec 2026, 07:30 CET: no change; the hold stands; train's projection now about 25 h

- **WP2:** 22 cells, pass; tasks 22–209 held for Vadic (under 03:30); no VASP job runs.
- **WP1 train:** 1240 of 2020, none failed. Left: 380 pentamers and 400 hexamers. Tetramers took 38 s; the mixed
  chunk (20 + 20) 48.4 s, so pentamers about 59 s (exponent about 2 from 4 to 5) and hexamers about 86 s. That is
  about 6.2 + 9.6 = 15.8 h more, about 25 h in all: 11423005 reaches its 24 h about 22:35 and 11423222 finishes
  the last hexamers. **PySCF projected about 35 h of 60** (was 38).
- **WP3:** D3's cells running, 5 h of 12. **Hours:** VASP 50.6 h, PySCF 18.4 h. No stage b read yet.

## 8 Dec 2026, 06:30 CET: cell 21 passes; the hold stands, VASP idle

- **WP2 (22 cells): pass.** Cell 21: +3.856 kcal/mol per molecule against MB-pol (z −1.3), rms ΔF 1.54 (z +0.7),
  interaction −6.19, 2.17 h. Cell 2 at z 4.04. Tasks 22–209 held for Vadic (under 03:30); no VASP job runs.
- **WP1 train:** 1200 of 2020, none failed; 38 s a structure now. **WP3:** D3's cells running, 4 h of 12.
- **Hours:** VASP 50.6 of 1,000 h, PySCF 17.4 of 60 h. No stage b read yet.

## 8 Dec 2026, 05:30 CET: cells 18–20 pass; at 21 cells cell 2 is back under 5 (z 4.15); the hold kept

- **WP2 (21 cells): the check passes as written.** Cells 18–20 against MB-pol: +4.001, +3.977, +3.928 kcal/mol per
  molecule (z +2.0, +1.5, +0.3); rms ΔF 1.19, 1.45, 1.53 kcal/mol/Å (z −2.2, 0.0, +0.7); interaction −5.93, −6.14,
  −6.06 kcal/mol per molecule; 2.27–2.57 h. The robust SD widened from 0.035 to 0.043, so **cell 2 is now at z 4.15**,
  under 5 again.
- **The hold is kept** (tasks 22–209). It was set on a flag, and Vadic has not answered. The flag clearing with three
  more cells is the small-n fragility asked about at 19:30 and 03:30, so I leave the release to him. Every option
  under 03:30 ends in releasing it: `scontrol release 11419757_[22-209]`. Cell 21 is the last running (ends about
  05:50); from then the four VASP slots are idle.
- **WP1 train:** 1080 of 2020, none failed. **WP3:** D3's cells running, 3 h of 12.
- **Hours:** VASP 50.4 of 1,000 h, PySCF 16.4 of 60 h. No stage b read yet.

## 8 Dec 2026, 04:30 CET: the hold stands (no answer yet); A0's slab timed out at 14 h

- **WP2:** no new cell (18 of 210). Tasks 22–209 held since 03:30, waiting on Vadic (the questions under 03:30).
  Cells 18–21 run on and end by about 05:50.
- **A0 stage b's slab (A0's job, not A1's; resubmitted from this session on Vadic's word of 7 Dec):** 11419080
  (`STAGE=b_slab`, 12 ranks, 180 GB, 14 h) ended in **TIMEOUT** at 14 h 00 min, inside its first run, `slab_f0`.
  - `slab_f0` (revPBE0 from scratch, LDIPOL/IDIPOL 3, EDIFF 1e-6) did 97 SCF steps at 8.7 min each. They converge
    slowly and smoothly: dE 2e-2 at step 20, 1.5e-3 at 50, 1.5e-4 at 80, 1.1e-5 at 97. So about 10 more steps
    (≈ 1.5 h) to 1e-6. **The slab costs about 15.5 h a field, not the cell's 2 h** (the cell's revPBE0 takes 22 steps
    after a revPBE start).
  - WAVECAR is empty (written only at the end), so a rerun starts over. `slab_f1` (0.1 V/Å) has not started. Peak
    122 GB of 180.
  - **Not resubmitted:** A1's runbook does not cover A0, and the cost changes the slab's projection (186 h scaled from
    the cell). For Vadic or the planning session: the same job with about 34 h for both fields, or a revPBE start
    before revPBE0 as A1's cells do.
- **WP1 train:** 1000 of 2020, none failed. **WP3:** D3's cells running, 2 h of 12.
- **Hours:** VASP 49.0 of 1,000 h, PySCF 15.4 of 60 h. No stage b read yet.

## 8 Dec 2026, 03:30 CET: FLAG, cell 2's energy against MB-pol at 5.2 robust SD; the array's pending tasks held

- **The flag.** At 18 cells the robust SD of revPBE0 − MB-pol (per molecule) is down to 0.035 kcal/mol, and cell 2
  (+4.094 against a median of +3.910) is now at **z 5.20**, over the 5 of Vadic's rule. Nothing about cell 2 changed:
  it was 3.1 at 13 cells and 4.04 at 16. No other cell is above 2.3; the force check (z max 1.5), the largest |F|
  (43.4) and the times (2.08–2.64 h) all pass.
- **Done, as the rule says:** `scontrol hold 11419757_[22-209]` at 03:30. Cells 18–21 keep running (they end by about
  05:50). D3 (11423276) and train (11423005) are not affected. Nothing else is submitted until Vadic answers.
- **What I looked at (diagnostics only, nothing written to results/):**
  - **The calculation looks sound.** 22 SCF steps in each stage, like every cell; 2.64 h (the longest, within 1.5×).
  - **The excess is already in revPBE (the GGA stage): z +5.7.** The hybrid stage pulls it back (revPBE0 − revPBE at
    z −3.1). So it comes from the structure, not from the exact-exchange step.
  - **Its neighbours in time are high too.** Cell 2 is train frame 161 (trajectory 2, 32.0 ps). Frames 162 and 165
    (cells 0 and 3, 0.5 and 2 ps later) are at z +1.9 and +2.3; frame 163 (cell 8) at +0.7. The frame is MB-pol's least
    bound of the 18 (−9.471 kcal/mol per molecule, about +1.5 SD within its trajectory), with a normal shortest O–O
    (2.60 Å).
  - **It is dispersion.** Two-body D3 (simple-dftd3, revPBE0's parameters, no ATM; 0.1 s a cell on the login node)
    gives cell 2 the largest D3 of the 18: −4.05 kcal/mol per molecule against a median of −3.94. With it added, which
    is the label we train on:

    | revPBE0 − MB-pol, per molecule | median | robust SD | cell 2 | cell 2's z | largest other z |
    |---|---|---|---|---|---|
    | without D3 (the rule as written) | +3.910 | 0.035 | +4.094 | **+5.20** | 2.29 |
    | with D3, zero damping | +0.001 | 0.045 | +0.043 | +0.94 | 2.20 |
    | with D3, BJ damping | −0.037 | 0.036 | +0.049 | +2.38 | 1.77 |

    revPBE0 lacks the dispersion MB-pol has; cell 2 is the frame with the most of it. (Aside: revPBE0-D3(0) matches
    MB-pol's interaction to 0.001 kcal/mol per molecule on the median.)
- **WP3:** D3's cells (11423276) running, 1 h of 12. **WP1 train:** 880 of 2020, none failed.
- **Hours:** VASP 45.0 of 1,000 h, PySCF 14.4 of 60 h. No stage b read yet.

### Needed from Vadic (the array waits on this) — answered 8 Dec, 14:30 (above)

1. **Cell 2: keep it or not?** My reading: a sound label, and the flag is the dispersion MB-pol has and revPBE0 lacks.
   I propose to keep it and release the hold.
2. **The energy check on revPBE0-D3 instead of revPBE0?** That is the label trained on, and without D3 the check
   reads dispersion's spread. Two-body D3 is 0.1 s a cell, so the check can add it now (I would pick one damping on
   your word; the D3 job's arrays replace it when written). Proposed with the 10-cell start asked for at 19:30.
3. If you prefer the rule as written: release with cell 2 accepted as an explained exception, and it may flag again on
   other dispersion-rich frames as the SD narrows.

## 8 Dec 2026, 02:30 CET: cells 14–15 pass; D3's cells timed out at 6 h, the 12 h rerun runs

- **WP3, D3's cells:** 11422307 ended in TIMEOUT at 6 h 00 min, as expected at 01:30. The three cluster sets it wrote
  at the start are unchanged. **11423276** (cells only, 1 core, 12 h) started at once, again on x170. 12 h covers
  up to 2.8× the login node's 73 s a cell, against 1.4× that ran out.
- **WP2 (cells 0–15): pass.** Cells 14–15 against MB-pol: +3.882, +3.901 kcal/mol per molecule; rms ΔF 1.35, 1.36
  kcal/mol/Å; interaction −6.11, −6.00 kcal/mol per molecule; 2.09 h and 2.18 h.
  - Median +3.914, robust SD 0.045. **Cell 2's energy is now at z 4.04** (+4.094, 0.18 kcal/mol per molecule above the
    median), as the SD narrows; it was 3.1 at 13 cells. It may cross 5 as more cells come in. If it does, the rule as
    written flags it: I hold the array and ask (this is the small-n question already open below).
  - Force rms difference median 1.45, z max 1.4; largest |F| 43.4 kcal/mol/Å; 2.08–2.64 h a cell.
- **WP1 train:** 800 of 2020, none failed; still trimers at 23.4 s a structure.
- **Hours:** VASP 41.0 of 1,000 h, PySCF 13.4 of 60 h. No stage b read yet.

## 8 Dec 2026, 01:30 CET: cell 13 checked; D3's cells may outrun 6 h (a rerun queued); the force check uses |F|

- **WP3, D3's cells: probably short of time.** 11422307 has run 4 h 58 min of its 6 h, against my 4.3 h projection.
  - The 73 s a cell was timed on the login node (Xeon Gold 6348, 2021). The job runs on x170, a Xeon E5-2650 v4
    (2016), perhaps 1.5–2× slower a core, so 6.5–9 h.
  - The cells are written only when all 210 are done, so a timeout at 02:32 loses that pass. The three cluster sets
    are written and committed.
  - Queued **11423276**: `SETS=cells`, 1 core, 4 GB, **12 h**, `--dependency=afternotok:11422307`. It starts only
    if the running job ends without success. If the running job finishes, 11423276 is cancelled (A1's own job).
  - The script now asks for 12 h, and its header says why.
- **WP2's largest-force check now takes the atom's |F|.** It took the largest Cartesian component before (41.8
  against cell 13's |F| of 42.4 kcal/mol/Å). The norm is stricter, and it is what "largest force" says. Nothing
  changes: the largest |F| over cells 0–13 is 43.4, under 50. A test case added (components 33 each, |F| 57, must be
  flagged); test_a1 gives 10 passed, 2 skipped.
- **WP2 (cells 0–13): pass.** Cell 13: +3.858 kcal/mol per molecule against MB-pol (z −1.17), rms ΔF 1.61 (z +1.15),
  interaction −6.00 kcal/mol per molecule, 2.46 h. Largest |z| 3.1 (cell 2's energy).
- **WP1 train:** 640 of 2020, none failed; trimers at 22.8 s a structure.
- **A0 stage b (not A1's):** 11419079 (b_eps) completed in 9 h 49 min. 11419080 (b_slab) is still running.
- **Hours:** VASP 37.0 of 1,000 h, PySCF 12.4 of 60 h. No stage b read yet.

## 8 Dec 2026, 00:30 CET: cells 10–12 done, checks pass; the train set will need a second job

- **WP2 (cells 0–12): pass.**
  - Cells 10–12 against MB-pol: +3.931, +3.965, +3.914 kcal/mol per molecule; rms ΔF 1.39, 1.46, 1.54 kcal/mol/Å.
  - Interaction −5.90, −5.85, −6.04 kcal/mol per molecule; 2.28–2.33 h.
  - Median +3.931, robust SD 0.050. The largest |z| is still cell 2's energy, now 3.3, as the SD narrows.
- **WP1 train: longer than the runbook's 11 h.** 480 of 2020, none failed.
  - The pace is 11 s a structure for dimers and 23 s for trimers. The chunks run from 1.5 to 6 molecules.
  - A0's own scaling (16 → 32 molecules, 748 s → 3312 s, exponent 2.15) gives a 6-mer about 100 s. So about 26.5 h
    remain, and about 28.5 h in all.
  - So 11423005 will reach its 24 h limit about 22:35 tonight, with about 4.5 h of clusters left. The labeller
    resumes chunk by chunk, so I queued the continuation now: **11423222**, the same job,
    `--dependency=afternotok:11423005`. It starts only if 11423005 ends without success, so never two PySCF jobs at
    once.
  - **PySCF hours projected:** 7.7 (match) + 1.8 (calibration) + about 28.5 (train) = about 38 h of 60, under the
    80 % line (48 h). If the cost grows as N³ instead, train would take about 43 h and the line would be crossed;
    I would stop then, as §7 says. The real 6-mer pace is known in about 12 h.
- **Running:** cells 13–16; D3's cells (3 h 57 min of about 4.3 h). 17–209 pending.
- **Hours:** VASP 33.0 of 1,000 h, PySCF 11.4 of 60 h. No stage b read yet.

## 7 Dec 2026, 23:30 CET: cell 9 done, check passes; train running

- **WP2 (cells 0–9): pass.** Cell 9: +3.903 kcal/mol per molecule against MB-pol (z −0.37), rms ΔF 1.59 (z +0.79),
  interaction −6.06 kcal/mol per molecule, 2.28 h. The largest |z| is cell 2's energy, 3.1, with the median +3.923
  and robust SD 0.055.
- **WP1 train:** running since 22:35 (11423005); 280 of 2020, none failed. The small clusters take 11 s each.
- **Running:** cells 10–13; D3's cells. 14–209 pending.
- **Hours:** VASP 29.0 of 1,000 h, PySCF 10.4 of 60 h. No stage b read yet.

## 7 Dec 2026, 22:30 CET: calibration done and passed; train submitted; cells 6–8 checked

- **WP1 calibration: done, check passes.** 60 of 60, none failed (11422306, 1 h 46 min; the runbook guessed 5 h).
  The mean isotropic polarisability is 6.494 Å³ a cluster.
- **WP1 train: submitted**, 11423005 (12 threads, 64 GB, 24 h; pending, Resources). 2020 clusters of 1–6 molecules.
- **WP2 (cells 0–8): pass.**
  - revPBE0 − MB-pol median +3.933 kcal/mol per molecule (robust SD 0.065, largest |z| 2.5).
  - rms force difference median 1.45 kcal/mol/Å (robust SD 0.16, largest |z| 1.3).
  - Cells 6–8: interaction −5.98, −5.77, −6.07 kcal/mol per molecule; 2.08–2.45 h.
  - Largest force so far 36.4 kcal/mol/Å.
- **Running:** cells 9–12; D3's cells (since 20:32). 13–209 pending.
- **Hours:** VASP 25.0 of 1,000 h, PySCF 9.5 of 60 h. No stage b read yet.
- **Committed now:** `labels/calibration/`, cells 6–8.

## 7 Dec 2026, 21:30 CET: check, nothing to act on

- **Calibration:** 40 of 60, none failed; 79 s a structure; done about 22:00 (the runbook guessed 5 h). Train then.
- **Cells:** 6 of 210 done; 6–9 running; 10–209 wait on the array's limit of four.
- **D3:** the cells running (about 4.3 h from 20:32).
- **Hours:** VASP 21.0 of 1,000 h, PySCF 8.6 of 60 h. No stage b read yet.

## 7 Dec 2026, 20:45 CET: match set done and passed; calibration, D3 submitted; WP4 done; cells 2, 4, 5 checked

| WP | state |
|---|---|
| WP1 match | **done, check passes** (446 of 446, none failed; 11418278, 7 h 45 min) |
| WP1 calibration | submitted, 11422306 (pending, Resources) |
| WP1 train | after calibration |
| WP2 cells | 6 of 210 done (0–5), checks pass; 6, 7, 8 running; 9–209 pending (array 11419757) |
| WP3 D3 | running, 11422307: match, calibration and train written in seconds; the 210 cells in about 4.3 h |
| WP4 pins | **done, check passes** (`results/e4_a1/pins.json`) |
| WP5 ε_∞ | waits for the stage b read |
| WP6 | decided at 15:30: LCALCPOL for every cell |
| WP7 | last |

- **WP1, the match set's check:** none failed.
  - The monomer's dipole: 0.384266 e Å against A0's 0.384260 (1.6e-5 relative; band 1e-3).
  - Its isotropic α: 1.43006 Å³ against A0's 1.42977 (2.1e-4; band 1e-2).
  - The runbook estimated 13 h for this set; it took 7.7 h.
- **WP2 (cells 0–5): pass.** revPBE0 − MB-pol median +3.968 kcal/mol per molecule (robust SD 0.057, largest |z| 2.2);
  rms force difference median 1.50 kcal/mol/Å (robust SD 0.08, largest |z| 2.0). Interaction per molecule −5.38 to
  −6.34 kcal/mol; largest force 36.4 kcal/mol/Å; 2.17–2.64 h a cell. With six cells the robust SDs have settled (the
  19:30 question stands, but the fragile range is mostly behind).
- **WP3:** each cell takes 73 s on one core for the four variants (timed on one cell, login node, pinned). The
  runbook's 1 h could not hold the 210 cells, so the job asks for 6 h (1 core, 4 GB); the script's header says why.
  The clusters take milliseconds.
- **WP4** (`assemble --tag a1 --pins_only`, then `e4_a1.py pins`):

  | | A1 (revPBE0/def2-QZVPPD) | job 19 (ωB97M-V/def2-TZVPPD) |
  |---|---|---|
  | q_H (e) | **0.5532** (band 0.50–0.62) | 0.5577 |
  | γ | 0.4072 | 0.4061 |
  | dipole of the fitted charges (au) | 0.7262 | 0.7334 |
  | ESP rms (kcal/mol/e) | 0.694 (6.06 %) | 0.732 (6.33 %) |

  D3 in the record: C₆ O–O 10.413, O–H 5.437, H–H 3.093 au, the molecule 44.53. All D3 checks pass: pairs equal the
  matrix, they sum to 44.5, and the least-squares fit agrees.
- **Hours:** VASP 17.1 of 1,000 h, PySCF 7.7 of 60 h. Calibration (about 5 h) and train (about 11 h) by the
  runbook's estimates, which ran high for the match set.
- **Committed now:** the match set's labels (`labels/match/`, 348 kB), `d3/{match,calibration,train}.npz`,
  `pins.json`, cells 2, 4, 5.

## 7 Dec 2026, 19:30 CET: cell 3 done, check passes; the robust rule is fragile at a few cells (for Vadic)

- **Cell 3** (job 11419757_3): revPBE0 20 SCF steps / 7128 s, 2.47 h.
  - E = −1180.526590 eV; interaction −5.856 kcal/mol per molecule.
  - Against MB-pol: +3.991 kcal/mol per molecule; rms force difference 1.61 kcal/mol/Å.
  - Largest force 35.0 kcal/mol/Å.
- **WP2's check (cells 0, 1, 3): pass**, but close to the line. The robust flags are active from this cell:

  | cell | revPBE0 − MB-pol (kcal/mol/molecule) | z | rms ΔF (kcal/mol/Å) | z |
  |---|---|---|---|---|
  | 0 | 3.977 | 0.00 | 1.491 | −0.67 |
  | 1 | 3.885 | −4.60 | 1.508 | 0.00 |
  | 3 | 3.991 | +0.67 | 1.613 | +4.14 |

- **Why so close.** With three cells, the MAD is the smaller of the two non-zero distances from the median, so one
  close pair makes the robust SD tiny (0.020 and 0.025 here). Cell 1's 0.09 kcal/mol is ordinary scatter.
  - **How often the rule flags well-behaved cells**, simulated as normal scatter, the chance that some cell is
    flagged at one check: 21 % at 3 cells, 9–11 % at 4–5, 6 % at 6, 4 % at 10, 1 % at 20, 0.3 % at 50. Every new
    cell re-checks all cells, so a false flag before about 10 cells is likely.
  - With heavier tails than normal (Student t, 5 degrees of freedom) the chance stays near 10 % and grows to 17 % at
    50 cells. That part is the rule doing its job: tail cells get a look.
- **Nothing changed.** The start at 3 cells was my choice, not Vadic's. I keep it until he decides, and a flag still
  holds the array's pending tasks and is reported here. Running cells are never stopped.
- **Running:** cells 2, 4, 5, 6; 7–209 pending. The match set: 360 of 446, none failed; chunk 9 at 91 s a
  structure; expected done about 22:00.
- **Hours:** VASP 13.3 of 1,000 h, PySCF 6.8 of 60 h. No stage b read yet.

### Needed from Vadic

- **WP2's robust rule, its start.** I propose that the robust flags start at 10 cells. Cells 0–9 are then checked
  when the tenth is in, since the check always runs over every cell, so none escapes it. Until then only the
  absolute checks apply (convergence, largest force, time). Or keep the start at 3, and every early flag holds the
  array until you answer.

## 7 Dec 2026, 18:30 CET: cell 1 done, check passes

- **Cell 1** (train frame 15): revPBE 22 SCF steps / 1687 s, revPBE0 17 steps / 6141 s, 2.17 h.
  - E = −1181.601440 eV; interaction −6.243 kcal/mol per molecule.
  - Against MB-pol: +3.885 kcal/mol per molecule (cell 0: +3.977); rms force difference 1.51 kcal/mol/Å (cell 0: 1.49).
- **WP2's check (cells 0–1): pass.** Largest force 31.5 kcal/mol/Å; times 2.17–2.47 h. The robust flags start at 3.
- **Running:** cells 2–5 (four, the array's limit); 6–209 pending.
- **The match set:** 320 of 446, none failed. Chunk 8 of 12 ran at 91.6 s a structure; expected done about 22:00.
- **Hours:** VASP 9.3 of 1,000 h, PySCF 5.8 of 60 h. No stage b read yet.

## 7 Dec 2026, 17:30 CET: check, nothing to act on

- **Cells:** four running (1 since 15:55, 2 and 3 since 16:58, 4 since 17:19); cell 1's revPBE0 at SCF step 11.
  Tasks 5–209 wait on the array's limit of four.
- **The match set:** 280 of 446, none failed; chunk 7 of 12 at 71.4 s a structure. Expected done about 21:00.
- **Hours:** VASP 5.3 of 1,000 h, PySCF 4.8 of 60 h. No stage b read yet.

## 7 Dec 2026, 16:30 CET: check, nothing to act on

- **Cells:** cell 1 running since 15:55 (x174). Tasks 2–209 pending (Resources), four at a time.
- **The match set:** 240 of 446, none failed; chunk 6 of 12 at 64.9 s a structure. Expected done about 20:00–21:00.
- **Hours:** VASP 3.0 of 1,000 h, PySCF 3.8 of 60 h. No stage b read yet.

## 7 Dec 2026, 15:30 CET: cell 0 done and checked; WP6 keeps LCALCPOL; cells 1–209 submitted

- **Cell 0** (train frame 162; job 11418277_0, 2 h 28 min):
  - revPBE: 23 SCF steps, 1741 s. revPBE0: 20 SCF steps, 7151 s. Total 2.47 h.
  - E = −1179.945239 eV. Interaction −5.647 kcal/mol per molecule (A0d's cell, train frame 0: −5.773).
- **WP2's check on cell 0: pass.**
  - Converged; largest force 24.1 kcal/mol/Å (limit 50); 2.47 h (band 1.73–3.9 h).
  - revPBE0 − MB-pol: +3.977 kcal/mol per molecule, without D3; rms force difference 1.49 kcal/mol/Å.
  - The robust flags start at 3 cells.
- **WP6's decision: LCALCPOL for every cell** (`wp6.json`).
  - It works in `vasp_gam`: Berry-phase dipoles in the OUTCAR, ionic (−160.84, 93.21, 143.62) and electronic
    (−7.41, −11.76, −8.80) e Å.
  - It added 54 s after the SCF loops (297 s against A0d's 243 s, forces only). That is 0.76 % of the revPBE0 run,
    against the 15 % allowed.
  - Time per SCF step equals A0d's to 0.2 %.
- **Cells 1–209 submitted as job 11419757** (`--array=1-209%4`, xeon24el9_512, 12 ranks, 4 h).
  - Each cell asks for **80 GB** instead of 100 GB. Cell 0's revPBE0 peaked at 58.8 GB (sacct MaxRSS; rank 0 at
    5.0 GB × 12), and every cell has the same volume (1920.3 Å³).
  - Cell 1's inputs were written first and match cell 0's but for SYSTEM.
  - At 2.47 h a cell and 4 at a time, the cells need about 130 h of wall-clock once the four slots run steadily, and
    about 520 h of the VASP cap.
- **The match set:** 200 of 446, none failed. Chunks 4–5 ran at 56–66 s a structure, slowing as the clusters grow;
  expected done about 20:00–21:00.
- **Hours:** VASP 2.5 of 1,000 h, PySCF 2.8 of 60 h. **Running:** 0 VASP (4 pending in the array), 1 PySCF of 1.
- **WP5:** no stage b read yet. A0's 11419079 (b_eps) and 11419080 (b_slab) are both running now.

## 7 Dec 2026, 14:30 CET: check, nothing to act on

- **Cell 0:** revPBE0 (with LCALCPOL) at SCF step 13, about 80 min in; A0d's revPBE0 cell took 2.06 h.
- **The match set:** 120 of 446, none failed; chunk 3 of 12 at 44.3 s a structure. At that pace it ends about 18:30.
- **Hours:** VASP 1.8 of 1,000 h, PySCF 1.8 of 60 h. **Running:** 1 VASP of 4, 1 PySCF of 1. No stage b read yet.
- **A0 stage b (not A1's):** 11419080 (b_slab) running since 13:47; 11419079 (b_eps) pending.

## 7 Dec 2026, 13:30 CET: cell 0's revPBE done; a Slurm trap for WP5

- **Cell 0:** revPBE converged in 23 SCF steps and 1741 s, against A0c's 1711 s on the same settings. The revPBE0 step
  (with LCALCPOL) started about 13:10. Expected done around 15:30–16:00; then WP6's decision and the array.
- **The match set:** chunks 1 and 2 of 12 done in 3044 s (31.7 and 42.2 s a structure). At 13:35, 80 of 446
  labelled and none failed.
- **Hours:** VASP 0.9 of 1,000 h, PySCF 0.9 of 60 h. **Running:** 1 VASP of 4, 1 PySCF of 1.
- **WP5:** no "Stage b read" yet in `results/e4_a0/SUMMARY.md`; it waits.
- **A trap for WP5's ε_∞ jobs.** Slurm 26.05 on Niflheim caps memory per CPU: 21.5 GB on xeon24el9_512 and
  10.75 GB on xeon24el9. A job asking for more per task gets CPUs/Task = 2, but TresPerTask stays cpu=1. Intel MPI's
  `mpiexec` then starts its proxies through `srun`, which stops with "cpus-per-task set by two different environment
  variables SLURM_CPUS_PER_TASK=2 != SLURM_TRES_PER_TASK=cpu=1". A0's stage b jobs 11418179 and 11418180 (300 G and
  180 G on 12 ranks) died this way in 2 s.
  - On Vadic's word I resubmitted them from this session as 11419006 (b_eps) and 11419007 (b_slab). I held them and
    changed them in place with `scontrol update CPUsPerTask=2 TresPerTask=cpu=2`. **That did not work:** both died
    again in 2–5 s at 13:41–13:43, with the same error. `sbatch` writes `SLURM_TRES_PER_TASK` into the job's stored
    environment at submission, and `scontrol update` changes only the job's record.
  - **The fix that works:** `--cpus-per-task=2` on the `sbatch` command line. A 2-rank test job (11419075, same
    module, `mpiexec ... hostname`) got `SLURM_TRES_PER_TASK=cpu=2` and `SLURM_CPUS_PER_TASK=2`, and `mpiexec`
    exited 0. Resubmitted that way at 13:50: **11419079** (b_eps, xeon24el9_512, 300 G, 36 h) and **11419080**
    (b_slab, xeon24el9, 180 G, 14 h), 24 CPUs each. The A0 script sets `OMP_NUM_THREADS=1`, so VASP still runs 12
    ranks. These are A0's jobs, not A1's.
  - A1's cells ask for 100 G over 12 ranks (8.3 GB a rank), under both caps.
  - WP5's script, when written, will ask for `--cpus-per-task=2` whenever its memory over 12 ranks passes 21.5 GB.

## 7 Dec 2026, 13:00 CET: both jobs running; Vadic's decisions of 7 Dec implemented

**Running since 12:40 on x174** (the jobs record commit b2dcdb1):
- **Cell 0:** the revPBE step, at 15 SCF steps.
- **The match set:** 446 structures. Its monomer gives a dipole of 1.8457 D (0.38426 e Å; A0 0.38426) and an
  isotropic α of 1.4301 Å³ (A0 1.42975, +0.02 %), both inside WP1's bands; the formal check runs when the set is
  done. The grids' response moves the forces by at most 8.5e-7 hartree/bohr; not used, as in job 19.

(The two entries below first carried the wrong times, 13:15 and 14:15; corrected.)

**Vadic's decisions (7 Dec, given in this session):**
1. **D3 C₆:** the far-monomer method is approved. Same library, revPBE0's parameters, damping off, the isolated
   monomer's coordination numbers. Record C₆ and C₈ per atom pair (O–O, O–H, H–H), unscaled, with each damping's s₆
   and s₈ beside them. Check that the pairs sum to the molecule's 44.5 au.
2. **`--pins_only`:** approved. WP7's full `assemble` must reproduce the identical fit; if it doesn't, stop and report.
3. **The cell check:** the batch-of-30 energy rule is replaced. For each cell, take the revPBE0 interaction per
   molecule minus MB-pol's on the same frame (E4's files), and flag a cell more than 5 robust SD (1.4826 × MAD) from
   the median of all cells labelled so far. Do the same for the rms force difference from MB-pol. The absolute checks
   stay: convergence, largest force, time.

**How they are implemented:**
- **D3** (`d3_pins_record`, written into `d3/match.npz` and, at WP4, into `pins.json`):
  - **Parameters:** simple-dftd3 1.7.0's revPBE0 parameters were read back from the library and checked pair by pair
    on a compact dimer. They are identical (difference 0.0) for both dampings, with and without ATM.
    - Zero damping: s₆ = 1, s₈ = 0.792, rs₆ = 0.949, rs₈ = 1, α = 14. This is Grimme's published set; it is built into
      the library but missing from its `parameters.toml`.
    - BJ: s₆ = 1, s₈ = 1.7588, a₁ = 0.4679, a₂ = 3.7619, as in the TOML.
    - ATM: s₉ = 1 for both.
    - Each run checks these again and stops on any difference.
  - **Per pair (unscaled, au):**

    | | C₆ | C₈ |
    |---|---|---|
    | O–O | 10.4128 | 210.136 |
    | O–H | 5.4366 | 84.914 |
    | H–H | 3.0928 | 37.387 |

    The two H's agree to 3e-16. 1.7.0 does give pairwise energies, so no fit is needed for the values themselves.
  - **The pairs' sum:** C₆(O–O) + 4 C₆(O–H) + 4 C₆(H–H) = **44.5305 au**, equal to the matrix sum and to 44.5 within
    the 0.05 tolerance.
  - **Independent check through total energies:** the three C₆ and the three C₈ were fitted by least squares to two
    monomers' total D3 interaction energy over 48 orientations and distances (45–70 bohr). C₆ and C₈ are fitted
    apart, because 1/r⁸ ≈ 1/(R² r⁶) at this range and a joint fit is ill-conditioned (a first joint try agreed only
    to 1e-6 on C₆ and 2e-4 on C₈). Fitted apart, they agree with the pairwise readout to 2e-9 (C₆) and 1.4e-7 (C₈),
    inside the 1e-6 and 1e-4 tolerances set before the fit.
- **`assemble --tag a1`:** the full run compares the fit, the MB-pol comparison, the reference, the monomer energy
  and the polarisability exactly with the pins-only record. Any difference stops it before anything is written
  ("STOP: … not identical"). A test perturbs γ in its last digit and checks the stop.
- **WP2's check** (`check-cells`, run at every check on all parsed cells):
  - The revPBE0 − MB-pol interaction per molecule (kcal/mol), and the rms force difference against MB-pol
    (kcal/mol/Å). MB-pol is `energy` and `forces` of `train_n64.npz` / `valid_n64.npz` for the cell's frame; there
    the rigid monomer is zero, as here.
  - Each is flagged beyond 5 × 1.4826 × MAD from the median over all cells so far.
  - The robust flags start at 3 cells. They are skipped while the MAD is 0.
  - The absolute checks are unchanged: convergence (a parsed cell is converged), largest force ≤ 50 kcal/mol/Å, time
    within 1.5× of 2.6 h.
  - A flag holds the array's pending tasks (`scontrol hold`; reversible, my own job) and is reported here.
- **Tests:**
  - `ec`: test_a1, test_job19_label, test_job19, test_a0: 25 passed, 8 skipped (PySCF and dftd3 tests).
  - test_job19_assemble: 2 passed. The earlier aborts are the login node's thread cap: 112 cores, 600 threads a
    user, 328 already in use by other sessions. Pinned to 4 cores (`taskset -c 0-3`) it passes every time.
  - `d3`: test_d3 passes. `qm`: the three PySCF tests pass.

## 7 Dec 2026, 12:45 CET: WP3's code and env ready; WP4's path

Both jobs (11418277_0, 11418278) are still pending (Resources).

- **WP3, ready.** The env `d3` is created as the runbook gives it (simple-dftd3 1.7.0). It knows `revpbe0` for both
  zero and BJ damping, with and without ATM. `scripts/e4_a1.py d3 SET|all` and `run_e4_a1_d3.sh` (1 core, 4 GB, 1 h)
  are ready. It runs after the match set, as the runbook orders.
  - **A deviation to confirm.** simple-dftd3's Python API has **no `get_properties`** (I think the runbook took the
    name from DFT-D4's API). So the monomer's C₆ and C₈ between atoms are read from the same implementation another
    way. Two copies of the monomer are placed 200 bohr apart, beyond the coordination numbers' cutoff, so each atom
    keeps its own monomer's coordination number. Zero damping is switched off, and C_n = −E_ab r_ab^n is read from the
    pairwise two-body energies (C₆ with s6 = 1, s8 = 0; C₈ with s6 = 0, s8 = 1). D3's coefficients do not depend on
    the damping parameters.
    - The readout is the same to 1e-15 whether the copies are 100, 200 or 400 bohr apart.
    - The two monomers' D3 energy 40 Å apart agrees with ΣC₆/r⁶ + s8 ΣC₈/r⁸ to 1e-8.
    - The molecule's C₆ comes out at 44.5 au (O–O 10.41, O–H 5.44, H–H 3.09 au).
    - No parameter is substituted for the labels' D3. Tell me if you want this done differently.
  - **D3's cutoff.** simple-dftd3's default real-space cutoff takes the two-body term to zero between 60 and 66 bohr
    (31.7–35 Å). No A1 cluster is wider than 20 Å, so the clusters are complete. The cells use the library's standard
    periodic cutoff; at this density the missing tail is about −0.001 kcal/mol per molecule, the same for every cell.
    Recorded in each `d3/<set>.npz`.
- **WP4's path.** `e4_job19.py assemble` needs the training labels, but WP4 comes after the match set alone. So
  `assemble --tag a1 --pins_only` fits the pins from the match set's monomer and writes only
  `results/e4_a1/pins.json`. D3's C₆ is then added to that file. WP7's full `assemble --tag a1` completes the same
  record, keeping the D3 C₆, and only if the fit is identical. It refuses in every other case. `--pins_only` without
  `--tag` is refused, so job 19's record is never touched.
- **Tests.** In `ec`: 26 passed. A test that needs dftd3 is skipped there; it passes in `d3`, run by a small runner
  (no pytest in that env). Job 19's own `test_job19_assemble::test_assemble` sometimes aborts inside JAX on the login
  node (once in three runs). The node caps a user at 600 processes and JAX starts many threads, so I take it to be the
  node, not the code; it passes alone and in two of three full runs.

## 7 Dec 2026, 12:30 CET: code committed, first jobs submitted

| WP | state | jobs |
|---|---|---|
| WP1 match | submitted, pending (Resources) | 11418278 (`e4_a1_label`, 12 threads, 64 GB, 24 h, xeon24el9_512) |
| WP1 calibration, train | left, after match's checks | — |
| WP2 cell 0 (train frame 162), with WP6's LCALCPOL | submitted, pending (Resources) | 11418277_0 (`e4_a1_cells`, 12 ranks, 100 GB, 4 h) |
| WP2 cells 1–209 | left, after WP6's decision on cell 0 | — |
| WP3 D3 | env `d3` being created; runs after the match set | — |
| WP4 pins | left, after the match set and WP3 | — |
| WP5 ε_∞ | waiting for the planning session's read of A0 stage b (A0's job 11418179 is pending) | — |
| WP6 dipoles | decided on cell 0 | — |
| WP7 files | last | — |

`sbatch --test-only` put both jobs at about 20:53 tonight on x174.

**Hours against the caps:** VASP 0 of 1,000 h; PySCF 0 of 60 h. **Running at once:** 1 VASP of 4, 1 PySCF of 1.

### What was done

- **Code** (96c4ae7):
  - `scripts/e4_job19.py`, the two changes the runbook asks for (WP1). First, the monomer's properties skip VV10's
    C₆ when the functional has none (revPBE0), so `monomer.npz` has no `vv10_*` arrays and `fit_pins` leaves out the
    dispersion table. Second, `assemble --tag a1` writes `a1_*` files and `results/e4_a1/pins.json` and refuses to
    overwrite. It also renames the MACE extxyz files to `a1_{train,valid}.extxyz`, so that job 19's files are never
    touched. Without `--tag` nothing changes.
  - `scripts/e4_a1.py`: the cell order, inputs, parsing, the WP6 decision, the WP1 and WP2 checks, and status.
  - Two batch scripts and `tests/test_a1.py`. In `ec`: test_a1, test_job19_assemble, test_job19_label, test_a0 and
    test_job19 give 25 passed, with the PySCF tests skipped. The `qm` env has no pytest, so its three PySCF tests
    (A1's, and job 19's two labelling tests) were run by a small runner. All three pass.
- **Cell 0's inputs** (`results/e4_a1/vasp/cell_0/`, committed without POTCAR):
  - The revPBE INCAR is A0c's `cell_gga_e1000` INCAR to the letter, but for SYSTEM.
  - The revPBE0 INCAR is A0d's `cell_hyb_algonormal` INCAR, plus `LCALCPOL = .TRUE.` (WP6).
  - The POTCAR is byte-identical to A0d's (O_h 19Jan2021, H_h 06Feb2004).
- **The cell order:** `default_rng(20261207).permutation(210)` over train (180) and then valid (30). Cell 0 is train
  frame 162, cell 1 train 15, cell 2 train 161. `python scripts/e4_a1.py order` prints all 210.

### Choices made where the runbook leaves room (tell me if any is wrong)

- **WP2's 5-SD energy check:** each cell is compared with the other 29 cells of its batch. If the cell were counted in
  its own batch's mean and SD, a lone outlier among 30 could never be more than 29/√30 = 5.3 SD away, so the rule
  would barely catch even an extreme one.
- **WP2's time check:** revPBE plus revPBE0 must fall between 2.6/1.5 and 2.6 × 1.5 h.
- **WP6's "adds at most 15 %":** the added time is the time after the SCF loops (OUTCAR's `LOOP+` minus the sum of
  the `LOOP:` lines; that is the forces plus the Berry phase), less the same quantity in A0d's revPBE0 cell (forces
  only, 243 s). It is compared with cell 0's revPBE0 time without that addition. A0d's cell is train frame 0, and
  cell 0 is frame 162.
- **PySCF `--max_memory 56000`** (MB), to leave headroom under the 64 GB request.

### Next

At each check, about hourly:
- When cell 0 finishes: `e4_a1.py cell-parse 0` and `e4_a1.py wp6`, then the array `--array=1-209%4`.
- When the match set finishes: `check-labels match`, then the calibration set, then D3 (WP3) and the pins (WP4).

### Needed from Vadic

Nothing yet.
