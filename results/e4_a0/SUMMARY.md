# Phase A, A0 stage a: revPBE0 in VASP and PySCF (5 Dec 2026)

Plan: `notes/e4-a0-plan.md` (v0.0.51, bands fixed before any run). Full read: `read.txt` / `read.json`
(`python scripts/e4_a0.py read`). Stage b (ε_∞, the slab at 0 and 0.1 V/Å) is not in this commit.

## Runs

- VASP 6.5.1-intel-2025b, standard PBE PAW (O 08Apr2002, H 15Jun2001), job 11406172 on xeon24el9 (12 ranks, 60 GB,
  2 h 30 min; peak 47 GB, cluster6). All 13 stage-a calculations finished. POTCARs are not committed (VASP licence).
- PySCF 2.15.1 (conda env `qm`), job 11406159 (12 threads, 15 min, peak 10.7 GB).

## Readings

1. **Cutoff** (revPBE, 64-molecule cell, against 850 eV, kcal/mol per molecule; forces' rms kcal/mol/Å):
   400 eV +0.244 / 0.650; 550 eV +0.326 / 0.123; 700 eV +0.062 / 0.038.
   revPBE0 PRECFOCK Fast against Normal: −0.0047 per molecule, forces 0.128, 3.66× faster.
   revPBE0 costs 12.1× revPBE on the cell (Normal 3402 s, 14 SCF steps, 12 ranks).
2. **The two codes** (§3 bands): outside the bands in both bases.

   | | VASP 550 eV | PySCF TZVPPD | PySCF QZVPPD | band |
   |---|---|---|---|---|
   | dimer interaction / molecule | −0.1153 | −0.0702 out | −0.0715 out | ≤ 0.02 |
   | cluster6 interaction / molecule | −1.8728 | −1.8074 out | −1.7973 out | ≤ 0.02 |
   | dipole (e Å) | 0.3894 | 0.3849 out | 0.3843 out | ≤ 1 % |
   | α_zz (Å³) | 1.4436 | 1.4143 out | 1.4255 ok | ≤ 2 % |

   VASP's own cutoff (dimer 550 vs 750 eV): 0.0037 kcal/mol per molecule, PASS.
   **By the registered rule: the clusters move to VASP.**
3. **Cost:** Phase A's periodic set projected at 440 h on 12 cores (slab and ε_∞ estimated from the cell until stage b).

**Note (not a registered reading):** PySCF barely moves from TZ to QZ (dimer 0.001, cluster6 0.010 kcal/mol per
molecule; dipole 0.15 %), so the gap to VASP looks like a difference between the codes (PAW, box) rather than basis
incompleteness.

## Fixes made while running (5 Dec)

- `scripts/e4_a0.py`: an f-string reusing its quotes (Python 3.12 only) broke `structures` under the env's 3.11.
- Batch scripts (local `run_e4_a0_vasp.sh`, `run_e4_a0_pyscf.sh`, not tracked): `module use
  /home/modules/energy/modules/all` before loading VASP; `mpiexec ... < /dev/null` (Intel MPI read the rest of the
  stage list from stdin, so the loop stopped after one calculation); PySCF from the `qm` env (not in `ec`).
- A first stage-a job (11406151) ran `bulk_gga_e400` in the same directory as a smoke test; its outputs were deleted
  and the calculation rerun in 11406172.

## Exploratory check after the verdict (read 6 Dec; plan §5, not a registered reading)

Job 11407574 on xeon24el9 (12 ranks, 140 GB requested, 2 h 25 min; peak 110 GB, hard/cluster6), at 2d9eddd. All 10
calculations finished (`logs/e4_a0_paw_11407574.out`). Read by `python scripts/e4_a0.py read` (`read.txt`,
`read.json` → `exploratory`). The registered reading above is unchanged.

| | VASP std 550 eV, 20 Å | VASP std 550 eV, 25 Å | **VASP hard 1000 eV, 20 Å** | PySCF TZVPPD | PySCF QZVPPD | band |
|---|---|---|---|---|---|---|
| dimer interaction / molecule | −0.1153 | −0.1143 | **−0.0718** | −0.0702 | −0.0715 | ≤ 0.02 |
| cluster6 interaction / molecule | −1.8728 | −1.8722 | **−1.7901** | −1.8074 | −1.7973 | ≤ 0.02 |
| dipole (e Å) | 0.3894 | 0.3894 | **0.3839** | 0.3849 | 0.3843 | ≤ 1 % |
| α_zz (Å³) | 1.4436 | — | **1.4403** | 1.4143 | 1.4255 | ≤ 2 % |

- **(a) the hard sets (O_h, H_h): inside every band against both bases.** Against TZVPPD: dimer 0.0017, cluster6
  0.0173 kcal/mol per molecule, dipole −0.26 %, α_zz +1.84 %. Against QZVPPD: 0.0004, 0.0072, −0.10 %, +1.04 %.
  So against TZVPPD, cluster6 and α_zz pass with little margin; against QZVPPD the margin is wide. VASP's own cutoff
  with the hard sets: the dimer at 1000 against 1300 eV differs by 0.0004 kcal/mol per molecule.
  `read` prints "if these settings were adopted: clusters in PySCF at def2-tzvppd".
- **(b) the 25 Å box moves no number by more than half its band:** dimer +0.0009, cluster6 +0.0006 kcal/mol per
  molecule, dipole +0.01 %. So the box is not part of the gap.
- **So the gap was the standard PAW sets.** By §5's branch fixed before the check: proposed to Vadic, VASP with the
  hard sets for the periodic labels and the clusters in PySCF. If adopted, the cells' cutoff scan and cost are redone
  with the hard sets. Not decided here.
- **Cost of the hard sets** (12 ranks, 20 Å box): cluster6 0.57 h against 0.18 h with the standard sets at 550 eV
  (3.2×), monomer and dimer 2.1–2.3×. Peak memory 110 GB (cluster6), against 47 GB. The 440 h projection above uses
  the standard sets.

Stage b: a first attempt (job 11407254, ε_∞) was cancelled after 9 min on 5 Dec, before the check was sent. Its
`bulk_eps` is unfinished and not read or committed; the slab has not run.

## A0c: the hard sets on the cell, and the basis check (read 6 Dec; plan §6, rules fixed before the runs)

Read by `python scripts/e4_a0.py read` (`read.txt`, `read.json` → `a0c`), with §6's rules (`BANDS_A0C`) as registered
in 8044d81.

### Runs

All on xeon24el9_512, 12 ranks (VASP) or 12 threads (PySCF), 140 / 120 GB requested. Peak memory is sacct's MaxRSS.

- **PySCF** job 11411278 (x174, 19 min, peak 54 GB): the monomer and the 16-molecule cluster cut from training cell
  frame 1, density fitted, def2-TZVPPD (1184 functions, 373 s) and def2-QZVPPD (2112 functions, 748 s).
- **VASP stage a** (O_h 19Jan2021, H_h 06Feb2004), all 14 calculations finished, logs in `logs/`:
  - 11411277 (x174): cell_gga_e800, monomer_gga_e800, cell_gga_e1000, then cancelled at 50 min to split the rest
    over three jobs. monomer_gga_e1000 had run about 20 s and was rerun from scratch in 11411395.
  - 11411395 (x179, 2 h 01, peak 26 GB): monomer_gga_e1000, then cell and monomer at 1200 and 1400 eV.
  - 11411396 (x179, 2 h 48, peak 60 GB): the revPBE0 cell, PRECFOCK Normal.
  - 11411397 (x169, 1 h 48, peak 73 GB at cluster6_e800): the revPBE0 cell with Fast, monomer_fast, then the monomer,
    the dimer and cluster6 at 800 eV.
  - The split only changes which job ran a calculation: the same script and 12 ranks each, from the lists
    `vasp_hard_cell/stage_a_{scan,normal,fast}.list`, which cover stage_a.list's remaining 11 exactly. Both revPBE0
    cells start from cell_gga_e1000's wavefunctions, as planned. The jobs report later local commits (d396157,
    845bab2), which touch only `preprint/`, `baselines/mace/preprint_fukui.py` and `results/preprint/`.
  - monomer_gga_e1000's log has "WAVECAR not read ... random wavefunctions": the cancelled job had left an empty
    WAVECAR. It starts from random wavefunctions, like every other GGA run, and took 26 SCF steps, like the other
    monomers.
- Committed: `vasp_hard_cell/` inputs, lists, OSZICAR, OUTCAR and vasp.log for stage a. No POTCARs, no binaries.
  Stage b's directories (cell_eps, slab_f0, slab_f1) have not run and are not committed.

### Readings

1. **The cutoff: 1000 eV.** revPBE, cell and monomer, against 1400 eV (interaction per molecule, kcal/mol; molecules'
   net forces rms, kcal/mol/Å; band 0.005 / 0.1):

   | ENCUT | Δ interaction | net forces | atomic forces | hours | |
   |---|---|---|---|---|---|
   | 800 eV | −0.0253 | 0.040 | 0.049 | 0.30 | outside |
   | 1000 eV | +0.0027 | 0.011 | 0.053 | 0.48 | inside |
   | 1200 eV | +0.0031 | 0.015 | 0.010 | 0.70 | inside |
   | 1400 eV | 0 | 0 | 0 | 0.94 | reference |

   The clusters' revPBE0 interactions at 800 against 1000 eV are inside (dimer −0.0010, cluster6 −0.0049), but 800 eV
   fails on the cell, so by the rule 1000 eV.
2. **PRECFOCK: Normal.** Fast against Normal on the cell at 1000 eV: +0.0222 kcal/mol per molecule, net forces 0.243,
   atomic 0.141 kcal/mol/Å. Both are outside. Fast is 2.50× faster (4041 s against 10089 s, 16 SCF steps each). With
   the standard sets at 550 eV Fast had been −0.0047, 0.128 (stage a above).
3. **The basis: def2-QZVPPD.** On the 16-molecule cluster TZVPPD gives −4.1240 and QZVPPD −4.1074 kcal/mol per
   molecule. The difference, 0.0166, is outside 0.013. By the rule, QZVPPD's cost on the larger test clusters is
   measured before the labels. On this cluster it was 2.0× TZVPPD's time.
4. **Cost.** The revPBE0 cell with Normal takes 2.80 h on 12 ranks: 5.9× the revPBE cell at 1000 eV, and 3.0× the
   standard sets' 0.94 h. Phase A's periodic set is projected at **1307 h** on 12 cores (bulk 841, slab 186, field 56,
   ε_∞ 224), against 440 h with the standard sets. The slab and ε_∞ are scaled from the cell until stage b measures them.

### Next

Stage b (ε_∞, the slab at 0 and 0.1 V/Å) with the hard sets at 1000 eV. Its inputs were written with Fast, so they have
to be written again with `--precfock_b Normal` before sending it. 10 h was the estimate with Fast. With Normal the
revPBE0 cell took 2.5× longer, so the time limit is sized from that.

## Stage b read (10 Dec 2026, the planning session; `e4_a0.py read` as pasted by Vadic)

The hard sets at 1000 eV, PRECFOCK Normal, ALGO Normal, as A1's cells (plan §§6-7).

- **epsilon_inf** of the 64-molecule cell (LCALCEPS, vasp_std at Gamma): 1.7166, the diagonal's mean. A1's WP5 on 20
  training cells: 1.7168 (1.7136-1.7193). Its run took 9.82 h on 12 ranks (WP5's reference).
- **The slab:** the same cell with 15 A of vacuum added along z, the dipole correction (LDIPOL, IDIPOL = 3) and EFIELD
  0 and 0.1 V/A. The field moves the dipole by **dmu_z = +0.375 e A**. With the O layer's thickness as the slab's,
  1 - 1/eps_perp = dmu / (A d eps_0 E) gives **eps_perp,eff = 1.557**, below the bulk's 1.717. The difference is the
  interface's weaker perpendicular response, and partly how d is defined. Models are compared on dmu itself (T4),
  never on eps_perp.
- **Cost:** a slab run takes about 16.9 h on 12 ranks (the projection's 508 h for 30 slabs), six times a bulk cell.
  Phase A's periodic set as first planned (300 bulk, 30 slabs, 20 field, 20 eps) projects at 1389 h. T4 is resized in
  `notes/e4-a2-registration.md`: 64 molecules only, 20 runs.
- Not run and not needed: the standard sets' stage b (`vasp/slab_f0`, `slab_f1`, `bulk_eps`), superseded on 6 Dec by
  the hard sets.
