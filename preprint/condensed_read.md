# Preprint: the condensed-phase and forces test, read (registered in 8c95450)

*7 Dec 2026. Registration: `preprint/condensed_prereg.md` (8c95450, 03:59 on 7 Dec), before any run on the registered
systems. Runs: Slurm 11415200–11415204 (S, M, AIMNet2-NSE 0–3, L's C; the read stage), L's V test timed out at 3 h in
11415202 and was rerun one molecule a job, 11416037–11416039 (`results/preprint/condensed/l_split/`). Outputs:
`results/preprint/condensed/*.json`, `summary.json` from the read stage (`baselines/mace/preprint_condensed.py read`).
In the paper: Sec. "In periodic water, the answer depends on the box", Fig. `fig_condensed` (`preprint/make_figures.py
--only fig_condensed`), Table 1, the theory section's direct check (V4), and the supplement's registration table.*

## What changed after the registration

Only plumbing, nothing that §5 of the registration fixes: after 11415202 ran out of time (V's results reached the JSON
only at the very end), `preprint_condensed.py` writes each finished step as it comes and takes `--mols` to split V by
molecule; `run_preprint_condensed.sh` passes `EXTRA` through. The frames, the radical's site, the clash radius, the
supercells, molecules, spectators, distances, models and thresholds are as registered.

## Predictions and outcomes (every one held)

Largest box: (2,2,2), 512 molecules, for MACE-POLAR-1; (3,3,3), 1728, for AIMNet2-NSE (fixed in §0 of the
registration). Two water frames (seeds 0 and 1) per model. Energies in kcal/mol.

| | prediction | outcome |
|---|---|---|
| C1a | s_R changes by > 0.01 in every model, both frames (about 75 %); ≥ 0.1 in one model of each family (about 60 %) | holds: \|Δs_R\| 0.12–0.49 (MACE-POLAR-1), 0.11–0.22 (AIMNet2-NSE) |
| C1b | \|δBDE\| > 0.5 in every model, both frames (about 70 %); ≥ 1 in one model of each family (about 65 %) | holds: 0.54–8.1 (MACE-POLAR-1; L seed 1 is the 0.54), 1.6–21.4 (AIMNet2-NSE) |
| C2 | max(\|δΔE\|, \|δΔE‡\|) > 0.5 in every model, both frames (about 65 %); ≥ 1 per family (about 60 %) | holds: 2.1–19.7 (MACE-POLAR-1), 10.4–64.1 (AIMNet2-NSE) |
| C3 | the replication check holds in every model (about 85 %) | holds: 0 (MACE-POLAR-1), at most 9.8e-4 per copy (AIMNet2-NSE) |
| V1 | the largest spurious force at 10⁴ Å > 1e-3 eV/Å, every model and molecule (about 85 %) | holds: smallest of the largest 0.075 (MACE-POLAR-1), 0.088 (AIMNet2-NSE); largest 1.14 and 2.29 eV/Å |
| V2 | some radical at 10⁴ Å shifts some frequency by > 1 cm⁻¹, every model and molecule (about 80 %) | holds: smallest of the largest 20 and 155 cm⁻¹; largest 279 and 490 cm⁻¹ |
| V3 | per family, a force ≥ 0.05 eV/Å or a shift ≥ 10 cm⁻¹ (about 85 %) | holds |
| V4 | Proposition 1 reproduces the force in S, M and L (about 85 %) | holds: rms difference 2.7e-5, 2.5e-5, 6.7e-5 eV/Å against rms forces 0.099, 0.055, 0.140 (0.03–0.05 %) |

## Seen in the run, not predicted

- The radical is already wrong in the 64-molecule box: s_R = −0.52 (S), about 0 (M, L), 0.35–0.68 (AIMNet2-NSE),
  where the exact value is about 1. In S it reaches −1.0 at 512 molecules.
- A single doubling, 64 → 128 molecules, shifts δBDE by up to 8.0 (MACE-POLAR-1) and 10.4 (AIMNet2-NSE), and R1's
  reaction energy or barrier by up to 7.5 and 28.7.
- In AIMNet2-NSE the shifts still change by up to 6.6 between 512 and 1728 molecules (R1's reaction energy, member 2,
  frame 1): no box tested is converged.
- A spectator H₂O (closed shell) at 10⁴ Å exerts up to 0.003 eV/Å (MACE-POLAR-1) and 0.085 eV/Å (AIMNet2-NSE).
- At 25 Å the forces and frequency shifts are of the same size in AIMNet2-NSE; MACE-POLAR-1 S shows a frequency shift
  of up to 1068 cm⁻¹ at 25 Å, not traced. The re-optimisations with the spectator present often did not converge in
  400 steps (the spurious force includes a net force on the molecule, which BFGS follows), so the bond-length and
  angle changes are not reported in the paper.
