# Preprint: CELLI, predictions written before the run (exploratory)

*7 Dec 2026, written before any run of CELLI on the test systems. By §5 of `preprint/more_models_prereg.md` (90fb39a),
anything added after that registration, CELLI included, is exploratory, and the paper labels it so. That note also says
CELLI's trained models are not released; that was wrong. They are in the authors' repository, github.com/tummfm/celli
(commit 75b8652, MIT; weights in Git LFS), found on 7 Dec after Vadic asked.*

## What was seen before this was written

- The code (`external/chemutils/chemutils/models/allegroQeq/model.py`, `external/chemtrain/jax_md_mod/custom_electrostatics.py`):
  CELLI is charge equilibration on learned electronegativities, hardnesses and Gaussian radii from Allegro features,
  solved directly with one Lagrange multiplier for the total charge of the whole structure
  (`mult = (sum(sol[:, 0]) - total_charge) / sum(sol[:, 1])`), then the charges are embedded back into the features
  and a learned correction is added to the electrostatic energy. The Coulomb term is a Gaussian-shielded pair sum with
  a multiplicative switch, exactly 1 below its onset; with `coulomb_cutoff = "max"` the onset is 1.1 times the extent
  of the evaluated set, so every pair is included unswitched.
- The models: `examples/spice/models/SPICE_Allegro_Qeq` (CELLI) and `SPICE_Allegro_Local` (the same Allegro without
  the charge layer, `exclude_electrostatics = true`), trained on four SPICE 2.0.1 subsets (PubChem, amino-acid ligands,
  dipeptides, DES370K); r_cutoff 0.5 nm; weights float32. The normalisation `varepsilon` is a trained parameter, so
  the training set's neighbour count is not needed. Units nm and kJ/mol.
- No energies of any structure had been computed when this was written.

## What runs (`preprint/celli_tests.py`, float64)

The SpookyNet structures: job 17R's eight different and three identical pairs (4 orientations), job 17's water
clusters (8 + 8, 16 + 16), at 30, 100, 1000 and 10^4 A; the eight molecules alone in 8 orientations. Total charge 0.
Both models. Each fragment alone is evaluated at the coordinates it has in the pair.

## Predictions

- **C1.** CELLI fails separability for the different molecules, rms at 1000 A above 1e-3 kcal/mol (about 90 %), with
  a net charge on A that does not vanish at 10^4 A (about 90 %).
- **C2.** The three identical controls pass, each at most 1e-4 (about 80 %).
- **C3.** The water clusters fail, pooled rms above 1e-3 (about 65 %: two clusters of the same liquid differ little in
  electronegativity).
- **C4.** The local twin passes everything, to rounding (about 95 %).
- **C5.** Both pass rotation, spread at most 1e-6 (about 80 %).
- No prediction for the size of the residual or for whether Eq. (3) of the paper (classical QEq's limit) describes it.
