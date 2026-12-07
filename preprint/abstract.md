# Abstract (draft 1, 5 Dec 2026)

Working title: Size consistency of learned long-range electrostatics: label-free tests and a class theorem

Machine-learned interatomic potentials with long-range electrostatics are judged by their energy and force errors
against reference data. These errors cannot show whether a model meets requirements that hold for every correct one.
We test three that need no reference: two neutral fragments far apart stop interacting; two radicals pulled apart end
with one unpaired electron each; and a lone molecule's energy does not depend on its orientation. The MACE-POLAR-1
foundation models (S, M and L) fail the first two. Two different neutral molecules 1000 Å apart still interact by
0.004 to 0.04 kcal/mol (rms over eight pairs), more than the true interaction beyond 20 to 30 Å. Two different radicals
pulled apart in their triplet keep up to 40 kcal/mol, with the unpaired electrons shared out between them. Identical
fragments separate exactly. In M and L a lone water molecule's energy also varies with its orientation, by
6 × 10⁻³ kcal/mol. Every charge-equilibration model we trained fails separability, and fine-tuning on our reference
made it worse. A short proof predicts these failures from the model class alone. Any model that shares a structure's
total charge and spin over all its atoms, with weights normalised over the whole structure, is not size-consistent.
Separated fragments keep charge and spin states set by the whole structure. Identical fragments escape only by
symmetry. MACE-LES separates, but its latent charges, which are not constrained to sum to zero on a neutral molecule,
leave a 1/R tail. Charges fixed per fragment pass all three tests by construction, but then no charge can move between
fragments. These tests take minutes and can be added to any benchmark.

(About 240 words.)

## Notes for Vadic

- **Every number traces to a file:**
  - "0.004 to 0.04": the hetero-pair pooled rms, L 0.0043 to S 0.043 (`results/preprint/verify.json`, job 17R).
  - "beyond 20 to 30 Å": the plan's 30 Å comparison of M against ωB97M-V.
  - "up to 40": M's CH₃ + H, +39.9 (`radicals.json`).
  - "6 × 10⁻³": M 6.0 × 10⁻³ and L 5.7 × 10⁻³ (job 17R).
- **Left out on purpose:**
  - The NaCl singlet: it depends on the convention and goes to the supplement.
  - Our model: the abstract says "charges fixed per fragment", the Proposition 4 class. Under the default decision
    our model gets one paragraph in the body.
  - The MACE-POLAR authors' open question: it fits better in the introduction's first paragraph than in an abstract.
- **Open:**
  - "Every charge-equilibration model we trained" is four PolarMACE runs plus the fine-tuned M. If AIMNet2 is added,
    this sentence becomes the class claim.
  - The last sentence may oversell "minutes" for L's charging check (about 8 minutes). The three tests themselves
    are minutes per model on a CPU.

## Added 5 Dec 2026 (evening): the MACE-LES tail (exploratory)

- "Every MACE-LES model that we tested, including the released MACELES-OFF, leaves a spurious 1/R tail":
  job 19's six models to 10^4 A (`results/preprint/les_sweep/`, Slurm 11406250, `run_preprint_les_sweep.sh`), slopes
  -1.00 to -1.24 from 1000 to 10^4 A; job 18's four (`results/e4_job17q/`), -0.97 to -1.63 from 200 to 1000 A.
- "even two identical methane molecules repel each other": MACELES-OFF (S) as released
  (`results/preprint/les_chem/MACELES-OFF_small_converted.npz`, Slurm 11406257, `run_preprint_macelesoff.sh`):
  CH4 net latent charge -0.0258 e; CH4-CH4 2.16e-3 kcal/mol at 100 A, 2.19e-4 at 1000 A (= 332 Q^2/R).
  Water clusters: `results/preprint/les_sweep/MACELES-OFF_small_converted.npz` (Slurm 11406264), 1.9e-4 at 1000 A.
- "in droplets of methane the charges add up until the energy is no longer extensive": `preprint/methane_droplets.py`,
  `run_preprint_droplets.sh`; `results/preprint/les_droplets/methane_MACELES-OFF.npz` (N 1-512, Slurm 11407280) and
  `_1024.npz` (Slurm 11407278). E/N relative to isolated molecules: -1.080 (256), -1.067 (512), -0.983 (1024) kcal/mol;
  Q_tot -8.98 e at 1024; interior molecules -0.005 e.
