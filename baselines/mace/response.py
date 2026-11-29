"""A trained MACE model's dipole and response to a uniform field on open frames (E4 job 17P, v0.0.49).

    python baselines/mace/response.py <run>.model data/e4/job17p_response.extxyz [--tag job17p] [--out <npz>]

Runs in the mace-polar env (a clone of mace-les with graph_longrange; run_e4_job17p.sbatch). Open frames only (pbc F F
F): a structure's dipole is defined there. For each frame, in the file's order:
  - energy (eV) at zero field;
  - dipole (e A):
      PolarMACE: its "dipole" output (its charges' and atomic dipoles' sum, with its own origin);
      MACE-LES: its latent charges' sum q_i r_i (LES's charges are in e: its Coulomb constant is 14.40 eV A), the
        quantity baselines/mace/train_dipole.py trains;
      a model without either: NaN;
  - polarisability (A^3), clamped nuclei:
      PolarMACE: alpha = -d mu / d f, f its external field (V/A: its energy gains f . mu, so f is minus the electric
        field), by autograd (mace's compute_polarizability, method "dipole"), times 14.3996 (1/(4 pi eps_0) in eV A / e^2:
        e A^2 / V to A^3); and the same from its energy (method "energy", -d^2E/df^2) beside, which equals it only if the
        model's dipole is its energy's field derivative;
      any other model: zero by construction (no field enters it);
  - the atoms' charges (e): PolarMACE's "charges", MACE-LES's latent charges; empty for a model without.
Writes <model without .model>_<tag>.npz: <stem>__energy (F,), <stem>__dipole (F, 3), <stem>__alpha (F, 3, 3),
<stem>__alpha_energy (F, 3, 3), <stem>__q (concatenated), <stem>__offsets (F + 1,), and has_response (bool).
"""
import argparse
import os
import time

import numpy as np

K_E = 14.3996454784255                         # eV A / e^2, 1/(4 pi eps_0)


def frame_response(model, calc, atoms, kind):
    """(energy eV, dipole e A (3,), alpha A^3 (3, 3), alpha from the energy A^3 (3, 3), charges (n,)) of one open frame."""
    import torch
    from mace.tools import torch_tools
    batch = calc._atoms_to_batch(atoms)
    nan3, nan33 = np.full(3, np.nan), np.full((3, 3), np.nan)
    with torch_tools.default_dtype("float64"):
        data = batch.to_dict()
        if kind == "PolarMACE":
            out = model(data, compute_force=False, compute_polarizability=True, polarizability_method="dipole")
            e = float(out["energy"].detach().sum())
            mu = out["dipole"].detach().cpu().numpy().reshape(3)
            al = out["polarizability"].detach().cpu().numpy().reshape(3, 3) * K_E
            out2 = model(batch.to_dict(), compute_force=False, compute_polarizability=True,
                         polarizability_method="energy")
            al_e = out2["polarizability"].detach().cpu().numpy().reshape(3, 3) * K_E
            q = out["charges"].detach().cpu().numpy().reshape(-1)
            return e, mu, al, al_e, q
        out = model(data, compute_force=False)
        e = float(out["energy"].detach().sum())
        q = out.get("latent_charges")
        if q is None:
            return e, nan3, np.zeros((3, 3)), np.zeros((3, 3)), np.zeros(0)
        q = q.detach().cpu().numpy()
        q = q.reshape(q.shape[0], -1).sum(axis=1)                       # one channel (les.yaml); summed if more
        mu = (q[:, None] * atoms.get_positions()).sum(axis=0)
        return e, mu, np.zeros((3, 3)), np.zeros((3, 3)), q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default="job17p")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max_frames", type=int, default=None)
    a = ap.parse_args()

    import torch
    from ase.io import read
    from mace.calculators import MACECalculator

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    calc = MACECalculator(model_paths=a.model, device=device, default_dtype="float64", compute_stress=False)
    model = calc.models[0]
    kind = type(model).__name__
    print(f"model {a.model} ({kind}) on {device}", flush=True)
    out = {}
    for path in a.files:
        t0 = time.time()
        stem = os.path.splitext(os.path.basename(path))[0]
        frames = read(path, index=":" if a.max_frames is None else f":{a.max_frames}")
        E, MU, AL, ALE, Q, off = [], [], [], [], [], [0]
        for at in frames:
            if np.any(at.pbc):
                raise ValueError(f"{path}: a periodic frame; the dipole is defined for open frames only")
            e, mu, al, al_e, q = frame_response(model, calc, at, kind)
            E.append(e); MU.append(mu); AL.append(al); ALE.append(al_e); Q.append(q); off.append(off[-1] + len(q))
        out[f"{stem}__energy"] = np.array(E)
        out[f"{stem}__dipole"] = np.array(MU).reshape(-1, 3)
        out[f"{stem}__alpha"] = np.array(AL).reshape(-1, 3, 3)
        out[f"{stem}__alpha_energy"] = np.array(ALE).reshape(-1, 3, 3)
        out[f"{stem}__q"] = np.concatenate(Q) if Q else np.zeros(0)
        out[f"{stem}__offsets"] = np.array(off, int)
        print(f"  {path}: {len(frames)} frames  [{time.time() - t0:.0f} s]", flush=True)
    dest = a.out or os.path.splitext(a.model)[0] + f"_{a.tag}.npz"
    np.savez(dest, model=np.array(os.path.abspath(a.model)), kind=np.array(kind),
             has_response=np.array(kind == "PolarMACE"), **out)
    print(f"written {dest}", flush=True)


if __name__ == "__main__":
    main()
