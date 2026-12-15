"""A MACE-family model on A3's periodic test structures (notes/e4-a2-registration.md sections 5-6; scripts/e4_a3_read.py).

    python baselines/mace/a3_periodic.py <model file> [--out_dir results/e4_a3_read/mace/periodic] [--device cpu]

Runs in the mace-polar env.  Model-only: positions from test_n64's frames and A3's slabs (scripts/e4_a3.py
unit_structure "t4"), never a label.  Writes <out_dir>/<tag>.npz, the tag the model file's name without .model:
  - mono_E: the model's lone molecule (test_n64 frame 0's first molecule, open), eV: the labels are relative to n
    monomers, so a cell's interaction is E - n mono_E (rigid molecules: every molecule the same geometry);
  - cells (T3b; T3a's and T5's are the first 10): cell_E (30,) eV, cell_F (30, 192, 3) eV/A, zero field;
  - slabs (T4): slab_E (12,) eV at zero field, the slab in its cell, pbc on all three axes as the model was trained
    (MACE has no slab boundary condition; the LES arms sum their charges in the 3D-periodic box: section 6);
  - PolarMACE only, its field input: T5's 10 cells' forces at 0 and 0.03 V/A along z (field_F0, field_FE); the
    slabs' "dipole" output at 0 and 0.1 V/A on units 0-7
    (slab_mu0, slab_mu1).  Recorded for the reading to judge: mace-polar defines PolarMACE's dipole and polarisability
    for open structures only.  MACE and the MACE-LES arms have no field input: nothing under a field is computed.
    The field E (V/A, physical) goes in as external_field = -E: PolarMACE adds +external_field . dipole to its energy
    (mace/modules/utils.py, compute_polarizability), and on one molecule external_field +0.03 V/A along z moves its
    dipole by -0.0028 e A (alpha 1.36 A^3).  Before 15 Dec this passed +E, which reversed the field (T5's torques at
    slope -0.95 against DFT, found on reading); the files written since carry external_field_sign = -1.
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
import e4_a3 as A3                                              # noqa: E402  (NumPy only)

T5_FIELD, T4_FIELD = 0.03, float(A3.T4_FIELD)                   # V/A


def atoms_cell(pos, cell, field=None):
    from ase import Atoms
    a = Atoms("OHH" * (len(pos) // 3), positions=np.asarray(pos, float), cell=np.asarray(cell, float), pbc=True)
    a.info["charge"], a.info["spin"] = 0, 1
    if field is not None:
        a.info["external_field"] = -np.asarray(field, float)     # mace-polar's external_field is minus the field
    return a


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--out_dir", default="results/e4_a3_read/mace/periodic")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    import torch
    from mace.calculators import MACECalculator
    from mace.tools import torch_tools
    from separability import atoms_of
    tag = os.path.basename(a.model)[:-len(".model")] if a.model.endswith(".model") else os.path.basename(a.model)
    dest = os.path.join(a.out_dir, f"{tag}.npz")
    if os.path.exists(dest):
        print(f"{tag}: written already ({dest})")
        return
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    calc = MACECalculator(model_paths=a.model, device=device, default_dtype="float64", compute_stress=False)
    model = calc.models[0]
    kind = type(model).__name__
    polar = kind == "PolarMACE"
    print(f"{tag}: {a.model} ({kind}) on {device}", flush=True)

    def call(atoms, forces=True):
        """(energy eV, forces eV/A or None, the model's "dipole" output e A or None)."""
        batch = calc._atoms_to_batch(atoms)
        with torch_tools.default_dtype("float64"):
            d = batch.to_dict()
            if "external_field" in atoms.info:
                d["external_field"] = torch.tensor(np.asarray(atoms.info["external_field"], float).reshape(1, 3),
                                                   dtype=torch.float64, device=d["positions"].device)
            out = model(d, compute_force=forces, compute_stress=False)
        e = float(out["energy"].detach().cpu().sum())
        f = out["forces"].detach().cpu().numpy() if forces and out.get("forces") is not None else None
        mu = out.get("dipole")
        mu = mu.detach().cpu().numpy().reshape(-1)[:3] if mu is not None else None
        return e, f, mu

    t0 = time.time()
    F = A3.load_frames("test_n64")
    P, cell = F["positions"], F["cell"]
    out = {"tag": np.array(tag), "model": np.array(os.path.abspath(a.model)), "kind": np.array(kind),
           "external_field_sign": np.array(-1)}
    out["mono_E"] = np.array(call(atoms_of(P[0][:3]), forces=False)[0])
    cE, cF = [], []
    for k in range(len(P)):
        e, f, _ = call(atoms_cell(P[k], cell))
        cE.append(e); cF.append(f)
    out.update(cell_frame=np.arange(len(P)), cell_E=np.array(cE), cell_F=np.stack(cF))
    print(f"  {len(P)} cells  [{time.time() - t0:.0f} s]", flush=True)
    sE, mu0, mu1, units = [], [], [], []
    for k, u in enumerate(A3.unit_defs("t4")):
        s = A3.unit_structure("t4", k)
        e, _, m0 = call(atoms_cell(s["positions"], s["cell"]), forces=False)
        sE.append(e); units.append((k, s["frame"], s["gap"]))
        if polar and len(u["fields"]) > 1:
            _, _, m0 = call(atoms_cell(s["positions"], s["cell"], [0.0, 0.0, 0.0]), forces=False)
            _, _, m1 = call(atoms_cell(s["positions"], s["cell"], [0.0, 0.0, T4_FIELD]), forces=False)
            mu0.append(np.full(3, np.nan) if m0 is None else m0); mu1.append(np.full(3, np.nan) if m1 is None else m1)
    out.update(slab_unit=np.array([x[0] for x in units]), slab_frame=np.array([x[1] for x in units]),
               slab_gap=np.array([x[2] for x in units]), slab_E=np.array(sE))
    print(f"  {len(sE)} slabs  [{time.time() - t0:.0f} s]", flush=True)
    if polar:
        out.update(slab_mu0=np.array(mu0), slab_mu1=np.array(mu1), slab_field_V_A=np.array(T4_FIELD))
        F0, FE = [], []
        for f in A3.T5_FRAMES:
            F0.append(call(atoms_cell(P[f], cell, [0.0, 0.0, 0.0]))[1])
            FE.append(call(atoms_cell(P[f], cell, [0.0, 0.0, T5_FIELD]))[1])
        out.update(field_frame=np.array(A3.T5_FRAMES), field_V_A=np.array(T5_FIELD), field_F0=np.stack(F0),
                   field_FE=np.stack(FE))
        print(f"  PolarMACE: {len(F0)} cells under the field, the slabs' dipoles  [{time.time() - t0:.0f} s]",
              flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    np.savez(dest + ".tmp.npz", seconds=np.array(time.time() - t0), **out)
    os.replace(dest + ".tmp.npz", dest)
    print(f"written {dest}  [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
