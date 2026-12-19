"""A MACE-family model on Phase B's flexible test structures (notes/phaseb-registration.md sections 2 and 5;
scripts/phaseb_read.py reads it).

    python baselines/mace/phaseb_read.py <model file> [--out_dir results/phaseb_read/mace] [--device cpu]

Runs in the mace-polar env, on a GPU if there is one. Model-only: positions from data/e4/flex/test_clusters.npz and
test_cells.npz (flex_data.py cut-test), never a label. Writes <out_dir>/<tag>.npz, the tag the model file's name less
.model (run_flex_mace.sh's <arm>_s<seed>_stagetwo). Energies eV (the model's totals, relative to the monomer at the fit's
minimum as it was trained), forces eV/A:
  - item_E, item_F (concatenated, item_offsets): every test structure, open (clusters of 6, 16, 32; the pairs; the
    singles), charge 0, spin 1;
  - alpha_index, alpha (A^3): the clusters with alpha, PolarMACE's polarisability output (baselines/mace/response.py's
    frame_response, from its dipole); MACE and MACE-LES have none (zeros);
  - t0_E_AB, t0_E_A, t0_E_B: T0a's pairs with B at 1000 A (scripts/phaseb_read.py t0_frames); rot_E: T0b's lone
    molecules in 8 orientations (rotation_frames);
  - cell_E, cell_F: the 30 test cells, pbc on all three axes;
  - PolarMACE only: field_dF (eps cells, 3, atoms, 3), (F(+E) - F(-E)) / 2 at 0.03 V/A along x, y, z on the LCALCEPS
    cells. The field goes in as external_field = -E (A3's fix, baselines/mace/a3_periodic.py): external_field_sign -1.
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
import phaseb_read as PR                                        # noqa: E402  (NumPy at import)
from a3_periodic import atoms_cell                              # noqa: E402
from separability import atoms_of                               # noqa: E402
from response import frame_response                             # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--out_dir", default=os.path.join(PR.OUT, "mace"))
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    import torch
    from mace.calculators import MACECalculator
    from mace.tools import torch_tools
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
        """(energy eV, forces eV/A or None)."""
        batch = calc._atoms_to_batch(atoms)
        with torch_tools.default_dtype("float64"):
            d = batch.to_dict()
            if "external_field" in atoms.info:
                d["external_field"] = torch.tensor(np.asarray(atoms.info["external_field"], float).reshape(1, 3),
                                                   dtype=torch.float64, device=d["positions"].device)
            out = model(d, compute_force=forces, compute_stress=False)
        e = float(out["energy"].detach().cpu().sum())
        f = out["forces"].detach().cpu().numpy() if forces and out.get("forces") is not None else None
        return e, f

    t0 = time.time()
    items, cells = PR.test_items(), PR.test_cells()
    out = {"tag": np.array(tag), "model": np.array(os.path.abspath(a.model)), "kind": np.array(kind),
           "external_field_sign": np.array(-1)}
    E, F = [], []
    for it in items:
        e, f = call(atoms_of(it["positions"]))
        E.append(e); F.append(f)
    out.update(item_E=np.array(E), item_F=np.concatenate(F), item_offsets=np.cumsum([0] + [len(f) for f in F]))
    print(f"  {len(items)} test structures  [{time.time() - t0:.0f} s]", flush=True)
    idx = [i for i, it in enumerate(items) if it["alpha"]]
    al = []
    for i in idx:
        _, _, a_, _, _ = frame_response(model, calc, atoms_of(items[i]["positions"]), kind)
        al.append(a_ if polar else np.zeros((3, 3)))
    out.update(alpha_index=np.array(idx, int), alpha=np.array(al).reshape(-1, 3, 3))
    print(f"  {len(idx)} polarisabilities  [{time.time() - t0:.0f} s]", flush=True)
    fr = PR.t0_frames(items)
    out.update(t0_E_A=np.array([call(atoms_of(A), False)[0] for A, _ in fr]),
               t0_E_B=np.array([call(atoms_of(B), False)[0] for _, B in fr]),
               t0_E_AB=np.array([call(atoms_of(np.concatenate([A, B])), False)[0] for A, B in fr]),
               rot_E=np.array([call(atoms_of(m), False)[0] for m in PR.rotation_frames(items)]),
               t0_gap=np.array(PR.T0_GAP))
    cE, cF = [], []
    for p in cells["positions"]:
        e, f = call(atoms_cell(p, cells["cell"]))
        cE.append(e); cF.append(f)
    out.update(cell_E=np.array(cE), cell_F=np.stack(cF))
    print(f"  T0 and {len(cE)} cells  [{time.time() - t0:.0f} s]", flush=True)
    if polar:
        dF = []
        for k in np.flatnonzero(cells["eps"]):
            row = []
            for j in range(3):
                e = np.zeros(3)
                e[j] = PR.FIELD_V_A
                Fp = call(atoms_cell(cells["positions"][k], cells["cell"], e))[1]
                Fm = call(atoms_cell(cells["positions"][k], cells["cell"], -e))[1]
                row.append((Fp - Fm) / 2)
            dF.append(row)
        out.update(field_dF=np.array(dF), field_V_A=np.array(PR.FIELD_V_A),
                   field_index=np.flatnonzero(cells["eps"]))
        print(f"  PolarMACE: {len(dF)} cells under the field  [{time.time() - t0:.0f} s]", flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    np.savez(dest + ".tmp.npz", seconds=np.array(time.time() - t0), **out)
    os.replace(dest + ".tmp.npz", dest)
    print(f"written {dest}  [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
