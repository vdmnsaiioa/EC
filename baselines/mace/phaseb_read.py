"""A MACE-family model on Phase B's flexible test structures (notes/phaseb-registration.md sections 2 and 5;
scripts/phaseb_read.py reads it).

    python baselines/mace/phaseb_read.py <model file> [--out_dir results/phaseb_read/mace] [--device cpu] [--tag T]

Runs in the mace-polar env, on a GPU if there is one. Model-only: positions from data/e4/flex/test_clusters.npz and
test_cells.npz (flex_data.py cut-test), never a label. Writes <out_dir>/<tag>.npz, the tag the model file's name less
.model (run_flex_mace.sh's <arm>_s<seed>_stagetwo) or --tag's. Energies eV (the model's totals, relative to the monomer at the fit's
minimum as it was trained), forces eV/A:
  - item_E, item_F (concatenated, item_offsets): every test structure, open (clusters of 6, 16, 32; the pairs; the
    singles), charge 0, spin 1;
  - alpha_index, alpha (A^3): the clusters with alpha, PolarMACE's polarisability output (baselines/mace/response.py's
    frame_response, from its dipole); a MACE-LES model with induced dipoles (uiu): its latent polarisabilities' sum,
    which is the cluster's own in vacuum (epsilon_e = 1); MACE and MACE-LES without them have none (zeros);
  - t0_E_AB, t0_E_A, t0_E_B: T0a's pairs with B at 1000 A (scripts/phaseb_read.py t0_frames); rot_E: T0b's lone
    molecules in 8 orientations (rotation_frames);
  - cell_E, cell_F: the 30 test cells, pbc on all three axes;
  - PolarMACE only: field_dF (eps cells, 3, atoms, 3), (F(+E) - F(-E)) / 2 at 0.03 V/A along x, y, z on the LCALCEPS
    cells. The field goes in as external_field = -E (A3's fix, baselines/mace/a3_periodic.py): external_field_sign -1;
  - every MACE-LES model (24 Dec, notes/phaseb-uiu-registration.md): les_Z (eps cells, atoms, 3, 3), its latent Born
    charges (the polarisation's index first, as VASP's), les_alpha_cell (eps cells, 3, 3) e A^2/V, its latent
    polarisabilities' sum in each cell, and cell_volume. scripts/phaseb_read.py scales them to physical ones. LES's own
    external field is not used: its energy, -E . alpha . (E + e) / 2, leaves the charges' and the permanent dipoles'
    work out, so its forces are not the field's.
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
from response import K_E, frame_response                        # noqa: E402


def latent_response(model, calc, atoms, born=True):
    """(Z (n, 3, 3) or None, alpha (3, 3) e A^2/V) of a MACELES model on one frame, latent (unscaled): Z the derivative
    of its latent polarisation (charges and dipoles, the induced ones too) by the positions, the polarisation's index
    first; alpha the sum of its atoms' latent polarisabilities (zero for a model without induced dipoles)."""
    import torch
    from mace.tools import torch_tools
    batch = calc._atoms_to_batch(atoms)
    with torch_tools.default_dtype("float64"):
        out = model(batch.to_dict(), compute_force=False, compute_stress=False, compute_bec=born)
    Z = None
    if born:
        Z = out["BEC"].detach().cpu().numpy()
        Z = Z.sum(1) if Z.ndim == 4 else Z                          # (n, charges and dipoles, 3, 3)
        if Z.shape != (len(atoms), 3, 3):
            raise SystemExit(f"Born charges of shape {Z.shape} for {len(atoms)} atoms")
    al = np.zeros((3, 3))
    if getattr(model, "use_induced_dipoles", False):
        a = out["latent_alphas"].detach().cpu().numpy().reshape(len(atoms), -1)
        if a.shape[1] not in (1, 9):
            raise SystemExit(f"latent polarisabilities of shape {a.shape}")
        al = a.sum(0).reshape(3, 3) if a.shape[1] == 9 else a.sum() * np.eye(3)
    return Z, al


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--out_dir", default=os.path.join(PR.OUT, "mace"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--tag", default=None, help="the file's name, where not the model's (maceles_z_s0_stagetwo)")
    a = ap.parse_args()
    import torch
    from mace.calculators import MACECalculator
    from mace.tools import torch_tools
    tag = a.tag or (os.path.basename(a.model)[:-len(".model")] if a.model.endswith(".model")
                    else os.path.basename(a.model))
    dest = os.path.join(a.out_dir, f"{tag}.npz")
    if os.path.exists(dest):
        print(f"{tag}: written already ({dest})")
        return
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    calc = MACECalculator(model_paths=a.model, device=device, default_dtype="float64", compute_stress=False)
    model = calc.models[0]
    kind = type(model).__name__
    polar, les = kind == "PolarMACE", kind == "MACELES"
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
        at = atoms_of(items[i]["positions"])
        if les:
            al.append(latent_response(model, calc, at, born=False)[1] * K_E)
        else:
            a_ = frame_response(model, calc, at, kind)[2]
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
    if les:
        import les_sc
        R = [latent_response(model, calc, atoms_cell(cells["positions"][k], cells["cell"]))
             for k in np.flatnonzero(cells["eps"])]
        out.update(les_Z=np.stack([r[0] for r in R]), les_alpha_cell=np.stack([r[1] for r in R]),
                   cell_volume=np.array(abs(np.linalg.det(cells["cell"]))), field_index=np.flatnonzero(cells["eps"]),
                   les_induced=np.array(bool(getattr(model, "use_induced_dipoles", False))),
                   les_neutral=np.array(str(getattr(model.les, "neutral_per", "none"))),   # les_patch.py's mode
                   les_together=np.array(les_sc.is_self_consistent(model)))                # les_sc.py's dipoles
        print(f"  MACE-LES: {len(R)} cells' latent Born charges  [{time.time() - t0:.0f} s]", flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    np.savez(dest + ".tmp.npz", seconds=np.array(time.time() - t0), **out)
    os.replace(dest + ".tmp.npz", dest)
    print(f"written {dest}  [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
