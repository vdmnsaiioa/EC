"""A MACE-family model on Phase A's water slabs under a field along the normal (26 Dec 2026;
notes/interface-comparison.md; scripts/interface_read.py scores it against VASP).

    python baselines/mace/slab_read.py <model file> [<model file> ...] [--out_dir results/fs/slabs] [--device cpu]

Runs in the mace-polar env, on a GPU if there is one; a model whose file exists is skipped.  Model-only: positions from
results/e4_a3/a3_t4.npz (A3's 12 rigid slabs: units 0-7 at 15 A of vacuum, 8-11 frames 3 and 2 at 9 and 24 A) and
a3_t3b64.npz (the bulk cells the slabs were cut from, frames 0-9), never a label.  <out_dir>/<tag>.npz, eV and A:
  - mono_E: one molecule alone (every molecule here has the same rigid geometry);
  - slab_E, slab_F: the slabs at zero field, periodic on all three axes as the model was trained;
  - bulk_E, bulk_F: the bulk cells;
  - MACE-LES models: slab_q, slab_u, the latent charges and dipoles (for the energy of a slab's own dipole, which the
    periodic box gets wrong); slab_dP, wide_dP (units 0-7 at WIDE A of vacuum), the derivative by every position of the
    latent dipole along z, sum (q - mean q) z + sum u_z; bulk_Z and bulk_alpha, the bulk cells' latent Born charges (the
    polarisation's index first) and latent polarisabilities' sum (e A^2/V) as phaseb_read.py's; slab_Z, the published
    code's Born charges in the slab's box, for the record.
Why slab_dP and not slab_Z along z: the published code takes a cell's dipole from the charges' phases, exp(2 pi i z /
L), which damps a charge that moves over part of the box (sin(2 pi dz / L) L / 2 pi for dz).  A slab's dipole along its
normal needs no phase: slab_dP is what slab_Z tends to in a wide box.
slab_dP still depends on the box: a moved charge leaves a field in the slab, 4 pi dM (1/V - 1/(A t)), that acts on the
latent polarisabilities.  It is linear in 1/V, so the two gaps give it at any box, the slab's own (V = A t, no field
left inside) among them.
A uiu whose induced dipoles are solved together (les_sc.py, 28 Dec) is not linear in 1/V.  Its slabs are read with
their own boundary instead (les_sc.isolated; the file's isolated is True): energies, forces, slab_dP, wide_dP and
slab_alpha are then the slab's by itself in vacuum, in whatever box."""
import argparse
import contextlib
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
SLABS, BULK = "results/e4_a3/a3_t4.npz", "results/e4_a3/a3_t3b64.npz"
N_BULK, WIDE = 10, 40.0


def widened(pos, cell, gap, new):
    """(positions, cell) of a slab whose vacuum along z goes from gap to new, the slab kept in the box's middle."""
    cell = np.array(cell, float)
    cell[2, 2] += new - gap
    return np.asarray(pos, float) + np.array([0.0, 0.0, (new - gap) / 2]), cell


def slab_derivative(model, calc, atoms):
    """(dP (n, 3) e, q (n,), u (n, 3)): the derivative of a slab's latent dipole along z, and the latent charges and
    dipoles (the induced ones in them) it is made of."""
    import torch
    from mace.tools import torch_tools
    with torch_tools.default_dtype("float64"):
        d = calc._atoms_to_batch(atoms).to_dict()
        d["positions"].requires_grad_(True)
        out = model(d, compute_force=False, compute_stress=False, compute_bec=False)
        q, u = out["latent_charges"].reshape(len(atoms), -1).sum(1), out.get("latent_dipoles")
        P = torch.sum((q - q.mean()) * d["positions"][:, 2])
        if u is not None:
            u = u.reshape(len(atoms), -1, 3).sum(1)
            P = P + u[:, 2].sum()
        dP = torch.autograd.grad(P, d["positions"])[0]
    return (dP.detach().cpu().numpy(), q.detach().cpu().numpy(),
            np.zeros((len(atoms), 3)) if u is None else u.detach().cpu().numpy())


def latent(model, calc, atoms):
    """(Z (n, 3, 3), alpha (3, 3)) of a MACE-LES model on one frame, latent, by the published code."""
    import torch
    from mace.tools import torch_tools
    batch = calc._atoms_to_batch(atoms)
    with torch_tools.default_dtype("float64"):
        out = model(batch.to_dict(), compute_force=False, compute_stress=False, compute_bec=True)
    n, get = len(atoms), lambda k: None if out.get(k) is None else out[k].detach().cpu().numpy()    # noqa: E731
    Z = get("BEC")
    Z = Z.sum(1) if Z.ndim == 4 else Z                                      # the charges' and the dipoles' parts
    if Z.shape != (n, 3, 3):
        raise SystemExit(f"Born charges of shape {Z.shape} for {n} atoms")
    al = np.zeros((3, 3))
    if getattr(model, "use_induced_dipoles", False):
        a = get("latent_alphas").reshape(n, -1)
        al = a.sum(0).reshape(3, 3) if a.shape[1] == 9 else a.sum() * np.eye(3)
    return Z, al


def read(path, dest, device):
    import torch
    from mace.calculators import MACECalculator
    from mace.tools import torch_tools
    from a3_periodic import atoms_cell
    from separability import atoms_of
    import les_sc
    calc = MACECalculator(model_paths=path, device=device, default_dtype="float64", compute_stress=False)
    model = calc.models[0]
    les = type(model).__name__ == "MACELES"

    def ef(atoms):
        with torch_tools.default_dtype("float64"):
            out = model(calc._atoms_to_batch(atoms).to_dict(), compute_force=True, compute_stress=False)
        return float(out["energy"].detach().cpu().sum()), out["forces"].detach().cpu().numpy()

    def on(name, f, structures):
        """f of each structure, a slab with its own boundary where the model has one."""
        with les_sc.isolated(model) if name != "bulk" else contextlib.nullcontext():
            return [f(a) for a in structures]
    t0 = time.time()
    s, b = np.load(SLABS, allow_pickle=False), np.load(BULK, allow_pickle=False)
    frames = [int(np.flatnonzero(b["frame"] == f)[0]) for f in range(N_BULK)]
    bcell = b["cell"] if b["cell"].ndim == 2 else b["cell"][0]
    slabs = [atoms_cell(p, c) for p, c in zip(s["positions"], s["cell"])]
    bulk = [atoms_cell(b["positions"][i], bcell) for i in frames]
    out = {"model": np.array(os.path.abspath(path)), "kind": np.array(type(model).__name__), "unit": s["unit"],
           "frame": s["frame"], "gap": s["gap"], "bulk_frame": np.arange(N_BULK),
           "mono_E": np.array(ef(atoms_of(np.asarray(b["positions"][frames[0]][:3])))[0])}
    for name, atoms in (("slab", slabs), ("bulk", bulk)):
        r = on(name, ef, atoms)
        out[f"{name}_E"], out[f"{name}_F"] = np.array([x[0] for x in r]), np.stack([x[1] for x in r])
    if les:
        wide = [atoms_cell(*widened(s["positions"][u], s["cell"][u], s["gap"][u], WIDE)) for u in range(8)]
        for name, atoms in (("slab", slabs), ("wide", wide)):
            r = on(name, lambda a: slab_derivative(model, calc, a), atoms)
            out.update({f"{name}_{k}": np.stack([x[i] for x in r]) for i, k in enumerate(("dP", "q", "u"))})
        for name, atoms in (("slab", slabs), ("bulk", bulk)):
            r = on(name, lambda a: latent(model, calc, a), atoms)
            out[f"{name}_Z"], out[f"{name}_alpha"] = np.stack([x[0] for x in r]), np.stack([x[1] for x in r])
        out.update(wide_gap=np.array(WIDE), slab_volume=np.array([abs(np.linalg.det(c)) for c in s["cell"]]),
                   bulk_volume=np.array(abs(np.linalg.det(bcell))),
                   les_induced=np.array(bool(getattr(model, "use_induced_dipoles", False))),
                   les_neutral=np.array(str(getattr(model.les, "neutral_per", "none"))),
                   isolated=np.array(les_sc.is_self_consistent(model)))
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    np.savez(dest + ".tmp.npz", seconds=np.array(time.time() - t0), **out)
    os.replace(dest + ".tmp.npz", dest)
    print(f"written {dest}  [{time.time() - t0:.0f} s]", flush=True)
    del calc, model
    if device != "cpu":
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--out_dir", default="results/fs/slabs")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    for path in a.models:
        dest = os.path.join(a.out_dir, os.path.basename(path).removesuffix(".model") + ".npz")
        if os.path.exists(dest):
            print(f"{dest}: written already")
        else:
            read(path, dest, device)


if __name__ == "__main__":
    main()
