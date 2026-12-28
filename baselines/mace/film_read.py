"""A MACE-family model on B3's films of confined water, positions only (28 Dec 2026; exploratory, written by the
Niflheim session at Vadic's request before notes/phaseb-b3-registration.md is registered; no label is read).

    python baselines/mace/film_read.py <model file> [<model file> ...] [--out_dir results/fs/films] [--device cpu]

Runs in the mace-polar env, on a GPU if there is one; a model whose file exists is skipped.  Positions from
data/e4/flex/b3_film{1,2,3}.npz (phaseb_interface.py cut --film: 16, 32 and 48 flexible waters, the walls gone, 15 A of
vacuum along z), periodic on all three axes as the model was trained.  <out_dir>/<tag>.npz, eV and A, a key per film
thickness f (1, 2, 3) and per unit (axis 0):
  - f{f}_E, f{f}_F: zero field;
  - MACE-LES models: f{f}_dP (units, 3, n, 3), the derivative by every position of the latent dipole along x, y and z,
    sum (q - mean q) r + sum u, the molecules whole (along x and y it is defined only when every molecule keeps its
    charge: the neutral arms); f{f}_wide_dPz, the same along z at WIDE A of vacuum (slab_read.py's two boxes, to take
    out the field a moved charge leaves in the film); f{f}_q, f{f}_u; f{f}_Z (units, n, 3, 3), the published code's Born
    charges, the polarisation's index first; f{f}_alpha (units, 3, 3), the latent polarisabilities' sum (A^3).
A uiu whose induced dipoles are solved together (les_sc.py) is read with the film's own boundary along z, not with its
periodic images (isolated is True in its file; slab_read.py says why)."""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
FILMS, WIDE = "data/e4/flex/b3_film{}.npz", 40.0


def whole(P, cell):
    """(3n, 3) A: each molecule's H atoms at the image nearest its O."""
    X = np.asarray(P, float).reshape(-1, 3, 3).copy()
    d = X[:, 1:] - X[:, :1]
    d -= np.round(d @ np.linalg.inv(cell)) @ cell
    X[:, 1:] = X[:, :1] + d
    return X.reshape(-1, 3)


def film_gap(pos, cell):
    """A of vacuum along z between the film's images."""
    z = np.asarray(pos, float)[:, 2]
    return float(cell[2, 2] - (z.max() - z.min()))


def widened(pos, cell, new):
    """(positions, cell): the film's vacuum along z taken to new A, the film kept in the box's middle."""
    cell, gap = np.array(cell, float), film_gap(pos, cell)
    cell[2, 2] += new - gap
    return np.asarray(pos, float) + np.array([0.0, 0.0, (new - gap) / 2]), cell


def derivative(model, calc, atoms, axes=(0, 1, 2)):
    """(dP (len(axes), n, 3) e, q (n,), u (n, 3)): the derivative of the latent dipole along each axis."""
    import torch
    from mace.tools import torch_tools
    n = len(atoms)
    with torch_tools.default_dtype("float64"):
        d = calc._atoms_to_batch(atoms).to_dict()
        d["positions"].requires_grad_(True)
        out = model(d, compute_force=False, compute_stress=False, compute_bec=False)
        q, u = out["latent_charges"].reshape(n, -1).sum(1), out.get("latent_dipoles")
        u = None if u is None else u.reshape(n, -1, 3).sum(1)
        dP = []
        for k, ax in enumerate(axes):
            P = torch.sum((q - q.mean()) * d["positions"][:, ax]) + (0 if u is None else u[:, ax].sum())
            dP.append(torch.autograd.grad(P, d["positions"], retain_graph=k < len(axes) - 1)[0].detach().cpu().numpy())
    return (np.stack(dP), q.detach().cpu().numpy(), np.zeros((n, 3)) if u is None else u.detach().cpu().numpy())


def read(path, dest, device, which=(1, 2, 3), films=FILMS):
    import torch
    from mace.calculators import MACECalculator
    from mace.tools import torch_tools
    from a3_periodic import atoms_cell
    from slab_read import latent
    import les_sc
    calc = MACECalculator(model_paths=path, device=device, default_dtype="float64", compute_stress=False)
    model = calc.models[0]
    les = type(model).__name__ == "MACELES"

    def ef(atoms):
        with torch_tools.default_dtype("float64"):
            out = model(calc._atoms_to_batch(atoms).to_dict(), compute_force=True, compute_stress=False)
        return float(out["energy"].detach().cpu().sum()), out["forces"].detach().cpu().numpy()
    t0 = time.time()
    out = {"model": np.array(os.path.abspath(path)), "kind": np.array(type(model).__name__), "wide_gap": np.array(WIDE)}
    with les_sc.isolated(model) as isolated:
        for f in which:
            s = np.load(os.path.join(REPO, films.format(f)), allow_pickle=False)
            cell = np.asarray(s["cell"], float)
            P = [whole(p, cell) for p in s["positions"]]
            atl = [atoms_cell(p, cell) for p in P]
            r = [ef(a) for a in atl]
            out[f"f{f}_E"], out[f"f{f}_F"] = np.array([x[0] for x in r]), np.stack([x[1] for x in r])
            out[f"f{f}_gap"] = np.array([film_gap(p, cell) for p in P])
            out[f"f{f}_cell"] = cell
            if les:
                r = [derivative(model, calc, a) for a in atl]
                out.update({f"f{f}_{k}": np.stack([x[i] for x in r]) for i, k in enumerate(("dP", "q", "u"))})
                wide = [atoms_cell(*widened(p, cell, WIDE)) for p in P]
                out[f"f{f}_wide_dPz"] = np.stack([derivative(model, calc, a, (2,))[0][0] for a in wide])
                r = [latent(model, calc, a) for a in atl]
                out[f"f{f}_Z"], out[f"f{f}_alpha"] = np.stack([x[0] for x in r]), np.stack([x[1] for x in r])
            print(f"  film {f}: {len(P)} units  [{time.time() - t0:.0f} s]", flush=True)
    if les:
        out.update(les_induced=np.array(bool(getattr(model, "use_induced_dipoles", False))),
                   les_neutral=np.array(str(getattr(model.les, "neutral_per", "none"))), isolated=np.array(isolated))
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
    ap.add_argument("--out_dir", default="results/fs/films")
    ap.add_argument("--device", default=None)
    ap.add_argument("--films", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--films_path", default=FILMS, help="a test's own files")
    a = ap.parse_args()
    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    for path in a.models:
        tag = os.path.basename(path).replace(".model", "")
        dest = os.path.join(a.out_dir, f"{tag}.npz")
        if os.path.exists(dest):
            print(f"{dest}: read before, skipped")
            continue
        read(path, dest, device, a.films, a.films_path)


if __name__ == "__main__":
    main()
