"""A MACE-family model on the blind test's structures, the fresh slabs and the films of confined water (28 Dec 2026;
notes/phaseb-b3-registration.md; scripts/b3_read.py scores it):

    python baselines/mace/b3_predict.py <model file> [<model file> ...] [--out_dir results/fs/b3] [--device cpu]

Runs in the mace-polar env, on a GPU if there is one.  Model-only: positions from data/e4/flex/b3_slabs.npz and
b3_film<n>.npz (phaseb_interface.py cut), never a label.  A model whose file has every set that has been cut is skipped.
<out_dir>/<tag>.npz, eV and A, for every set s (slab, film1, film2, film3), slab_read.py's quantities:
  - s_E, s_F at zero field, periodic on all three axes as the model was trained;
  - MACE-LES models: s_q, s_u, s_dP and s_wide_q, s_wide_u, s_wide_dP, the latent charges and dipoles and the derivative
    of the latent dipole along the normal, in the set's box and at WIDE A of vacuum; s_alpha, the latent
    polarisabilities' sum; s_Z, the published code's Born charges in the set's box, whose rows x and y are the response
    along the surface;
  - neutral molecules: s_exact, those two rows as the exact derivative of the latent dipole (resp_read.py says why).
A uiu whose induced dipoles are solved together is read with the unit's own boundary along z (slab_read.py says why)."""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(REPO, "scripts"), HERE]
import phaseb_interface as B3                                                          # noqa: E402  (NumPy at import)
import slab_read as SR                                                                 # noqa: E402


def sets():
    """{set: (positions (U, 3n, 3) A, cell A)} of the sets that have been cut."""
    out = {}
    for film in (None, *B3.FILMS):
        p = B3.slabs_file(film)
        if os.path.exists(p):
            d = np.load(p, allow_pickle=False)
            out[B3.set_name(film)] = (np.asarray(d["positions"], float), np.asarray(d["cell"], float))
    return out


def read(path, dest, device, S):
    import torch
    from mace.calculators import MACECalculator
    from mace.tools import torch_tools
    from a3_periodic import atoms_cell
    import les_sc
    t0 = time.time()
    calc = MACECalculator(model_paths=path, device=device, default_dtype="float64", compute_stress=False)
    model = calc.models[0]
    les = type(model).__name__ == "MACELES"
    neutral = str(getattr(model.les, "neutral_per", "none")) if les else "none"
    out = {"model": np.array(os.path.abspath(path)), "kind": np.array(type(model).__name__), "gap": np.array(B3.GAP),
           "wide_gap": np.array(SR.WIDE), "les_neutral": np.array(neutral),
           "les_induced": np.array(bool(les and getattr(model, "use_induced_dipoles", False)))}

    def ef(atoms):
        with torch_tools.default_dtype("float64"):
            r = model(calc._atoms_to_batch(atoms).to_dict(), compute_force=True, compute_stress=False)
        return float(r["energy"].detach().cpu().sum()), r["forces"].detach().cpu().numpy()
    with les_sc.isolated(model) as isolated:
        for s, (P, cell) in S.items():
            A = [atoms_cell(p, cell) for p in P]
            r = [ef(a) for a in A]
            out[f"{s}_E"], out[f"{s}_F"] = np.array([x[0] for x in r]), np.stack([x[1] for x in r])
            if les:
                for name, B in (("", A), ("wide_", [atoms_cell(*SR.widened(p, cell, B3.GAP, SR.WIDE)) for p in P])):
                    r = [SR.slab_derivative(model, calc, a) for a in B]
                    out.update({f"{s}_{name}{k}": np.stack([x[i] for x in r]) for i, k in enumerate(("dP", "q", "u"))})
                r = [SR.latent(model, calc, a) for a in A]
                out[f"{s}_Z"], out[f"{s}_alpha"] = np.stack([x[0] for x in r]), np.stack([x[1] for x in r])
            if neutral == "molecule":
                import train_resp as TR
                b = TR.Batches([(p, cell) for p in P], model)
                out[f"{s}_exact"] = np.stack([np.stack([z.detach().cpu().numpy() for z in TR.born(
                    model, b([i], device).to_dict(), (0, 1), False)[0]]) for i in range(len(P))])
            print(f"  {s}: {len(P)} units  [{time.time() - t0:.0f} s]", flush=True)
    out["isolated"] = np.array(isolated)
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
    ap.add_argument("--out_dir", default="results/fs/b3")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    import torch
    device, S = a.device or ("cuda" if torch.cuda.is_available() else "cpu"), sets()
    if not S:
        raise SystemExit("no slab or film has been cut yet (run_b3_sample.sh)")
    for path in a.models:
        dest = os.path.join(a.out_dir, os.path.basename(path).removesuffix(".model") + ".npz")
        if os.path.exists(dest) and all(f"{s}_E" in np.load(dest, allow_pickle=False).files for s in S):
            print(f"{dest}: written already")
        else:
            read(path, dest, device, S)


if __name__ == "__main__":
    main()
