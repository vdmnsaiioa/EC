"""What notes/interface-comparison.md section 7 needs of a MACELES-uiu model beyond phaseb_read.py and slab_read.py
(26 Dec 2026; scripts/interface_read.py control scores it):

    python baselines/mace/resp_read.py <model file> [<model file> ...] [--out_dir results/fs/resp] [--device cpu]
    python baselines/mace/resp_read.py --keep        # which weight of the response labels goes on to seeds 1 and 2

Runs in the mace-polar env, on a GPU if there is one; a model whose file exists is skipped.  <out_dir>/<tag>.npz:
  - drop_n, drop_alpha (A^3): the polarisabilities of ours_c.drops(), the liquid's molecules in vacuum;
  - neutral molecules only: exact_Z (cells, 3n, 3, 3), e, B2a's test cells with Born charges, the polarisation's index
    first: d (sum q r + sum u) / d x with the molecules whole (train_resp.born), the latent quantities as they come;
  - neutral molecules only: held_* and fit_*, the errors on the response labels (train_resp.Response.errors), those held
    out and those in the loss of the models trained on them, the latent quantities taken as physical ones;
  - neutral molecules only: charge_sign, -1 if the model's latent charges make O positive (held_*, fit_* are read with
    it, exact_Z is as it comes); valid_F, the rms force error on the validation file, eV/A.

WHY exact_Z beside phaseb_read.py's les_Z.  The published code (les.module.bec) takes the charges' part of a cell's
polarisation from their phases: a charge that changes at dz from the moved atom counts with (L / 2 pi) sin(2 pi dz / L)
in place of dz.  The dipole that a move gives to a neutral neighbour dz away then comes with cos(2 pi dz / L): 0.15 at
2.8 A in a cell of 12.4 A, 1 in a wide one.  Molecules that stay neutral have a dipole that needs no phase."""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(REPO, "scripts"), HERE]            # phaseb_read is scripts', not this directory's
import ours_c as OC                                             # noqa: E402  (NumPy at import)
import phaseb_read as PR                                        # noqa: E402
import train_resp as TR                                         # noqa: E402

LABELS, VALID = "data/e4/fs/response_both.npz", "data/e4/fs/flex_valid.extxyz"
WEIGHTS, WORSE = ("10", "100"), 1.10


def exact_born(model, cells, device):
    """(C, 3n, 3, 3) e of the test cells with Born charges."""
    ix = np.flatnonzero(cells["eps"])
    b = TR.Batches([(PR.whole(cells["positions"][k], cells["cell"]).reshape(-1, 3), cells["cell"]) for k in ix], model)
    Z = [np.stack([z.detach().cpu().numpy() for z in TR.born(model, b([i], device).to_dict(), (0, 1, 2), False)[0]])
         for i in range(len(ix))]
    return np.transpose(np.stack(Z), (0, 2, 1, 3))


def drop_alphas(model, drops, device):
    out = []
    for _, x in drops:
        d = TR.Batches([(x, None)], model)([0], device).to_dict()
        a = TR.latents(model(d, compute_force=False, compute_stress=False), len(x))[2]
        out.append(a.detach().sum(0).cpu().numpy() * TR.K_E)
    return np.stack(out)


def force_error(model, calc, path):
    from ase.io import read
    from mace.tools import torch_tools
    e = []
    for at in read(path, ":"):
        with torch_tools.default_dtype("float64"):
            out = model(calc._atoms_to_batch(at).to_dict(), compute_force=True, compute_stress=False)
        e.append((out["forces"].detach().cpu().numpy() - at.arrays["REF_forces"]).ravel())
    return float(np.sqrt(np.mean(np.concatenate(e) ** 2)))


def read_model(path, dest, device, labels, valid):
    import torch
    from mace.calculators import MACECalculator
    t0 = time.time()
    calc = MACECalculator(model_paths=path, device=device, default_dtype="float64", compute_stress=False)
    model = calc.models[0]
    if type(model).__name__ != "MACELES" or not getattr(model, "use_induced_dipoles", False):
        print(f"{path}: no induced dipoles, not read")
        return
    neutral, cells = str(getattr(model.les, "neutral_per", "none")), PR.test_cells()
    D = OC.drops(cells)
    out = {"model": np.array(os.path.abspath(path)), "les_neutral": np.array(neutral),
           "drop_n": np.array([n for n, _ in D]), "drop_alpha": drop_alphas(model, D, device)}
    if neutral == "molecule":
        out["exact_Z"] = exact_born(model, cells, device)
        # trained without labels the charges may come out with either sign, for the same energy: read with O negative
        sign = -1.0 if np.trace(out["exact_Z"][:, 0::3], axis1=-2, axis2=-1).mean() > 0 else 1.0
        out["charge_sign"] = np.array(sign)
        if os.path.exists(labels):
            r = TR.Response(labels, model, device)
            r.sign = sign
            for name, held in (("held", True), ("fit", False)):
                out.update({f"{name}_{k}": np.array(v) for k, v in r.errors(model, held).items()})
        if os.path.exists(valid):
            out["valid_F"] = np.array(force_error(model, calc, valid))
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    np.savez(dest + ".tmp.npz", seconds=np.array(time.time() - t0), **out)
    os.replace(dest + ".tmp.npz", dest)
    print(f"written {dest}: " + ", ".join(f"{k} {float(v):.4f}" for k, v in out.items()
                                          if k.startswith(("held_", "valid_"))) + f"  [{time.time() - t0:.0f} s]",
          flush=True)
    del calc, model
    if device != "cpu":
        torch.cuda.empty_cache()


def keep(out_dir):
    """the weight for seeds 1 and 2, once both seed-0 models are read: the lower loss on the held-out response labels,
    unless its validation forces are more than 10 % worse than the other's.  None before that."""
    f = {w: os.path.join(out_dir, f"fs_both_uiunr{w}_s0_stagetwo.npz") for w in WEIGHTS}
    if not all(os.path.exists(p) for p in f.values()):
        return None
    z = {w: np.load(p, allow_pickle=False) for w, p in f.items()}
    loss, F = ({w: float(z[w][k]) for w in WEIGHTS} for k in ("held_loss", "valid_F"))
    a, b = sorted(WEIGHTS, key=loss.get)
    w = b if F[a] > WORSE * F[b] else a
    json.dump({"weight": w, "held_loss": loss, "valid_F": F}, open(os.path.join(out_dir, "kept.json"), "w"), indent=1)
    return w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--out_dir", default="results/fs/resp")
    ap.add_argument("--labels", default=LABELS)
    ap.add_argument("--valid", default=VALID)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    if a.keep:
        print(keep(a.out_dir) or "")
        return
    import torch
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    for path in a.models:
        dest = os.path.join(a.out_dir, os.path.basename(path).removesuffix(".model") + ".npz")
        if os.path.exists(dest):
            print(f"{dest}: written already")
        else:
            read_model(path, dest, device, a.labels, a.valid)


if __name__ == "__main__":
    main()
