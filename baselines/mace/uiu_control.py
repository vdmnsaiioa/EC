"""The positive control of notes/phaseb-uiu-registration.md: the published MACE-LES water models on their authors' own
Born charges and polarisabilities, read with our code (phaseb_read.py's latent_response, les_born and read_t5).

    git clone https://github.com/ChengUCB/extended_les_fit <dir>          # d407ec5
    python baselines/mace/uiu_control.py <dir> [--cells 10] [--snapshots 100] [--out results/phaseb_read/uiu_control.json]

Env mace-polar (or mace-les), CPU, about 5 minutes. For the uiu model with an anisotropic polarisability (all cells), the
isotropic uiu and the charges-and-dipoles model (4 cells each):
  - Born charges against data-sets/h2o_bec.xyz (64 waters, evenly drawn): the RMSE, and T5a's and T5b's measures;
  - for the first, the polarisability against data-sets/water_bulk_alpha.xyz (32 waters): the offset, the correlation,
    and the mean relative error before and after one scale.
Then, over every MACE-LES model there, the dipole read-outs that are bit-identical between models: weights no optimiser
has touched. eps_inf 1.78, as the authors give it.
"""
import argparse
import glob
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(REPO, "scripts"), HERE]          # both hold a phaseb_read.py: the reader is scripts/
import phaseb_read as PR                                        # noqa: E402  (NumPy at import)

spec = importlib.util.spec_from_file_location("mace_phaseb_read", os.path.join(HERE, "phaseb_read.py"))
BR = importlib.util.module_from_spec(spec)
spec.loader.exec_module(BR)

EPS_INF = 1.78
WATER = "MLIPs/MACE-LES/water"
MODELS = {"uiu_aniso": "maceles-uiu-aniso_alpha-r-4.5-nl-1/H20.model", "uiu": "maceles-uiu-r-4.5-nl-1/H20.model",
          "u": "maceles-u-r-4.5-nl-1/H20_stagetwo.model"}


def by_molecule(a):
    """the atoms' order O H H, molecule by molecule."""
    s = np.array(a.get_chemical_symbols())
    O, H = np.flatnonzero(s == "O"), np.flatnonzero(s == "H")
    D = a.get_all_distances(mic=True)[np.ix_(O, H)]
    order = np.concatenate([[o, *H[np.argsort(D[i])[:2]]] for i, o in enumerate(O)])
    if len(set(order)) != len(a):
        raise SystemExit("a hydrogen with two oxygens")
    return order


def bare(a):
    from ase import Atoms
    return Atoms(a.get_chemical_symbols(), positions=a.positions, cell=a.cell, pbc=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo")
    ap.add_argument("--cells", type=int, default=10)
    ap.add_argument("--snapshots", type=int, default=100)
    ap.add_argument("--out", default=os.path.join(PR.OUT, "uiu_control.json"))
    a = ap.parse_args()
    import torch
    from ase.io import read
    from mace.calculators import MACECalculator
    frames = read(os.path.join(a.repo, "data-sets/h2o_bec.xyz"), index=":")
    out = {"eps_inf": EPS_INF, "models": {}}
    for name, f in MODELS.items():
        calc = MACECalculator(model_paths=os.path.join(a.repo, WATER, f), device="cpu", default_dtype="float64",
                              compute_stress=False)
        m = calc.models[0]
        n = a.cells if name == "uiu_aniso" else min(4, a.cells)
        Z, A, Zt, P = [], [], [], []
        for fr in frames[::len(frames) // n][:n]:
            o = by_molecule(fr)
            z, al = BR.latent_response(m, calc, bare(fr[o]))
            Z.append(z); A.append(al); P.append(fr.positions[o]); Zt.append(fr.get_array("BEC").reshape(-1, 3, 3)[o])
        cell = np.asarray(frames[0].cell.array)
        Zp, ee = PR.les_born({"les_Z": np.array(Z), "les_alpha_cell": np.array(A),
                              "cell_volume": abs(np.linalg.det(cell))}, EPS_INF)
        r = PR.read_t5(PR.FIELD_V_A * np.transpose(Zp, (0, 2, 1, 3)), PR.truth_field({"born": np.array(Zt)}),
                       np.array(P), cell)
        x = {"cells": n, "eps_e": float(ee.mean()), "born_rmse_e": float(np.sqrt(np.mean((Zp - np.array(Zt)) ** 2))),
             "T5a": r["T5a"], "T5b": r["T5b"], "net": r["net"], "intra": r["intra"], "Z_O": r["Z_O"], "Z_H": r["Z_H"]}
        print(f"{name}: {n} cells, eps_e {x['eps_e']:.3f}, Born charges' RMSE {x['born_rmse_e']:.4f} e, T5a "
              f"{r['T5a']['rel']:.4f}, T5b {r['T5b']['rel']:.4f}", flush=True)
        if name == "uiu_aniso" and a.snapshots:
            t, y = [], []
            fa = read(os.path.join(a.repo, "data-sets/water_bulk_alpha.xyz"), index=":")
            for fr in fa[::len(fa) // a.snapshots][:a.snapshots]:
                al = np.trace(BR.latent_response(m, calc, bare(fr), born=False)[1]) / 3
                y.append(al * BR.K_E * EPS_INF / (1 + al / fr.get_volume() / PR.EPS0_E_V_A))
                t.append(np.trace(np.asarray(fr.info["alpha"]).reshape(3, 3)) / 3)
            t, y = np.array(t), np.array(y)
            k = t.mean() / y.mean()
            x["alpha"] = {"snapshots": len(t), "pbe_A3": float(t.mean()), "offset_A3": float((y - t).mean()),
                          "offset_rel": float(y.mean() / t.mean() - 1), "r": float(np.corrcoef(t, y)[0, 1]),
                          "mean_abs_rel": float(np.abs(y / t - 1).mean()), "one_scale": float(k),
                          "mean_abs_rel_one_scale": float(np.abs(k * y / t - 1).mean())}
            print("  alpha: " + ", ".join(f"{q} {v:.4g}" for q, v in x["alpha"].items()), flush=True)
        out["models"][name] = x
    W = {}
    for p in sorted(glob.glob(os.path.join(a.repo, "MLIPs/MACE-LES/*/*/*.model"))):
        m = torch.load(p, map_location="cpu", weights_only=False)
        for n, w in m.named_parameters():
            if n.startswith("les_u_readouts"):
                W.setdefault(w.detach().double().numpy().tobytes(), []).append(
                    os.path.relpath(p, os.path.join(a.repo, "MLIPs/MACE-LES")))
    out["identical_dipole_readouts"] = [v for v in W.values() if len({os.path.dirname(x) for x in v}) > 1]
    for v in out["identical_dipole_readouts"]:
        print("bit-identical dipole read-outs: " + ", ".join(v))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"written {a.out}")


if __name__ == "__main__":
    main()
