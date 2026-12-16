"""A MACE-family model on A3's validation set (data/e4/a3_valid.extxyz: A1's validation clusters and cells, training
data, never a test structure): the learning curves' score (16 Dec; notes/e4-a3-gpu-week2.md), the same measures as
scripts/e4_a3_bulk.py's -- each structure's energy per molecule, each molecule's net force and torque about its centre of
mass, the atomic forces -- cells and clusters apart.

    python baselines/mace/lc_score.py <model> --tag maceles_f10_s0 [--out results/e4_a3_lc/scores] [--device cuda]

Runs in the mace-polar env. REF_energy is relative to the monomers (E0s zero), as the model's energy.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import e4_a3_bulk as B                                          # noqa: E402  (NumPy at import)

EV_PER_HARTREE = 27.211386245988
EV_A_PER_HARTREE_BOHR = EV_PER_HARTREE / 0.529177210903


def score(frames, predict):
    """{cells, clusters}: e4_a3_bulk.metrics on the frames (ase Atoms with REF_energy, REF_forces) and the model's
    predictions predict(atoms) -> (energy eV, forces eV/A)."""
    out = {}
    for kind in ("cell", "cluster"):
        sel = [f for f in frames if f.info.get("kind") == kind]
        if not sel:
            continue
        Em, Fm, Et, Ft, P, n = [], [], [], [], [], []
        for at in sel:
            e, f = predict(at)
            Em.append(e / EV_PER_HARTREE); Fm.append(np.asarray(f) / EV_A_PER_HARTREE_BOHR)
            Et.append(float(at.info["REF_energy"]) / EV_PER_HARTREE)
            Ft.append(np.asarray(at.arrays["REF_forces"]) / EV_A_PER_HARTREE_BOHR)
            P.append(at.get_positions()); n.append(len(at) // 3)
        cell = np.asarray(sel[0].cell.array, float) if kind == "cell" else None
        out[kind + "s"] = B.metrics(Em, Fm, Et, Ft, P, n, cell)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--valid", default="data/e4/a3_valid.extxyz")
    ap.add_argument("--out", default="results/e4_a3_lc/scores")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="float64")
    a = ap.parse_args()
    os.chdir(REPO)
    import ase.io
    import torch
    from mace.calculators import MACECalculator
    dest = os.path.join(a.out, f"{a.tag}.json")
    if os.path.exists(dest):
        print(f"{dest}: scored already")
        return
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    calc = MACECalculator(model_paths=a.model, device=device, default_dtype=a.dtype)
    frames = ase.io.read(a.valid, ":")
    t0 = time.time()

    def predict(at):
        at = at.copy()
        at.info["charge"], at.info["spin"] = 0, 1
        at.calc = calc
        return float(at.get_potential_energy()), at.get_forces()
    rec = {"tag": a.tag, "model": os.path.abspath(a.model), "valid": a.valid, "splits": {"valid": score(frames, predict)},
           "seconds": time.time() - t0, "exploratory": True, "written": time.strftime("%Y-%m-%d %H:%M")}
    os.makedirs(a.out, exist_ok=True)
    json.dump(rec, open(dest, "w"), indent=1)
    v = rec["splits"]["valid"]["cells"]
    print(f"{a.tag}: validation cells net force {v['net_force_rmse']:.3f} ({v['net_force_rel']:.1%}), torque "
          f"{v['torque_rmse']:.3f} ({v['torque_rel']:.1%}); {dest}")


if __name__ == "__main__":
    main()
