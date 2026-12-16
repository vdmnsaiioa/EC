"""PolarMACE on T5′'s cells (notes/e4-a3-t5p-registration.md, registered 16 Dec 2026; read beside, not banded).

    python baselines/mace/a3_t5p.py results/e4_a3_mace/polarmace_s0/polarmace_s0_stagetwo.model --seed 0 [--device cpu]

Runs in the mace-polar env. Model-only: positions from test_n64 frames 10-19, never a label. As a3_periodic.py did for
T5's cells (with the field's sign fixed on 15 Dec): forces at 0 and 0.03 V/A along z through PolarMACE's field input
(external_field = -E), in float64, written in scripts/e4_a3_t5p.py's format (hartree/bohr) to
results/e4_a3_t5p/pred_polarmace_seed<k>.npz, which `scripts/e4_a3_t5p.py read` reads beside the harness models.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
import e4_a3 as A3                                              # noqa: E402  (NumPy only)
from a3_periodic import atoms_cell                              # noqa: E402

FIELD = 0.03                                                    # V/A along z
EV_A_PER_HARTREE_BOHR = 27.211386245988 / 0.529177210903


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    os.chdir(REPO)
    import torch
    from mace.calculators import MACECalculator
    from mace.tools import torch_tools
    dest = os.path.join("results/e4_a3_t5p", f"pred_polarmace_seed{a.seed}.npz")
    if os.path.exists(dest):
        print(f"{dest}: written already")
        return
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    calc = MACECalculator(model_paths=a.model, device=device, default_dtype="float64", compute_stress=False)
    model = calc.models[0]
    if type(model).__name__ != "PolarMACE":
        raise SystemExit(f"{a.model}: a {type(model).__name__}, not PolarMACE (the others have no field input)")

    def forces(atoms):
        batch = calc._atoms_to_batch(atoms)
        with torch_tools.default_dtype("float64"):
            d = batch.to_dict()
            d["external_field"] = torch.tensor(np.asarray(atoms.info["external_field"], float).reshape(1, 3),
                                               dtype=torch.float64, device=d["positions"].device)
            out = model(d, compute_force=True, compute_stress=False)
        return out["forces"].detach().cpu().numpy() / EV_A_PER_HARTREE_BOHR

    t0 = time.time()
    F = A3.load_frames("test_n64")
    P, cell = F["positions"], F["cell"]
    F0, FE = [], []
    for f in A3.T5P_FRAMES:
        F0.append(forces(atoms_cell(P[f], cell, [0.0, 0.0, 0.0])))
        FE.append(forces(atoms_cell(P[f], cell, [0.0, 0.0, FIELD])))
        print(f"  cell {f}  [{time.time() - t0:.0f} s]", flush=True)
    meta = {"model": "polarmace", "seed": a.seed, "file": os.path.abspath(a.model), "external_field_sign": -1,
            "frames": list(A3.T5P_FRAMES), "field_V_A": FIELD, "units": "forces hartree/bohr", "device": device,
            "seconds": time.time() - t0, "written": time.strftime("%Y-%m-%d %H:%M"),
            "registration": "notes/e4-a3-t5p-registration.md"}
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    np.savez(dest + ".tmp.npz", frame=np.array(A3.T5P_FRAMES), field_V_A=np.array(FIELD), meta=np.array(json.dumps(meta)),
             forces_0=np.stack(F0), forces_E=np.stack(FE))
    os.replace(dest + ".tmp.npz", dest)
    print(f"written {dest}  [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
