"""Exploratory (6 Dec 2026; run on CPU, outputs in results/preprint/rotation_offsets/): is MACE-POLAR-1's rotation spread graph_longrange's finite-offset real-space dipoles?

Scales the displacement of the energy's dipole charges (default 0.02 A) and the field features' forward-difference
step (default 0.1 A) by f, separately and together, and prints each molecule's energy spread over 8 orientations
(job 17R's frames), by part.  l1_factors carry 1/offset and are rescaled with it.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

EC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(EC, "scripts"))
sys.path.insert(0, os.path.join(EC, "baselines/mace"))
import e4_job17r as R17                                       # noqa: E402
import preprint_common as P                                   # noqa: E402
from graph_longrange.realspace_electrostatics import (       # noqa: E402
    RealSpaceFiniteDifferenceElectrostaticFeatures as Feat, RealSpaceFiniteDiffereneEnergy as Ener)

MOLS = ("H2O", "NH3", "HF", "CH4", "CH3OH", "CH3CN", "CH3COCH3", "C6H6")


def set_offsets(model, f_feat, f_ener):
    for m in model.modules():
        if isinstance(m, (Feat, Ener)):
            if not hasattr(m, "_offset0"):
                m._offset0 = float(m.offset)
                if isinstance(m, Feat):
                    m._l1_0 = m.l1_factors.clone()
            f = f_feat if isinstance(m, Feat) else f_ener
            new = m._offset0 * f
            m.offset = new
            for i, ax in enumerate(("x", "y", "z")):
                v = torch.zeros(3, dtype=getattr(m, ax).dtype)
                v[i] = new
                getattr(m, ax).copy_(v)
            if isinstance(m, Feat):
                m.l1_factors.copy_(m._l1_0 * (m._offset0 / new))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="polar-1-m")
    ap.add_argument("--mols", default=",".join(MOLS))
    ap.add_argument("--out")
    a = ap.parse_args()
    calc = P.load(a.model, "cpu", documented=True)
    model = calc.models[0]
    offs = sorted({(type(m).__name__, float(m.offset)) for m in model.modules() if isinstance(m, (Feat, Ener))})
    print(a.model, "offsets:", offs, flush=True)
    settings = [("both", f, f) for f in (1.0, 0.1, 0.01, 0.001)] + \
               [("feat only", 0.01, 1.0), ("energy only", 1.0, 0.01)]
    res = {}
    for mol in a.mols.split(","):
        sym, Pos = R17.rotated(mol, 8)
        for tag, ff, fe in settings:
            set_offsets(model, ff, fe)
            t = time.time()
            rows = [P.raw_energy(calc, sym, p) for p in Pos]
            E = np.array([r[0] for r in rows]) * P.KCAL_PER_EV
            parts = {k: float(np.ptp([r[1][k] for r in rows]) * P.KCAL_PER_EV) for k in rows[0][1]}
            key = f"{mol}|{tag}|{ff:g}|{fe:g}"
            res[key] = {"total": float(np.ptp(E)), **parts}
            print(f"{mol:9s} {tag:12s} f_feat={ff:<6g} f_ener={fe:<6g} total {np.ptp(E):.2e}  " +
                  "  ".join(f"{k.split('_')[0]} {v:.2e}" for k, v in parts.items()) + f"  ({time.time()-t:.1f}s)",
                  flush=True)
        set_offsets(model, 1.0, 1.0)
    if a.out:
        json.dump({"model": a.model, "offsets": offs, "spreads_kcal": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
