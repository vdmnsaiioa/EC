"""The label-free preprint's curves (v0.0.51; the Project's paper plan, Figs 1 and 3): the interaction against the
separation on a fine grid, 2.5 to 10^4 A, for any MACE model.

    python baselines/mace/preprint_sweep.py [--models polar-1-s,polar-1-m,polar-1-l] [--device cpu] \
        [--out results/preprint/sweep.json]

Runs in the mace-polar env; a few minutes a model on a CPU.  Systems, each at every separation on GRID (the smallest
atom-atom distance for molecules, as job 17R; between the two first atoms for radicals):
  closed-shell neutral pairs (singlet), job 17R's frames (seed and orientations), all 4 orientations:
      H2O-CH3COCH3 and NH3-HF (hetero), H2O-H2O (the control);
  two doublets in the triplet (preprint_radicals.py's geometries): H+OH and CH3+H (hetero), OH+OH (the control);
  NaCl in the triplet (job 17R's geometry along z; the triplet's separated limit is the two neutral doublets).
Per point: the interaction (kcal/mol, against the fragments alone: neutral singlets; doublets), the net charge and the
spin on A (the model's own).  Nothing here is a test; the tests are preprint_verify.py and preprint_radicals.py.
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
sys.path.insert(0, HERE)
import e4_job17r as R17                                       # noqa: E402
import preprint_common as P                                   # noqa: E402
from preprint_radicals import RADICALS                        # noqa: E402

GRID = tuple(float(x) for x in np.round(np.geomspace(2.5, 1e4, 37), 4))
MOLECULE_PAIRS = (("H2O", "CH3COCH3"), ("NH3", "HF"), ("H2O", "H2O"))
RADICAL_PAIRS = (("H", "OH"), ("CH3", "H"), ("OH", "OH"))


def molecules(calc, a, b):
    _, s = R17.pair_system(a, b, gaps=GRID)
    nA = len(s["symbols_A"])
    out = []
    for k in range(len(s["A"])):
        A = s["A"][k]
        eA = P.raw_energy(calc, s["symbols_A"], A)[0]
        eB = P.raw_energy(calc, s["symbols_B"], s["B"][k, 0])[0]
        E, Q, S = [], [], []
        for g in range(len(GRID)):
            e, _, q, sp = P.raw_energy(calc, s["symbols_A"] + s["symbols_B"], np.concatenate([A, s["B"][k, g]]))
            E.append((e - eA - eB) * P.KCAL_PER_EV)
            Q.append(float(q[:nA].sum()))
            S.append(float(sp[:nA].sum()) if sp is not None else None)
        out.append({"orientation": k, "E": E, "q_A": Q, "spin_A": S})
    return out


def doublets(calc, symA, posA, symB, posB, mult):
    """two doublet fragments, B moved along z; the interaction against both alone as doublets."""
    eA = P.raw_energy(calc, symA, posA, 0, 2)[0]
    eB = P.raw_energy(calc, symB, posB, 0, 2)[0]
    nA = len(symA)
    E, Q, S = [], [], []
    for d in GRID:
        e, _, q, sp = P.raw_energy(calc, symA + symB, np.concatenate([posA, posB + [0.0, 0.0, d]]), 0, mult)
        E.append((e - eA - eB) * P.KCAL_PER_EV)
        Q.append(float(q[:nA].sum()))
        S.append(float(sp[:nA].sum()) if sp is not None else None)
    return {"E": E, "q_A": Q, "spin_A": S}


def run(a):
    report = {"environment": P.environment(), "grid": list(GRID), "models": {}}
    for model in a.models.split(","):
        t0 = time.time()
        calc = P.load(model, a.device)
        res = {}
        for x, y in MOLECULE_PAIRS:
            res[f"{x}-{y}"] = {"kind": "control" if x == y else "hetero", "state": "singlet",
                               "orientations": molecules(calc, x, y)}
        for x, y in RADICAL_PAIRS:
            (sa, pa), (sb, pb) = RADICALS[x], RADICALS[y]
            res[f"{x}+{y}"] = {"kind": "control" if x == y else "hetero", "state": "triplet",
                               **doublets(calc, sa, np.array(pa), sb, np.array(pb), 3)}
        z = np.zeros((1, 3))
        res["Na+Cl"] = {"kind": "hetero", "state": "triplet", **doublets(calc, ["Na"], z, ["Cl"], z, 3)}
        report["models"][model] = {"systems": res, "seconds": time.time() - t0}
        print(f"\n{model}: interaction (kcal/mol) at 10, 100, 1000, 10^4 A   [{time.time() - t0:.0f} s]", flush=True)
        at = [int(np.argmin(np.abs(np.array(GRID) - d))) for d in (10.0, 100.0, 1000.0, 1e4)]
        for name, r in res.items():
            rows = [o["E"] for o in r["orientations"]] if "orientations" in r else [r["E"]]
            for k, E in enumerate(rows):
                print(f"  {name + (' #' + str(k) if len(rows) > 1 else ''):20s} {r['state']:8s} "
                      + "".join(f"{E[i]:+10.4f}" for i in at), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(report, fh, indent=1, default=float)
    print(f"written {a.out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="polar-1-s,polar-1-m,polar-1-l")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results/preprint/sweep.json")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
