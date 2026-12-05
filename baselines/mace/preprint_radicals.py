"""The label-free preprint's spin test (v0.0.51; the Project's paper plan): two doublet radicals pulled apart in their
high-spin (triplet) state, for any MACE model.

    python baselines/mace/preprint_radicals.py [--models polar-1-s,polar-1-m,polar-1-l] [--device cpu] \
        [--out results/preprint/radicals.json]

Runs in the mace-polar env; a minute a model on a CPU.  Two doublets coupled high-spin have an exact separated limit,
whatever the electronic-structure convention: the triplet of two radicals far apart is the two doublets, its spin one
unpaired electron on each and no charge moved (OMol25 computes every non-singlet unrestricted).  So the interaction
E(AB, triplet) - E(A, doublet) - E(B, doublet) must vanish as R grows, and the spin on A must go to 1.  Identical
radicals are the controls; different ones test whether the model partitions spin and charge between fragments by
their own identities or by a structure-wide constraint (MACE-POLAR-1 adds the structure's missing alpha and beta charge
to every atom with Fukui weights normalised over the whole structure: mace/modules/extensions.py).

The singlet is printed beside, not as a test: its separated limit depends on the convention (restricted closed shell,
or broken symmetry), and OMol25 computes ordinary singlets restricted, broken symmetry only "where bonds are expected to
be breaking" (OMol25 section 2.7).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import preprint_common as P                                   # noqa: E402

RADICALS = {                                                  # doublets: symbols, positions (A)
    "H": (["H"], [[0.0, 0.0, 0.0]]),
    "F": (["F"], [[0.0, 0.0, 0.0]]),
    "Cl": (["Cl"], [[0.0, 0.0, 0.0]]),
    "Na": (["Na"], [[0.0, 0.0, 0.0]]),
    "Li": (["Li"], [[0.0, 0.0, 0.0]]),
    "OH": (["O", "H"], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]]),
    "CH3": (["C", "H", "H", "H"], [[0.0, 0.0, 0.0], [1.079, 0.0, 0.0], [-0.5395, 0.9344, 0.0],
                                   [-0.5395, -0.9344, 0.0]]),
}
CONTROLS = (("H", "H"), ("OH", "OH"), ("CH3", "CH3"), ("Na", "Na"), ("F", "F"))
HETERO = (("H", "F"), ("H", "Cl"), ("H", "OH"), ("CH3", "H"), ("CH3", "OH"), ("Na", "Cl"), ("Li", "F"), ("OH", "F"))
DIST = (3.0, 5.0, 10.0, 20.0, 50.0, 100.0, 1000.0, 10000.0)   # A, along z between the two first atoms
BAND = 0.05                                                   # kcal/mol: the separated limit, |c0| below


def limit(E, R=DIST):
    """the separated limit c0 and the 1/R coefficient c1 (kcal/mol, kcal/mol A) of E = c0 + c1/R through the two
    largest distances: identical radicals keep a small 1/R tail in these models (no charge moved) and reach 0."""
    (r1, r2), (e1, e2) = R[-2:], E[-2:]
    c0 = (r2 * e2 - r1 * e1) / (r2 - r1)
    return float(c0), float((e1 - c0) * r1)


def run(a):
    report = {"environment": P.environment(), "distances": list(DIST), "models": {}}
    for model in a.models.split(","):
        t0 = time.time()
        calc = P.load(model, a.device)
        e1 = {k: P.raw_energy(calc, s, np.array(p), 0, 2)[0] for k, (s, p) in RADICALS.items()}
        rows = {}
        for x, y in CONTROLS + HETERO:
            sa, pa = RADICALS[x]
            sb, pb = RADICALS[y]
            na = len(sa)
            r = {m: {"E": [], "q_A": [], "spin_A": []} for m in (3, 1)}
            for d in DIST:
                pos = np.concatenate([np.array(pa), np.array(pb) + [0.0, 0.0, d]])
                for m in (3, 1):
                    e, _, q, sp = P.raw_energy(calc, sa + sb, pos, 0, m)
                    r[m]["E"].append((e - e1[x] - e1[y]) * P.KCAL_PER_EV)
                    r[m]["q_A"].append(float(q[:na].sum()))
                    r[m]["spin_A"].append(float(sp[:na].sum()) if sp is not None else np.nan)
            c0, c1 = limit(r[3]["E"])
            rows[f"{x}+{y}"] = {"kind": "control" if x == y else "hetero", "triplet": r[3], "singlet": r[1],
                                "limit_kcal": c0, "inverse_R_kcal_A": c1, "separates": bool(abs(c0) <= BAND)}
        report["models"][model] = {"pairs": rows, "seconds": time.time() - t0}
        print(f"\n{model}: two doublets in the triplet, kcal/mol against the doublets alone at R (A); the separated "
              f"limit c0 of c0 + c1/R; at the largest R the charge and spin on A (exact: 0, 0 and 1)   "
              f"[{time.time() - t0:.0f} s]", flush=True)
        print("  pair       " + "".join(f"{d:>9g}" for d in DIST) + "     limit     q_A  spin_A   singlet (beside)")
        for name, r in rows.items():
            t = r["triplet"]
            ok = "separates" if r["separates"] else "FAILS"
            print(f"  {name:10s} " + "".join(f"{e:+9.3f}" for e in t["E"]) + f"  {r['limit_kcal']:+8.3f}  "
                  f"{t['q_A'][-1]:+.3f}  {t['spin_A'][-1]:+.3f}   {r['singlet']['E'][-1]:+9.3f}   {ok}", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(report, fh, indent=1, default=float)
    print(f"written {a.out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="polar-1-s,polar-1-m,polar-1-l")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results/preprint/radicals.json")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
