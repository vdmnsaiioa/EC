"""The label-free preprint: LaTeX rows for the spectator test's tables, from results/preprint/spectator/*.json (registered,
preprint/spectator_prereg.md) and results/preprint/spectator_distance/*.json (exploratory).  Prints the rows; nothing
is computed here but differences, maxima and counts.

    python preprint/spectator_tables.py [main | A25 | A10000 | B2 | stats | distance]
"""
import json
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(REPO, "results/preprint/spectator")
MODELS = (("polar-1-s", "MACE-POLAR-1 S"), ("polar-1-m", "MACE-POLAR-1 M"), ("polar-1-l", "MACE-POLAR-1 L"),
          ("aimnet2-nse_0", "AIMNet2-NSE 0"), ("aimnet2-nse_1", "AIMNet2-NSE 1"), ("aimnet2-nse_2", "AIMNet2-NSE 2"),
          ("aimnet2-nse_3", "AIMNet2-NSE 3"))
RADICALS = ("H", "F", "Cl", "OH", "CH3")
TEX = {"H": "H", "F": "F", "Cl": "Cl", "OH": "OH", "CH3": "CH$_3$", "H2O": "H$_2$O"}
RX = {"R1": r"CH$_4$\,+\,OH", "R2": r"CH$_4$\,+\,Cl"}
SEP, MATTERS = 0.05, 1.0


def load(m):
    return json.load(open(os.path.join(D, f"{m}.json")))


def f(v, nd=1):
    s = f"{v:+.{nd}f}"
    return s.replace("-", "$-$")


def bold(v, s):
    return rf"\textbf{{{s}}}" if abs(v) >= MATTERS else s


def main_rows():
    """per model: each reaction's barrier alone, and the shifts by H at 1e4 A; the largest shift over the radical
    spectators; how many of the 10 radical cases shift the reaction energy or the barrier by 1 kcal/mol or more."""
    for m, name in MODELS:
        A = load(m)["A"]
        cells, big, n_big = [], (0.0, ""), 0
        for rx in ("R1", "R2"):
            r = A[rx]
            h = r["spectators"]["H"]["10000.0"]
            cells += [f"{r['barrier']:.1f}", f(h["delta_rxn"]), f(h["delta_ts"])]
            for x in RADICALS:
                v = r["spectators"][x]["10000.0"]
                mx = max(abs(v["delta_rxn"]), abs(v["delta_ts"]))
                n_big += mx >= MATTERS
                if mx > big[0]:
                    q = "rxn" if abs(v["delta_rxn"]) >= abs(v["delta_ts"]) else "ts"
                    big = (mx, v[f"delta_{q}"], rx, x, q)
        _, val, rx, x, q = big
        sym = r"\Delta E" if q == "rxn" else r"\Delta E^\ddagger"
        print(f"{name} & " + " & ".join(cells) + f" & {f(val)} (${sym}$, {rx}\\,+\\,{TEX[x]}) & {n_big} \\\\")


def a_rows(d):
    """every combination at distance d: delta_rxn / delta_TS, one column per model"""
    reps = {m: load(m)["A"] for m, _ in MODELS}
    for rx in ("R1", "R2"):
        for x in RADICALS + ("H2O",):
            cells = []
            for m, _ in MODELS:
                v = reps[m][rx]["spectators"][x][d]
                cells.append(f"{f(v['delta_rxn'], 2)} / {f(v['delta_ts'], 2)}")
            print(f"{RX[rx]} & {TEX[x]} & " + " & ".join(cells) + r" \\")
        print(r"\addlinespace")


def b2_rows():
    reps = {m: load(m)["B2"] for m, _ in MODELS}
    for N in ("2", "4", "8", "16"):
        print(f"{N} & " + " & ".join(f"{f(reps[m][N]['delta_E_per_radical'], 2)} "
                                    f"[{f(min(reps[m][N]['spins']), 2)}, {f(max(reps[m][N]['spins']), 2)}]"
                                    for m, _ in MODELS) + r" \\")


def stats():
    for m, name in MODELS:
        rep = load(m)
        A = rep["A"]
        out = {}
        for d in ("25.0", "1000.0", "10000.0"):
            vals = [(max(abs(A[rx]["spectators"][x][d]["delta_rxn"]), abs(A[rx]["spectators"][x][d]["delta_ts"])), rx, x)
                    for rx in A for x in RADICALS]
            out[d] = (max(vals)[0], sum(v[0] >= MATTERS for v in vals), sum(v[0] <= SEP for v in vals))
        drift = max(max(abs(A[rx]["spectators"][x]["1000.0"][f"delta_{q}"] - A[rx]["spectators"][x]["10000.0"][f"delta_{q}"])
                        for q in ("rxn", "ts")) for rx in A for x in RADICALS + ("H2O",))
        d25 = max(max(abs(A[rx]["spectators"][x]["25.0"][f"delta_{q}"] - A[rx]["spectators"][x]["10000.0"][f"delta_{q}"])
                      for q in ("rxn", "ts")) for rx in A for x in RADICALS + ("H2O",))
        h2o = max(max(abs(A[rx]["spectators"]["H2O"]["10000.0"][f"delta_{q}"]) for q in ("rxn", "ts")) for rx in A)
        B1 = rep["B1"]
        s64 = {x: B1[x]["64"]["spin_radical"] for x in B1}
        e_max = max(abs(r["delta_E"]) for x in B1 for r in B1[x].values())
        s_rng = (min(r["spin_radical"] for x in B1 for r in B1[x].values()),
                 max(r["spin_radical"] for x in B1 for r in B1[x].values()))
        print(f"{name}: max|d| (count>=1, count<=0.05 of 10) " +
              ", ".join(f"{k}: {v[0]:.1f} ({v[1]}, {v[2]})" for k, v in out.items()) +
              f"; |d(1e3)-d(1e4)| max {drift:.2f}; |d(25)-d(1e4)| max {d25:.2f}; H2O max {h2o:.2f}; "
              f"B1 s_R(64) {s64}, s_R range [{s_rng[0]:.2f}, {s_rng[1]:.2f}], max|dE| {e_max:.1f}; "
              f"barriers {A['R1']['barrier']:.2f}, {A['R2']['barrier']:.2f}; dE_rxn {A['R1']['reaction_energy']:.2f}, "
              f"{A['R2']['reaction_energy']:.2f}")


def distance():
    dd = os.path.join(REPO, "results/preprint/spectator_distance")
    for m, name in MODELS[:3]:
        fn = os.path.join(dd, f"{m}.json")
        if not os.path.exists(fn):
            continue
        rep = json.load(open(fn))
        dist = [str(x) for x in rep["distances_A"]]
        print(f"{name}:")
        for rx, r in rep["A"].items():
            for x, byd in r["spectators"].items():
                v = np.array([[byd[d]["delta_rxn"], byd[d]["delta_ts"]] for d in dist])
                last = v[-1]
                k = next((i for i in range(len(dist)) if np.abs(v[i:] - last).max() <= SEP), None)
                print(f"  {rx}+{x:3s} d_rxn " + " ".join(f"{a:+7.2f}" for a in v[:, 0]) +
                      f"  | within 0.05 of 1e6 from {dist[k] if k is not None else '-'} A")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "stats"
    {"main": main_rows, "A25": lambda: a_rows("25.0"), "A10000": lambda: a_rows("10000.0"), "B2": b2_rows,
     "stats": stats, "distance": distance}[what]()
