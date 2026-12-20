#!/usr/bin/env python
"""flex_gamma_curve.py -- EXPLORATORY (Claude, 20 Dec 2026; Vadic: "yes run the gamma curve"). How many Born-charge cells
does the charge flux's gamma need?

flex_born.py fit-gamma fitted gamma (2 terms) on 15 of the 20 training cells and read it on the other 5. gamma enters
the field forces linearly, and results/flex_born/field.npz holds every cell's basis forces (dF0, dFk) and VASP's Z*.E
(truth), so a fit on any subset of cells is a least-squares solve, with no model evaluation. Here: fit on n of the same
15 cells (every subset when there are at most MAX_ALL of them, else N_DRAW random ones), always read on the same 5
held-out cells (flex_born's hold, default_rng(19122026)), with flex_born's own fit_gamma / h_along_oh and
phaseb_read.read_t5. n = 15 must give gamma.json's numbers exactly (checked).

Beside: gamma's linear term alone (terms = 1: the first basis term of the same file), on all 15 cells and on each
one alone.

    python scripts/flex_gamma_curve.py        # env ec, NumPy only, seconds -> results/flex_born/gamma_curve.json
"""
import itertools
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
os.chdir(REPO)

import flex_born as FB                                   # noqa: E402
import flex_data as FD                                   # noqa: E402
import phaseb_read as PR                                 # noqa: E402

NS = (1, 2, 3, 5, 8, 10, 15)
MAX_ALL, N_DRAW, DRAW_SEED = 500, 200, 20122026
OUT = "results/flex_born/gamma_curve.json"


def main():
    t0 = time.time()
    f = np.load("results/flex_born/field.npz")
    idx, dF0, dFk, truth = list(f["cells"]), f["dF0"], f["dFk"], f["truth"]
    ref = json.load(open("results/flex_born/gamma.json"))
    d = np.load(os.path.join(FD.DATA, "cells.npz"), allow_pickle=False)
    cell = np.asarray(d["cell"], float)
    P = np.asarray(d["positions"], float)[idx]
    rng = np.random.default_rng(FB.HOLD_SEED)
    hold = np.sort(rng.choice(len(idx), FB.N_HOLD, replace=False))
    pool = np.setdiff1d(np.arange(len(idx)), hold)
    assert [idx[i] for i in hold] == ref["held_out"], (hold, ref["held_out"])
    X = np.stack([PR.whole(p, cell) for p in P[hold]])

    def read(g):
        F = dF0[hold] + sum(gk * x[hold] for gk, x in zip(g, dFk))
        t5 = PR.read_t5(F, truth[hold], P[hold], cell)
        return {"gamma": [float(x) for x in g], "T5a": t5["T5a"]["rel"], "T5b": t5["T5b"]["rel"],
                "intra": t5["intra"]["rel"], "Z_O": t5["Z_O"]["iso_model"], "Z_H": t5["Z_H"]["iso_model"],
                "H_along_OH": FB.h_along_oh(F, X)}

    base = read(np.zeros(dFk.shape[0]))
    vasp = {"Z_O": PR.read_t5(truth[hold], truth[hold], P[hold], cell)["Z_O"]["iso_truth"],
            "Z_H": PR.read_t5(truth[hold], truth[hold], P[hold], cell)["Z_H"]["iso_truth"],
            "H_along_OH": FB.h_along_oh(truth[hold], X)}
    drng = np.random.default_rng(DRAW_SEED)
    rec = {"exploratory": True, "what": __doc__.split("\n\n")[0], "cells": [int(x) for x in idx],
           "held_out": [int(idx[i]) for i in hold], "fit_pool": [int(idx[i]) for i in pool],
           "gamma_0_on_held_out": base, "vasp_on_held_out": vasp, "by_n": {}}
    keys = ("T5a", "T5b", "intra", "H_along_OH", "Z_O", "Z_H")
    print(f"held out {rec['held_out']}; without the flux: T5b {base['T5b']:.3f}, T5a {base['T5a']:.3f}, "
          f"H along O-H {base['H_along_OH']:+.3f} (VASP {vasp['H_along_OH']:+.3f})", flush=True)
    print(f"{'n':>3} {'fits':>5}  {'gamma_1 (10-50-90 %)':>26}  {'gamma_2 (10-50-90 %)':>26}  "
          f"{'T5b held out':>20}  {'T5a held out':>20}  {'H along O-H':>22}", flush=True)
    for n in NS:
        total = math.comb(len(pool), n)
        if total <= MAX_ALL:
            subsets = [np.array(s) for s in itertools.combinations(pool, n)]
        else:
            seen, subsets = set(), []
            while len(subsets) < N_DRAW:
                s = tuple(sorted(drng.choice(pool, n, replace=False)))
                if s not in seen:
                    seen.add(s)
                    subsets.append(np.array(s))
        rows = []
        for s in subsets:
            r = read(FB.fit_gamma(dF0, dFk, truth, s))
            r["fit_cells"] = [int(idx[i]) for i in s]
            rows.append(r)
        q = lambda v: [float(x) for x in np.percentile(v, [10, 50, 90])]          # noqa: E731
        summ = {"subsets": len(rows), "of": total, "all_subsets": total <= MAX_ALL,
                "gamma_1": q([r["gamma"][0] for r in rows]), "gamma_2": q([r["gamma"][1] for r in rows])}
        for k in keys:
            summ[k] = q([r[k] for r in rows])
            summ[k + "_max"] = float(np.max([r[k] for r in rows]))
        rec["by_n"][str(n)] = {"summary": summ, "fits": rows if n <= 2 else None}
        fmt = lambda v, p="+.2f": "/".join(format(x, p) for x in v)                # noqa: E731
        print(f"{n:>3} {len(rows):>5}  {fmt(summ['gamma_1']):>26}  {fmt(summ['gamma_2']):>26}  "
              f"{fmt(summ['T5b'], '.3f'):>20}  {fmt(summ['T5a'], '.3f'):>20}  {fmt(summ['H_along_OH'], '+.3f'):>22}"
              f"   [{time.time() - t0:.0f} s]", flush=True)
    full = rec["by_n"][str(len(pool))]["summary"]
    h = ref["sets"]["held_out"]["fitted"]
    ok = (np.allclose(full["gamma_1"][1], ref["gamma"][0]) and np.allclose(full["gamma_2"][1], ref["gamma"][1])
          and np.isclose(full["T5b"][1], h["T5b_atomic"]["rel"]) and np.isclose(full["T5a"][1], h["T5a_torques"]["rel"]))
    rec["n15_matches_gamma_json"] = bool(ok)
    print(f"n = 15 reproduces gamma.json: {ok}")
    singles = rec["by_n"]["1"]["fits"]
    print("one cell at a time (cell: gamma; held-out T5b, T5a):")
    for r in sorted(singles, key=lambda r: r["T5b"]):
        print(f"  {r['fit_cells'][0]:>4}: [{r['gamma'][0]:+.2f}, {r['gamma'][1]:+.2f}]; {r['T5b']:.3f}, {r['T5a']:.3f}")
    lin, one = dFk[:1], []
    g = FB.fit_gamma(dF0, lin, truth, pool)
    full = read(np.r_[g, np.zeros(dFk.shape[0] - 1)])
    for c in pool:
        r = read(np.r_[FB.fit_gamma(dF0, lin, truth, np.array([c])), np.zeros(dFk.shape[0] - 1)])
        r["fit_cells"] = [int(idx[c])]
        one.append(r)
    rng_ = lambda k: [float(min(r[k] for r in one)), float(max(r[k] for r in one))]     # noqa: E731
    rec["linear_only"] = {"all_15": full, "one_cell": one,
                          "one_cell_range": {k: rng_(k) for k in ("T5b", "T5a", "intra", "H_along_OH")}
                          | {"gamma_1": [float(min(r["gamma"][0] for r in one)), float(max(r["gamma"][0] for r in one))]}}
    o = rec["linear_only"]["one_cell_range"]
    print(f"linear term only: 15 cells gamma {full['gamma'][0]:.3f}, held-out T5b {full['T5b']:.3f}, T5a "
          f"{full['T5a']:.3f}, H along O-H {full['H_along_OH']:+.3f}; one cell gamma {o['gamma_1'][0]:.2f}-"
          f"{o['gamma_1'][1]:.2f}, T5b {o['T5b'][0]:.3f}-{o['T5b'][1]:.3f}, T5a {o['T5a'][0]:.3f}-{o['T5a'][1]:.3f}")
    json.dump(rec, open(OUT, "w"), indent=1)
    print(f"== {OUT}  [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
