#!/usr/bin/env python
"""flex_born.py -- exploratory, after B2a's reading (19 Dec 2026): the hydrogen-bond charge flux's gamma
(sseft.flexible.with_charge_flux, v0.0.56) fitted to VASP's Born charges on flexible *training* cells
(FLEX_TRAIN=1 run_flex_eps.sh: flex_data.eps_train_cells(), never a validation or test cell).

    python scripts/flex_born.py fit-gamma [--config configs/flex_train_alpha.yaml] [--terms 2]
        env ec, GPU: results/flex_born/gamma.json (and field.npz, the field forces of every basis term)

Why gamma can be fitted before any training: the field's forces do not depend on E_0 (it never sees the field). They
are the surfaces' charges and charge flux, the read-out's response (held: the same in every seed) and, with
alpha(geometry), its correction. So the base run's parameters give them, and they are linear in gamma:
dF(gamma) = dF_0 + sum_k gamma_k dF_k, each from (F(+E) - F(-E)) / 2 at 0.03 V/A along x, y, z
(phaseb_read.part_field). gamma is the least-squares fit of every atom's field forces against VASP's Z*.E on 15 of
the cells; the other 5 are held out (default_rng(19122026)), as T5''s Born step held out WP5's. Read on both: T5a's and
T5b's measures (phaseb_read.read_t5) and H's Born charge along its O-H, the component B2a's diagnosis found missing.
The held-out torques say whether the read-out also needs a Born step on flexible cells (T5a, B2a's issue 3).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

import flex_data as FD                                   # noqa: E402
import phaseb_read as PR                                 # noqa: E402

OUT = "results/flex_born"
EPS_TRAIN = "results/flex_data/eps_train"
HOLD_SEED, N_HOLD = 19122026, 5


def fit_gamma(dF0, dFk, truth, fit):
    """gamma (K,) minimising |dF0 + sum_k gamma_k dFk[k] - truth|^2 over the cells `fit`; dF0, truth (C, 3, N, 3),
    dFk (K, C, 3, N, 3)."""
    A = np.stack([np.asarray(d)[fit].ravel() for d in dFk], axis=1)
    y = (np.asarray(truth) - np.asarray(dF0))[fit].ravel()
    g, *_ = np.linalg.lstsq(A, y, rcond=None)
    return g


def h_along_oh(dF, X, field=PR.FIELD_V_A):
    """the mean of every H's Born charge along its own O-H (e), from field forces (C, 3, N, 3) eV/A at whole
    molecules X (C, n, 3, 3) A."""
    Z = np.transpose(dF, (0, 2, 1, 3)) / field                              # (C, atoms, field, force)
    C, n = X.shape[:2]
    Zm = Z.reshape(C, n, 3, 3, 3)
    v = []
    for h in (1, 2):
        u = X[:, :, h] - X[:, :, 0]
        u /= np.linalg.norm(u, axis=-1, keepdims=True)
        v.append(np.einsum("cni,cnij,cnj->cn", u, Zm[:, :, h], u))
    return float(np.mean(v))


def run_fit_gamma(a):
    import flex_train as FT
    from sseft import water as W
    from sseft.flexible import pin_flexible_site_model, with_charge_flux, charge_flux
    import e4_water as E4
    import e4_job17 as J17
    J17.no_gpu_autotune()
    cfg = FT.load_config(a.config)
    S0 = FT.surfaces(cfg)
    if charge_flux(S0) is not None:
        raise SystemExit(f"{a.config} has the charge flux on already: fit gamma on the config without it")
    bcfg, j18, a3, setup, params, _ = FT.base_run(cfg)
    K, om = int(bcfg["model"]["K"]), float(bcfg["model"]["omega0"])
    d3 = json.load(open(a3["pins"]))["d3"]
    d = np.load(os.path.join(FD.DATA, "cells.npz"), allow_pickle=False)
    cell = np.asarray(d["cell"], float)
    idx, Zs, why = [], [], {}
    for k in FD.eps_train_cells():
        r, w = PR.parse_eps_cell(k, a.eps_dir, np.asarray(d["positions"]).shape[1])
        if r is None:
            why[k] = w
            continue
        idx.append(k); Zs.append(r[1])
    if len(idx) < N_HOLD + 3:
        raise SystemExit(f"{len(idx)} training cells with Born charges ({why}); run FLEX_TRAIN=1 run_flex_eps.sh first")
    cells = {"positions": np.asarray(d["positions"], float)[idx], "cell": cell, "eps": np.ones(len(idx), bool)}
    truth = PR.truth_field({"born": np.array(Zs)})                           # (C, 3, N, 3) eV/A

    def arm(S):
        def pin(P_list, c=None):
            sts = []
            for p in P_list:
                st = W.water_structure(np.asarray(p, float), pinned_q=False)
                if c is not None:
                    st.cell, st.pbc = W.ang_to_bohr(np.asarray(c, float)), True
                sts.append(st)
            pin_flexible_site_model(sts, S0, K, om)
            W.pin_d3_dispersion(sts, d3, K, om)
            return sts
        return {"arm": "gamma_basis", "seed": 0, "params": params, "rung_open": setup["rung_open"], "S": S, "K": K,
                "pin": pin, "flexible": True, "in_cell": lambda cb: E4.in_cell(setup["rung_cell"], cb)}

    t0 = time.time()
    basis = [None] + [np.eye(a.terms)[k] for k in range(a.terms)]
    dF = []
    for g in basis:
        S = S0 if g is None else with_charge_flux(S0, g, a.on, a.off)
        dF.append(PR.part_field(arm(S), cells)["dF"] * PR.EV_A_PER_HARTREE_BOHR)
        print(f"  basis {'0' if g is None else list(g)}: {len(idx)} cells  [{time.time() - t0:.0f} s]", flush=True)
    dF0, dFk = dF[0], [x - dF[0] for x in dF[1:]]                            # linear: the unit terms less the zero
    rng = np.random.default_rng(HOLD_SEED)
    hold = np.sort(rng.choice(len(idx), N_HOLD, replace=False))
    fit = np.setdiff1d(np.arange(len(idx)), hold)
    g = fit_gamma(dF0, dFk, truth, fit)
    model = dF0 + sum(gk * x for gk, x in zip(g, dFk))
    X = np.stack([PR.whole(p, cell) for p in cells["positions"]])
    rec = {"exploratory": True, "config": a.config, "base": cfg["base"], "gamma": [float(x) for x in g],
           "gamma_units": "e / (bohr au^k), k = 1..terms", "on_A": a.on, "off_A": a.off, "cells": idx,
           "held_out": [idx[i] for i in hold], "failed": why, "field_V_A": PR.FIELD_V_A, "sets": {}}
    for name, sel in (("fit", fit), ("held_out", hold)):
        r = {}
        for tag, F in (("gamma_0", dF0), ("fitted", model)):
            t5 = PR.read_t5(F[sel], truth[sel], cells["positions"][sel], cell)
            r[tag] = {"T5a_torques": t5["T5a"], "T5b_atomic": t5["T5b"], "intra": t5["intra"], "Z_O": t5["Z_O"],
                      "Z_H": t5["Z_H"], "H_along_OH": h_along_oh(F[sel], X[sel])}
        r["vasp_H_along_OH"] = h_along_oh(truth[sel], X[sel])
        rec["sets"][name] = r
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(rec, open(os.path.join(a.out_dir, "gamma.json"), "w"), indent=1)
    np.savez(os.path.join(a.out_dir, "field.npz"), cells=np.array(idx), dF0=dF0, dFk=np.array(dFk), truth=truth)
    h = rec["sets"]["held_out"]
    print(f"gamma {rec['gamma']}; held-out cells: T5b {h['gamma_0']['T5b_atomic']['rel']:.3f} -> "
          f"{h['fitted']['T5b_atomic']['rel']:.3f}, T5a {h['gamma_0']['T5a_torques']['rel']:.3f} -> "
          f"{h['fitted']['T5a_torques']['rel']:.3f}; H along O-H {h['gamma_0']['H_along_OH']:+.3f} -> "
          f"{h['fitted']['H_along_OH']:+.3f} (VASP {h['vasp_H_along_OH']:+.3f})  [{time.time() - t0:.0f} s]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit-gamma")
    f.add_argument("--config", default="configs/flex_train_alpha.yaml")
    f.add_argument("--terms", type=int, default=2, help="gamma's powers of the field: 1 linear, 2 and quadratic")
    f.add_argument("--on", type=float, default=5.0, help="the source taper's start (A)")
    f.add_argument("--off", type=float, default=6.0, help="the source taper's end (A)")
    f.add_argument("--eps_dir", default=EPS_TRAIN)
    f.add_argument("--out_dir", default=OUT)
    a = ap.parse_args()
    {"fit-gamma": run_fit_gamma}[a.cmd](a)


if __name__ == "__main__":
    main()
