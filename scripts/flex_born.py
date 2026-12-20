#!/usr/bin/env python
"""flex_born.py -- exploratory, after B2a's reading (19 Dec 2026): the hydrogen-bond charge flux's gamma
(sseft.flexible.with_charge_flux, v0.0.56) fitted to VASP's Born charges on flexible *training* cells
(FLEX_TRAIN=1 run_flex_eps.sh: flex_data.eps_train_cells(), never a validation or test cell).

    python scripts/flex_born.py fit-gamma [--config configs/flex_train_alpha.yaml] [--terms 2]
        env ec, GPU: results/flex_born/gamma.json (and field.npz, the field forces of every basis term)
    python scripts/flex_born.py born-step [--smoke]       (21 Dec; run_flex_born_step.sh: one 3090)
        the read-out's Born step on the flexible training cells with gamma's linear term refitted between rounds:
        results/flex_born/born_step.{json,readout.pkl}, gamma_born_step.json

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


# ------------------------------------------------------------------ the Born step on flexible cells (21 Dec)
BORN_STEP = {"params": "last", "w_torque": 1e-3, "w_net": 0.0, "w_atomic": 1e-3, "maxiter": [150, 50],
             "max_hours": 7.0, "scale": "leaf", "eval_every": 5}


def born_terms(F0, FE, P, tt, tf, ta):
    """sum |tau - tau_VASP|^2, sum |F_net - F_net,VASP|^2, sum |dF - dF_VASP|^2 over the three fields (eV, eV/A), and
    the model's torques (3, n_mol, 3), net forces (3, n_mol, 3) and field forces (3, n, 3): F0 (N, 3), FE (3, N, 3)
    hartree/bohr at zero field and at FIELD_V_A along x, y, z; P (n, 3) A, whole molecules (O, H, H each)."""
    import jax.numpy as jnp
    n = P.shape[0]
    dF = (FE[:, :n] - F0[None, :n]) * PR.EV_A_PER_HARTREE_BOHR
    X = P.reshape(-1, 3, 3)
    m3 = jnp.asarray(PR.MASS)
    com = (m3[None, :, None] * X).sum(1) / m3.sum()
    tau = jnp.cross((X - com[:, None, :])[None], dF.reshape(3, -1, 3, 3)).sum(2)
    fn = dF.reshape(3, -1, 3, 3).sum(2)
    return jnp.sum((tau - tt) ** 2), jnp.sum((fn - tf) ** 2), jnp.sum((dF - ta) ** 2), tau, fn, dF


def flex_fns(pc, rung, ro_of, S):
    """jitted forces of the flexible model (sseft.flexible, surfaces S: alpha(geometry), the charge flux) at the read-out
    parameters th, their vector-Jacobian product in th, and the Born term's gradient in (F0, FE)."""
    import jax
    from sseft import flexible as FX

    def forces(th, b, E):
        return FX.flexible_energy_forces({**pc, "readout": ro_of(th)}, rung, {**b, "E_ext": E}, S)[1]

    def scalar(F0, FE, P, tt, tf, ta, w):
        st, sf, sa, _, _, _ = born_terms(F0, FE, P, tt, tf, ta)
        return w[0] * st + w[1] * sf + w[2] * sa
    return {"f_fwd": jax.jit(forces),
            "f_vjp": jax.jit(lambda th, b, E, cot: jax.vjp(lambda t: forces(t, b, E), th)[1](cot)[0]),
            "terms": jax.jit(born_terms), "grad": jax.jit(jax.grad(scalar, argnums=(0, 1)))}


def _fields():
    out = [np.zeros(3)]
    for i in range(3):
        e = np.zeros(3)
        e[i] = PR.FIELD_V_A / PR.V_A_PER_AU
        out.append(e)
    return out


def born_value_grad(fns, th, batches, P, tt, tf, ta, cells, w, grad=True):
    """the Born term over cells, its gradient in th, and per cell the model's torques, net forces and field forces."""
    Es = _fields()
    L, g, out = 0.0, np.zeros_like(th), {}
    for c in cells:
        b = batches[c]
        F = [np.asarray(fns["f_fwd"](th, b, E)) for E in Es]
        F0, FE = F[0], np.stack(F[1:])
        st, sf, sa, tm, fm, dF = fns["terms"](F0, FE, P[c], tt[c], tf[c], ta[c])
        L += w[0] * float(st) + w[1] * float(sf) + w[2] * float(sa)
        out[c] = (np.asarray(tm), np.asarray(fm), np.asarray(dF))
        if grad:
            g0, gE = fns["grad"](F0, FE, P[c], tt[c], tf[c], ta[c], np.asarray(w, float))
            g = g + np.asarray(fns["f_vjp"](th, b, Es[0], g0))
            for i in range(3):
                g = g + np.asarray(fns["f_vjp"](th, b, Es[i + 1], gE[i]))
    return L, g, out


def field_forces(fns, th, batches, P, cells):
    """(cells, 3, n, 3) eV/A: F(E) - F(0) at FIELD_V_A along x, y, z."""
    Es = _fields()
    out = []
    for c in cells:
        F = [np.asarray(fns["f_fwd"](th, batches[c], E)) for E in Es]
        n = P[c].shape[0]
        out.append(np.stack([(F[i + 1][:n] - F[0][:n]) * PR.EV_A_PER_HARTREE_BOHR for i in range(3)]))
    return np.array(out)


def linear_gamma(path):
    """gamma's linear term alone: the γ curve's fit on all 15 cells (flex_gamma_curve.py, 4.31), else gamma.json's first."""
    d = json.load(open(path))
    if "linear_only" in d:
        return float(d["linear_only"]["all_15"]["gamma"][0])
    return float(d["gamma"][0])


def run_born_step(a):
    """the read-out's Born step on flexible training cells, with the charge flux's linear gamma refitted between rounds
    (block coordinate descent): round r refits the read-out's output layers by L-BFGS-B at gamma_r against VASP's
    torques and atomic field forces on the 15 fitted cells beside the matching's anchors (T5''s objective, e4_a3_bulk's
    born_setup: A1's far probes and the 60 calibration clusters, from the held read-out); then gamma_{r+1} is the
    closed-form fit of the atomic field forces at that read-out (fit-gamma's). Read on the 5 held-out cells (fit-gamma's
    split), never in the objective. Exploratory: training cells only."""
    import pickle
    import jax
    from scipy.optimize import minimize
    import e4_a3_born_fit as BFT
    import e4_a3_bulk as BB
    import e4_water as E4
    import flex_train as FT
    from sseft import water as W
    from sseft.flexible import pin_flexible_site_model, with_charge_flux, charge_flux
    import e4_job17 as J17
    J17.no_gpu_autotune()
    t_start = time.time()
    st = dict(BORN_STEP)
    st.update({k: v for k, v in (("w_torque", a.w_torque), ("w_atomic", a.w_atomic), ("max_hours", a.max_hours))
               if v is not None})
    if a.maxiter:
        st["maxiter"] = [int(x) for x in a.maxiter.split(",")]
    cfg = FT.load_config(a.config)
    S_a = FT.surfaces(cfg)
    if charge_flux(S_a) is not None:
        raise SystemExit(f"{a.config} has the charge flux on: the step refits its gamma itself")
    bcfg, j18, a3, setup, params, _ = FT.base_run(cfg)
    arm = cfg["base"]["arm"]
    born = {**BB.born_spec(a3["arms"][arm]), "params": st["params"], "scale": st["scale"]}
    K, om = int(bcfg["model"]["K"]), float(bcfg["model"]["omega0"])
    d3 = json.load(open(a3["pins"]))["d3"]
    d = np.load(os.path.join(FD.DATA, "cells.npz"), allow_pickle=False)
    cell = np.asarray(d["cell"], float)
    idx, Zs, why = [], [], {}
    for k in FD.eps_train_cells():
        r, w = PR.parse_eps_cell(k, a.eps_dir, np.asarray(d["positions"]).shape[1])
        if r is None:
            why[k] = w
        else:
            idx.append(k); Zs.append(r[1])
    if len(idx) < N_HOLD + 3:
        raise SystemExit(f"{len(idx)} training cells with Born charges ({why})")
    hold = list(np.sort(np.random.default_rng(HOLD_SEED).choice(len(idx), N_HOLD, replace=False)))
    fit = [i for i in range(len(idx)) if i not in hold]
    if a.smoke:
        fit, hold = fit[:1], hold[:1]
    P = [PR.whole(d["positions"][k], cell).reshape(-1, 3) for k in idx]
    ta = [PR.FIELD_V_A * np.transpose(Z, (1, 0, 2)) for Z in Zs]                 # (3, N, 3) eV/A: the field's index first
    import e4_a3_read as R
    tt = [np.stack([R.torques(ta[c][i], P[c]) for i in range(3)]) for c in range(len(idx))]
    tf = [ta[c].reshape(3, -1, 3, 3).sum(2) for c in range(len(idx))]
    truth = {"cells": idx, "P": P, "Zv": np.array(Zs), "tt": tt, "tf": tf, "cell": cell}
    s = BB.born_setup(bcfg, j18, a3, arm, setup, params["readout"], truth, born, a.smoke)
    sts = []
    for p in P:
        x = W.water_structure(np.asarray(p, float), pinned_q=False)
        x.cell, x.pbc = W.ang_to_bohr(cell), True
        sts.append(x)
    pin_flexible_site_model(sts, S_a, K, om)
    W.pin_d3_dispersion(sts, d3, K, om)
    batches = [PR._one(x, s["rung"].K) for x in sts]
    afn = BFT.build_fns(s, None)                                                # the anchors' functions (T5''s)
    gamma = float(a.gamma0) if a.gamma0 is not None else linear_gamma(a.gamma_from)
    St = sum(float(np.sum(tt[c] ** 2)) for c in fit)
    Sf = sum(float(np.sum(tf[c] ** 2)) for c in fit)
    Sa = sum(float(np.sum(ta[c] ** 2)) for c in fit)
    w = [st["w_torque"] / St, st["w_net"] / Sf, st["w_atomic"] / Sa]
    th0 = s["th0"]
    sig = s["sigma"] if st["scale"] == "leaf" else np.ones_like(th0)
    rec = {"exploratory": True, "config": a.config, "base": cfg["base"], "settings": st, "born": born,
           "n_parameters": int(s["n_theta"]), "cells": idx, "fit_cells": [idx[i] for i in fit],
           "held_cells": [idx[i] for i in hold], "failed": why, "smoke": bool(a.smoke), "device": str(jax.devices()[0]),
           "rounds": [], "checks": {}}
    print(f"Born step on {len(fit)} flexible training cells ({len(hold)} held out), {s['n_theta']} read-out parameters, "
          f"gamma_0 {gamma:.4f}; JAX on {jax.devices()[0]}  [{time.time() - t_start:.0f} s]", flush=True)

    def read(fns, th, sel):
        dF = np.array([born_value_grad(fns, th, batches, P, tt, tf, ta, [c], w, grad=False)[2][c][2] for c in sel])
        t5 = PR.read_t5(dF, np.array([ta[c] for c in sel]), np.array([P[c] for c in sel]), cell)
        return {"T5a": t5["T5a"], "T5b": t5["T5b"], "intra": t5["intra"], "net": t5["net"], "Z_O": t5["Z_O"],
                "Z_H": t5["Z_H"], "H_along_OH": h_along_oh(dF, np.array([P[c].reshape(-1, 3, 3) for c in sel]))}

    x = th0.copy()
    Lp0, Lc0, _ = BFT.anchor_part(afn, th0, s, grad=False)
    rec["start"] = {"anchors": {"probes": Lp0, "calibration": Lc0}, "calibration_read": BFT._cal_read(s, th0)}
    for r_i, maxiter in enumerate(st["maxiter"]):
        fns = flex_fns(s["pc"], s["rung"], s["ro_of"], with_charge_flux(S_a, [gamma]))
        if r_i == 0:
            rec["start"].update(fit=read(fns, x, fit), held=read(fns, x, hold))
            c = fit[0]
            _, g, _ = born_value_grad(fns, x, batches, P, tt, tf, ta, [c], w)
            v = np.random.default_rng(0).standard_normal(len(x))
            v *= 1e-4 * np.linalg.norm(x) / np.linalg.norm(v)
            fd = (born_value_grad(fns, x + v, batches, P, tt, tf, ta, [c], w, grad=False)[0]
                  - born_value_grad(fns, x - v, batches, P, tt, tf, ta, [c], w, grad=False)[0]) / 2
            rec["checks"]["gradient"] = {"finite_difference": fd, "analytic": float(g @ v),
                                         "rel_dev": abs(fd - float(g @ v)) / max(abs(float(g @ v)), 1e-300)}
            print(f"  start (gamma {gamma:.4f}): held out T5a {rec['start']['held']['T5a']['rel']:.4f}, T5b "
                  f"{rec['start']['held']['T5b']['rel']:.4f}; gradient check {rec['checks']['gradient']['rel_dev']:.1e}"
                  f"  [{time.time() - t_start:.0f} s]", flush=True)
            if rec["checks"]["gradient"]["rel_dev"] > 1e-3:
                raise SystemExit("the Born term's gradient is not its finite difference: stopped")
        hist, state = [], {"x": x.copy(), "f": None}
        to_theta = lambda u: th0 + sig * np.asarray(u)                                    # noqa: E731

        def fun_u(u):
            if time.time() - t_start > 3600.0 * st["max_hours"]:
                raise BB._Budget()
            th = to_theta(u)
            Lb, gb, _ = born_value_grad(fns, th, batches, P, tt, tf, ta, fit, w)
            Lp, Lc, ga = BFT.anchor_part(afn, th, s)
            state["last"] = {"born": Lb, "probes": Lp, "calibration": Lc}
            return Lb + Lp + Lc, sig * (gb + ga)

        def callback(intermediate_result):
            state["x"], state["f"] = to_theta(intermediate_result.x), float(intermediate_result.fun)
            h = {"round": r_i, "step": len(hist) + 1, "time": time.time() - t_start, "objective": state["f"],
                 **state["last"]}
            if h["step"] % st["eval_every"] == 0:
                h["held"] = read(fns, state["x"], hold)["T5b"]["rel"]
            hist.append(h)
            print(f"  round {r_i} step {h['step']}: objective {h['objective']:.6e} (Born {h['born']:.4e}, probes "
                  f"{h['probes']:.3e}, calibration {h['calibration']:.3e})"
                  + (f"; held out T5b {h['held']:.4f}" if "held" in h else "") + f"  [{h['time']:.0f} s]", flush=True)
        stopped = "steps"
        try:
            res = minimize(fun_u, (x - th0) / sig, jac=True, method="L-BFGS-B", callback=callback,
                           options={"maxiter": 2 if a.smoke else maxiter, "maxfun": 3 * maxiter, "maxcor": 20,
                                    "ftol": 1e-12, "gtol": 1e-12})
            stopped = f"scipy: {res.message}"
            if state["f"] is None or res.fun <= state["f"]:
                state["x"] = to_theta(res.x)
        except BB._Budget:
            stopped = "budget"
        x = state["x"]
        # gamma at this read-out: the atomic field forces are linear in gamma (fit-gamma's closed form)
        f0 = flex_fns(s["pc"], s["rung"], s["ro_of"], S_a)
        f1 = flex_fns(s["pc"], s["rung"], s["ro_of"], with_charge_flux(S_a, [1.0]))
        d0, d1 = field_forces(f0, x, batches, P, fit), field_forces(f1, x, batches, P, fit)
        g_new = float(fit_gamma(d0, [d1 - d0], np.array([ta[c] for c in fit]), np.arange(len(fit)))[0])
        rec["rounds"].append({"round": r_i, "gamma_in": gamma, "gamma_out": g_new, "stopped": stopped,
                              "steps": len(hist), "history": hist})
        print(f"  round {r_i} stopped ({stopped}) after {len(hist)} steps; gamma {gamma:.4f} -> {g_new:.4f}  "
              f"[{time.time() - t_start:.0f} s]", flush=True)
        gamma = g_new
        if stopped == "budget":
            break
    fns = flex_fns(s["pc"], s["rung"], s["ro_of"], with_charge_flux(S_a, [gamma]))
    Lp1, Lc1, _ = BFT.anchor_part(afn, x, s, grad=False)
    ro = s["ro_of"](x)
    rec["end"] = {"gamma": gamma, "fit": read(fns, x, fit), "held": read(fns, x, hold),
                  "anchors": {"probes": Lp1, "calibration": Lc1}, "calibration_read": BFT._cal_read(s, x),
                  "far_probes": {"start": BB.probe_numbers(E4.read_probes(s["pa"], s["base_open"], s["probes"])),
                                 "end": BB.probe_numbers(E4.read_probes({**s["pa"], "readout": ro}, s["base_open"],
                                                                        s["probes"]))}}
    rec["seconds"] = time.time() - t_start
    os.makedirs(a.out_dir, exist_ok=True)
    tag = "born_step" + ("_smoke" if a.smoke else "")
    with open(os.path.join(a.out_dir, f"{tag}.readout.pkl.tmp"), "wb") as fh:
        pickle.dump(jax.tree_util.tree_map(np.asarray, ro), fh)
    os.replace(os.path.join(a.out_dir, f"{tag}.readout.pkl.tmp"), os.path.join(a.out_dir, f"{tag}.readout.pkl"))
    json.dump(rec, open(os.path.join(a.out_dir, f"{tag}.json"), "w"), indent=1, default=float)
    json.dump({"gamma": [gamma], "on_A": 5.0, "off_A": 6.0, "from": f"{tag}.json", "readout": f"{tag}.readout.pkl"},
              open(os.path.join(a.out_dir, f"gamma_{tag}.json"), "w"), indent=1)
    s0, e = rec["start"]["held"], rec["end"]["held"]
    print(f"held-out cells: T5a {s0['T5a']['rel']:.4f} -> {e['T5a']['rel']:.4f}, T5b {s0['T5b']['rel']:.4f} -> "
          f"{e['T5b']['rel']:.4f}, H along O-H {s0['H_along_OH']:+.3f} -> {e['H_along_OH']:+.3f}; gamma {gamma:.4f}; "
          f"anchors probes {Lp0:.3e} -> {Lp1:.3e}, calibration {Lc0:.3e} -> {Lc1:.3e}; far probes "
          f"{rec['end']['far_probes']['start']['line']} -> {rec['end']['far_probes']['end']['line']}  "
          f"[{rec['seconds']:.0f} s]", flush=True)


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
    b = sub.add_parser("born-step")
    b.add_argument("--config", default="configs/flex_train_alpha.yaml", help="alpha(geometry) on, the flux off")
    b.add_argument("--gamma0", type=float, default=None, help="gamma's start (default: --gamma_from's linear term)")
    b.add_argument("--gamma_from", default=os.path.join(OUT, "gamma_curve.json"))
    b.add_argument("--w_torque", type=float, default=None)
    b.add_argument("--w_atomic", type=float, default=None)
    b.add_argument("--maxiter", default=None, help="L-BFGS steps per round, comma-separated (default 150,50)")
    b.add_argument("--max_hours", type=float, default=None)
    b.add_argument("--eps_dir", default=EPS_TRAIN)
    b.add_argument("--out_dir", default=OUT)
    b.add_argument("--smoke", action="store_true", help="one cell each, few probes, 2 steps a round")
    a = ap.parse_args()
    {"fit-gamma": run_fit_gamma, "born-step": run_born_step}[a.cmd](a)


if __name__ == "__main__":
    main()
