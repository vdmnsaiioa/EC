#!/usr/bin/env python
"""e4_a3_born_fit.py -- Phase A, A3, exploratory (15 Dec 2026, after T5 was read; Vadic: "set up the born charge
retraining test").  It changes no reading and no verdict.

results/e4_a3_born/compare.txt: on A1's 20 WP5 cells the calibrated arm's torques under a uniform field are right on
average but 13 % off molecule by molecule, as on T5's cells.  Is that the data (nothing A3's training sees puts a force
on a molecule through a field) or the model's form?  Refit with VASP's Born charges in the objective, on 15 of the 20
cells, and read the torques on the other 5: if the held-out error falls well below 0.10 the model lacked the data; if it
stays near 0.13 (or falls on the 15 alone) the form lacks the physics.

Only the read-out can move a field's forces in our arms: the site model's charges are pinned, E_0 never sees the external
field (its field term reads the pinned charges alone) and neither does the range-separated near response
(sseft/model.py).  So the test refits the read-out alone, from the calibrated arm's, and no E_0 is retrained.

The objective, minimised by L-BFGS (scipy) from ours_calibrated seed S's read-out:
  w_born * (sum over the 15 training cells, the field along x, y and z, and the 64 molecules of |tau_model - tau_VASP|^2)
         / (the same sum of |tau_VASP|^2)       -- the pooled relative error squared, 0.133^2 at the start;
         --terms torque_force adds each molecule's net force (its net dynamic charge) the same way
  + the matching's own objective, as the arm's read-out was matched (scripts/e4_water.py match_readout, LIN.solve_readout,
    the ridge left out): A1's 328 far training probes' energies (the match rung, E_0 at its initialisation) and the 60
    calibration clusters' whole response (scripts/e4_job18.py calibration_block, weight 0.1).
w_born 0.1 is the calibration block's convention (0.1 times the relative squared error); w_born 1e-3 makes the Born term
at the start about five times the matching's objective (3.8e-6), so that the probes and the calibration resist it.

Torques: the model's from its forces at 0.03 V/A along x, y and z less those at zero field (Rung.field_on_permanent, as
T5 and e4_a3_born.py compare read), each molecule's about its centre of mass; VASP's from 0.03 V/A times Z* (LCALCEPS).

Variants: last -- the output layers the matching moves (every order's columns and the node term, 3729 numbers);
readout -- every read-out parameter (8657).

The split, fixed before any fit: 5 of the 20 cells held out, numpy's default_rng(15122026).permutation(20)[:5].  The
held-out cells are read every --eval_every L-BFGS steps and at the end, never in the objective; nothing is chosen on them.

    python scripts/e4_a3_born_fit.py fit --variant last --w_born 0.1      (a 3090: run_e4_a3_born_fit.sh)
        -> results/e4_a3_born/fit/ours_calibrated_seed0_last_w0.1.{json,readout.pkl,ckpt.npz}
    python scripts/e4_a3_born_fit.py fit ... --smoke                       (CPU: one cell each, a few probes, 2 steps)

Before fitting, three checks, each stopping the run if it fails: the matching's objective on the starting read-out is the
one its cache recorded (3.80167e-6, of which the calibration clusters' 9.2718e-7) to 1e-4 relative; the starting torques'
rel rms per cell are compare.json's to 1e-4; the Born term's gradient along a random direction is a central finite
difference's to 1e-3 (one training cell).  --smoke skips the first two (its sets are cut).
"""
import argparse
import copy
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

import e4_a3_born as B                                                       # noqa: E402

OUT = "results/e4_a3_born/fit"
HOLD_SEED, N_HELD = 15122026, 5
MATCH_OBJECTIVE, MATCH_CALIBRATION = 3.8016671773111006e-06, 9.27180630104889e-07   # the cache's last (after) values
MASSES = (15.999, 1.008, 1.008)


def split():
    held = sorted(int(i) for i in np.random.default_rng(HOLD_SEED).permutation(B.N_CELLS)[:N_HELD])
    return [k for k in range(B.N_CELLS) if k not in held], held


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


class Budget(Exception):
    pass


def setup(a):
    """the arm's model, the 20 cells with VASP's torques, the matching's probes and calibration block, and the
    trainable vector's map to the read-out."""
    from dataclasses import replace
    import jax
    import jax.numpy as jnp
    import e4_a3_read as R                       # load_ours turns XLA's GPU autotuner off before JAX's backend starts
    m = R.load_ours(a.arm, a.seed, a.config)
    import e4_a0 as A0
    import e4_a2 as A2
    import e4_a3_train as TR
    import e4_job18 as J18
    import e4_water as E4
    import e3_water as E3
    from sseft import linear as LIN, model as M, structure as S, train as T, water as W
    cfg, j18, a3 = TR.load_config(a.config or TR.CONFIG)
    spec = a3["arms"][a.arm]
    K, om = int(cfg["model"]["K"]), float(cfg["model"]["omega0"])
    # the cells, VASP's Z* and torques (eV) under 0.03 V/A along x, y, z
    cells = B.wp5_cells()
    cell = np.asarray(np.load(os.path.join(REPO, cells[0][3]))["cell"], float)
    rung = E4.in_cell(replace(m["rung_cell"], field_on_permanent=True), W.ang_to_bohr(cell))
    sts = m["pin"]([c[2] for c in cells], cell)
    batches = [R._one(st, rung.K) for st in sts]
    Zv = np.stack([A2.born_charges(os.path.join(B.A1_EPS, f"cell_{k}", "OUTCAR"), A0.vasp_order(len(P)))
                   for k, _, P, _, _ in cells])                                # (20, 192, field i, force j)
    P = [np.asarray(c[2], float) for c in cells]
    tt = np.stack([[R.torques(B.FIELD * Zv[c, :, i, :], P[c]) for i in range(3)] for c in range(B.N_CELLS)])
    tf = np.stack([[(B.FIELD * Zv[c, :, i, :]).reshape(-1, 3, 3).sum(1) for i in range(3)] for c in range(B.N_CELLS)])
    # the matching's rung, probes and calibration block, as e4_a3_train.arm_setup builds them
    d3 = json.load(open(a3["pins"]))["d3"]
    C, X = TR.cluster_arrays(j18["clusters"], a3["d3"]), TR.cell_arrays(a3["cells"], a3["d3"])
    clusters, tcells, _ = TR.structures(C, X, d3, K, om)
    cell_bohr = np.asarray(tcells[0].cell)
    scale = T.energy_scale(clusters + tcells)
    _, base_open = (TR.with_d3(r) for r in E4.rungs_for(spec["match"], cfg, cell_bohr))
    base_open = E4.warm_started(spec["match"], base_open, clusters)
    probes = TR.probes_d3(cfg["data"]["probes"], d3, K, om, a3["d3"])
    idx = np.flatnonzero(E3.far_field_blind(probes["train"], cfg["model"]["r_cut_angstrom"]))
    block = J18.calibration_block(base_open, J18.load_clusters(j18["clusters"]), spec["calibration"], K, om)
    del clusters, tcells, C, X
    params0 = M.init_params(jax.random.PRNGKey(0), base_open, energy_scale=scale)
    ro0 = jax.tree_util.tree_map(jnp.asarray, m["params"]["readout"])
    # the trainable vector
    if a.variant == "last":
        n_all = int(ro0["theta"][-1]["w"].shape[1])
        th0, unflat = LIN._flat_last(ro0, n_all)
        ro_of = lambda th: LIN._with_last({"readout": ro0}, th, unflat)["readout"]
        flat = lambda tree: LIN._flat_last(tree, n_all)[0]
    else:
        from jax.flatten_util import ravel_pytree
        th0, ro_of = ravel_pytree(ro0)
        flat = lambda tree: ravel_pytree(tree)[0]
    # each parameter's scale: the rms of its array (--scale leaf), floored
    sigma = np.maximum(np.asarray(flat(jax.tree_util.tree_map(
        lambda v: jnp.full_like(v, jnp.sqrt(jnp.mean(v ** 2))), ro0))), 1e-6)
    pc = {**m["params"]}
    pa = E4.with_readout(params0, m["params"]["readout"])
    # the probes' rows (LIN.solve_readout's objective_rows: energies per atom, the matching's weights)
    if a.smoke:
        idx = idx[:8]
    data = S.pad_batch([probes["train"][i] for i in idx], n_freq=base_open.K)
    w_energy = float(cfg["training"]["loss"]["energy_weight"])
    wgt = np.array(data["weight"])
    has_e = np.array(data["has_energy"]) * wgt * np.array(data.get("energy_weight", 1.0))
    cnt_e = max(float(np.sum(has_e)), 1.0)
    natoms = np.maximum(np.array(data["mask"]).sum(1), 1.0)
    we = w_energy * has_e / natoms ** 2 / cnt_e / scale ** 2
    cal = block["block"]
    cal_items = list(zip(cal["batches"], cal["targets"], cal["weights"]))
    if a.smoke:
        cal_items = cal_items[:4]
    return dict(m=m, rung=rung, base_open=base_open, cells=cells, P=P, batches=batches, Zv=Zv, tt=tt, tf=tf,
                th0=np.asarray(th0), sigma=sigma, ro_of=ro_of, pc=pc, pa=pa, data=data, we=we, cal_items=cal_items, block=block,
                probes=probes, n_theta=int(np.size(th0)))


def build_fns(s, a):
    import jax
    import jax.numpy as jnp
    from sseft import model as M
    rung, base_open, ro_of, pc, pa = s["rung"], s["base_open"], s["ro_of"], s["pc"], s["pa"]
    EV = B.EV_A_PER_HARTREE_BOHR
    m3 = jnp.array(MASSES)

    def forces(th, b, E):
        return M.energy_forces_single({**pc, "readout": ro_of(th)}, rung, {**b, "E_ext": E})[1]
    f_fwd = jax.jit(forces)
    f_vjp = jax.jit(lambda th, b, E, cot: jax.vjp(lambda t: forces(t, b, E), th)[1](cot)[0])

    def terms(F0, FE, P, tt, tf):
        """sum |tau - tau_VASP|^2, sum |F_net - F_net,VASP|^2 over the three fields and the molecules (eV, eV/A)."""
        n = P.shape[0]
        dF = (FE[:, :n] - F0[None, :n]) * EV                                  # (3, n, 3) eV/A
        X = P.reshape(-1, 3, 3)
        com = (m3[None, :, None] * X).sum(1) / m3.sum()
        tau = jnp.cross((X - com[:, None, :])[None], dF.reshape(3, -1, 3, 3)).sum(2)   # (3, n_mol, 3)
        fn = dF.reshape(3, -1, 3, 3).sum(2)
        return jnp.sum((tau - tt) ** 2), jnp.sum((fn - tf) ** 2), tau, fn
    terms_j = jax.jit(terms)

    def born_scalar(F0, FE, P, tt, tf, wt, wf):
        st, sf, _, _ = terms(F0, FE, P, tt, tf)
        return wt * st + wf * sf
    born_grad = jax.jit(jax.grad(born_scalar, argnums=(0, 1)))

    def probe_obj(th, b, w, t):
        p = {**pa, "readout": ro_of(th)}
        E = jax.vmap(lambda bb: M.energy_single(p, base_open, bb)[0])(b)
        return jnp.sum(w * (t - E) ** 2)
    probe_vg = jax.jit(jax.value_and_grad(probe_obj))
    probe_v = jax.jit(probe_obj)
    fx = s["block"]["block"]["fn"]

    def cal_obj(th, b, t, w):
        return jnp.sum(w * (t - fx({**pa, "readout": ro_of(th)}, b)) ** 2)
    cal_vg = jax.jit(jax.value_and_grad(cal_obj))
    cal_v = jax.jit(cal_obj)
    return dict(f_fwd=f_fwd, f_vjp=f_vjp, terms=terms_j, born_grad=born_grad, probe_vg=probe_vg, probe_v=probe_v,
                cal_vg=cal_vg, cal_v=cal_v)


def fields():
    import e4_a3_read as R
    out = [np.zeros(3)]
    for i in range(3):
        E = np.zeros(3)
        E[i] = B.FIELD / R.V_A_PER_AU
        out.append(E)
    return out


def cell_forces(fn, th, b):
    """F at zero field (N, 3) and under the field along x, y, z (3, N, 3), hartree/bohr."""
    Fs = [np.asarray(fn["f_fwd"](th, b, E)) for E in fields()]
    return Fs[0], np.stack(Fs[1:])


def born_part(fn, th, s, cells, wt, wf, grad=True):
    """the Born term over cells and its gradient in th; the torques and net forces (for the measures)."""
    import jax.numpy as jnp
    L, g, tau, fnet = 0.0, np.zeros_like(th), {}, {}
    Es = fields()
    for c in cells:
        b = s["batches"][c]
        F0, FE = cell_forces(fn, th, b)
        st, sf, tm, fm = fn["terms"](F0, FE, s["P"][c], s["tt"][c], s["tf"][c])
        L += wt * float(st) + wf * float(sf)
        tau[c], fnet[c] = np.asarray(tm), np.asarray(fm)
        if grad:
            g0, gE = fn["born_grad"](F0, FE, s["P"][c], s["tt"][c], s["tf"][c], wt, wf)
            g = g + np.asarray(fn["f_vjp"](th, b, Es[0], g0))
            for i in range(3):
                g = g + np.asarray(fn["f_vjp"](th, b, Es[i + 1], gE[i]))
    return L, g, tau, fnet


def anchor_part(fn, th, s, grad=True, chunk=32):
    """the matching's objective: the probes' rows and the calibration clusters' rows, and its gradient in th."""
    data, we = s["data"], s["we"]
    n = len(we)
    Lp, Lc, g = 0.0, 0.0, np.zeros_like(th)
    for i0 in range(0, n, chunk):
        sl = slice(i0, min(i0 + chunk, n))
        b = {k: v[sl] for k, v in data.items()}
        t = np.asarray(data["energy"][sl], float)
        if grad:
            v, gg = fn["probe_vg"](th, b, we[sl], t)
            g = g + np.asarray(gg)
        else:
            v = fn["probe_v"](th, b, we[sl], t)
        Lp += float(v)
    for b, t, w in s["cal_items"]:
        if grad:
            v, gg = fn["cal_vg"](th, b, np.asarray(t, float), np.asarray(w, float))
            g = g + np.asarray(gg)
        else:
            v = fn["cal_v"](th, b, np.asarray(t, float), np.asarray(w, float))
        Lc += float(v)
    return Lp, Lc, g


def measures(s, tau, fnet, cells):
    """T5's measures on cells, the three fields pooled; per cell; by field direction; net forces."""
    tm = np.concatenate([tau[c][i] for c in cells for i in range(3)])
    tt = np.concatenate([s["tt"][c][i] for c in cells for i in range(3)])
    fm = np.concatenate([fnet[c][i] for c in cells for i in range(3)])
    ft = np.concatenate([s["tf"][c][i] for c in cells for i in range(3)])
    out = {"torques": B.torque_measures(tm, tt),
           "rel_rms_by_cell": {str(c): B.torque_measures(np.concatenate(list(tau[c])),
                                                         np.concatenate(list(s["tt"][c])))["rel_rms"] for c in cells},
           "by_field_direction": {"xyz"[i]: B.torque_measures(np.concatenate([tau[c][i] for c in cells]),
                                                             np.concatenate([s["tt"][c][i] for c in cells]), axis=i)
                                  for i in range(3)},
           "net_force": {"rel_rms": _rms(fm - ft) / _rms(ft), "rms_model": _rms(fm), "rms_vasp": _rms(ft)}}
    return out


def run_fit(a):
    import jax
    from scipy.optimize import minimize
    t_start = time.time()
    train, held = split()
    if a.smoke:
        train, held = train[:1], held[:1]
    tag = f"{a.arm}_seed{a.seed}_{a.variant}_w{a.w_born:g}" + ("_" + a.terms if a.terms != "torque" else "") \
        + ("_scaled" if a.scale == "leaf" else "") + ("_smoke" if a.smoke else "")
    os.makedirs(a.out, exist_ok=True)
    stem = os.path.join(a.out, tag)
    s = setup(a)
    fn = build_fns(s, a)
    print(f"{tag}: {s['n_theta']} parameters; training cells {train}, held out {held}; JAX on "
          f"{jax.devices()[0]}  [{time.time() - t_start:.0f} s]", flush=True)
    th0 = s["th0"]
    # the Born term's normalisation: the training cells' sums of |tau_VASP|^2 and |F_net,VASP|^2
    St = float(sum(np.sum(s["tt"][c] ** 2) for c in train))
    Sf = float(sum(np.sum(s["tf"][c] ** 2) for c in train))
    wt = a.w_born / St
    wf = a.w_born / Sf if a.terms == "torque_force" else 0.0

    # ---------------------------------------------------------------- the checks at the start
    rec = {"note": "exploratory (15 Dec 2026, after T5 was read): no reading or verdict changes",
           "arm": a.arm, "seed": a.seed, "variant": a.variant, "w_born": a.w_born, "terms": a.terms,
           "n_parameters": s["n_theta"], "train_cells": train, "held_cells": held, "hold_seed": HOLD_SEED,
           "field_V_A": B.FIELD, "smoke": bool(a.smoke), "device": str(jax.devices()[0]), "checks": {}}
    t0 = time.time()
    Lp, Lc, _ = anchor_part(fn, th0, s, grad=False)
    rec["checks"]["matching_objective"] = {"probes": Lp, "calibration": Lc, "total": Lp + Lc,
                                           "recorded_total": MATCH_OBJECTIVE, "recorded_calibration": MATCH_CALIBRATION}
    print(f"  the matching's objective at the start: probes {Lp:.6e}, calibration {Lc:.6e}, total {Lp + Lc:.6e} "
          f"(recorded {MATCH_OBJECTIVE:.6e}, {MATCH_CALIBRATION:.6e})  [{time.time() - t0:.0f} s]", flush=True)
    if not a.smoke and (abs(Lp + Lc - MATCH_OBJECTIVE) > 1e-4 * MATCH_OBJECTIVE
                        or abs(Lc - MATCH_CALIBRATION) > 1e-4 * MATCH_CALIBRATION):
        raise SystemExit("the matching's objective at the start is not the recorded one: stopped")
    t0 = time.time()
    _, _, tau, fnet = born_part(fn, th0, s, train + held, wt, wf, grad=False)
    start = {"train": measures(s, tau, fnet, train), "held": measures(s, tau, fnet, held)}
    cmp_ = json.load(open(os.path.join(B.OUT, "compare.json")))["arms"].get(a.arm, {}).get(str(a.seed))
    if cmp_ is not None:
        mine = {**start["train"]["rel_rms_by_cell"], **start["held"]["rel_rms_by_cell"]}
        dev = max(abs(mine[str(c)] - cmp_["rel_rms_by_cell"][c]) for c in train + held)
        rec["checks"]["compare_rel_rms_by_cell_max_dev"] = dev
        print(f"  the starting torques against compare.json: largest per-cell difference of rel rms {dev:.2e}  "
              f"[{time.time() - t0:.0f} s]", flush=True)
        if not a.smoke and dev > 1e-4:
            raise SystemExit("the starting torques are not compare.json's: stopped")
    print(f"  start: training cells rel rms {start['train']['torques']['rel_rms']:.4f}, held out "
          f"{start['held']['torques']['rel_rms']:.4f}", flush=True)
    # the Born term's gradient against a central finite difference, one training cell
    t0 = time.time()
    c = train[0]
    L, g, _, _ = born_part(fn, th0, s, [c], wt, wf)
    rng = np.random.default_rng(0)
    v = rng.standard_normal(len(th0))
    v *= 1e-4 * np.linalg.norm(th0) / np.linalg.norm(v)
    Lplus = born_part(fn, th0 + v, s, [c], wt, wf, grad=False)[0]
    Lminus = born_part(fn, th0 - v, s, [c], wt, wf, grad=False)[0]
    fd, an = (Lplus - Lminus) / 2, float(g @ v)
    rec["checks"]["gradient"] = {"cell": c, "finite_difference": fd, "analytic": an,
                                 "rel_dev": abs(fd - an) / max(abs(an), 1e-300)}
    print(f"  the Born term's gradient on cell {c}: along a random direction {an:.6e}, central difference {fd:.6e} "
          f"(rel {rec['checks']['gradient']['rel_dev']:.1e})  [{time.time() - t0:.0f} s]", flush=True)
    if rec["checks"]["gradient"]["rel_dev"] > 1e-3:
        raise SystemExit("the Born term's gradient is not its finite difference: stopped")
    Lb0 = sum(wt * float(np.sum((tau[c] - s["tt"][c]) ** 2)) + wf * float(np.sum((fnet[c] - s["tf"][c]) ** 2))
              for c in train)
    rec["start"] = {**start, "matching": {"probes": Lp, "calibration": Lc}, "born": Lb0,
                    "calibration_read": _cal_read(s, th0), "objective": Lb0 + Lp + Lc}
    print(f"  the objective at the start: Born {Lb0:.4e} + matching {Lp + Lc:.4e}", flush=True)

    # ---------------------------------------------------------------- L-BFGS
    hist, state = [], {"it": 0, "x": th0.copy(), "f": None, "n_eval": 0}

    def fun(x):
        if time.time() - t_start > a.max_seconds:
            raise Budget()
        t1 = time.time()
        Lb, gb, tau_, fnet_ = born_part(fn, x, s, train, wt, wf)
        Lp_, Lc_, ga = anchor_part(fn, x, s)
        state["n_eval"] += 1
        state["last"] = {"born": Lb, "probes": Lp_, "calibration": Lc_, "seconds": time.time() - t1,
                         "train_rel_rms": measures(s, tau_, fnet_, train)["torques"]["rel_rms"]}
        return Lb + Lp_ + Lc_, gb + ga

    def callback(intermediate_result):
        state["it"] += 1
        state["x"], state["f"] = np.array(intermediate_result.x), float(intermediate_result.fun)
        h = {"step": state["it"], "evaluations": state["n_eval"], "time": time.time() - t_start,
             "objective": state["f"], **state["last"]}
        if state["it"] % a.eval_every == 0:
            _, _, tau_, fnet_ = born_part(fn, state["x"], s, held, wt, wf, grad=False)
            h["held_rel_rms"] = measures(s, tau_, fnet_, held)["torques"]["rel_rms"]
        hist.append(h)
        print(f"  step {h['step']} ({h['evaluations']} evaluations, {h['seconds']:.0f} s the last): objective "
              f"{h['objective']:.6e}; Born {h['born']:.4e} (training rel rms {h['train_rel_rms']:.4f}"
              + (f", held out {h['held_rel_rms']:.4f}" if "held_rel_rms" in h else "") + f"), probes {h['probes']:.4e}"
              f", calibration {h['calibration']:.4e}  [{h['time']:.0f} s]", flush=True)
        tmp = stem + ".ckpt.tmp.npz"
        np.savez(tmp, theta=state["x"], step=state["it"])
        os.replace(tmp, stem + ".ckpt.npz")

    # the optimiser's variable u: theta = theta_0 + sigma u (--scale leaf: sigma each array's rms, so that L-BFGS-B's
    # first step, of unit length, moves the parameters by a small share of their size; the output layers' norm is 0.25,
    # and a unit step from them sent 11491478_0's first line search far out; --scale none: sigma = 1, as 11491478 ran)
    sig = s["sigma"] if a.scale == "leaf" else np.ones_like(th0)
    rec["scale"] = a.scale
    to_theta = lambda u: th0 + sig * np.asarray(u)

    def fun_u(u):
        f, g = fun(to_theta(u))
        return f, sig * g

    def callback_u(intermediate_result):
        from scipy.optimize import OptimizeResult
        callback(OptimizeResult(x=to_theta(intermediate_result.x), fun=intermediate_result.fun))

    x0 = th0
    if a.resume and os.path.exists(stem + ".ckpt.npz"):
        z = np.load(stem + ".ckpt.npz")
        x0, state["x"], state["it"] = np.asarray(z["theta"]), np.asarray(z["theta"]), int(z["step"])
        print(f"  resumed from {stem}.ckpt.npz, step {state['it']}", flush=True)
    stopped = "steps"
    if a.maxiter > 0:
        try:
            res = minimize(fun_u, (x0 - th0) / sig, jac=True, method="L-BFGS-B", callback=callback_u,
                           options={"maxiter": a.maxiter, "maxfun": 3 * a.maxiter, "maxcor": 20, "ftol": 1e-12,
                                    "gtol": 1e-12})
            stopped = f"scipy: {res.message}"
            if res.fun <= (state["f"] if state["f"] is not None else np.inf):
                state["x"] = to_theta(res.x)
        except Budget:
            stopped = "budget"
    x = state["x"]
    print(f"  stopped ({stopped}) after {state['it']} steps  [{time.time() - t_start:.0f} s]", flush=True)

    # ---------------------------------------------------------------- the end: every cell, the anchors, the read-out
    _, _, tau, fnet = born_part(fn, x, s, train + held, wt, wf, grad=False)
    Lp1, Lc1, _ = anchor_part(fn, x, s, grad=False)
    end = {"train": measures(s, tau, fnet, train), "held": measures(s, tau, fnet, held),
           "matching": {"probes": Lp1, "calibration": Lc1}, "calibration_read": _cal_read(s, x)}
    # the atoms' Z* on the held-out cells (e4_a3_born.z_measures)
    Zm = []
    for c in held:
        F0, FE = cell_forces(fn, x, s["batches"][c])
        n = len(s["P"][c])
        Zm.append(np.transpose((FE[:, :n] - F0[None, :n]) * B.EV_A_PER_HARTREE_BOHR, (1, 0, 2)) / B.FIELD)
    end["held_born"] = B.z_measures(np.concatenate(Zm), np.concatenate([s["Zv"][c] for c in held]))
    try:
        import e4_water as E4
        import e3_water as E3
        ro = s["ro_of"](x)
        pr = E4.read_probes({**s["pa"], "readout": ro}, s["base_open"], s["probes"])
        pr0 = E4.read_probes(s["pa"], s["base_open"], s["probes"])
        end["far_probes"] = {"start": E3.probe_summary(pr0), "end": E3.probe_summary(pr)}
    except Exception as e:                                       # noqa: BLE001 -- a reading only
        end["far_probes"] = {"error": repr(e)}
    rec.update(end=end, history=hist, stopped=stopped, steps=state["it"], seconds=time.time() - t_start)
    with open(stem + ".readout.pkl.tmp", "wb") as fh:
        pickle.dump(jax.tree_util.tree_map(np.asarray, s["ro_of"](x)), fh)
    os.replace(stem + ".readout.pkl.tmp", stem + ".readout.pkl")
    json.dump(rec, open(stem + ".json.tmp", "w"), indent=1, default=float)
    os.replace(stem + ".json.tmp", stem + ".json")
    st, en = rec["start"], rec["end"]
    print(f"{tag}: torques' rel rms, training cells {st['train']['torques']['rel_rms']:.4f} -> "
          f"{en['train']['torques']['rel_rms']:.4f}, held out {st['held']['torques']['rel_rms']:.4f} -> "
          f"{en['held']['torques']['rel_rms']:.4f} (direction {en['held']['torques']['err_direction']:.3f}, length "
          f"{en['held']['torques']['err_length']:.3f}); net force held out {st['held']['net_force']['rel_rms']:.3f} -> "
          f"{en['held']['net_force']['rel_rms']:.3f}; matching probes {st['matching']['probes']:.3e} -> {Lp1:.3e}, "
          f"calibration {st['matching']['calibration']:.3e} -> {Lc1:.3e}; far probes {end['far_probes']}; "
          f"{stem}.json", flush=True)


def _cal_read(s, th):
    """the calibration clusters' whole response on the read-out th (scripts/e4_job18.py read_calibration)."""
    import e4_job18 as J18
    blk = s["block"]
    if len(s["cal_items"]) != len(blk["block"]["batches"]):
        blk = {**blk, "block": {**blk["block"], "batches": [b for b, _, _ in s["cal_items"]],
                                "targets": [t for _, t, _ in s["cal_items"]],
                                "weights": [w for _, _, w in s["cal_items"]]}}
    return J18.read_calibration({**s["pa"], "readout": s["ro_of"](th)}, s["base_open"], blk)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--arm", default="ours_calibrated", choices=("ours_calibrated",))   # the recorded objective is its
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--variant", default="last", choices=("last", "readout"))
    f.add_argument("--w_born", type=float, default=0.1)
    f.add_argument("--terms", default="torque", choices=("torque", "torque_force"))
    f.add_argument("--maxiter", type=int, default=200)
    f.add_argument("--eval_every", type=int, default=5)
    f.add_argument("--max_seconds", type=float, default=5.0 * 3600)
    f.add_argument("--scale", default="leaf", choices=("leaf", "none"))
    f.add_argument("--resume", action="store_true")
    f.add_argument("--smoke", action="store_true")
    f.add_argument("--config", default=None)
    f.add_argument("--out", default=OUT)
    a = ap.parse_args()
    if a.cmd == "fit":
        run_fit(a)


if __name__ == "__main__":
    main()
