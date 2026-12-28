#!/usr/bin/env python
"""ours_c.py -- our electrostatics with its environment-dependent polarisability C, calibrated on a few response labels
and put under MACE (26 Dec 2026; notes/interface-comparison.md section 2).  run_ours_prep.sh does the first three on
CPUs (env ec), run_ours.sh trains:

    python scripts/ours_c.py fit --side both        # results/fs/fit_both.json: the calibration
    python scripts/ours_c.py predict --side both    # results/fs/lr/both/*.npz: B2a's structures and A3's slabs
    python scripts/ours_c.py labels --side both     # data/e4/fs/both_oursc_{train,valid}.extxyz: the arm's labels less
                                                    # the electrostatics, for MACE
    python scripts/ours_c.py response --side both   # data/e4/fs/response_both.npz: the calibration's labels, for the
                                                    # control trained on them (baselines/mace/train_resp.py)
    python scripts/ours_c.py drops --side both      # results/fs/lr/both/drops.npz: drops of the liquid (drops()), their
                                                    # polarisabilities
    python scripts/ours_c.py labels --side both --arm oursd        # and predict: the same with the hand-over at 3-4.5 A
    python scripts/ours_c.py b3 --side both --arm oursd            # results/fs/lr/both_oursd/b3.npz: the blind test's
                                                    # slabs and films (scripts/b3_read.py), positions only

THE ELECTROSTATICS.  Every molecule's charges and polarisability are its DFT surfaces' at its geometry (PySCF, one
molecule).  The induced dipoles are solved self-consistently, coupled through a dipole tensor smeared at WIDTH_A.
Fitted:
  - C, how an atom's polarisability changes with its neighbours: 66 numbers (lean_response.py); a molecule alone keeps
    its DFT polarisability whatever they are;
  - the hydrogen-bond charge flux's two numbers, gamma and c0, fed by neighbours within REACH_A.
WIDTH_A, REACH_A and RIDGE were chosen on B2a's and A3's structures and clusters, which are validation sets.

THE HAND-OVER, at zero field alone.  What the induction answers to near molecules is left to MACE: the energy of the
dipoles that the molecules within the hand-over's distances induce comes off the electrostatics again (Rung.bf_near_on,
_off).  ARMS: oursc has it at the base run's 5-6 A, where MACE's sight, 6 A, has all but faded; oursd at 3-4.5 A
(27 Dec 2026, notes/interface-comparison.md section 11).  ourse (28 Dec, section 13) also leaves MACE the near part of
the Coulomb energy between the molecules' permanent charges: the electrostatics keeps erf(r / w) / r with w = sqrt(2) A
(COULOMB_A), the width of MACE-LES's and uiu's own long-range sums, where the other arms have 0.75 A.  No applied field
enters either: polarisabilities, Born charges and chi are the same in every arm.

SIDES, the labels a calibration sees (training structures only), and the trainings that go with it:
  - both:     the training clusters that have a polarisability (compact, 3-6 and 16 molecules; dipoles and
              polarisabilities, PySCF) and N_CELLS of the LCALCEPS training cells (Born charges and eps_inf, VASP);
              data/e4/fs/flex_*: clusters and cells;
  - bulk:     the cells alone; data/e4/fs/bulk_*;
  - clusters: the clusters alone; data/e4/transfer/clusters_*.
No energy, force or slab enters a calibration.  Five LCALCEPS training cells are held out (flex_born.py's)."""
import argparse
import copy
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (REPO, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import phaseb_read as PR                                                               # noqa: E402

OUT, DATA = "results/fs", "data/e4/fs"
FILES = {"both": "data/e4/fs/flex", "bulk": "data/e4/fs/bulk", "clusters": "data/e4/transfer/clusters"}
SIDES = tuple(FILES)
SLABS, BULK64 = "results/e4_a3/a3_t4.npz", "results/e4_a3/a3_t3b64.npz"
BOHR = PR.BOHR
WIDTH_A, REACH_A = 1.225, (2.5, 3.5)
ARMS = {"oursc": None, "oursd": (3.0, 4.5), "ourse": (3.0, 4.5)}   # MACE's arms: their hand-over, A; None: the base
#                                                                   run's, 5-6 A
COULOMB_A = {"ourse": 2 ** 0.5}                           # A: the permanent charges' Coulomb width where not the base run's
START, RIDGE, STEPS = (3.4, 0.7), 0.03, 4                 # gamma and c0 at the start; on C's numbers alone; the fit's
W_ALPHA = W_CHI = 3.0
N_CELLS, B_FIT = 6, 3.2                                   # B_FIT: the k-sums' reach in the cells' Jacobians
DROPS, DROP_CELLS = (32, 64, 128, 256, 512), (0, 1)       # molecules in a drop; the test cells they are cut from


def drops(cells=None):
    """[(n, positions A (3n, 3))]: the n molecules nearest the middle of a test cell repeated in space, centred, by cell
    and size.  Drops have no label; the liquid's molecules, in vacuum."""
    cells, out = cells or PR.test_cells(), []
    a = np.asarray(cells["cell"], float)
    g = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"), -1).reshape(-1, 3) @ a
    for k in DROP_CELLS:
        X = (PR.whole(cells["positions"][k], a)[None] + g[:, None, None]).reshape(-1, 3, 3)
        near = np.argsort(np.linalg.norm(X[:, 0] - a.sum(0) / 2, axis=1), kind="stable")
        for n in DROPS:
            x = X[near[:n]].reshape(-1, 3)
            out.append((n, x - x.mean(0)))
    return out


# ------------------------------------------------------------------------------------------ the light response
def surfaces_at(S0, phi):
    """the monomer's surfaces with the flux at phi's last two numbers (gamma, c0), which may be traced."""
    s = copy.copy(S0)
    s.charge_flux = {"gamma": [phi[-2]], "on": REACH_A[0] / BOHR, "off": REACH_A[1] / BOHR, "c0": phi[-1]}
    return s


def open_fn(S0, st):
    """phi, x (3n, 3) bohr -> (the dipole (3,) e bohr, the polarisability (3, 3) bohr^3) of an open structure."""
    import lean_response as LR
    return lambda phi, x: LR.dipole(x, surfaces_at(S0, phi), phi[:-2], st)


def cell_fn(S0, st, cb, b_max=4.0):
    """phi, x -> (the Born charges (3, 3n, 3) e, the isotropic chi) of a cell cb (bohr) under tin-foil."""
    import jax
    import jax.numpy as jnp
    import lean_response as LR
    kE, kT = (jnp.asarray(LR.k_half(cb, st[k], b_max)) for k in ("l_field", "l_mutual"))
    V, cj = abs(np.linalg.det(cb)), jnp.asarray(cb)

    def f(phi, x):
        def M(y):
            return LR.dipole(y, surfaces_at(S0, phi), phi[:-2], st, cj, kE, kT)
        Z, a = jax.jacrev(M, has_aux=True)(x)
        return Z, 4 * jnp.pi * jnp.trace(a) / (3 * V)
    return f


def slab_fn(S0, st, cb):
    """phi, x -> (dM_z / dx (3n, 3) e, alpha_zz bohr^3) of a slab in the box cb (bohr), vacuum along z, under the slab's
    own boundary condition: the response to the field in the vacuum."""
    import jax
    import jax.numpy as jnp
    import lean_response as LR
    kE, kT = (jnp.asarray(LR.k_half(cb, st[k])) for k in ("l_field", "l_mutual"))
    cj = jnp.asarray(cb)

    def f(phi, x):
        def Mz(y):
            m, a = LR.dipole(y, surfaces_at(S0, phi), phi[:-2], st, cj, kE, kT, True)
            return m[2], a[2, 2]
        return jax.grad(Mz, has_aux=True)(x)
    return f


def along_fn(S0, st, cb):
    """phi, x -> (dM_j / dx (3, 3n, 3) e, alpha (3, 3) bohr^3) of a slab in the box cb (bohr) under tin-foil.  Along the
    surface the slab is uniform and the field continuous, so the rows x and y are the slab's own response to a field
    along it; z's are not the slab's."""
    import jax
    import jax.numpy as jnp
    import lean_response as LR
    kE, kT = (jnp.asarray(LR.k_half(cb, st[k])) for k in ("l_field", "l_mutual"))
    cj = jnp.asarray(cb)
    return lambda phi, x: jax.jacrev(lambda y: LR.dipole(y, surfaces_at(S0, phi), phi[:-2], st, cj, kE, kT),
                                     has_aux=True)(x)


# -------------------------------------------------------------------------------------------- the calibration
class Clusters:
    """open structures with dipoles and polarisabilities: items [(x bohr (3n, 3), dipole e bohr (3,), its molecules' own
    dipole, alpha bohr^3 (3, 3) or None)].  Residuals: the dipoles over the rms of what the molecules add to their own;
    the polarisabilities over their mean a molecule, times W_ALPHA."""

    def __init__(self, S0, st, items):
        import jax
        f = open_fn(S0, st)
        self.items, self.f, self.J = items, jax.jit(f), jax.jit(jax.jacfwd(f))
        self.mu = float(np.sqrt(np.mean([(d - o) ** 2 for _, d, o, _ in items])))
        self.al = float(np.mean([np.trace(a) / len(x) for x, _, _, a in items if a is not None]))   # iso, a molecule

    def rows(self, phi, jac=False):
        out = []
        for x, d, _, a in self.items:
            m, p = (self.J if jac else self.f)(phi, x)
            n = len(x) // 3
            m, p = np.asarray(m), np.asarray(p)
            out.append(m / self.mu if jac else (m - d) / self.mu)
            if a is not None:
                w = W_ALPHA / (self.al * n)
                out.append(p.reshape(9, -1) * w if jac else ((p - a) * w).ravel())
        return np.concatenate(out)

    def errors(self, phi):
        """{induced dipole: rms error over the induced dipoles' rms; alpha: mean |relative error| of its trace}"""
        r = [(np.asarray(m), np.asarray(p)) for m, p in (self.f(phi, x) for x, *_ in self.items)]
        e = [m - d for (m, _), (_, d, _, _) in zip(r, self.items)]
        al = [abs(np.trace(p) / np.trace(a) - 1) for (_, p), (_, _, _, a) in zip(r, self.items) if a is not None]
        return {"induced_dipole": float(np.sqrt(np.mean(np.square(e))) / self.mu),
                "alpha": float(np.mean(al)) if al else None, "of": len(self.items)}


class Cell:
    """a cell with Born charges Z (3, 3n, 3) e and chi.  Residuals: Z over its rms; chi's relative error times W_CHI and
    the root of a tenth of Z's size."""

    def __init__(self, S0, st, cb, x, Z, chi):
        import jax
        self.x, self.Z, self.chi, self.rms = x, Z, chi, float(np.sqrt(np.mean(Z ** 2)))
        self.f, g = jax.jit(cell_fn(S0, st, cb)), cell_fn(S0, st, cb, B_FIT)
        self.jv = jax.jit(lambda phi, V: jax.vmap(lambda v: jax.jvp(lambda q: g(q, x), (phi,), (v,))[1])(V))

    def _w(self):
        return W_CHI * np.sqrt(self.Z.size / 10) / self.chi

    def rows(self, phi):
        Z, c = self.f(phi, self.x)
        return np.concatenate([((np.asarray(Z) - self.Z) / self.rms).ravel(), [(float(c) - self.chi) * self._w()]])

    def jacobian(self, phi, chunk=4):
        n, out = len(phi), []
        for s in range(0, n, chunk):
            V = np.zeros((chunk, n))
            for i, a in enumerate(range(s, min(s + chunk, n))):
                V[i, a] = 1.0
            dZ, dc = self.jv(phi, V)
            k = min(chunk, n - s)
            out.append(np.concatenate([np.asarray(dZ)[:k].reshape(k, -1) / self.rms,
                                       np.asarray(dc)[:k, None] * self._w()], 1))
        return np.concatenate(out).T


def solve(clusters, cells, phi0, ridge=RIDGE, steps=STEPS, log=print):
    """phi (C's numbers, gamma, c0): Gauss-Newton on the mean square residual of the clusters plus that of the cells,
    each cell the same weight, and ridge |C's numbers|^2; the Jacobians are the start's."""
    phi = np.asarray(phi0, float).copy()
    R = np.where(np.arange(len(phi)) < len(phi) - 2, ridge, 0.0)
    blocks = ([clusters] if clusters is not None else []) + list(cells)
    w = ([1.0] if clusters is not None else []) + [1.0 / max(len(cells), 1)] * len(cells)
    t0, Js = time.time(), []
    for b in blocks:
        Js.append(b.rows(phi, True) if isinstance(b, Clusters) else b.jacobian(phi))
        log(f"  {type(b).__name__}: Jacobian {Js[-1].shape}  [{time.time() - t0:.0f} s]")
    A = np.diag(R) + sum(c * J.T @ J / len(J) for c, J in zip(w, Js))
    for k in range(steps + 1):
        r = [b.rows(phi) for b in blocks]
        cost = float(sum(c * np.mean(x ** 2) for c, x in zip(w, r)) + np.sum(R * phi ** 2))
        log(f"  step {k}: cost {cost:.6f}, gamma {phi[-2]:.3f}, c0 {phi[-1]:.3f}, |C| {np.linalg.norm(phi[:-2]):.3f}  "
            f"[{time.time() - t0:.0f} s]")
        if k < steps:
            phi -= np.linalg.solve(A, R * phi + sum(c * J.T @ x / len(x) for c, J, x in zip(w, Js, r)))
    return phi, cost


def training_clusters(cfg, S0):
    """(fit, held) items of the flexible clusters that have a polarisability: the training split's and the validation
    tenth's."""
    import flex_train as FT
    Cl = FT.cluster_labels(cfg)
    alpha = np.asarray(np.load(cfg["data"]["labels"], allow_pickle=False)["alpha"], float)            # bohr^3
    out = ([], [])
    for i in np.flatnonzero(np.isfinite(alpha).all(axis=(1, 2))):
        x = np.asarray(Cl["positions"][i], float) / BOHR
        own = np.asarray(S0.dipole(x.reshape(-1, 3, 3))).sum(0)
        out[int(Cl["valid"][i])].append((x, np.asarray(Cl["dipole"][i], float) / BOHR, own, alpha[i]))
    return out


def training_cells(eps_dir):
    """(the cell (A), [(its number, x bohr whole molecules, Z (3, 3n, 3) e, chi)] of the 15 to fit, of the 5 held out,
    the failed)."""
    import flex_born as FB
    d = np.load(os.path.join(PR.DATA, "cells.npz"), allow_pickle=False)
    cell, rec, why = np.asarray(d["cell"], float), [], {}
    for k in PR.FD.eps_train_cells():
        P = np.asarray(d["positions"][k], float)
        r, w = PR.parse_eps_cell(k, eps_dir, len(P))
        if r is None:
            why[str(k)] = w
        else:
            Z = np.transpose(np.asarray(r[1], float), (1, 0, 2))
            rec.append((int(k), PR.whole(P, cell).reshape(-1, 3) / BOHR, Z, float(np.trace(r[0])) / 3 - 1))
    if len(rec) < FB.N_HOLD + 3:
        raise SystemExit(f"{len(rec)} training cells with Born charges: {why}")
    hold = set(np.random.default_rng(FB.HOLD_SEED).choice(len(rec), FB.N_HOLD, replace=False).tolist())
    return cell, [r for i, r in enumerate(rec) if i not in hold], [r for i, r in enumerate(rec) if i in hold], why


def light_settings(rung):
    import lean_response as LR
    return {**LR.settings(rung), "l_mutual": WIDTH_A / BOHR}


def run_fit(a):
    import jax
    import lean_response as LR
    import transfer as TR
    path = os.path.join(OUT, f"fit_{a.side}.json")
    if os.path.exists(path):
        print(f"{path}: written before, skipped")
        return
    t0 = time.time()
    b = TR.base()
    cfg, S0, st = b[0], b[1], light_settings(TR.lr_rung(b[3]["rung_open"]))
    cl_fit, cl_held = training_clusters(cfg, S0)
    cell, fit, held, why = training_cells(a.eps_dir)
    cb = cell / BOHR
    use = fit[:N_CELLS]
    clusters = Clusters(S0, st, cl_fit) if a.side != "bulk" else None
    cells = [Cell(S0, st, cb, x, Z, c) for _, x, Z, c in use] if a.side != "clusters" else []
    print(f"{a.side}: {len(cl_fit) if clusters else 0} clusters, cells {[r[0] for r in use] if cells else []} (failed: "
          f"{why}), on {jax.devices()}  [{time.time() - t0:.0f} s]", flush=True)
    phi, cost = solve(clusters, cells, np.r_[np.zeros(LR.n_theta(st["nr"])), START],
                      log=lambda s: print(s, flush=True))
    f = jax.jit(cell_fn(S0, st, cb))
    out = [f(phi, x) for _, x, _, _ in held]
    P = np.stack([x.reshape(-1, 3) * BOHR for _, x, _, _ in held])
    r = PR.read_t5(PR.FIELD_V_A * np.stack([np.asarray(z) for z, _ in out]),
                   PR.FIELD_V_A * np.stack([z for _, _, z, _ in held]), P, cell)
    rec = {"side": a.side, "phi": phi.tolist(), "gamma": phi[-2], "c0": phi[-1], "cost": cost, "width_A": WIDTH_A,
           "reach_A": list(REACH_A), "ridge": RIDGE, "settings": st, "clusters": len(cl_fit) if clusters else 0,
           "cells": [r_[0] for r_ in use] if cells else [],
           "held_out": {"cells": [r_[0] for r_ in held], "T5a": r["T5a"]["rel"], "T5b": r["T5b"]["rel"],
                        "chi": float(np.mean([float(c) / t[3] - 1 for (_, c), t in zip(out, held)])),
                        "clusters": Clusters(S0, st, cl_held).errors(phi) if cl_held else None},
           "written": time.strftime("%Y-%m-%d %H:%M"), "seconds": time.time() - t0}
    os.makedirs(OUT, exist_ok=True)
    json.dump(rec, open(path + ".tmp", "w"), indent=1)
    os.replace(path + ".tmp", path)
    print(f"{path}: held out {json.dumps(rec['held_out'])}  [{time.time() - t0:.0f} s]", flush=True)


def run_response(a):
    """the labels a side's calibration sees, and those it is held out from, in A and e: cluster_pos (concatenated,
    cluster_offsets), cluster_dipole (e A), cluster_alpha (A^3), cluster_held; cell_pos (C, 3n, 3; whole molecules),
    cell_Z (C, 3, 3n, 3; e, the dipole's index first), cell_chi, cell_number, cell_held, cell; and the two scales of
    the calibration's residuals, mu_rms (e A) and alpha_mean (A^3)."""
    import transfer as TR
    b = TR.base()
    cl, held = training_clusters(b[0], b[1])
    cell, fit, out, why = training_cells(a.eps_dir)
    rows = [(x, d, al, h) for h, g in ((False, cl if a.side != "bulk" else []), (True, held)) for x, d, _, al in g]
    cells = [(*r, h) for h, g in ((False, fit[:N_CELLS] if a.side != "clusters" else []), (True, out)) for r in g]
    dest = os.path.join(DATA, f"response_{a.side}.npz")
    os.makedirs(DATA, exist_ok=True)
    np.savez(dest + ".tmp.npz", cluster_pos=np.concatenate([x for x, *_ in rows]) * BOHR,
             cluster_offsets=np.cumsum([0] + [len(x) for x, *_ in rows]),
             cluster_dipole=np.stack([d for _, d, _, _ in rows]) * BOHR,
             cluster_alpha=np.stack([al for _, _, al, _ in rows]) * BOHR ** 3,
             cluster_held=np.array([h for *_, h in rows]), cell_pos=np.stack([c[1] for c in cells]) * BOHR,
             cell_Z=np.stack([c[2] for c in cells]), cell_chi=np.array([c[3] for c in cells]),
             cell_number=np.array([c[0] for c in cells]), cell_held=np.array([c[4] for c in cells]), cell=cell,
             mu_rms=np.sqrt(np.mean([(d - o) ** 2 for _, d, o, _ in cl])) * BOHR,
             alpha_mean=np.mean([np.trace(al) / len(x) for x, _, _, al in cl]) * BOHR ** 3)
    os.replace(dest + ".tmp.npz", dest)
    print(f"{dest}: {len(rows)} clusters ({sum(h for *_, h in rows)} held out), cells {[c[0] for c in cells]} "
          f"({sum(c[4] for c in cells)} held out; failed: {why})")


# ------------------------------------------------------------------------- the same electrostatics in the full model
def lr_dir(side, arm="oursc"):
    """where predict writes an arm's electrostatics."""
    return os.path.join(OUT, "lr", side if arm == "oursc" else f"{side}_{arm}")


def electrostatics(f, b, arm="oursc"):
    """the calibration f in sseft's own model, as phaseb_read's parts take it (transfer.model's dict), with the arm's
    hand-over and Coulomb width."""
    from dataclasses import replace
    import lean_response as LR
    import transfer as TR
    from sseft import flexible as FX
    _, S0, params, setup, K, om, in_cell = b
    phi, own = np.asarray(f["phi"], float), {"bf_l_mutual": f["width_A"] / BOHR}
    if ARMS[arm]:
        own.update(bf_near_on=ARMS[arm][0] / BOHR, bf_near_off=ARMS[arm][1] / BOHR)
    if arm in COULOMB_A:                                 # the Coulomb energy's width alone; the response keeps the base's
        own.update(l1=COULOMB_A[arm] / BOHR, bf_l=LR.settings(setup["rung_open"])["l_field"])
    m = TR.model("bulk", S0, params, {**setup, "rung_open": replace(setup["rung_open"], **own)}, K, om,
                 lambda cb: replace(in_cell(cb), **own))
    ro = LR.to_readout(m["params"], phi[:-2], LR.settings(m["rung_open"])["nr"])
    return {**m, "arm": f"{arm}_{f['side']}", "params": {**m["params"], "readout": ro},
            "S": FX.with_charge_flux(m["S"], [phi[-2]], *f["reach_A"], c0=phi[-1])}


def load_fit(side):
    path = os.path.join(OUT, f"fit_{side}.json")
    if not os.path.exists(path):
        raise SystemExit(f"no {path}: ours_c.py fit --side {side} first")
    return json.load(open(path))


def part_slabs(m, f, S0):
    """A3's 12 slabs, each under its own boundary condition along z, and the 10 bulk cells the first ones were cut from:
    the electrostatics' energy (hartree) and forces (hartree/bohr) at zero field, which MACE's are added to; dM_z/dx
    (e), a slab's field force per unit field along z in the vacuum, and alpha_zz (A^3)."""
    from dataclasses import replace
    import jax
    import flex_train as FT
    s, b = np.load(SLABS, allow_pickle=False), np.load(BULK64, allow_pickle=False)
    bcell = b["cell"] if b["cell"].ndim == 2 else b["cell"][0]
    out = {k: [] for k in ("slab_E", "slab_F", "slab_Mz", "slab_alpha_zz", "bulk_E", "bulk_F")}
    t0, phi, fns = time.time(), np.asarray(f["phi"], float), {}
    for u, (p, c) in enumerate(zip(s["positions"], s["cell"])):
        x = PR.whole(p, c).reshape(-1, 3)
        rung = replace(m["in_cell"](c / BOHR), slab_dipole_correction=True)
        E, F = FT.predict_flexible(m["params"], rung, m["pin"]([x], c), m["S"], 1)
        key = round(float(c[2, 2]), 6)
        fns.setdefault(key, jax.jit(slab_fn(S0, f["settings"], np.asarray(c) / BOHR)))
        Mz, al = fns[key](phi, x / BOHR)
        for k, v in (("slab_E", E[0]), ("slab_F", F[0]), ("slab_Mz", np.asarray(Mz)),
                     ("slab_alpha_zz", float(al) * BOHR ** 3)):
            out[k].append(v)
        print(f"  slab {u}  [{time.time() - t0:.0f} s]", flush=True)
    ix = [int(np.flatnonzero(b["frame"] == k)[0]) for k in range(min(10, len(b["frame"])))]
    sts = m["pin"]([b["positions"][i] for i in ix], bcell)
    E, F = FT.predict_flexible(m["params"], m["in_cell"](bcell / BOHR), sts, m["S"], 1)
    out.update(bulk_E=E, bulk_F=F, unit=s["unit"], frame=s["frame"], gap=s["gap"], bulk_frame=np.arange(len(ix)))
    return {k: np.array(v) for k, v in out.items()}


def run_predict(a):
    import transfer as TR
    f, b = load_fit(a.side), TR.base()
    m, d = electrostatics(f, b, a.arm), lr_dir(a.side, a.arm)
    os.makedirs(d, exist_ok=True)
    dest = os.path.join(d, "slabs.npz")
    if not os.path.exists(dest):
        np.savez(dest + ".tmp.npz", **part_slabs(m, f, b[1]))
        os.replace(dest + ".tmp.npz", dest)
        print(dest, flush=True)
    PR.predict_parts(m, PR.test_items(), PR.test_cells(), list(PR.PARTS), d)


def b3_part(m, f, S0, P, cell):
    """the electrostatics on slabs or films of one box, P (U, 3n, 3) and cell in A: at zero field E (U,) hartree and F
    (U, 3n, 3) hartree/bohr, each under its own boundary condition along z; Mz (U, 3n, 3) e, the response to a field
    across it in the vacuum, and alpha_zz (U,) A^3; Mxy (U, 2, 3n, 3) e and alpha_xy (U, 2) A^3 to a field along it."""
    from dataclasses import replace
    import jax
    import flex_train as FT
    phi, cb = np.asarray(f["phi"], float), np.asarray(cell, float) / BOHR
    rung = replace(m["in_cell"](cb), slab_dipole_correction=True)
    across, along = jax.jit(slab_fn(S0, f["settings"], cb)), jax.jit(along_fn(S0, f["settings"], cb))
    out = {k: [] for k in ("E", "F", "Mz", "alpha_zz", "Mxy", "alpha_xy")}
    for p in P:
        x = PR.whole(p, cell).reshape(-1, 3)
        E, F = FT.predict_flexible(m["params"], rung, m["pin"]([x], cell), m["S"], 1)
        (Mz, zz), (Z, a) = across(phi, x / BOHR), along(phi, x / BOHR)
        for k, v in (("E", E[0]), ("F", F[0]), ("Mz", Mz), ("alpha_zz", float(zz) * BOHR ** 3), ("Mxy", Z[:2]),
                     ("alpha_xy", np.diagonal(a)[:2] * BOHR ** 3)):
            out[k].append(np.asarray(v))
    return {k: np.array(v) for k, v in out.items()}


def run_b3(a):
    """every set of the blind test that has been cut (phaseb_interface.py cut), positions only."""
    import phaseb_interface as B3
    import transfer as TR
    f, b, t0, out = load_fit(a.side), TR.base(), time.time(), {}
    m = electrostatics(f, b, a.arm)
    for film in (None, *B3.FILMS):
        path = B3.slabs_file(film)
        if os.path.exists(path):
            d = np.load(path, allow_pickle=False)
            r = b3_part(m, f, b[1], d["positions"], d["cell"])
            out.update({f"{B3.set_name(film)}_{k}": v for k, v in r.items()})
            print(f"{path}: {len(d['positions'])} units  [{time.time() - t0:.0f} s]", flush=True)
    if not out:
        raise SystemExit("no slab or film has been cut yet (run_b3_sample.sh)")
    dest = os.path.join(lr_dir(a.side, a.arm), "b3.npz")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    np.savez(dest + ".tmp.npz", **out)
    os.replace(dest + ".tmp.npz", dest)
    print(dest)


def run_drops(a):
    import jax
    import transfer as TR
    f, S0, t0 = load_fit(a.side), TR.base()[1], time.time()
    fn, D, al, own = jax.jit(open_fn(S0, f["settings"])), drops(), [], []
    for n, x in D:
        al.append(np.asarray(fn(np.asarray(f["phi"], float), x / BOHR)[1]) * BOHR ** 3)
        own.append(np.asarray(S0.alpha(x.reshape(-1, 3, 3) / BOHR)).sum(0) * BOHR ** 3)
        print(f"  {n} molecules: {np.trace(al[-1]) / 3 / n:.4f} A^3 a molecule, alone {np.trace(own[-1]) / 3 / n:.4f}  "
              f"[{time.time() - t0:.0f} s]", flush=True)
    dest = os.path.join(lr_dir(a.side), "drops.npz")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    np.savez(dest + ".tmp.npz", n=np.array([n for n, _ in D]), alpha=np.stack(al), own=np.stack(own))
    os.replace(dest + ".tmp.npz", dest)
    print(dest)


# --------------------------------------------------------------------------------------------- the labels for MACE
def read_xyz(path):
    """[{n, head, names, pos (n, 3) A, F (n, 3) eV/A, E eV, cell (3, 3) A or None}] of e4_a3_train.write_xyz's file."""
    out = []
    with open(path) as fh:
        while True:
            line = fh.readline()
            if not line.strip():
                return out
            n, head = int(line), fh.readline().rstrip("\n")
            if "Properties=species:S:1:pos:R:3:REF_forces:R:3 " not in head:
                raise SystemExit(f"{path}: not a file of e4_a3_train.write_xyz: {head[:90]}")
            row = [fh.readline().split() for _ in range(n)]
            v = np.array([r[1:7] for r in row], float)
            box = re.search(r'Lattice="([^"]+)"', head) if 'pbc="T T T"' in head else None
            out.append({"n": n, "head": head, "names": [r[0] for r in row], "pos": v[:, :3], "F": v[:, 3:],
                        "E": float(re.search(r"REF_energy=(\S+)", head).group(1)),
                        "cell": np.array(box.group(1).split(), float).reshape(3, 3) if box else None})


def write_xyz(path, frames):
    with open(path + ".tmp", "w") as fh:
        for r in frames:
            head = re.sub(r"REF_energy=\S+", f"REF_energy={r['E']:.12f}", r["head"])
            fh.write(f"{r['n']}\n{head}\n")
            for s, x, f in zip(r["names"], r["pos"], r["F"]):
                fh.write(s + "".join(f" {v:.10f}" for v in (*x, *f)) + "\n")
    os.replace(path + ".tmp", path)


def less(m, frames):
    """the frames with the electrostatics m taken off their energies and forces (a molecule alone has none)."""
    import transfer as TR
    E, F = TR.lr_labels(m, [(r["pos"], None, None, r["cell"], None) for r in frames])
    return [{**r, "E": r["E"] - e * PR.EV_PER_HARTREE, "F": r["F"] - f * PR.EV_A_PER_HARTREE_BOHR}
            for r, e, f in zip(frames, E, F)]


def run_labels(a):
    import transfer as TR
    m = None
    for which in ("valid", "train"):
        src, dst = f"{FILES[a.side]}_{which}.extxyz", os.path.join(DATA, f"{a.side}_{a.arm}_{which}.extxyz")
        if os.path.exists(dst):
            print(f"{dst}: written before, skipped")
            continue
        t0 = time.time()
        fr = read_xyz(src)
        m = m or electrostatics(load_fit(a.side), TR.base(), a.arm)
        new = less(m, fr)
        os.makedirs(DATA, exist_ok=True)
        write_xyz(dst, new)
        big = [i for i, r in enumerate(fr) if r["n"] > 3]
        rms = [float(np.sqrt(np.mean(np.concatenate([x[i]["F"].ravel() for i in big]) ** 2))) for x in (fr, new)]
        print(f"{dst}: {len(fr)} frames of {src}; the forces' rms {rms[0]:.3f} -> {rms[1]:.3f} eV/A  "
              f"[{time.time() - t0:.0f} s]", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fit", "predict", "labels", "response", "drops", "b3"):
        p = sub.add_parser(name)
        p.add_argument("--side", choices=SIDES, required=True)
        if name in ("fit", "response"):
            p.add_argument("--eps_dir", default=PR.EPS_TRAIN)
        if name in ("predict", "labels", "b3"):
            p.add_argument("--arm", choices=tuple(ARMS), default="oursc")
    a = ap.parse_args()
    import e4_job17 as J17
    J17.no_gpu_autotune()
    {"fit": run_fit, "predict": run_predict, "labels": run_labels, "response": run_response,
     "drops": run_drops, "b3": run_b3}[a.cmd](a)


if __name__ == "__main__":
    main()
