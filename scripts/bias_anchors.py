"""
bias_anchors.py -- the bias theory without a network (notes/bias-theory-audit.md section 4): which charge scale the
labels ask of the students' band once a linear local model has absorbed what it can (nothing; pair potentials inside
r_c; pairs and a local three-body basis), and how much of the band's dependence on the scale that model leaves. CPU
only.

    python scripts/bias_anchors.py frames --seed 903 --frames 48 --out results/bias_anchors/frames_tip4pew_s903.npz
    python scripts/bias_anchors.py label  --mbx DIR --frames results/bias_anchors/frames_tip4pew_s903.npz \
        --out results/bias_anchors/elec_tip4pew_s903.npz
    python scripts/bias_anchors.py run    --data results/bias_anchors/elec_tip4pew_s903.npz \
        --out results/bias_anchors/anchors_s903.json
    (label --full_out FILE and run --also FILE: the whole of MB-pol as a second truth, where the pair model is all the
    short-range model there is. run --data takes any E4 data file: on E4's own training cells its labels are the
    whole of MB-pol, and no MBX is needed -- run_bias_anchors.sh.)

The students of jobs 7-15 are E_0 (short-range) plus a band of O/H charges at c times MB-pol's dipole, kernel
erf(r/l1)/r, l1 = 0.75 A. In s = c^2 their residual is exactly linear: r = rho(theta) + s e, with e the band at c = 1 in
the loss's metric (per-atom energies at weight 100, each molecule's net force and torque at weight 1). For any account
F of what the network absorbs (a projector, a ridge, a training filter), the scale the fit prefers is

    s*(F) = <e, F t> / <e, F e>,        t = what the truth asks of the band.

Here t is MB-pol's electrostatics alone (permanent plus induced; MBX with its polynomials and dispersion switched off),
on TIP4P-Ew frames of 64 molecules: the idealised student whose E_0 has learned the truth's short-range part exactly.
E_0 absorbs a constant energy trivially (the labels are never shifted), so that direction, the gauge, is projected out
of everything first.

  total        one scale for the whole band: F = 1 less the gauge;
  bands        the band split by wavevector, kernels erf(r/L)/r at edges L (low-pass filters exp(-k^2 L^2 / 4)) and
               their differences: one scale each, fitted jointly;
  cumulative   two scales, [e(L), e - e(L)], and the far one alone with the rest at s = 1: the network-free analogue
               of bias_stacked's split;
  pairs        F = 1 less the gauge and every intermolecular pair potential inside r_c (Gaussians in r for O-O, O-H,
               H-H, switched off over the last 1 A): what a local two-body model of range r_c cannot absorb.
               eta'_2b = |F e| / |e| bounds the network's from above, as far as the network contains the pair class.
  three_body   the same with a local three-body basis added (--three_body): products of two neighbour sums around
               each atom, radial and angular (l = 1); a many-body short-range model that is still linear. Its control:
               the same columns with their frames permuted.

Errors: a bootstrap over frames.
"""
import argparse
import json
import math
import os
import sys
import time
from dataclasses import replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

EDGES = (4.8, 2.4, 1.2)                         # A: the wavevector bands' edges, above the students' l1 = 0.75
CUM_EDGES = (4.8, 2.4, 1.8)                     # A: bias_stacked's splits at reaches 12, 6 and 4.5 A
RCUTS = (3.0, 4.5, 6.0)                         # A: the pair models' ranges
PAIR_STEP, PAIR_START, PAIR_SWITCH = 0.25, 1.0, 1.0        # A: the Gaussians' spacing (= width), first centre, switch


# ---- frames and the truth's electrostatics ----

def frames(a):
    import bias_check_a as A
    out = A.run_md_openmm(a.seed, a.frames, a.every_ps, a.equil_ps)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(f"written {a.out}: {a.frames} frames, g_OO's first peak {out['g_peak']:.2f} at {out['r_peak']:.2f} A")


def elec_only(mbx_root):
    """MB-pol's electrostatics alone through MBX: the 2- and 3-body polynomials and the pair dispersion ignored, the
    dispersion's Ewald sum off (alpha 0: its reciprocal part is not on the ignore list's side), the cell as it is
    (the electrostatics' Ewald sum needs no replica)."""
    from sseft import mbpol as MB

    class ElecOnly(MB.MBPol):
        def config(self, periodic, cell=None, settings=None):
            cfg = super().config(periodic, cell, settings)
            cfg["MBX"].update(ignore_2b_poly=[["h2o", "h2o"]], ignore_3b_poly=[["h2o", "h2o", "h2o"]],
                              ignore_dispersion=[["h2o", "h2o"]])
            return cfg
    return ElecOnly(mbx_root, settings={"replicate": False, "elec_only": True, "alpha_ewald_disp": 0.0})


def label(a):
    import e4_data as E4D
    from sseft import mbpol as MB
    d = np.load(a.frames)
    pos, cell = d["positions"], d["cell"]
    truth = elec_only(a.mbx)
    sq, sa, gamma = E4D.site_model(truth)
    # checks: the terms switched off are zero; the energy is the full model's electrostatic term; the gradient
    comp = truth.components(pos[0], cell)
    off = max(abs(comp[k]) for k in ("two_body", "three_body", "dispersion", "buckingham"))
    e0, g0 = truth.energy_gradient_kcal(pos[0], cell)
    full = MB.MBPol(a.mbx, settings={"replicate": False})
    cf = full.components(pos[0], cell)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(3):
        i, x = int(rng.integers(len(pos[0]))), int(rng.integers(3))
        p, m = pos[0].copy(), pos[0].copy()
        p[i, x] += 1e-3; m[i, x] -= 1e-3
        fd = (truth.energy_kcal(p, cell) - truth.energy_kcal(m, cell)) / 2e-3
        worst = max(worst, abs(fd - g0[i, x]) / max(abs(g0[i, x]), 1e-3))
    print(f"electrostatics alone: switched-off terms {off:.1e} hartree; energy {comp['electrostatics']:.8f} against "
          f"the full model's term {cf['electrostatics']:.8f} hartree; gradient against finite differences {worst:.1e}",
          flush=True)
    if off > 1e-12 or abs(comp["electrostatics"] - cf["electrostatics"]) > 1e-8 or worst > 1e-4:
        raise RuntimeError("MBX's electrostatics alone do not check")
    E, F, perm, ind = [], [], [], []
    t0 = time.time()
    for f in range(len(pos)):
        e, fo = truth.energy_forces(pos[f], cell)
        c = truth.components(pos[f], cell)
        E.append(e); F.append(fo); perm.append(c["permanent"]); ind.append(c["induced"])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    common = dict(positions=pos, cell=cell, time_ps=np.arange(len(pos), dtype=float),
                  source=np.full(len(pos), int(d["seed"])), site_q=sq, site_alpha=sa, site_gamma=np.array(gamma))
    np.savez_compressed(a.out, energy=np.array(E), forces=np.array(F), permanent=np.array(perm),
                        induced=np.array(ind), **common)
    n = pos.shape[1] // 3
    print(f"written {a.out}: {len(pos)} frames [{time.time() - t0:.0f} s]; per molecule, permanent "
          f"{np.mean(perm) / n * 627.5095:.3f}, induced {np.mean(ind) / n * 627.5095:.3f} kcal/mol", flush=True)
    if a.full_out:                                  # the whole of MB-pol on the same frames, E4's settings (a replica)
        t0 = time.time()
        whole = MB.MBPol(a.mbx)
        lab = [whole.energy_forces(pos[f], cell) for f in range(len(pos))]
        np.savez_compressed(a.full_out, energy=np.array([x[0] for x in lab]), forces=np.array([x[1] for x in lab]),
                            **common)
        print(f"written {a.full_out}: MB-pol's whole interaction energy and forces [{time.time() - t0:.0f} s]",
              flush=True)


# ---- the loss's metric ----

def metric_fn(batch, w_e=100.0, w_f=1.0):
    """(E (F,), forces (F, n, 3)) -> the residual's vector in the loss's metric, up to one overall factor: per-atom
    energies at sqrt(w_e / F), each molecule's six rigid components at sqrt(w_f / (6 n_mol F)); and the entries' kinds
    (0 energy, 1 translation, 2 rotation) and frames."""
    import jax
    import jax.numpy as jnp
    import bias_stacked as BS
    F = int(batch["mask"].shape[0])
    n_at = np.asarray(jnp.sum(batch["mask"], axis=1))
    n_frag = int(batch["frag_mask"].shape[1])
    comp = jax.jit(jax.vmap(BS.rigid_components))

    def to_vec(E, Fo):
        c = np.asarray(comp(jnp.asarray(Fo), batch["positions"], batch["mask"], batch["frag_mask"], batch["cell"]))
        return np.concatenate([math.sqrt(w_e / F) * np.asarray(E) / n_at,
                               math.sqrt(w_f / (6 * n_frag * F)) * c.reshape(-1)])
    kind = np.concatenate([np.zeros(F, int), np.tile(np.array([1, 1, 1, 2, 2, 2]), F * n_frag)])
    frame = np.concatenate([np.arange(F), np.repeat(np.arange(F), n_frag * 6)])
    return to_vec, kind, frame


def band_vectors(cfg, train, edges, chunk=4, say=print):
    """the students' band at c = 1 (the O/H charges, kernel erf(r/L)/r) for every edge L: energies (F,) and forces
    (F, n, 3), in atomic units. E_0 is blind to the band, so the band is the model with the pinned charges less the
    model without them."""
    import jax
    import jax.numpy as jnp
    import e4_water as E
    import bias_stacked as BS
    from sseft import model as M, structure as S
    rung, _ = E.rungs_for("M_1q100", cfg, train[0].cell)
    if BS.charge_mode(rung) != "atom" or rung.q_scale != 1.0:
        raise ValueError("M_1q100 should be an O/H student at c = 1")
    batch = S.pad_batch(train, n_freq=rung.K)
    params = jax.tree_util.tree_map(jnp.asarray, M.init_params(jax.random.PRNGKey(0), rung, energy_scale=1.0))
    F = int(batch["mask"].shape[0])
    out = {}
    for L in edges:
        t0 = time.time()
        r = rung if L is None else BS.with_edge(rung, train[0].cell, L)
        fn = jax.jit(lambda b, r=r: M.energy_forces(params, r, b))
        Es, Fs = [], []
        for i in range(0, F, chunk):
            b = {k: v[i:i + chunk] for k, v in batch.items()}
            e1, f1 = fn(b)
            e0, f0 = fn({**b, "pin_q": 0.0 * b["pin_q"]})
            Es.append(np.asarray(e1 - e0)); Fs.append(np.asarray(f1 - f0))
        out[L] = (np.concatenate(Es), np.concatenate(Fs))
        say(f"  the band at edge {'l1' if L is None else L} A: {F} frames [{time.time() - t0:.0f} s]", flush=True)
    return out, batch, rung


# ---- pair potentials inside r_c ----

def pair_columns(batch, r_cut, step=PAIR_STEP, start=PAIR_START, switch=PAIR_SWITCH):
    """energies (F, K) and forces (F, K, n, 3) of every intermolecular pair basis function inside r_cut: Gaussians in r
    (centres from start to r_cut every step, width step) for O-O, O-H and H-H, times a cosine switch over the last
    `switch` A. Analytic forces, frame by frame. Atomic units out; distances in A inside."""
    from sseft.units import bohr_to_ang
    centres = np.arange(start, r_cut + 1e-9, step)
    numbers = np.asarray(batch["numbers"])
    z = numbers[0]
    if not np.all(numbers == z[None]) or set(np.unique(z)) != {1, 8}:
        raise ValueError("pair_columns expects frames of the same water molecules in the same order")
    isO = z == 8
    n = int(z.shape[0])
    mol = np.argmax(np.asarray(batch["frag_mask"][0]), axis=0)
    inter = mol[:, None] != mol[None, :]
    types = [isO[:, None] & isO[None, :], isO[:, None] ^ isO[None, :], (~isO[:, None]) & (~isO[None, :])]
    w = np.stack([(t & inter).astype(float) for t in types])                                 # (3, n, n), symmetric
    P, C = np.asarray(batch["positions"]), np.asarray(batch["cell"])
    ang = float(bohr_to_ang(1.0))
    Es, Fs = [], []
    for pos, cell in zip(P, C):
        d = pos[:, None, :] - pos[None, :, :]
        d = d - np.round(d @ np.linalg.inv(cell)) @ cell                                     # bohr, minimum image
        rb = np.sqrt(np.sum(d * d, axis=-1) + np.eye(n))
        r = rb * ang
        x = np.clip((r - (r_cut - switch)) / switch, 0.0, 1.0)
        inside = r < r_cut
        cut = np.where(inside, 0.5 * (1.0 + np.cos(np.pi * x)), 0.0)
        dcut = np.where(inside & (x > 0), -0.5 * np.pi / switch * np.sin(np.pi * x), 0.0)    # per A
        unit = d / rb[:, :, None]
        E, Fo = [], []
        for t in range(3):
            for mu in centres:
                g = np.exp(-0.5 * ((r - mu) / step) ** 2)
                phi = g * cut
                dphi = (-(r - mu) / step ** 2 * g * cut + g * dcut) * ang                    # d phi / d r, per bohr
                E.append(0.5 * np.sum(w[t] * phi))
                Fo.append(-np.einsum("ij,ijx->ix", w[t] * dphi, unit))
        Es.append(E); Fs.append(Fo)
    return np.array(Es), np.array(Fs)


def _geometry(batch):
    from sseft.units import bohr_to_ang
    numbers = np.asarray(batch["numbers"])
    z = numbers[0]
    if not np.all(numbers == z[None]) or set(np.unique(z)) != {1, 8}:
        raise ValueError("the surrogates expect frames of the same water molecules in the same order")
    mol = np.argmax(np.asarray(batch["frag_mask"][0]), axis=0)
    return z == 8, mol[:, None] != mol[None, :], float(bohr_to_ang(1.0))


def three_body_columns(batch, r_cut, step=0.5, start=1.5, switch=PAIR_SWITCH):
    """energies (F, K) and forces (F, K, n, 3) of a local three-body basis inside r_cut, intermolecular neighbours only.
    Around every atom i, for a neighbour channel a = (species, Gaussian in r: centres from start to r_cut every step,
    width step, the pair columns' switch): the scalar rho_i^a = sum_j g_a(r_ij) and the vector V_i^a = sum_j g_a(r_ij)
    u_ij. The basis is, per species of the centre, every product rho_i^a rho_i^b (radial) and every V_i^a . V_i^b (the
    angular part, cos of the angle at i), a <= b, summed over the centres: the two-neighbour terms of a cluster
    expansion with l = 0 and 1. Analytic forces. Atomic units out; distances in A inside."""
    isO, inter, ang = _geometry(batch)
    n = int(isO.shape[0])
    centres = np.arange(start, r_cut + 1e-9, step)
    chan = [(sp, mu) for sp in (True, False) for mu in centres]              # (neighbour is O, the Gaussian's centre)
    A = len(chan)
    iu = [(a, b) for a in range(A) for b in range(a, A)]
    P, C = np.asarray(batch["positions"]), np.asarray(batch["cell"])
    eye3 = np.eye(3)
    Es, Fs = [], []
    for pos, cell in zip(P, C):
        d = pos[:, None, :] - pos[None, :, :]
        d = d - np.round(d @ np.linalg.inv(cell)) @ cell
        rb = np.sqrt(np.sum(d * d, axis=-1) + np.eye(n))
        r = rb * ang
        u = d / rb[:, :, None]                                               # u_ij = (r_i - r_j) / r_ij
        x = np.clip((r - (r_cut - switch)) / switch, 0.0, 1.0)
        inside = r < r_cut
        cut = np.where(inside, 0.5 * (1.0 + np.cos(np.pi * x)), 0.0)
        dcut = np.where(inside & (x > 0), -0.5 * np.pi / switch * np.sin(np.pi * x), 0.0)
        uu = u[:, :, :, None] * u[:, :, None, :]
        rho, V, T, S0, D, S1 = [], [], [], [], [], []
        for sp, mu in chan:
            w = (inter & (isO[None, :] == sp)).astype(float)
            g = np.exp(-0.5 * ((r - mu) / step) ** 2)
            G = w * g * cut
            H = w * (-(r - mu) / step ** 2 * g * cut + g * dcut) * ang       # d G / d r_ij, per bohr
            rho.append(G.sum(axis=1))
            V.append(np.einsum("ij,ijx->ix", G, u))
            Ta = H[:, :, None] * u                              # d rho_i / d r_i = sum_j T_ij; d rho_i / d r_j = -T_ij
            T.append(Ta); S0.append(Ta.sum(axis=1))
            Da = H[:, :, None, None] * uu + (G / rb)[:, :, None, None] * (eye3 - uu)   # d V_i / d r_i = sum_j D_ij
            D.append(Da); S1.append(Da.sum(axis=1))
        E, Fo = [], []
        for centre in (isO, ~isO):
            m = centre.astype(float)
            for a, b in iu:
                E.append(float(np.sum(m * rho[a] * rho[b])))
                grad = (m * rho[b])[:, None] * S0[a] + (m * rho[a])[:, None] * S0[b] \
                    - np.einsum("i,ikx->kx", m * rho[b], T[a]) - np.einsum("i,ikx->kx", m * rho[a], T[b])
                Fo.append(-grad)
            for a, b in iu:
                E.append(float(np.sum(m[:, None] * V[a] * V[b])))
                Va, Vb = m[:, None] * V[a], m[:, None] * V[b]
                grad = np.einsum("kxy,ky->kx", S1[a], Vb) + np.einsum("kxy,ky->kx", S1[b], Va) \
                    - np.einsum("ikxy,iy->kx", D[a], Vb) - np.einsum("ikxy,iy->kx", D[b], Va)
                Fo.append(-grad)
        Es.append(E); Fs.append(Fo)
    return np.array(Es), np.array(Fs)


# ---- the regressions ----

def lstsq_proj(A, v):
    """v less its least-squares projection onto A's columns."""
    if A.shape[1] == 0:
        return v
    coef, *_ = np.linalg.lstsq(A, v, rcond=1e-10)
    return v - A @ coef


def scales(cols, t):
    """the joint least-squares scales of the columns against t."""
    A = np.stack(cols, axis=1)
    s, *_ = np.linalg.lstsq(A, t, rcond=None)
    return s


def root(s):
    return float(math.copysign(math.sqrt(abs(s)), s))


def analyse(vec, kind, frame, absorb=None, edges=EDGES, cum_edges=CUM_EDGES, rows=None):
    """every reading from the metric vectors vec = {"e": the band, ("e", L): the band at edge L, "t": the truth}, on
    the rows `rows` (a bootstrap's), with the gauge and the columns `absorb` projected out (one factorisation for
    every vector)."""
    idx = np.arange(len(kind)) if rows is None else rows
    k = kind[idx]
    G = (k == 0).astype(float)[:, None]                          # the gauge: one constant over the energies
    A = G if absorb is None else np.concatenate([G, absorb[idx]], axis=1)
    Ls = sorted(set(edges) | set(cum_edges), reverse=True)
    V = np.stack([vec["e"][idx], vec["t"][idx]] + [vec[("e", L)][idx] for L in Ls], axis=1)
    coef, *_ = np.linalg.lstsq(A, V, rcond=1e-10)
    V = V - A @ coef
    e, t = V[:, 0], V[:, 1]
    lowpass = {L: V[:, 2 + i] for i, L in enumerate(Ls)}
    out = {"c_total": root(e @ t / (e @ e))}
    for name, m in (("energy", k == 0), ("translation", k == 1), ("rotation", k == 2), ("forces", k > 0)):
        out[f"c_{name}"] = root(e[m] @ t[m] / (e[m] @ e[m]))
    out["e2_parts"] = {name: float(e[m] @ e[m]) for name, m in (("energy", k == 0), ("translation", k == 1),
                                                                ("rotation", k == 2))}
    eg = lstsq_proj(G, vec["e"][idx])
    out["eta_prime"] = float(math.sqrt(e @ e / (eg @ eg)))        # what is left of the band, the gauge apart
    if absorb is None:
        raw = vec["e"][idx]
        out["gauge_fraction"] = float(1.0 - eg @ eg / (raw @ raw))
        out["energy_fraction"] = float(raw[k == 0] @ raw[k == 0] / (raw @ raw))
    # the wavevector bands: e(L1), e(L2) - e(L1), ..., e - e(Ln), jointly
    low = [lowpass[L] for L in edges]
    bands = [low[0]] + [low[i] - low[i - 1] for i in range(1, len(low))] + [e - low[-1]]
    s = scales(bands, t)
    out["c_bands"] = [root(x) for x in s]
    out["band_weights"] = [float(b @ b / (e @ e)) for b in bands]
    out["c_cumulative"] = {}
    for L in cum_edges:
        far = lowpass[L]
        near = e - far
        sj = scales([far, near], t)
        alone = 1.0 + far @ (t - e) / (far @ far)
        out["c_cumulative"][str(L)] = {"far_joint": root(sj[0]), "near_joint": root(sj[1]), "far_alone": root(alone),
                                       "far_weight": float(far @ far / (e @ e))}
    return out


def bootstrap(vec, kind, frame, n_boot, seed, **kw):
    rng = np.random.default_rng(seed)
    F = int(frame.max()) + 1
    by = [np.flatnonzero(frame == f) for f in range(F)]
    draws = []
    for _ in range(n_boot):
        rows = np.concatenate([by[f] for f in rng.integers(F, size=F)])
        draws.append(analyse(vec, kind, frame, rows=rows, **kw))
    return draws


def spread(draws, get):
    x = np.array([get(d) for d in draws], float)
    return float(np.nanstd(x))


def run(a):  # noqa: C901
    import e4_water as E
    from sseft import water as W
    from sseft.units import bohr_to_ang
    t_all = time.time()
    cfg = E.load_config(a.config)
    K, om = int(cfg["model"]["K"]), float(cfg["model"]["omega0"])
    train = W.e4_structures(a.data, pins=True, K=K, omega0=om)
    if a.max_frames:
        train = train[:a.max_frames]
    edges = sorted(set(EDGES) | set(CUM_EDGES), reverse=True)
    print(f"{len(train)} frames of {train[0].n_atoms // 3} molecules from {a.data}; the band's edges {edges} A and l1",
          flush=True)
    bands, batch, rung = band_vectors(cfg, train, [None] + edges, chunk=a.chunk)
    ls = cfg["training"]["loss"]
    to_vec, kind, frame = metric_fn(batch, float(ls["energy_weight"]), float(ls["force_weight"]))
    vec = {"e": to_vec(*bands[None]), "t": to_vec(np.asarray(batch["energy"]), np.asarray(batch["forces"]))}
    for L in edges:
        vec[("e", L)] = to_vec(*bands[L])
    res = {"data": a.data, "frames": len(train), "config": a.config, "edges": list(EDGES), "cum_edges": list(CUM_EDGES),
           "l1_angstrom": float(bohr_to_ang(rung.l1)), "metric": {"energy_weight": float(ls["energy_weight"]),
                                                             "force_weight": float(ls["force_weight"])}}
    base = analyse(vec, kind, frame)
    boot = bootstrap(vec, kind, frame, a.boot, 0)
    res["none"] = base
    res["none_sd"] = {"c_total": spread(boot, lambda d: d["c_total"]),
                      "c_forces": spread(boot, lambda d: d["c_forces"]),
                      "c_bands": [spread(boot, lambda d, i=i: d["c_bands"][i]) for i in range(len(EDGES) + 1)],
                      "c_cumulative": {str(L): {k: spread(boot, lambda d, L=L, k=k: d["c_cumulative"][str(L)][k])
                                                for k in ("far_joint", "near_joint", "far_alone")} for L in CUM_EDGES}}
    sd = res["none_sd"]
    ep = base["e2_parts"]
    tot = sum(ep.values())
    print(f"the band's derivative: {base['energy_fraction']:.4%} of |e|^2 is in the energies and "
          f"{base['gauge_fraction']:.4%} is the constant (the gauge); the gauge apart: energies "
          f"{ep['energy'] / tot:.3%}, net forces {ep['translation'] / tot:.1%}, torques {ep['rotation'] / tot:.1%}")
    print(f"one scale for the whole band: c {base['c_total']:.3f} +- {sd['c_total']:.3f} (forces alone "
          f"{base['c_forces']:.3f} +- {sd['c_forces']:.3f}; net forces {base['c_translation']:.3f}, torques "
          f"{base['c_rotation']:.3f}, energies {base['c_energy']:.3f})")
    names = [f"beyond {EDGES[0]} A"] + [f"{EDGES[i]}-{EDGES[i - 1]} A" for i in range(1, len(EDGES))] + \
            [f"l1-{EDGES[-1]} A"]
    print("by wavevector band (jointly): " + "; ".join(
        f"{n}: c {c:.3f} +- {s:.3f} (weight {w:.3f})" for n, c, s, w in zip(names, base["c_bands"], sd["c_bands"],
                                                                         base["band_weights"])))
    for L in CUM_EDGES:
        r, s = base["c_cumulative"][str(L)], sd["c_cumulative"][str(L)]
        print(f"split at {L} A: far {r['far_joint']:.3f} +- {s['far_joint']:.3f}, near {r['near_joint']:.3f} +- "
              f"{s['near_joint']:.3f} (jointly); far alone {r['far_alone']:.3f} +- {s['far_alone']:.3f}; the far "
              f"part's weight {r['far_weight']:.4f}")
    res["pairs"] = {}
    for rc in a.rcuts:
        t0 = time.time()
        row = {}
        for step in (PAIR_STEP, a.fine_step):
            Ek, Fk = pair_columns(batch, rc, step=step)
            A = np.stack([to_vec(Ek[:, j], Fk[:, j]) for j in range(Ek.shape[1])], axis=1)
            r = analyse(vec, kind, frame, absorb=A)
            if step == PAIR_STEP:
                bt = bootstrap(vec, kind, frame, max(a.boot // 4, 20), 1, absorb=A)
                row = {**r, "columns": int(A.shape[1]),
                       "sd": {"c_total": spread(bt, lambda d: d["c_total"]),
                              "eta_prime": spread(bt, lambda d: d["eta_prime"]),
                              "c_low": spread(bt, lambda d: d["c_bands"][0])}}
            else:
                row["finer"] = {"step": step, "columns": int(A.shape[1]), "c_total": r["c_total"],
                                "eta_prime": r["eta_prime"], "c_bands": r["c_bands"]}
        res["pairs"][str(rc)] = row
        print(f"pair potentials inside {rc} A absorbed ({row['columns']} columns): eta' {row['eta_prime']:.3f} +- "
              f"{row['sd']['eta_prime']:.3f}; c {row['c_total']:.3f} +- {row['sd']['c_total']:.3f} (forces alone "
              f"{row['c_forces']:.3f}); by band " + ", ".join(f"{c:.3f}" for c in row["c_bands"])
              + f"; with Gaussians every {a.fine_step} A: eta' {row['finer']['eta_prime']:.3f}, c "
              f"{row['finer']['c_total']:.3f}  [{time.time() - t0:.0f} s]", flush=True)
    vec2 = None
    if a.also:
        from sseft import structure as S
        other = W.e4_structures(a.also, pins=True, K=K, omega0=om)[:len(train)]
        ob = S.pad_batch(other, n_freq=rung.K)
        if not np.allclose(np.asarray(ob["positions"]), np.asarray(batch["positions"])):
            raise ValueError(f"{a.also} is not on {a.data}'s frames")
        vec2 = {**vec, "t": to_vec(np.asarray(ob["energy"]), np.asarray(ob["forces"]))}
    res["three_body"] = {}
    for rc in a.three_body:
        # the pair model with the local three-body basis added: a many-body short-range model, still linear
        t0 = time.time()
        Ek, Fk = pair_columns(batch, rc)
        E3, F3 = three_body_columns(batch, rc, step=a.three_step)
        A2 = np.stack([to_vec(Ek[:, j], Fk[:, j]) for j in range(Ek.shape[1])], axis=1)
        A3 = np.stack([to_vec(E3[:, j], F3[:, j]) for j in range(E3.shape[1])], axis=1)
        half = A3.shape[1] // 4                                  # per centre: radial products, then angular
        radial = np.concatenate([A3[:, :half], A3[:, 2 * half:3 * half]], axis=1)
        row = {}
        # the control: the same three-body columns with their frames permuted (each frame's rows given another
        # frame's), which keeps their number and statistics and breaks what they know about this frame
        F = int(frame.max()) + 1
        perm = np.roll(np.arange(F), F // 2 + 1)
        order = np.argsort(frame, kind="stable").reshape(F, -1)              # each frame's rows, in a fixed order
        A3c = np.empty_like(A3)
        A3c[order.reshape(-1)] = A3[order[perm].reshape(-1)]
        for name, cols in (("pairs", A2), ("pairs_radial", np.concatenate([A2, radial], axis=1)),
                           ("pairs_radial_angular", np.concatenate([A2, A3], axis=1)),
                           ("pairs_shuffled_three_body", np.concatenate([A2, A3c], axis=1))):
            r = analyse(vec, kind, frame, absorb=cols)
            bt = bootstrap(vec, kind, frame, a.boot3, 3, absorb=cols)
            row[name] = {"columns": int(cols.shape[1]), "chance": float(math.sqrt(1.0 - cols.shape[1] / len(kind))),
                         "eta_prime": r["eta_prime"], "c_total": r["c_total"], "c_forces": r["c_forces"],
                         "c_translation": r["c_translation"], "c_rotation": r["c_rotation"],
                         "sd": {"c_total": spread(bt, lambda d: d["c_total"]),
                                "eta_prime": spread(bt, lambda d: d["eta_prime"])}}
            line = (f"inside {rc} A, {name} ({cols.shape[1]} columns): eta' {r['eta_prime']:.3f} +- "
                    f"{row[name]['sd']['eta_prime']:.3f}; c {r['c_total']:.3f} +- {row[name]['sd']['c_total']:.3f}")
            if vec2 is not None:
                r2 = analyse(vec2, kind, frame, absorb=cols)
                row[name]["also_c_total"] = r2["c_total"]
                line += f"; the second truth: c {r2['c_total']:.3f}"
            print(line + f"  [{time.time() - t0:.0f} s]", flush=True)
        res["three_body"][str(rc)] = row
    if a.also:
        # a second truth on the same frames (the whole of MB-pol): E_0 is then no better than the pair model itself
        res["also"] = {"data": a.also, "none": analyse(vec2, kind, frame), "pairs": {}}
        print(f"the truth of {a.also}: one scale for the whole band, nothing absorbed: c "
              f"{res['also']['none']['c_total']:.3f} (forces alone {res['also']['none']['c_forces']:.3f})")
        for rc in a.rcuts:
            Ek, Fk = pair_columns(batch, rc)
            A = np.stack([to_vec(Ek[:, j], Fk[:, j]) for j in range(Ek.shape[1])], axis=1)
            r = analyse(vec2, kind, frame, absorb=A)
            bt = bootstrap(vec2, kind, frame, max(a.boot // 4, 20), 2, absorb=A)
            res["also"]["pairs"][str(rc)] = {**r, "sd": {"c_total": spread(bt, lambda d: d["c_total"])}}
            print(f"  pair potentials inside {rc} A absorbed: c {r['c_total']:.3f} +- "
                  f"{res['also']['pairs'][str(rc)]['sd']['c_total']:.3f} (forces alone {r['c_forces']:.3f}; net forces "
                  f"{r['c_translation']:.3f}, torques {r['c_rotation']:.3f})", flush=True)
    res["seconds"] = time.time() - t_all
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"written {a.out} [{time.time() - t_all:.0f} s]")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("frames")
    f.add_argument("--seed", type=int, default=903)
    f.add_argument("--frames", type=int, default=48)
    f.add_argument("--every_ps", type=float, default=2.0)
    f.add_argument("--equil_ps", type=float, default=20.0)
    f.add_argument("--out", required=True)
    lb = sub.add_parser("label")
    lb.add_argument("--mbx", required=True)
    lb.add_argument("--frames", required=True)
    lb.add_argument("--out", required=True)
    lb.add_argument("--full_out", default=None, help="also the whole of MB-pol on the same frames (E4's settings)")
    r = sub.add_parser("run")
    r.add_argument("--data", required=True)
    r.add_argument("--config", default=os.path.join(REPO, "configs", "e4_job14_r45.yaml"))
    r.add_argument("--rcuts", type=float, nargs="*", default=list(RCUTS))
    r.add_argument("--fine_step", type=float, default=0.15)
    r.add_argument("--chunk", type=int, default=4)
    r.add_argument("--boot", type=int, default=200)
    r.add_argument("--max_frames", type=int, default=None)
    r.add_argument("--also", default=None, help="a second truth on the same frames (label --full_out)")
    r.add_argument("--three_body", type=float, nargs="*", default=[], help="ranges for the pair + three-body model")
    r.add_argument("--three_step", type=float, default=0.5)
    r.add_argument("--boot3", type=int, default=20)
    r.add_argument("--out", required=True)
    a = ap.parse_args()
    {"frames": frames, "label": label, "run": run}[a.cmd](a)


if __name__ == "__main__":
    main()
