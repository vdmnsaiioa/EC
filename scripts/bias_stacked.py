"""
bias_stacked.py -- the bias theory's linear computation on a trained E4 student (notes/bias-stacked-registration.md).

    python scripts/bias_stacked.py run --config configs/e4_job11.yaml --rung M_1q100 \
        --params results/e4_job11/M_1q100_seed0.params.pkl --split_angstrom 4.8 --out results/bias_stacked/r12_q100_s0.json

A student of jobs 7-14: E_0 (a short-range network, parameters theta) around O/H charges pinned at c times MB-pol's
dipole (Rung.q_scale = c), trained on MB-pol's 64-molecule cells, energies and each molecule's net force and torque
(force_mode rigid). Its training objective is a sum of squares, L = |r(theta, c)|^2; this script builds r exactly
(rigid_components; |r|^2 is checked against e4_water.final_loss) and, at the trained theta:

  b       = dr/dc at fixed theta (central differences in q_scale: the band is quadratic in c, so they are exact);
  walls   = d2L/dc2 at fixed theta (central differences of L);
  J       = dr/dtheta, applied by JAX's JVP and VJP, never formed;
  R(lam)  = min_x |b - J x|^2 + lam |x|^2 = lam b^T (J J^T + lam)^-1 b: the part of b the network cannot absorb, from a
            Golub-Kahan bidiagonalisation started at b with full reorthogonalisation (every lambda from one run; R_k is
            an upper bound that decreases with the iterations k, logged for convergence);
  eta     = sqrt(R / |b|^2);   kappa = 2 R, the profiled (Gauss-Newton) curvature of L in c;
  c_pred  = c - e^T r / R, with e = lam (J J^T + lam)^-1 b: one Newton step on the linearised profile;
  slope   = 2 b^T r (the envelope theorem's profile slope, exact if theta is optimal) and 2 e^T r.

--split_angstrom L_s splits the band's kernel erf(r/l1)/r into a far part erf(r/L_s)/r (the same band at the edge L_s)
and the rest, b = b_near + b_far, and runs a second bidiagonalisation from b_far. The 2 x 2 profile in (c_near, c_far)
then gives each part's preferred scale alone, and the joint one.

In the s-units of jobs 13-14 (the charges at s c): profile curvature c^2 kappa, walls c^2 walls (job 13: 1.087e6 c^4).

Two kinds of student (charge_mode): "atom", jobs 7-14's O/H charges scaled by Rung.q_scale; and "site", MB-pol's site
model pinned -- E4's own model D' (addendum 1):
    python scripts/bias_stacked.py run --config configs/e4_job11d.yaml --rung M_16C2pm_us_d20 --dagger M_16pm_us_d20 \
        --params results/e4_job11/M_16C2pm_us_d20_seed0.params.pkl --out results/bias_stacked/dprime_r12_s0.json
There every site charge is scaled through the batch (c0 = 1), the held read-out is left out of theta, and J is taken on
the dagger (the model less its read-out), which is exact because D''s response is a constant of every trained parameter;
the full model's JVP is checked against the dagger's along one direction.
"""
import argparse
import json
import math
import os
import pickle
import sys
import time
from dataclasses import replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
import jax                                      # noqa: E402
import jax.numpy as jnp                         # noqa: E402
from jax.flatten_util import ravel_pytree       # noqa: E402
import e4_water as E                            # noqa: E402
from sseft import model as M, train as T, water as W, structure as S    # noqa: E402
from sseft.units import ang_to_bohr             # noqa: E402

H_C = 1e-3                                      # the step in c for b and the walls


# ---- the residual vector ----

def rigid_components(err, positions, mask, frag_mask, cell):
    """sseft.train.rigid_force_sums as a vector: per fragment (F, 6) = (net force / sqrt(n_f), the torque in the inertia
    tensor's principal axes / sqrt(lambda)), zero where a principal moment is off; |.|^2 summed is rigid_force_sums."""
    fm = (frag_mask & mask[None, :]).astype(err.dtype)
    n_f = jnp.sum(fm, axis=1)
    first = jnp.argmax(fm, axis=1)
    af = jnp.argmax(fm, axis=0)
    d = positions - positions[first[af]]
    d = d - jnp.round(d @ jnp.linalg.inv(cell)) @ cell
    d = d - ((fm @ d) / jnp.maximum(n_f, 1.0)[:, None])[af]
    d = jax.lax.stop_gradient(d * mask[:, None])
    e = err * mask[:, None]
    net = fm @ e
    tau = fm @ jnp.cross(d, e)
    inertia = jnp.einsum("fi,ijk->fjk", fm, jnp.sum(d * d, axis=1)[:, None, None] * jnp.eye(3, dtype=d.dtype)
                         - d[:, :, None] * d[:, None, :])
    lam, vec = jnp.linalg.eigh(inertia)
    on = lam > 1e-8 * jnp.maximum(jnp.max(lam, axis=1, keepdims=True), 1e-300)
    proj = jnp.einsum("fjk,fj->fk", vec, tau)
    rot = jnp.where(on, proj / jnp.sqrt(jnp.where(on, lam, 1.0)), 0.0)
    trans = net / jnp.sqrt(jnp.maximum(n_f, 1.0))[:, None]
    has = (n_f > 0)[:, None]
    return jnp.where(has, jnp.concatenate([trans, rot], axis=1), 0.0)


def stacked_data(data, chunk):
    n = int(data["mask"].shape[0])
    n_chunks = -(-n // chunk)
    pad = n_chunks * chunk - n

    def padded(v):
        if pad == 0:
            return v
        tail = jnp.zeros((pad,) + v.shape[1:], dtype=v.dtype)
        return jnp.concatenate([v, tail], axis=0)
    st = {k: padded(v).reshape((n_chunks, chunk) + v.shape[1:]) for k, v in data.items()}
    if pad > 0:
        st["cell"] = st["cell"].at[-1, chunk - pad:].set(data["cell"][0])
    return st, n_chunks


def make_residual(rung, scale, w_e, w_f, ce, cf, data, chunk):
    """r(params) over every training frame, chunk by chunk (rematerialised), in the order: per chunk, the chunk's
    energies then its fragments' six rigid components."""
    st, _ = stacked_data(data, chunk)
    ae, af = math.sqrt(w_e / max(ce, 1.0)), math.sqrt(w_f / max(cf, 1.0))

    def res_chunk(params, b):
        En, Fo = M.energy_forces(params, rung, b)
        n = jnp.maximum(jnp.sum(b["mask"], axis=1), 1.0)
        wgt = b.get("weight", jnp.ones_like(b["energy"]))
        e_err = (En - b["energy"]) / n / scale
        we = b["has_energy"] * wgt * b.get("energy_weight", 1.0)
        re = ae * jnp.sqrt(we) * e_err
        comp = jax.vmap(rigid_components)((Fo - b["forces"]) / scale, b["positions"], b["mask"], b["frag_mask"],
                                          b["cell"])
        wf = b["has_forces"] * wgt
        rf = af * jnp.sqrt(wf)[:, None, None] * comp
        return jnp.concatenate([re, rf.reshape(-1)])

    ck = jax.checkpoint(res_chunk)

    def r(params):
        return jax.lax.map(lambda c: ck(params, c), st).reshape(-1)
    return r


def residual_parts(data, chunk):
    """index masks of r's entries: energy, translation, rotation."""
    st, n_chunks = stacked_data(data, chunk)
    nf = int(st["frag_mask"].shape[2])
    per = chunk + chunk * nf * 6
    kind = np.zeros(per, int)
    k = np.zeros((chunk, nf, 6), int)
    k[..., :3], k[..., 3:] = 1, 2
    kind[chunk:] = k.reshape(-1)
    kind = np.tile(kind, n_chunks)
    return {"energy": kind == 0, "translation": kind == 1, "rotation": kind == 2}


# ---- the run ----

HELD = ("readout",)                             # parameters held through training (the read-out, matched before it)


def charge_mode(rung):
    """"atom": O/H charges pinned and scaled by Rung.q_scale, E_0 blind to the band (jobs 7-14's students, M_1q...);
    "site": MB-pol's site model pinned (O, H, H and the M-site; Rung.msites), scaled here through the batch's pinned
    charges -- E4's own model D' (M_16C2pm_us_d20) and its dagger. The scale then moves every term that reads the pinned
    charges: the band, the response (the read-out reads their field), and E_0's field term."""
    if rung.charges and rung.pin_q and rung.msites:
        return "site"
    if rung.charges and rung.pin_q and rung.band_fields < 0 and not rung.e0_field:
        return "atom"
    raise ValueError(f"{rung.name}: bias_stacked needs pinned charges: O/H atoms (M_1q...) or MB-pol's site model (D')")


def load(config, rung_name, params_path, train_path=None, dagger_name=None):
    cfg = E.load_config(config)
    dcfg, tr = cfg["data"], cfg["training"]
    L0 = int(dcfg["train_size"])
    K, om = int(cfg["model"]["K"]), float(cfg["model"]["omega0"])
    path = train_path or os.path.join(dcfg["dir"], f"train_n{L0}.npz")
    train = W.e4_structures(path, pins=True, K=K, omega0=om)
    scale = T.energy_scale(train)
    rung, _ = E.rungs_for(rung_name, cfg, train[0].cell)
    rung = E.warm_started(rung_name, rung, train)
    ls = tr["loss"]
    if ls["forces"] != "rigid":
        raise ValueError("bias_stacked builds the rigid force term only")
    mode = charge_mode(rung)
    dagger = None
    if rung.band_fields >= 0:
        # a response: J is taken on the dagger (the same less its read-out), exact when the response is a constant of
        # every trained parameter (model.response_constant: D'); checked on one direction in run()
        if not M.response_constant(rung):
            raise ValueError(f"{rung_name}'s response depends on trained parameters: J cannot be taken on a dagger")
        if not dagger_name:
            raise ValueError(f"{rung_name} has a response: name its dagger (--dagger, e.g. M_16pm_us_d20)")
        dagger, _ = E.rungs_for(dagger_name, cfg, train[0].cell)
        if not M.is_response_free(rung, dagger):
            raise ValueError(f"{dagger_name} is not {rung_name} less its response")
    chunk = E.divisor_at_most(len(train), int(tr["lbfgs"]["chunk_size"]))
    if params_path:
        with open(params_path, "rb") as fh:
            params = pickle.load(fh)
    else:
        params = M.init_params(jax.random.PRNGKey(0), rung, energy_scale=scale)
    params = jax.tree_util.tree_map(jnp.asarray, params)
    return dict(cfg=cfg, train=train, train_path=path, scale=scale, rung=rung, mode=mode, dagger=dagger,
                w_e=float(ls["energy_weight"]),
                w_f=float(ls["force_weight"]), chunk=chunk, params=params, data=S.pad_batch(train, n_freq=rung.K))


def with_scale(rung, c):
    return replace(rung, q_scale=float(c))


def scaled(rung, data, mode, c):
    """(rung, data) with the pinned charges at c times the reference: q_scale for "atom" (c absolute, as jobs 7-14's
    scan), the batch's site charges for "site" (c relative to MB-pol's, so c0 = 1)."""
    if mode == "atom":
        return with_scale(rung, c), data
    return rung, {**data, "pin_q_site": c * data["pin_q_site"], "vs_q": c * data["vs_q"]}


def with_edge(rung, cell_bohr, edge_angstrom):
    return E.in_cell(replace(rung, l1=ang_to_bohr(float(edge_angstrom))), cell_bohr)


def gkl(jv, jtv, b, kmax, lam_grid, log_every=25, tol=1e-4, say=print):  # noqa: C901
    """Golub-Kahan bidiagonalisation of J started at b, full reorthogonalisation; returns U (k+1 rows), the bidiagonal
    B ((k+1) x k) and beta1, and the convergence log of R_k(lambda) on lam_grid."""
    beta1 = float(np.linalg.norm(b))
    U = np.zeros((kmax + 1, b.size))
    U[0] = b / beta1
    w = jtv(U[0])
    V = np.zeros((kmax + 1, w.size))
    alphas = [float(np.linalg.norm(w))]
    V[0] = w / alphas[0]
    betas = []
    log = []

    def reorth(x, basis, n):
        for _ in range(2):
            x = x - basis[:n].T @ (basis[:n] @ x)
        return x

    t0 = time.time()
    for i in range(kmax):
        j = len(alphas)                                        # V[:j] and U[:j] are filled
        p = reorth(jv(V[j - 1]) - alphas[-1] * U[j - 1], U, j)
        beta = float(np.linalg.norm(p))
        amax = max(alphas)                                     # breakdown is judged against J's scale
        if beta < 1e-10 * amax:                                # b's part outside J's range is exhausted
            betas.append(0.0)
            break
        betas.append(beta)
        U[j] = p / beta
        w = reorth(jtv(U[j]) - beta * V[j - 1], V, j)
        alpha = float(np.linalg.norm(w))
        stop = alpha < 1e-10 * amax or i == kmax - 1           # the Krylov space of J^T J is exhausted
        if (i + 1) % log_every == 0 or stop:
            Rk = ridge_curve(bidiag(alphas, betas), beta1, lam_grid)[0]
            log.append({"k": len(alphas), "R": Rk.tolist(), "seconds": time.time() - t0})
            say(f"    k {len(alphas)}: R/|b|^2 at lam 0 {Rk[0] / beta1 ** 2:.4e}, at lam_mid "
                f"{Rk[len(Rk) // 2] / beta1 ** 2:.4e}  [{time.time() - t0:.0f} s]", flush=True)
            if len(log) >= 3:
                prev = np.array(log[-3]["R"])
                if np.all(np.abs(prev - Rk) <= tol * np.maximum(Rk, 1e-300)):
                    break
        if stop:
            break
        alphas.append(alpha)
        V[j] = w / alpha
    k = min(len(alphas), len(betas))
    return U[:k + 1].copy(), bidiag(alphas[:k], betas[:k]), beta1, log


def bidiag(alphas, betas):
    k = min(len(alphas), len(betas))
    B = np.zeros((k + 1, k))
    for j in range(k):
        B[j, j] = alphas[j]
        B[j + 1, j] = betas[j]
    return B


def ridge_curve(B, beta1, lam_grid):
    """R(lam) = min_y |beta1 e1 - B y|^2 + lam |y|^2 for every lam, and the coefficients of e_lam = beta1 e1 - B y_lam
    (= lam (J J^T + lam)^-1 b in the Krylov subspace) in the basis U, (n_lam, k + 1)."""
    Q, sig, _ = np.linalg.svd(B, full_matrices=True)
    c = beta1 * Q[0, :]
    k = len(sig)
    R, coefs = [], []
    for lam in lam_grid:
        f = np.ones(k + 1)
        f[:k] = lam / (sig ** 2 + lam) if lam > 0 else (sig ** 2 < 1e-30 * max(sig.max() ** 2, 1e-300)).astype(float)
        R.append(float(np.sum(f * c * c)))                    # |beta1 e1 - B y|^2 + lam |y|^2 at the ridge's y
        coefs.append(Q @ (f * c))                             # beta1 e1 - B y in the basis U
    return np.array(R), np.array(coefs), sig


def primary_index(log, back=4, rel=0.01):
    """the registered choice of lambda: the smallest on the grid whose R_k moved by less than rel over the last back log
    points (back * log_every iterations); None if none did (then no primary reading exists)."""
    if len(log) <= back:
        return None
    now, before = np.array(log[-1]["R"]), np.array(log[-1 - back]["R"])
    ok = np.abs(before - now) <= rel * np.maximum(now, 1e-300)
    idx = np.flatnonzero(ok)
    return int(idx[0]) if idx.size else None


def analyse(U, B, beta1, lam_grid, vectors):
    """for each lam: R, and e_lam's dot products with the named vectors (each (N,))."""
    R, coefs, sig = ridge_curve(B, beta1, lam_grid)
    dots = {name: coefs @ (U @ x) for name, x in vectors.items()}
    return R, dots, sig


def run(a):
    t_all = time.time()
    L = load(a.config, a.rung, a.params, a.train, a.dagger)
    rung, data, chunk, mode, dagger = L["rung"], L["data"], L["chunk"], L["mode"], L["dagger"]
    if a.split_angstrom and mode != "atom":
        raise ValueError("the band's near/far split is defined for the O/H students (mode atom) only")
    params = L["params"]
    c0 = float(rung.q_scale) if mode == "atom" else 1.0
    sums = T.make_chunked_sums(rung, L["scale"], data, L["w_f"], chunk, "rigid")
    se, ce, sf, cf = (float(x) for x in sums(params))
    loss_ref = L["w_e"] * se / max(ce, 1.0) + L["w_f"] * sf / max(cf, 1.0)
    fl = E.final_loss(params, rung, L["train"], L["scale"], L["w_e"], L["w_f"], chunk, "rigid")
    mk = lambda rg, dat=data: jax.jit(make_residual(rg, L["scale"], L["w_e"], L["w_f"], ce, cf, dat, chunk))  # noqa
    at = lambda c: mk(*scaled(rung, data, mode, c))                                                          # noqa
    r_fn = mk(rung)
    r = np.asarray(r_fn(params))
    loss = float(r @ r)
    print(f"{a.rung} ({mode} charges) at c = {c0}: {len(L['train'])} frames, |r|^2 = {loss:.10e}; the training "
          f"objective {loss_ref:.10e}; e4_water.final_loss {fl['total']:.10e}", flush=True)
    if abs(loss / loss_ref - 1) > 1e-8:
        raise RuntimeError("the residual vector does not reproduce the training objective")

    rp, rm = np.asarray(at(c0 + H_C)(params)), np.asarray(at(c0 - H_C)(params))
    b = (rp - rm) / (2 * H_C)
    walls = float((rp @ rp - 2 * loss + rm @ rm) / H_C ** 2)
    quad_err = float(np.abs(rp + rm - 2 * r - (H_C ** 2) * 2 * (b / (2 * c0))).max() / max(np.abs(b).max(), 1e-300))
    print(f"  |b|^2 {b @ b:.6e}; walls d2L/dc2 {walls:.6e} (2|b|^2 {2 * b @ b:.6e}); in s-units {c0 ** 2 * walls:.6e} "
          f"(job 13's O/H students: 1.087e6 c^4 = {1.087e6 * c0 ** 4:.6e}); quadratic-in-c check {quad_err:.1e} "
          f"(exact for mode atom; for site, the response and E_0's field term are not quadratic in c)", flush=True)

    # J on the trained parameters only: the held read-out out of theta; on the dagger when there is a response
    held = {k: v for k, v in params.items() if k in HELD}
    theta = {k: v for k, v in params.items() if k not in HELD}
    flat, unravel = ravel_pytree(theta)
    j_fn = mk(dagger) if dagger is not None else r_fn
    f_flat = (lambda th: j_fn(unravel(th))) if dagger is not None else (lambda th: j_fn({**unravel(th), **held}))
    jv_j = jax.jit(lambda t: jax.jvp(f_flat, (flat,), (t,))[1])
    jtv_j = jax.jit(lambda u: jax.vjp(f_flat, flat)[1](u)[0])
    jv = lambda x: np.array(jv_j(jnp.asarray(x)))                               # noqa: E731
    jtv = lambda y: np.array(jtv_j(jnp.asarray(y)))                             # noqa: E731
    rng = np.random.default_rng(0)
    xt, yt = rng.normal(size=flat.size), rng.normal(size=r.size)
    dagger_check = None
    if dagger is not None:
        # the response is a constant of theta: the full rung's JVP along one direction must be the dagger's
        full_flat = lambda th: r_fn({**unravel(th), **held})                    # noqa: E731
        jf = np.asarray(jax.jit(lambda t: jax.jvp(full_flat, (flat,), (t,))[1])(jnp.asarray(xt)))
        jd = jv(xt)
        dagger_check = float(np.linalg.norm(jf - jd) / np.linalg.norm(jf))
        print(f"  J on the dagger {dagger.name}: the full rung's JVP agrees to {dagger_check:.1e}; held: "
              f"{sorted(held)}", flush=True)
        if dagger_check > 1e-6:
            raise RuntimeError("the response is not a constant of the trained parameters: J cannot be the dagger's")
    dot1, dot2 = float(jv(xt) @ yt), float(xt @ jtv(yt))
    grad_theta = jtv(r)
    print(f"  {flat.size} trained parameters, {r.size} residuals; dot-product test {abs(dot1 - dot2) / abs(dot1):.1e}; "
          f"|J^T r| {np.linalg.norm(grad_theta):.3e} against |J^T b| {np.linalg.norm(jtv(b)):.3e} (optimality)",
          flush=True)

    smax2 = None
    lam_rel = np.concatenate([[0.0], np.logspace(-14, -2, 25)])
    # lambda relative to the largest singular value squared of J, from a short power iteration
    x = rng.normal(size=flat.size)
    for _ in range(20):
        x = jtv(jv(x)); x /= np.linalg.norm(x)
    smax2 = float(np.linalg.norm(jv(x)) ** 2)
    lam_grid = lam_rel * smax2
    print(f"  sigma_max(J)^2 {smax2:.4e}; lambda / sigma_max^2 from 1e-14 to 1e-2, and 0", flush=True)

    parts = residual_parts(data, chunk)
    t0 = time.time()
    U, B, beta1, log = gkl(jv, jtv, b, a.kmax, lam_grid, log_every=a.log_every, tol=a.tol)
    R, dots, sig = analyse(U, B, beta1, lam_grid, {"r": r, "b": b})
    out = {"rung": a.rung, "mode": mode, "dagger": a.dagger, "dagger_check": dagger_check, "held": sorted(held),
           "c": c0, "params": a.params, "config": a.config, "train": L["train_path"],
           "frames": len(L["train"]), "n_params": int(flat.size), "n_residuals": int(r.size),
           "loss": loss, "loss_check": {"objective": loss_ref, "final_loss": fl},
           "b2": float(b @ b), "walls": walls, "walls_s_units": c0 ** 2 * walls, "job13_walls_s_units": 1.087e6 * c0 ** 4,
           "slope_envelope": float(2 * b @ r),
           "slope_parts": {k: float(2 * b[m] @ r[m]) for k, m in parts.items()},
           "b2_parts": {k: float(b[m] @ b[m]) for k, m in parts.items()},
           "grad_theta_norm": float(np.linalg.norm(grad_theta)), "dot_test": abs(dot1 - dot2) / abs(dot1),
           "sigma_max2": smax2, "lam_rel": lam_rel.tolist(), "k": int(B.shape[1]), "gkl_log": log,
           "gkl_seconds": time.time() - t0, "singular_values_B": sig.tolist()}
    rows = []
    for i, lr in enumerate(lam_rel):
        eta = math.sqrt(R[i] / beta1 ** 2)
        er = float(dots["r"][i])
        rows.append({"lam_rel": float(lr), "R": float(R[i]), "eta": eta, "kappa": 2 * float(R[i]),
                     "kappa_s_units": 2 * c0 ** 2 * float(R[i]), "slope_projected": 2 * er,
                     "c_pred": c0 - er / float(R[i]), "c_pred_envelope": c0 - float(b @ r) / float(R[i])})
    out["ridge"] = rows
    out["primary"] = primary_index(log, back=a.converged_back)
    pi = out["primary"]
    if pi is not None:
        print(f"  primary lambda (the smallest converged over the last {a.converged_back} log points): "
              f"lam/smax^2 {lam_rel[pi]:.0e}; eta {rows[pi]['eta']:.4f}, profile curvature (s-units) "
              f"{rows[pi]['kappa_s_units']:.4e}, c_pred {rows[pi]['c_pred']:.4f}", flush=True)

    if a.split_angstrom:
        cell = L["train"][0].cell
        far = with_edge(rung, cell, a.split_angstrom)
        fp, fm = np.asarray(mk(with_scale(far, c0 + H_C))(params)), np.asarray(mk(with_scale(far, c0 - H_C))(params))
        b_far = (fp - fm) / (2 * H_C)
        b_near = b - b_far
        print(f"  split at {a.split_angstrom} A: |b_far|^2 / |b|^2 {b_far @ b_far / (b @ b):.4f}, |b_near|^2 / |b|^2 "
              f"{b_near @ b_near / (b @ b):.4f}", flush=True)
        U2, B2, beta2, log2 = gkl(jv, jtv, b_far, a.kmax, lam_grid, log_every=a.log_every, tol=a.tol)
        R2, dots2, _ = analyse(U2, B2, beta2, lam_grid, {"r": r, "b": b, "b_far": b_far, "b_near": b_near})
        split_rows = []
        for i, lr in enumerate(lam_rel):
            # S = lam (J J^T + lam)^-1; S b from run 1 (e1), S b_far from run 2 (e2); S b_near = e1 - e2
            sb_r, sb_b = float(dots["r"][i]), float(R[i])                          # e1.r, e1.b
            sf_r, sf_b, sf_f, sf_n = (float(dots2[k][i]) for k in ("r", "b", "b_far", "b_near"))
            Rff, Rfn = sf_f, sf_n                                                   # b_far S b_far, b_near S b_far
            Rnn = sb_b - 2 * Rfn - Rff                                              # (b - b_far) S (b - b_far)
            sn_r = sb_r - sf_r                                                      # (S b_near) . r
            Rm = np.array([[Rnn, Rfn], [Rfn, Rff]])
            g = np.array([sn_r, sf_r])
            joint = -np.linalg.solve(Rm, g) if np.linalg.cond(Rm) < 1e14 else [float("nan")] * 2
            split_rows.append({
                "lam_rel": float(lr), "R_near": Rnn, "R_far": Rff, "R_cross": Rfn,
                "c_pred_near_alone": c0 - sn_r / Rnn if Rnn > 0 else float("nan"),
                "c_pred_far_alone": c0 - sf_r / Rff if Rff > 0 else float("nan"),
                "c_pred_joint_near": c0 + float(joint[0]), "c_pred_joint_far": c0 + float(joint[1]),
                "eta_far": math.sqrt(max(Rff, 0.0) / float(b_far @ b_far)),
                "eta_near": math.sqrt(max(Rnn, 0.0) / float(b_near @ b_near))})
        pi2 = primary_index(log2, back=a.converged_back)
        out["split_primary"] = None if (pi is None or pi2 is None) else max(pi, pi2)
        if out["split_primary"] is not None:
            row = split_rows[out["split_primary"]]
            print(f"  split, primary lambda: near alone {row['c_pred_near_alone']:.4f}, far alone "
                  f"{row['c_pred_far_alone']:.4f}; joint near {row['c_pred_joint_near']:.4f}, joint far "
                  f"{row['c_pred_joint_far']:.4f}", flush=True)
        out["split"] = {"edge_angstrom": a.split_angstrom, "b_far2": float(b_far @ b_far),
                        "b_near2": float(b_near @ b_near), "k": int(B2.shape[1]), "gkl_log": log2,
                        "slope_far_envelope": float(2 * b_far @ r), "slope_near_envelope": float(2 * b_near @ r),
                        "rows": split_rows}
    out["seconds"] = time.time() - t_all
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    for row in rows[::5]:
        print(f"  lam/smax^2 {row['lam_rel']:.0e}: eta {row['eta']:.4f}, profile curvature (s-units) "
              f"{row['kappa_s_units']:.4e}, c_pred {row['c_pred']:.4f} (envelope {row['c_pred_envelope']:.4f})")
    print(f"written {a.out} [{time.time() - t_all:.0f} s]")
    return out


# ---- the registered reading (notes/bias-stacked-registration.md section 3) ----

C_STAR = {"r12": 1.070, "r6": 1.054, "r45": 1.006}          # jobs 11 and 14's profile minima (registered constructions)
CURV_S = {"r12": 142.8, "r6": 173.8, "r45": 304.0}          # their c*^2 L*''
WALLS_S = 1.087e6                                           # job 13: the walls in s-units, 1.087e6 c^4
P0_TOL, P1_FACTOR, P2_BAND, P3_FAR = 0.02, 2.0, 0.05, (0.74, 0.94)


P4_BAND, P4_NEAR = 0.02, 0.05                               # addendum 1: E4's model, c_pred against 1


def verdicts_site(tag, res):
    out = {"tag": tag, "mode": "site", "c_ref": res["c"],
           "P0": {"loss_check": res["loss"] / res["loss_check"]["final_loss"]["total"],
                  "dagger_check": res.get("dagger_check")}}
    pi = res.get("primary")
    if pi is None:
        out["status"] = "not converged: rerun once with kmax doubled before reading"
        return out
    row = res["ridge"][pi]
    off = row["c_pred"] - 1.0
    out.update(primary_lam_rel=row["lam_rel"], eta=row["eta"])
    out["P4"] = {"c_pred": row["c_pred"], "c_pred_envelope": row["c_pred_envelope"], "off": off,
                 "verdict": "pass" if abs(off) <= P4_BAND else "near" if abs(off) <= P4_NEAR else "fail"}
    return out


def verdicts(tag, res):
    if res.get("mode") == "site":
        return verdicts_site(tag, res)
    reach = tag.split("_")[0]
    cs, curv = C_STAR[reach], CURV_S[reach] / C_STAR[reach] ** 2
    out = {"tag": tag, "c_ref": res["c"], "c_star": cs}
    walls_ratio = res["walls_s_units"] / (WALLS_S * res["c"] ** 4)
    out["P0"] = {"walls_ratio": walls_ratio, "loss_check": res["loss"] / res["loss_check"]["final_loss"]["total"],
                 "holds": bool(abs(walls_ratio - 1) <= P0_TOL)}
    pi = res.get("primary")
    if pi is None:
        out["status"] = "not converged: rerun once with kmax doubled before reading"
        return out
    row = res["ridge"][pi]
    ratio = row["kappa"] / curv
    out["primary_lam_rel"] = row["lam_rel"]
    out["eta"] = row["eta"]
    out["P1"] = {"kappa": row["kappa"], "measured": curv, "ratio": ratio,
                 "holds": bool(1 / P1_FACTOR <= ratio <= P1_FACTOR)}
    out["P2"] = {"c_pred": row["c_pred"], "c_pred_envelope": row["c_pred_envelope"], "off": row["c_pred"] - cs,
                 "holds": bool(abs(row["c_pred"] - cs) <= P2_BAND)}
    sp = res.get("split_primary")
    if sp is None or "split" not in res:
        out["P3"] = {"status": "no converged split reading"}
    else:
        srow = res["split"]["rows"][sp]
        far, near = srow["c_pred_joint_far"], srow["c_pred_joint_near"]
        out["P3"] = {"far": far, "near": near, "far_alone": srow["c_pred_far_alone"],
                     "near_alone": srow["c_pred_near_alone"],
                     "P3a_holds": bool(far < cs < near), "P3b_holds": bool(P3_FAR[0] <= far <= P3_FAR[1])}
    return out


def read(a):
    import glob
    rows = []
    for path in sorted(glob.glob(os.path.join(a.dir, "*_s0.json"))):
        tag = os.path.basename(path)[:-len("_s0.json")]
        with open(path) as fh:
            rows.append(verdicts(tag, json.load(fh)))
    for v in rows:
        if v.get("mode") == "site":
            if "P4" in v:
                print(f"{v['tag']:10s} (E4's model) c_pred {v['P4']['c_pred']:.4f} (envelope {v['P4']['c_pred_envelope']:.4f}),"
                      f" eta {v['eta']:.4f}: P4 {v['P4']['verdict']}")
            else:
                print(f"{v['tag']:10s} (E4's model): {v['status']}")
            continue
        line = f"{v['tag']:10s} c {v['c_ref']:.2f}: P0 walls {v['P0']['walls_ratio']:.4f} {'holds' if v['P0']['holds'] else 'FAILS'}"
        if "P1" in v:
            line += (f"; eta {v['eta']:.4f}; P1 curvature x{v['P1']['ratio']:.2f} {'holds' if v['P1']['holds'] else 'fails'}"
                     f"; P2 c_pred {v['P2']['c_pred']:.3f} (c* {v['c_star']:.3f}) {'holds' if v['P2']['holds'] else 'fails'}")
            if "far" in v["P3"]:
                line += (f"; P3 far {v['P3']['far']:.3f}, near {v['P3']['near']:.3f}: a "
                         f"{'holds' if v['P3']['P3a_holds'] else 'fails'}, b {'holds' if v['P3']['P3b_holds'] else 'fails'}")
        else:
            line += f"; {v['status']}"
        print(line)
    with open(os.path.join(a.dir, "reading.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rd = sub.add_parser("read")
    rd.add_argument("--dir", default=os.path.join(REPO, "results", "bias_stacked"))
    p = sub.add_parser("run")
    p.add_argument("--config", required=True)
    p.add_argument("--rung", required=True)
    p.add_argument("--params", default=None, help="the trained run's .params.pkl (none: the initialisation, a test)")
    p.add_argument("--train", default=None, help="another training file than the config's (a test)")
    p.add_argument("--dagger", default=None, help="a rung with a response: its dagger, on which J is taken")
    p.add_argument("--kmax", type=int, default=400)
    p.add_argument("--tol", type=float, default=1e-4)
    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--split_angstrom", type=float, default=None)
    p.add_argument("--converged_back", type=int, default=4, help="log points back for the primary lambda's test")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "read":
        read(a)
    else:
        run(a)


if __name__ == "__main__":
    main()
