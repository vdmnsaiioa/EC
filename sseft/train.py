"""
Training: energies and forces, targets scaled (never shifted), Adam with a cosine schedule and an optional
L-BFGS polish, float64, independent seeds for ensembles.
"""
import time
import numpy as np
import jax
import jax.numpy as jnp
import optax
from .structure import pad_batch
from . import model as M


def energy_scale(structures):
    """std of the per-atom reference energies; the targets are divided by it, never shifted."""
    e = np.array([s.energy / s.n_atoms for s in structures if s.energy is not None])
    return float(np.std(e) + 1e-30) if len(e) > 1 else float(abs(e[0]) + 1e-30)


FORCE_MODES = ("atomic", "rigid")


def rigid_force_sums(err, positions, mask, frag_mask, cell):
    """the squared norm of a force residual's projection onto every fragment's rigid-body motions, and the number of
    rigid-body degrees of freedom, for one structure.  Per fragment f with n_f atoms: |sum_i e_i|^2 / n_f (translation)
    + tau^T I^+ tau (rotation about the fragment's centroid: tau = sum_i d_i x e_i, I = sum_i |d_i|^2 1 - d_i d_i^T the
    unweighted inertia tensor, I^+ its pseudo-inverse); the degrees of freedom 3 + rank I.  This is the Euclidean
    projection on the fragment's atoms, so a residual with no net force and no net torque on any fragment is invisible:
    on rigid molecules, the flux of a truth's geometry-dependent charges, sum_a phi(s_a) dq_a/dr_i, which pinned rigid
    charges cannot represent and whose long-range part no local model can (notes/e4-x3-preregistration.md section 2).
    Each fragment is made whole by the minimum image from its first atom (an open structure's 1e6 cell: a no-op)."""
    fm = (frag_mask & mask[None, :]).astype(err.dtype)                      # (F, N)
    n_f = jnp.sum(fm, axis=1)
    first = jnp.argmax(fm, axis=1)                                          # every fragment's first atom
    af = jnp.argmax(fm, axis=0)                                             # every atom's fragment
    d = positions - positions[first[af]]
    d = d - jnp.round(d @ jnp.linalg.inv(cell)) @ cell
    d = d - ((fm @ d) / jnp.maximum(n_f, 1.0)[:, None])[af]
    d = jax.lax.stop_gradient(d * mask[:, None])
    e = err * mask[:, None]
    net = fm @ e                                                            # (F, 3)
    tau = fm @ jnp.cross(d, e)                                              # (F, 3)
    inertia = jnp.einsum("fi,ijk->fjk", fm, jnp.sum(d * d, axis=1)[:, None, None] * jnp.eye(3, dtype=d.dtype)
                         - d[:, :, None] * d[:, None, :])
    lam, vec = jnp.linalg.eigh(inertia)                                     # (F, 3), (F, 3, 3)
    on = lam > 1e-8 * jnp.maximum(jnp.max(lam, axis=1, keepdims=True), 1e-300)
    proj = jnp.einsum("fjk,fj->fk", vec, tau)                               # tau in the principal axes
    rot = jnp.sum(jnp.where(on, proj ** 2 / jnp.where(on, lam, 1.0), 0.0), axis=1)
    trans = jnp.sum(net ** 2, axis=1) / jnp.maximum(n_f, 1.0)
    has = n_f > 0
    return jnp.sum(jnp.where(has, trans + rot, 0.0)), jnp.sum(jnp.where(has, 3.0 + jnp.sum(on, axis=1), 0.0))


def make_loss_sums(rung, scale, w_force=10.0, force_mode="atomic", surfaces=None):
    """per-batch sums and counts of the squared scaled residuals: (sum_e, cnt_e, sum_f, cnt_f).  force_mode "atomic":
    every atomic force component; "rigid": the residual's projection on every fragment's rigid-body motions, counted
    per rigid-body degree of freedom (rigid_force_sums).  surfaces (Phase B, 18 Dec): a sseft.monomer.MonomerSurfaces,
    and the energies and forces are flexible water's interaction (sseft.flexible: every water's charges the surfaces'
    at its geometry, the charge flux in the forces); the batch must carry pin_flexible_site_model's frame."""
    if force_mode not in FORCE_MODES:
        raise ValueError(f"force_mode must be one of {FORCE_MODES}")
    if surfaces is None:
        ef = lambda params, batch: M.energy_forces(params, rung, batch)                       # noqa: E731
        e_only = lambda params, bb: M.energy_single(params, rung, bb)[0]                     # noqa: E731
    else:
        from . import flexible as FX
        ef = lambda params, batch: FX.energy_forces(params, rung, batch, surfaces)          # noqa: E731
        e_only = lambda params, bb: FX.interaction_energy(params, rung, bb, surfaces)[0]    # noqa: E731

    def sums(params, batch):
        n = jnp.maximum(jnp.sum(batch["mask"], axis=1), 1.0)
        wgt = batch.get("weight", jnp.ones_like(batch["energy"]))          # per-structure weights (default 1)
        if w_force > 0 and force_mode == "rigid":
            E, F = ef(params, batch)
            s_b, c_b = jax.vmap(rigid_force_sums)((F - batch["forces"]) / scale, batch["positions"], batch["mask"],
                                                  batch["frag_mask"], batch["cell"])
            wf = batch["has_forces"] * wgt
            sf, cf = jnp.sum(s_b * wf), jnp.sum(c_b * wf)
        elif w_force > 0:
            E, F = ef(params, batch)
            f_err = (F - batch["forces"]) / scale
            fm = batch["mask"][:, :, None] * (batch["has_forces"] * wgt)[:, None, None]
            sf, cf = jnp.sum(f_err ** 2 * fm), jnp.sum(fm)
        else:
            E = jax.vmap(lambda bb: e_only(params, bb))(batch)
            sf, cf = jnp.zeros(()), jnp.zeros(())
        e_err = (E - batch["energy"]) / n / scale
        we = batch["has_energy"] * wgt * batch.get("energy_weight", 1.0)   # the energy term: a weighted mean over structures
        return jnp.sum(e_err ** 2 * we), jnp.sum(we), sf, cf
    return sums


def make_loss(rung, scale, w_energy=1.0, w_force=10.0, force_mode="atomic"):
    sums = make_loss_sums(rung, scale, w_force, force_mode)
    def loss_fn(params, batch):
        se, ce, sf, cf = sums(params, batch)
        le = se / jnp.maximum(ce, 1.0); lf = sf / jnp.maximum(cf, 1.0)
        return w_energy * le + w_force * lf, (le, lf)
    return loss_fn


def make_chunked_loss(rung, scale, data, w_energy=1.0, w_force=10.0, chunk=48, force_mode="atomic"):
    """the full-data loss evaluated chunk by chunk (exact: sums and counts are combined after the chunks) with
    a scan over rematerialised chunks, so that the full-batch gradient of L-BFGS holds the forward graph of one
    chunk only.  The data are padded to a multiple of the chunk size with inert structures (no energy, no
    forces, no atoms), which contribute nothing to the sums."""
    sums_fn = make_chunked_sums(rung, scale, data, w_force, chunk, force_mode)

    def loss_fn(params):
        se, ce, sf, cf = sums_fn(params)
        le = se / jnp.maximum(ce, 1.0); lf = sf / jnp.maximum(cf, 1.0)
        return w_energy * le + w_force * lf
    return loss_fn


def make_chunked_sums(rung, scale, data, w_force=10.0, chunk=48, force_mode="atomic", surfaces=None):
    """v0.0.54: make_chunked_loss's sums and counts, (se, ce, sf, cf) (4,), before they are combined: so that the sums of
    several data sets, each with its own rung (fit_mixed: open clusters and periodic cells), make one loss."""
    sums = make_loss_sums(rung, scale, w_force, force_mode, surfaces)
    n = int(data["mask"].shape[0])
    n_chunks = -(-n // chunk)
    pad = n_chunks * chunk - n
    def padded(v):
        if pad == 0: return v
        tail = jnp.zeros((pad,) + v.shape[1:], dtype=v.dtype)
        if v.dtype == jnp.bool_: tail = jnp.zeros((pad,) + v.shape[1:], dtype=bool)
        return jnp.concatenate([v, tail], axis=0)
    stacked = {k: padded(v).reshape((n_chunks, chunk) + v.shape[1:]) for k, v in data.items()}
    # padded structures: cell must stay invertible, and positions / numbers are zero -> masked everywhere.  v0.0.54: the
    # first structure's cell, not a 1e6 box -- open data's cell is that box already, and a periodic rung's reciprocal
    # grid (sized for its cells) on a 1e6 box would be NaN, which the padded rows' zero weights cannot mask
    if pad > 0:
        stacked["cell"] = stacked["cell"].at[-1, chunk - pad:].set(data["cell"][0])
    chunk_sums = jax.checkpoint(lambda params, c: jnp.stack(sums(params, c)))
    def sums_fn(params):
        out = jax.lax.map(lambda c: chunk_sums(params, c), stacked)          # (n_chunks, 4)
        return jnp.sum(out, axis=0)
    return sums_fn


def _integer_option(name, value, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _finite_option(name, value, minimum=0.0, *, positive=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number")
    if not np.isfinite(value) or value < minimum or (positive and value == minimum):
        sign = ">" if positive else ">="
        raise ValueError(f"{name} must be finite and {sign} {minimum}")


def fit(rung, structures, seed=0, steps=2000, lr=3e-3, w_energy=1.0, w_force=10.0, batch_size=None,
        lbfgs_steps=0, verbose=False, scale=None, lbfgs_chunk=48, readout_adam=False,
        lr_final_ratio=0.01, adam_b1=0.9, adam_b2=0.999, adam_eps=1e-8, adam_eps_root=0.0,
        gradient_clip_norm=None, readout_linear_solve=None, readout_ridge=1e-8, lbfgs_lr=None,
        lbfgs_memory=10, lbfgs_scale_init_precond=True, lbfgs_max_linesearch_steps=20,
        lbfgs_readout_only=False, readout_orders="zero", readout_solve_iterations=1, readout_ridge_selection="fixed",
        readout_solve_weights=None, readout_solve_groups=None, lbfgs_freeze_readout=False, readout_first=False,
        readout_solve_subset=None, readout_solve_w_force=None, readout_init=None, force_mode="atomic",
        charge_lr_scale=1.0, trace_every=0, trace_fn=None, scale_gradient=False, snapshot_adam=False,
        params_init=None, lbfgs_trace_every=0, lbfgs_max_seconds=None, freeze_charge_head=False):
    """train one model; returns (params, info).  The band-field read-out (when the rung has one) is held at its
    zero initialisation during the Adam stage unless readout_adam=True, and switched on in the L-BFGS polish: a
    quadratic read-out in the band field spans four orders of magnitude in |E|^2 across a training set with near and
    far sources, so that Adam's fixed-size steps on its coefficients either do nothing in the far field (coefficients
    in physical units) or wreck the near configurations (coefficients O(1)); L-BFGS, being curvature-aware, handles
    the stiff directions (e3r-bandfield-response-preregistration.md section 8).  The polish is therefore mandatory
    when the read-out is frozen during Adam.  Set lbfgs_readout_only=True to preserve the Adam-trained model
    outside the read-out during that polish.  readout_linear_solve=None follows the frozen-read-out default;
    True or False explicitly enables or disables the solve on rungs with a read-out.  steps=0 runs only the
    subsequent stages.

    The solve (sseft.linear.solve_readout): readout_orders "zero" (the order-0 columns, as before) or "all";
    readout_solve_iterations Gauss-Newton steps (a read-out not linear in its coefficients: the self-consistent
    response); readout_ridge_selection "fixed" (readout_ridge) or "groups" (chosen from linear.RIDGE_GRID on held-out
    groups of readout_solve_groups, one per structure); readout_solve_weights: the structures' weights in the solve
    instead of their training weights (e.g. far-field probes weighted up: the response matched on the far field, the
    clusters keeping it sane in the near field); readout_solve_subset: the indices of the structures it is solved on.
    lbfgs_freeze_readout keeps the solved read-out through the polish (everything else polished).  readout_first: the
    solve before Adam, on readout_solve_subset -- a read-out that does not depend on E_0 (Rung.bf_species) matched on
    configurations E_0 does not see (far-field probes, their interaction energies), then held through Adam and the
    polish while E_0 learns the rest with the response in place.  readout_solve_w_force: the forces' weight in the solve
    (default w_force; 0: energies only -- for rigid monomers whose truth has geometry-dependent charges, the atomic forces'
    internal components carry the charge flux that pinned charges cannot represent).

    readout_init (v0.0.21, E4): the read-out's parameters matched elsewhere -- on structures of another kind, e.g. the
    open far-field probes of a model trained on periodic cells (scripts/e4_water.py) -- put in place of its
    initialisation and held through Adam and the polish (no solve here; the polish may then be skipped).
    force_mode: "atomic" (every force component) or "rigid" (each fragment's net force and torque: rigid_force_sums).

    v0.0.33 (E4 job 9), for rungs with learned charges: charge_lr_scale, the charge head's own learning rate (its layers
    and species offsets, model.charge_labels) as a multiple of lr, on the same cosine schedule; 1 is the single Adam as
    before.  The charges' diagnostics: trace_fn(params) (any host-side reading, e.g. the learned dipole) at every
    trace_every-th Adam step from the start and after the last (info["trace"]: [(step, reading), ...]);
    scale_gradient, every Adam step's pull on the charges' overall scale on its batch (model.charge_scale_slope,
    info["scale_gradient"]); snapshot_adam, the parameters at the end of Adam, before any solve or polish
    (info["params_adam"]).  None of them changes the training.

    v0.0.34 (E4 job 10): params_init, a trained model's parameters to start from instead of the seed's initialisation
    (the seed then draws only Adam's batches); lbfgs_trace_every, trace_fn read at every lbfgs_trace_every-th step of the
    L-BFGS polish with the objective there, and after the last (info["lbfgs_trace"]: [(step, reading, objective or None
    after the last), ...]).

    v0.0.35 (E4 job 11): lbfgs_max_seconds, a wall-clock budget for the L-BFGS polish -- it stops after the step that
    exceeds it, and the options record the steps it took (lbfgs_steps_done).

    v0.0.37 (E4 job 13): freeze_charge_head, for rungs with learned charges, holds the charge head's layers
    (heads.charge) through Adam and the polish and trains its species offsets (heads.q_ref) with the rest: started with
    its last layer at zero (a warm start, Rung.q_ref_start), every charge is then its species' offset alone, the same in
    every environment -- learned charges by species, with one free scale for water (the neutrality shift ties O to H)."""
    _integer_option("seed", seed)
    _integer_option("steps", steps)
    _integer_option("lbfgs_steps", lbfgs_steps)
    _integer_option("lbfgs_chunk", lbfgs_chunk, 1)
    _integer_option("lbfgs_memory", lbfgs_memory, 1)
    _integer_option("lbfgs_max_linesearch_steps", lbfgs_max_linesearch_steps, 1)
    if batch_size is not None:
        _integer_option("batch_size", batch_size, 1)
    if steps + lbfgs_steps == 0:
        raise ValueError("at least one Adam or L-BFGS optimization step is required")
    for name, value in (("lr", lr), ("adam_eps", adam_eps), ("adam_eps_root", adam_eps_root),
                        ("w_energy", w_energy), ("w_force", w_force), ("readout_ridge", readout_ridge)):
        _finite_option(name, value, positive=name == "lr")
    for name, value in (("adam_b1", adam_b1), ("adam_b2", adam_b2)):
        _finite_option(name, value)
        if value >= 1:
            raise ValueError(f"{name} must be < 1")
    _finite_option("lr_final_ratio", lr_final_ratio)
    if lr_final_ratio > 1:
        raise ValueError("lr_final_ratio must be <= 1")
    if adam_eps + adam_eps_root == 0:
        raise ValueError("adam_eps and adam_eps_root cannot both be zero")
    if w_energy + w_force == 0:
        raise ValueError("w_energy and w_force cannot both be zero")
    for name, value in (("scale", scale), ("gradient_clip_norm", gradient_clip_norm), ("lbfgs_lr", lbfgs_lr)):
        if value is not None:
            _finite_option(name, value, positive=True)
    for name, value in (("readout_adam", readout_adam), ("lbfgs_scale_init_precond", lbfgs_scale_init_precond),
                        ("lbfgs_readout_only", lbfgs_readout_only)):
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be a boolean")
    if readout_linear_solve is not None and not isinstance(readout_linear_solve, (bool, np.bool_)):
        raise ValueError("readout_linear_solve must be a boolean or None")
    if readout_orders not in ("zero", "all"):
        raise ValueError("readout_orders must be 'zero' or 'all'")
    if readout_ridge_selection not in ("fixed", "groups"):
        raise ValueError("readout_ridge_selection must be 'fixed' or 'groups'")
    _integer_option("readout_solve_iterations", readout_solve_iterations, 1)
    if not isinstance(lbfgs_freeze_readout, (bool, np.bool_)):
        raise ValueError("lbfgs_freeze_readout must be a boolean")
    if lbfgs_freeze_readout and lbfgs_readout_only:
        raise ValueError("lbfgs_freeze_readout and lbfgs_readout_only exclude each other")
    if not isinstance(readout_first, (bool, np.bool_)):
        raise ValueError("readout_first must be a boolean")
    if readout_solve_w_force is not None:
        _finite_option("readout_solve_w_force", readout_solve_w_force)
        if w_energy == 0 and readout_solve_w_force == 0:
            raise ValueError("the solve needs energies or forces: w_energy and readout_solve_w_force are both zero")
    if readout_first and (readout_adam or not lbfgs_freeze_readout or readout_solve_subset is None):
        raise ValueError("readout_first solves the read-out on readout_solve_subset before Adam and keeps it: it needs "
                         "the read-out frozen in Adam and in the polish (lbfgs_freeze_readout)")
    _finite_option("charge_lr_scale", charge_lr_scale, positive=True)
    _integer_option("trace_every", trace_every)
    _integer_option("lbfgs_trace_every", lbfgs_trace_every)
    if lbfgs_max_seconds is not None:
        _finite_option("lbfgs_max_seconds", lbfgs_max_seconds, positive=True)
    if lbfgs_trace_every > 0 and trace_fn is None:
        raise ValueError("lbfgs_trace_every needs trace_fn")
    if trace_fn is not None and trace_every == 0 and lbfgs_trace_every == 0:
        raise ValueError("trace_fn needs trace_every or lbfgs_trace_every > 0")
    if trace_every > 0 and trace_fn is None:
        raise ValueError("trace_every > 0 and trace_fn go together")
    for name, value in (("scale_gradient", scale_gradient), ("snapshot_adam", snapshot_adam)):
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be a boolean")
    if (charge_lr_scale != 1.0 or scale_gradient) and not (rung.charges and not rung.pin_q and not rung.msites):
        raise ValueError("charge_lr_scale and scale_gradient act on learned charges: a rung whose charges are learned")
    if not isinstance(freeze_charge_head, (bool, np.bool_)):
        raise ValueError("freeze_charge_head must be a boolean")
    if freeze_charge_head and not (rung.charges and not rung.pin_q and not rung.msites):
        raise ValueError("freeze_charge_head holds a learned charge head: a rung whose charges are learned")
    if len(structures) == 0:
        raise ValueError("training structures must not be empty")
    if force_mode not in FORCE_MODES:
        raise ValueError(f"force_mode must be one of {FORCE_MODES}")
    if force_mode == "rigid" and any(s.frag is None for s in structures):
        raise ValueError("force_mode 'rigid' projects the forces on every fragment's rigid-body motions: every structure "
                         "needs its fragments")
    key = jax.random.PRNGKey(seed)
    scale = energy_scale(structures) if scale is None else scale
    params = M.init_params(key, rung, energy_scale=scale)
    if params_init is not None:                                   # v0.0.34: a trained model's parameters to start from
        ref, new = (jax.tree_util.tree_structure(t) for t in (params, params_init))
        shapes = lambda t: [np.shape(x) for x in jax.tree_util.tree_leaves(t)]
        if ref != new or shapes(params) != shapes(params_init):
            raise ValueError("params_init does not have the rung's parameter structure")
        params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), params_init)
    has_readout = "readout" in params
    if readout_init is not None:
        if not has_readout:
            raise ValueError("readout_init needs a rung with a band-field read-out")
        if readout_adam or readout_first or readout_linear_solve or lbfgs_readout_only:
            raise ValueError("readout_init is a matched read-out, held as given: it excludes readout_adam, readout_first, "
                             "readout_linear_solve and lbfgs_readout_only")
        ref, new = (jax.tree_util.tree_structure(t) for t in (params["readout"], readout_init))
        shapes = lambda t: [np.shape(x) for x in jax.tree_util.tree_leaves(t)]
        if ref != new or shapes(params["readout"]) != shapes(readout_init):
            raise ValueError("readout_init does not have the rung's read-out structure")
        params = {**params, "readout": jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), readout_init)}
        readout_linear_solve, lbfgs_freeze_readout = False, True
    freeze_readout = has_readout and not readout_adam
    linear_solve = has_readout and (freeze_readout if readout_linear_solve is None else readout_linear_solve)
    if lbfgs_readout_only and (not has_readout or lbfgs_steps == 0):
        raise ValueError("lbfgs_readout_only requires a band-field read-out and lbfgs_steps > 0")
    if freeze_readout and lbfgs_steps == 0 and readout_init is None:
        raise ValueError("a band-field rung needs the L-BFGS polish (lbfgs_steps > 0): the read-out is frozen during Adam")
    loss_fn = make_loss(rung, scale, w_energy, w_force, force_mode)
    data = pad_batch(structures, n_freq=rung.K)
    n_data = len(structures)
    batch_size = n_data if batch_size is None else batch_size
    sched = optax.cosine_decay_schedule(lr, max(steps, 1), alpha=lr_final_ratio)
    adam = lambda sch: optax.adam(sch, b1=adam_b1, b2=adam_b2, eps=adam_eps, eps_root=adam_eps_root)
    if charge_lr_scale != 1.0:                                    # v0.0.33: the charge head's own learning rate
        sched_q = optax.cosine_decay_schedule(lr * charge_lr_scale, max(steps, 1), alpha=lr_final_ratio)
        opt = optax.multi_transform({"charge": adam(sched_q), "rest": adam(sched)}, M.charge_labels)
    else:
        opt = adam(sched)
    if gradient_clip_norm is not None:
        opt = optax.chain(optax.clip_by_global_norm(gradient_clip_norm), opt)
    state = opt.init(params)

    @jax.jit
    def step(params, state, batch):
        (l, parts), g = jax.value_and_grad(loss_fn, has_aux=True)(params, batch)
        if freeze_readout:
            g = {**g, "readout": jax.tree_util.tree_map(jnp.zeros_like, g["readout"])}
        if freeze_charge_head:
            g = held_charge_head(g)
        gs = M.charge_scale_slope(params, g) if scale_gradient else jnp.zeros(())
        upd, state = opt.update(g, state, params)
        if freeze_readout:
            upd = {**upd, "readout": jax.tree_util.tree_map(jnp.zeros_like, upd["readout"])}
        if freeze_charge_head:
            upd = held_charge_head(upd)
        return optax.apply_updates(params, upd), state, l, parts, gs

    t0 = time.time(); hist = []; trace = []; pulls = []
    solve = None

    def run_solve(params):
        from .linear import solve_readout, RIDGE_GRID
        extra = {}
        if readout_orders != "zero": extra["orders"] = readout_orders
        if readout_solve_iterations != 1: extra["iterations"] = int(readout_solve_iterations)
        if readout_ridge_selection == "groups":
            if readout_solve_groups is None:
                raise ValueError("readout_ridge_selection 'groups' needs readout_solve_groups")
            extra.update(ridge_grid=RIDGE_GRID, groups=np.asarray(readout_solve_groups))
        solve_data, n_solve = data, n_data
        if readout_solve_subset is not None:
            subset = np.asarray(readout_solve_subset, dtype=int)
            if subset.ndim != 1 or len(subset) == 0 or subset.min() < 0 or subset.max() >= n_data:
                raise ValueError("readout_solve_subset must index the training structures")
            solve_data, n_solve = {k: v[subset] for k, v in data.items()}, len(subset)
        if "groups" in extra and len(extra["groups"]) != n_solve:
            raise ValueError("readout_solve_groups must give one group per structure the read-out is solved on")
        if readout_solve_weights is not None:
            sw = np.asarray(readout_solve_weights, dtype=float)
            if sw.shape != (n_solve,) or not np.all(np.isfinite(sw)) or np.any(sw < 0) or not np.any(sw > 0):
                raise ValueError("readout_solve_weights must give a finite weight >= 0 per structure of the solve, not all zero")
            solve_data = {**solve_data, "weight": jnp.asarray(sw)}
        params, report = solve_readout(params, rung, solve_data, scale,
                                       w_force=w_force if readout_solve_w_force is None else readout_solve_w_force,
                                       ridge=readout_ridge, chunk=lbfgs_chunk, w_energy=w_energy, **extra)
        steps_txt = "; ".join(f"{b:.3e} -> {a:.3e}" + (f" (ridge {r:.0e})" if r is not None and "ridge_grid" in extra else "")
                              for (b, a), r in zip(getattr(report, "history", [report]), getattr(report, "ridge", [None])))
        print(f"    read-out linear solve" + (f" on {n_solve} structures" if readout_solve_subset is not None else "")
              + (" (structure weights of the solve)" if readout_solve_weights is not None else "")
              + f": objective {steps_txt}  [{time.time() - t0:.0f} s]", flush=True)
        return params, report

    if linear_solve and readout_first:
        params, solve = run_solve(params)
        state = opt.init(params)
    rng = np.random.default_rng(seed)
    for it in range(steps):
        idx = rng.choice(n_data, size=min(batch_size, n_data), replace=False) if batch_size < n_data else np.arange(n_data)
        batch = {k: v[idx] for k, v in data.items()}
        if trace_every > 0 and it % trace_every == 0:
            trace.append((it, trace_fn(params)))
        params, state, l, parts, gs = step(params, state, batch)
        if scale_gradient:
            pulls.append(gs)                                      # on the device: no synchronisation per step
        if it % max(steps // 10, 1) == 0 or it == steps - 1:
            hist.append((it, float(l), float(parts[0]), float(parts[1])))
            if verbose:
                print(f"    step {it:5d}  loss {float(l):.3e}  (E {float(parts[0]):.2e}, F {float(parts[1]):.2e})  [{time.time() - t0:.0f} s]", flush=True)
    extra_info = {}
    if trace_every > 0:
        trace.append((steps, trace_fn(params)))
        extra_info["trace"] = trace
    if scale_gradient:
        extra_info["scale_gradient"] = np.asarray(jnp.stack(pulls)) if pulls else np.zeros(0)
    if snapshot_adam:
        extra_info["params_adam"] = params
    if linear_solve and not readout_first:
        # the read-out's output layers are linear in the energies and forces: set them to the weighted least-squares
        # optimum of the objective given the Adam-trained rest of the model (sseft.linear), then polish everything
        params, solve = run_solve(params)
    if lbfgs_steps > 0:
        f = make_chunked_loss(rung, scale, data, w_energy, w_force, chunk=lbfgs_chunk, force_mode=force_mode)
        extra = {"freeze_readout": True} if lbfgs_freeze_readout and has_readout else {}
        if freeze_charge_head:
            extra["freeze_charge_head"] = True
        if lbfgs_trace_every > 0:
            extra.update(trace_every=lbfgs_trace_every, trace_fn=trace_fn, trace=[])
        lbfgs_stats = {}
        if lbfgs_max_seconds is not None:
            extra.update(max_seconds=float(lbfgs_max_seconds), stats=lbfgs_stats)
        params = polish_lbfgs(params, f, lbfgs_steps, verbose, learning_rate=lbfgs_lr,
                              memory_size=lbfgs_memory, scale_init_precond=lbfgs_scale_init_precond,
                              max_linesearch_steps=lbfgs_max_linesearch_steps, readout_only=lbfgs_readout_only, **extra)
        if lbfgs_trace_every > 0:
            extra_info["lbfgs_trace"] = extra["trace"]
    options = dict(seed=int(seed), steps=int(steps), lr=float(lr), lr_final_ratio=float(lr_final_ratio),
                   adam_b1=float(adam_b1), adam_b2=float(adam_b2), adam_eps=float(adam_eps),
                   adam_eps_root=float(adam_eps_root),
                   gradient_clip_norm=None if gradient_clip_norm is None else float(gradient_clip_norm),
                   w_energy=float(w_energy), w_force=float(w_force), batch_size=int(min(batch_size, n_data)),
                   scale=float(scale), readout_adam=bool(readout_adam), freeze_readout=bool(freeze_readout),
                   readout_linear_solve=bool(linear_solve), readout_ridge=float(readout_ridge),
                   lbfgs_steps=int(lbfgs_steps), lbfgs_chunk=int(lbfgs_chunk),
                   lbfgs_lr=None if lbfgs_lr is None else float(lbfgs_lr),
                   lbfgs_memory=int(lbfgs_memory), lbfgs_scale_init_precond=bool(lbfgs_scale_init_precond),
                   lbfgs_max_linesearch_steps=int(lbfgs_max_linesearch_steps), lbfgs_readout_only=bool(lbfgs_readout_only),
                   verbose=bool(verbose))
    if readout_init is not None:
        options["readout_init"] = True                       # matched elsewhere and held (lbfgs_freeze_readout below)
    if force_mode != "atomic":
        options["force_mode"] = force_mode
    if charge_lr_scale != 1.0:
        options["charge_lr_scale"] = float(charge_lr_scale)
    if trace_every > 0:
        options["trace_every"] = int(trace_every)
    if params_init is not None:
        options["params_init"] = True                       # started from a trained model's parameters
    if lbfgs_trace_every > 0:
        options["lbfgs_trace_every"] = int(lbfgs_trace_every)
    if lbfgs_max_seconds is not None and lbfgs_steps > 0:
        options.update(lbfgs_max_seconds=float(lbfgs_max_seconds), lbfgs_steps_done=int(lbfgs_stats["steps_done"]))
    if freeze_charge_head:
        options["freeze_charge_head"] = True                 # v0.0.37: learned charges by species
    if (readout_orders, readout_solve_iterations, readout_ridge_selection, lbfgs_freeze_readout, readout_first) != \
            ("zero", 1, "fixed", False, False) or readout_solve_weights is not None or readout_solve_subset is not None \
            or readout_solve_w_force is not None:
        options.update(readout_orders=readout_orders, readout_solve_iterations=int(readout_solve_iterations),
                       readout_ridge_selection=readout_ridge_selection, lbfgs_freeze_readout=bool(lbfgs_freeze_readout),
                       readout_first=bool(readout_first), readout_solve_w_force=None if readout_solve_w_force is None
                       else float(readout_solve_w_force),
                       readout_solve_structures=None if readout_solve_subset is None else int(len(readout_solve_subset)),
                       readout_solve_weights=None if readout_solve_weights is None
                       else sorted(set(float(w) for w in readout_solve_weights)))
        if solve is not None and hasattr(solve, "ridge"):
            options["readout_solve_ridge"] = [float(r) for r in solve.ridge]
    return params, {"scale": scale, "history": hist, "time": time.time() - t0, "readout_solve": solve,
                    "training_options": options, **extra_info}


def held_charge_head(tree):
    """a parameter tree (or its gradient or update) with the charge head's layers zeroed: v0.0.37's freeze_charge_head."""
    h = tree["heads"]
    return {**tree, "heads": {**h, "charge": jax.tree_util.tree_map(jnp.zeros_like, h["charge"])}}


def polish_lbfgs(params, f, steps, verbose=False, learning_rate=None, memory_size=10,
                 scale_init_precond=True, max_linesearch_steps=20, readout_only=False, freeze_readout=False,
                 trace_every=0, trace_fn=None, trace=None, max_seconds=None, stats=None, freeze_charge_head=False,
                 stop_window=0, stop_rel=0.0, time_steps=False):
    """f(params) -> scalar loss over the whole data set.  With readout_only, preserve all other parameters; with
    freeze_readout, preserve the read-out (polish everything else).  v0.0.34: with trace_every > 0, (step,
    trace_fn(params), f(params)) is appended to the list trace at every trace_every-th step, and (steps done,
    trace_fn(params), None) after the last; the polish itself is unchanged.  v0.0.35: max_seconds, a wall-clock budget
    -- the polish stops after the step that exceeds it; stats (a dict) receives steps_done.  v0.0.37: freeze_charge_head,
    the charge head's layers held (their gradient and updates zero), its species offsets polished.  v0.0.54 (Phase A,
    A3's stopping rule): with stop_window = n > 0 the polish stops after the first step at which the objective has fallen
    by less than stop_rel of its value n steps before (A2a: 10 steps, 0.1 %, at most `steps`); stats then also receives
    stopped ("rule", "budget" or "steps") and the last objective."""
    _integer_option("steps", steps)
    _integer_option("stop_window", stop_window)
    if stop_window > 0:
        _finite_option("stop_rel", stop_rel, positive=True)
    _integer_option("memory_size", memory_size, 1)
    _integer_option("max_linesearch_steps", max_linesearch_steps, 1)
    for name, value in (("scale_init_precond", scale_init_precond), ("readout_only", readout_only)):
        if not isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be a boolean")
    if learning_rate is not None:
        _finite_option("learning_rate", learning_rate, positive=True)
    if readout_only and ("readout" not in params or steps == 0):
        raise ValueError("readout_only requires read-out parameters and steps > 0")
    if not isinstance(freeze_readout, (bool, np.bool_)) or (freeze_readout and ("readout" not in params or readout_only)):
        raise ValueError("freeze_readout requires read-out parameters and excludes readout_only")
    frozen = params
    if freeze_readout:
        objective = lambda p: f({**p, "readout": frozen["readout"]})
        def mask(tree):
            return {key: jax.tree_util.tree_map(jnp.zeros_like, value) if key == "readout" else value
                    for key, value in tree.items()}
    elif readout_only:
        objective = lambda p: f({**frozen, "readout": p["readout"]})
        def mask(tree):
            return {key: value if key == "readout" else jax.tree_util.tree_map(jnp.zeros_like, value)
                    for key, value in tree.items()}
    else:
        objective = f
        mask = lambda tree: tree
    if freeze_charge_head:
        outer = mask
        mask = lambda tree: held_charge_head(outer(tree))
    opt = optax.lbfgs(learning_rate=learning_rate, memory_size=memory_size,
                      scale_init_precond=scale_init_precond,
                      linesearch=optax.scale_by_zoom_linesearch(max_linesearch_steps=max_linesearch_steps,
                                                               initial_guess_strategy="one"))
    state = opt.init(params)
    vg = optax.value_and_grad_from_state(objective)

    @jax.jit
    def step(params, state):
        value, grad = vg(params, state=state)
        grad = mask(grad)
        upd, state = opt.update(grad, state, params, value=value, grad=grad, value_fn=objective)
        new = optax.apply_updates(params, mask(upd))
        if readout_only:
            new = {**frozen, "readout": new["readout"]}
        elif freeze_readout:
            new = {**new, "readout": frozen["readout"]}
        return new, state, value
    if trace_every > 0 and (trace_fn is None or trace is None):
        raise ValueError("trace_every needs trace_fn and a list trace")
    t_start, done, values, stopped, step_times = time.time(), 0, [], "steps", []
    for it in range(steps):
        reading = trace_fn(params) if trace_every > 0 and it % trace_every == 0 else None
        ts = time.time()
        params, state, value = step(params, state)
        if time_steps:
            value.block_until_ready()
            step_times.append(time.time() - ts)
        done = it + 1
        if reading is not None:
            trace.append((it, reading, float(value)))         # value: the objective at the parameters read
        if verbose and (it % max(steps // 5, 1) == 0 or it == steps - 1):
            print(f"    lbfgs {it:4d}  loss {float(value):.3e}", flush=True)
        if stop_window > 0:
            values.append(float(value))
            if len(values) > stop_window and values[-stop_window - 1] - values[-1] < stop_rel * abs(values[-stop_window - 1]):
                stopped = "rule"
                if verbose:
                    print(f"    lbfgs stopped after {done} steps: the loss fell by less than {stop_rel:.1%} over "
                          f"{stop_window} steps ({values[-stop_window - 1]:.6e} -> {values[-1]:.6e})", flush=True)
                break
        if max_seconds is not None and time.time() - t_start > max_seconds:
            stopped = "budget"
            if verbose:
                print(f"    lbfgs stopped after {done} steps: the budget of {max_seconds:.0f} s is spent "
                      f"(loss {float(value):.3e})", flush=True)
            break
    if trace_every > 0:
        trace.append((done, trace_fn(params), None))
    if stats is not None:
        stats["steps_done"] = done
        if stop_window > 0:
            stats.update(stopped=stopped, last_value=values[-1] if values else None)
        if time_steps:
            stats["step_seconds"] = step_times
    return params


def fit_mixed(groups, seed=0, steps=2000, lr=3e-3, w_energy=1.0, w_force=10.0, batch_sizes=None, lbfgs_steps=0,
              lbfgs_chunks=None, verbose=False, scale=None, lr_final_ratio=0.01, adam_b1=0.9, adam_b2=0.999,
              adam_eps=1e-8, lbfgs_memory=10, lbfgs_max_linesearch_steps=20, readout_init=None, force_mode="atomic",
              charge_lr_scale=1.0, lbfgs_stop_window=0, lbfgs_stop_rel=0.0, lbfgs_max_seconds=None, time_steps=False,
              surfaces=None, params_init=None):
    """v0.0.54 (Phase A, A3): one model trained on several data sets at once, each with its own rung, the parameters
    shared -- A1's open clusters with a rung and its cells with the same rung made periodic (scripts/e4_water.rungs_for
    gives the pair).  groups: [(rung, structures), ...].  The rungs must give the same parameter tree.

    The objective is fit's over the union of the structures: the energy term a mean over every structure (each counts
    once, a cell as a cluster: its error per atom), the force term a mean over every force component (or rigid-body
    degree of freedom), each group's sums and counts added before the means are taken.  Adam draws batch_sizes[g]
    structures from group g at every step (all of it when None) and scales the group's sums and counts by N_g / B_g, so
    that each step's ratio estimates the full objective whatever the batch sizes.  With a single group it is fit's
    arithmetic and batches (the same seed draws the same indices).

    Then L-BFGS on the full objective (each group chunked by lbfgs_chunks[g], make_chunked_sums), stopped by the A2a
    rule when lbfgs_stop_window > 0 (polish_lbfgs: the loss falls by less than lbfgs_stop_rel over that many steps), at
    most lbfgs_steps.  A band-field read-out must be given matched (readout_init) and is held throughout, as job 20
    holds it: a read-out solve on the union is not set up here.  charge_lr_scale as fit's (learned charges).
    time_steps: every step's wall time, synchronised (info["adam_step_seconds"], ["lbfgs_step_seconds"]): the timing
    probes' reading; it does not change the training.
    Phase B (18 Dec): force_mode may give one mode a group (the flexible cells' rigid-body terms beside the clusters'
    atomic forces); surfaces, flexible water's interaction energies and forces (make_loss_sums); params_init, a
    parameter tree of the rungs' shape to start from (a trained run's: the warm start) in place of init_params' draw;
    its read-out is held unless readout_init gives another."""
    _integer_option("seed", seed)
    _integer_option("steps", steps)
    _integer_option("lbfgs_steps", lbfgs_steps)
    if steps + lbfgs_steps == 0:
        raise ValueError("at least one Adam or L-BFGS optimization step is required")
    for name, value in (("lr", lr), ("w_energy", w_energy), ("w_force", w_force), ("adam_eps", adam_eps)):
        _finite_option(name, value, positive=name in ("lr", "adam_eps"))
    if w_energy + w_force == 0:
        raise ValueError("w_energy and w_force cannot both be zero")
    _finite_option("charge_lr_scale", charge_lr_scale, positive=True)
    groups = [(r, list(s)) for r, s in groups]
    modes = [force_mode] * len(groups) if isinstance(force_mode, str) else list(force_mode)
    if len(modes) != len(groups) or any(m not in FORCE_MODES for m in modes):
        raise ValueError(f"force_mode: one of {FORCE_MODES}, or one a group")
    if not groups or any(len(s) == 0 for _, s in groups):
        raise ValueError("every group needs structures")
    G = len(groups)
    batch_sizes = [None] * G if batch_sizes is None else list(batch_sizes)
    lbfgs_chunks = [48] * G if lbfgs_chunks is None else list(lbfgs_chunks)
    if len(batch_sizes) != G or len(lbfgs_chunks) != G:
        raise ValueError("batch_sizes and lbfgs_chunks give one value per group")
    for b in batch_sizes:
        if b is not None:
            _integer_option("batch_size", b, 1)
    for c in lbfgs_chunks:
        _integer_option("lbfgs_chunk", c, 1)
    if any(m == "rigid" and any(st.frag is None for st in s) for m, (_, s) in zip(modes, groups)):
        raise ValueError("force_mode 'rigid' needs every structure's fragments")
    everything = [st for _, s in groups for st in s]
    scale = energy_scale(everything) if scale is None else scale
    key = jax.random.PRNGKey(seed)
    params = M.init_params(key, groups[0][0], energy_scale=scale)
    shapes = lambda t: [np.shape(x) for x in jax.tree_util.tree_leaves(t)]       # noqa: E731
    if params_init is not None:
        if jax.tree_util.tree_structure(params_init) != jax.tree_util.tree_structure(params) \
                or shapes(params_init) != shapes(params):
            raise ValueError("params_init does not have the rungs' parameter structure")
        params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), params_init)
        if readout_init is None and "readout" in params:
            readout_init = params["readout"]
    for r, _ in groups[1:]:
        other = M.init_params(key, r, energy_scale=scale)
        if jax.tree_util.tree_structure(other) != jax.tree_util.tree_structure(params) or shapes(other) != shapes(params):
            raise ValueError(f"the groups' rungs do not share a parameter tree ({groups[0][0].name}, {r.name})")
    has_readout = "readout" in params
    if has_readout and readout_init is None:
        raise ValueError("fit_mixed holds a matched read-out: a rung with a band-field read-out needs readout_init")
    if readout_init is not None:
        if not has_readout:
            raise ValueError("readout_init needs a rung with a band-field read-out")
        if jax.tree_util.tree_structure(readout_init) != jax.tree_util.tree_structure(params["readout"]) \
                or shapes(readout_init) != shapes(params["readout"]):
            raise ValueError("readout_init does not have the rung's read-out structure")
        params = {**params, "readout": jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), readout_init)}
    if (charge_lr_scale != 1.0) and not all(r.charges and not r.pin_q and not r.msites for r, _ in groups):
        raise ValueError("charge_lr_scale acts on learned charges: rungs whose charges are learned")

    datas = [pad_batch(s, n_freq=r.K) for r, s in groups]
    ns = [len(s) for _, s in groups]
    bs = [n if b is None else min(int(b), n) for b, n in zip(batch_sizes, ns)]
    sums_fns = [make_loss_sums(r, scale, w_force, m, surfaces) for (r, _), m in zip(groups, modes)]
    factors = [n / b for n, b in zip(ns, bs)]

    def combine(tot):
        se, ce, sf, cf = tot
        le = se / jnp.maximum(ce, 1.0); lf = sf / jnp.maximum(cf, 1.0)
        return w_energy * le + w_force * lf, (le, lf)

    def loss_fn(params, batches):
        tot = sum(fac * jnp.stack(f(params, b)) for f, b, fac in zip(sums_fns, batches, factors))
        return combine(tot)

    sched = optax.cosine_decay_schedule(lr, max(steps, 1), alpha=lr_final_ratio)
    adam = lambda sch: optax.adam(sch, b1=adam_b1, b2=adam_b2, eps=adam_eps)       # noqa: E731
    if charge_lr_scale != 1.0:
        sched_q = optax.cosine_decay_schedule(lr * charge_lr_scale, max(steps, 1), alpha=lr_final_ratio)
        opt = optax.multi_transform({"charge": adam(sched_q), "rest": adam(sched)}, M.charge_labels)
    else:
        opt = adam(sched)
    state = opt.init(params)

    @jax.jit
    def step(params, state, batches):
        (l, parts), g = jax.value_and_grad(loss_fn, has_aux=True)(params, batches)
        if has_readout:
            g = {**g, "readout": jax.tree_util.tree_map(jnp.zeros_like, g["readout"])}
        upd, state = opt.update(g, state, params)
        if has_readout:
            upd = {**upd, "readout": jax.tree_util.tree_map(jnp.zeros_like, upd["readout"])}
        return optax.apply_updates(params, upd), state, l, parts

    t0 = time.time(); hist = []; adam_times = []
    rng = np.random.default_rng(seed)
    for it in range(steps):
        batches = []
        for d, n, b in zip(datas, ns, bs):
            idx = rng.choice(n, size=b, replace=False) if b < n else np.arange(n)
            batches.append({k: v[idx] for k, v in d.items()})
        ts = time.time()
        params, state, l, parts = step(params, state, tuple(batches))
        if time_steps:
            l.block_until_ready()
            adam_times.append(time.time() - ts)
        if it % max(steps // 10, 1) == 0 or it == steps - 1:
            hist.append((it, float(l), float(parts[0]), float(parts[1])))
            if verbose:
                print(f"    step {it:5d}  loss {float(l):.3e}  (E {float(parts[0]):.2e}, F {float(parts[1]):.2e})  "
                      f"[{time.time() - t0:.0f} s]", flush=True)
    stats = {}
    if lbfgs_steps > 0:
        chunked = [make_chunked_sums(r, scale, d, w_force, c, m, surfaces)
                   for (r, _), d, c, m in zip(groups, datas, lbfgs_chunks, modes)]
        f = lambda p: combine(sum(cs(p) for cs in chunked))[0]                    # noqa: E731
        extra = {"freeze_readout": True} if has_readout else {}
        if lbfgs_max_seconds is not None:
            extra["max_seconds"] = float(lbfgs_max_seconds)
        f_jit = jax.jit(f)
        stats["objective_start"] = float(f_jit(params))                          # the full objective after Adam
        params = polish_lbfgs(params, f, lbfgs_steps, verbose, memory_size=lbfgs_memory,
                              max_linesearch_steps=lbfgs_max_linesearch_steps, stats=stats,
                              stop_window=lbfgs_stop_window, stop_rel=lbfgs_stop_rel, time_steps=time_steps, **extra)
        stats["objective_end"] = float(f_jit(params))
    options = dict(seed=int(seed), steps=int(steps), lr=float(lr), lr_final_ratio=float(lr_final_ratio),
                   adam_b1=float(adam_b1), adam_b2=float(adam_b2), adam_eps=float(adam_eps), w_energy=float(w_energy),
                   w_force=float(w_force), force_mode=force_mode if isinstance(force_mode, str) else list(modes),
                   scale=float(scale),
                   groups=[{"rung": r.name, "periodic": bool(r.periodic), "structures": int(n), "batch_size": int(b),
                            "lbfgs_chunk": int(c)} for (r, _), n, b, c in zip(groups, ns, bs, lbfgs_chunks)],
                   lbfgs_steps=int(lbfgs_steps), lbfgs_memory=int(lbfgs_memory),
                   lbfgs_max_linesearch_steps=int(lbfgs_max_linesearch_steps), readout_held=bool(has_readout),
                   charge_lr_scale=float(charge_lr_scale), flexible=surfaces is not None,
                   warm_start=params_init is not None)
    if lbfgs_steps > 0:
        options.update(lbfgs_steps_done=int(stats["steps_done"]), objective_start=stats["objective_start"],
                       objective_end=stats["objective_end"])
        if lbfgs_stop_window > 0:
            options.update(lbfgs_stop_window=int(lbfgs_stop_window), lbfgs_stop_rel=float(lbfgs_stop_rel),
                           lbfgs_stopped=stats["stopped"], lbfgs_last_loss=stats["last_value"])
        if lbfgs_max_seconds is not None:
            options["lbfgs_max_seconds"] = float(lbfgs_max_seconds)
    out = {"scale": scale, "history": hist, "time": time.time() - t0, "training_options": options}
    if time_steps:
        out.update(adam_step_seconds=adam_times, lbfgs_step_seconds=stats.get("step_seconds", []))
    return params, out


def fit_ensemble(rung, structures, seeds, **kw):
    return [fit(rung, structures, seed=s, **kw) for s in seeds]


def predict(params, rung, structures):
    """energies (hartree) and forces (hartree/bohr) per structure."""
    data = pad_batch(structures, n_freq=rung.K)
    E, F = jax.jit(lambda b: M.energy_forces(params, rung, b))(data)
    E = np.array(E); F = np.array(F)
    return E, [F[i, :s.n_atoms] for i, s in enumerate(structures)]


_ENERGY_FNS = {}


def predict_energies(params, rung, structures, chunk=256):
    """interaction energies (hartree) only -- no forces -- for many structures: grouped by atom count and evaluated in
    chunks of one shape per group (the last chunk padded with repeats of its first structure), so that one compilation
    serves each group; params enter as an argument, so the compilation is reused across seeds."""
    key = repr(rung)
    if key not in _ENERGY_FNS:
        _ENERGY_FNS[key] = jax.jit(lambda p, b: jax.vmap(lambda bb: M.energy_single(p, rung, bb)[0])(b))
    f = _ENERGY_FNS[key]
    out = np.zeros(len(structures))
    groups = {}
    for i, s in enumerate(structures):
        groups.setdefault(s.n_atoms, []).append(i)
    for idx in groups.values():
        size = min(chunk, len(idx))
        for i0 in range(0, len(idx), size):
            sel = idx[i0:i0 + size]
            batch = [structures[i] for i in sel]
            batch += [batch[0]] * (size - len(batch))
            out[sel] = np.asarray(f(params, pad_batch(batch, n_freq=rung.K)))[:len(sel)]
    return out


def predict_aux(params, rung, structures):
    data = pad_batch(structures, n_freq=rung.K)
    aux = jax.jit(lambda b: M.aux_batched(params, rung, b))(data)
    return {k: np.array(v) for k, v in aux.items()}
