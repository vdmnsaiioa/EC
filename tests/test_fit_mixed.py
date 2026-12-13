"""v0.0.54: one model on open clusters and periodic cells at once (sseft.train.fit_mixed), and the L-BFGS stopping rule
(polish_lbfgs's stop_window, stop_rel; A2a's: 0.1 % over 10 steps)."""
from dataclasses import replace

import numpy as np
import jax
import jax.numpy as jnp
import pytest

import sseft  # noqa: F401  (x64)
from sseft import model as M, structure as S, train as T
from sseft.units import ang_to_bohr as A2B
from test_periodic import water_structure, cluster, in_cell, frozen
from sseft.mbpol import random_box

L_CELL = 9.5


def dagger(r_cut=3.0, F=8):
    """the dagger's form (pinned site charges and dispersion, no response) with a small E_0."""
    e0 = {**M.RUNGS["M_1"].e0, "r_cut": A2B(r_cut), "F": F, "n_rbf_readout": 8}
    return M.with_rung(M.RUNGS["M_1"], name="dagger", pin_q=True, msites=True, dispersion=True, pin_alpha=True,
                       l1=A2B(0.75), e0=e0)


def learned(r_cut=3.0, F=8):
    e0 = {**M.RUNGS["M_1"].e0, "r_cut": A2B(r_cut), "F": F, "n_rbf_readout": 8}
    return M.with_rung(M.RUNGS["M_1"], name="learned", l1=A2B(0.75), e0=e0)


def labelled(structs, rung, key=11):
    """the teacher's (another seed of the same rung) energies and forces as the labels."""
    teacher = M.init_params(jax.random.PRNGKey(key), rung, energy_scale=1e-3)
    data = S.pad_batch(structs, n_freq=rung.K)
    E, F = M.energy_forces(teacher, rung, data)
    for i, s in enumerate(structs):
        s.energy, s.forces = float(E[i]), np.asarray(F[i][:s.n_atoms])
    return structs


def sets(rung_open):
    clusters = [water_structure(cluster(n, seed=s)) for n, s in ((2, 1), (3, 2), (2, 3), (3, 4), (2, 5), (3, 6))]
    cells = [water_structure(random_box(5, np.eye(3) * L_CELL, np.random.default_rng(s), min_oo=2.6, min_any=1.6),
                             np.eye(3) * L_CELL) for s in (7, 8, 9)]
    rung_cell = in_cell(rung_open, np.asarray(cells[0].cell))
    return labelled(clusters, rung_open), labelled(cells, rung_cell), rung_cell


def test_single_group_is_fit():
    rung = dagger()
    clusters, _, _ = sets(rung)
    kw = dict(seed=3, steps=4, lr=3e-3, w_energy=100.0, w_force=1.0, lbfgs_steps=2, force_mode="rigid")
    p1, _ = T.fit(rung, clusters, batch_size=3, lbfgs_chunk=4, **kw)
    p2, info = T.fit_mixed([(rung, clusters)], batch_sizes=[3], lbfgs_chunks=[4], **kw)
    for a, b in zip(jax.tree_util.tree_leaves(p1), jax.tree_util.tree_leaves(p2)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-9, atol=1e-12)
    assert info["training_options"]["groups"][0]["batch_size"] == 3


def _union_loss(params, groups, scale, w_energy, w_force):
    tot = jnp.zeros(4)
    for rung, structs in groups:
        tot = tot + jnp.stack(T.make_loss_sums(rung, scale, w_force, "rigid")(params, S.pad_batch(structs, n_freq=rung.K)))
    se, ce, sf, cf = tot
    return float(w_energy * se / ce + w_force * sf / cf)


def test_objective_is_the_union():
    """the polished objective is fit's over the clusters and the cells together: sums and counts added, then the means
    (each cell one structure in the energy term, every rigid-body degree of freedom one term in the forces)."""
    rung = dagger()
    clusters, cells, rung_cell = sets(rung)
    groups = [(rung, clusters), (rung_cell, cells)]
    scale = T.energy_scale(clusters + cells)
    _, info = T.fit_mixed(groups, seed=5, steps=0, lbfgs_steps=1, w_energy=100.0, w_force=1.0, force_mode="rigid",
                          lbfgs_chunks=[4, 2])
    p0 = M.init_params(jax.random.PRNGKey(5), rung, energy_scale=scale)
    ref = _union_loss(p0, groups, scale, 100.0, 1.0)
    assert info["training_options"]["objective_start"] == pytest.approx(ref, rel=1e-10)
    assert info["training_options"]["objective_end"] <= info["training_options"]["objective_start"]
    assert [g["periodic"] for g in info["training_options"]["groups"]] == [False, True]


def test_mixed_training_lowers_both_groups():
    rung = learned()
    clusters, cells, rung_cell = sets(rung)
    groups = [(rung, clusters), (rung_cell, cells)]
    scale = T.energy_scale(clusters + cells)
    p, info = T.fit_mixed(groups, seed=0, steps=40, lr=3e-3, w_energy=100.0, w_force=1.0, batch_sizes=[3, 1],
                          lbfgs_steps=30, lbfgs_chunks=[3, 3], force_mode="rigid", charge_lr_scale=0.5,
                          lbfgs_stop_window=5, lbfgs_stop_rel=1e-3)
    p0 = M.init_params(jax.random.PRNGKey(0), rung, energy_scale=scale)
    for r, s in groups:
        before = _union_loss(p0, [(r, s)], scale, 100.0, 1.0)
        after = _union_loss(p, [(r, s)], scale, 100.0, 1.0)
        assert after < before
    o = info["training_options"]
    assert o["lbfgs_steps_done"] <= 30 and o["lbfgs_stopped"] in ("rule", "steps") and o["charge_lr_scale"] == 0.5


def test_the_stopping_rule():
    target = jnp.arange(5.0)
    f = lambda p: jnp.sum((p["a"] - target) ** 2) + 1.0                                       # noqa: E731
    stats = {}
    T.polish_lbfgs({"a": jnp.zeros(5)}, f, 200, stats=stats, stop_window=10, stop_rel=1e-3)
    assert stats["stopped"] == "rule" and stats["steps_done"] < 200 and stats["last_value"] == pytest.approx(1.0)
    stats = {}
    T.polish_lbfgs({"a": jnp.zeros(5)}, f, 12, stats=stats)                                     # no rule: every step
    assert stats["steps_done"] == 12 and "stopped" not in stats
    with pytest.raises(ValueError):
        T.polish_lbfgs({"a": jnp.zeros(5)}, f, 5, stop_window=3, stop_rel=0.0)


def test_refusals():
    rung = dagger()
    clusters, cells, rung_cell = sets(rung)
    with pytest.raises(ValueError, match="parameter tree"):
        T.fit_mixed([(rung, clusters), (in_cell(frozen(r_cut=3.0), np.asarray(cells[0].cell)), cells)], steps=1)
    fr = frozen(r_cut=3.0)
    with pytest.raises(ValueError, match="readout_init"):
        T.fit_mixed([(fr, clusters)], steps=1)
    with pytest.raises(ValueError, match="one value per group"):
        T.fit_mixed([(rung, clusters), (rung_cell, cells)], steps=1, batch_sizes=[2])


def test_held_readout_stays_put():
    """job 20's held read-out: given matched (readout_init), it is the same after Adam and the polish, while the rest
    of the model trains.  Two open groups: the response's second derivatives in a cell are a GPU's job (on this test's
    CPU budget they exhaust the memory); the periodic groups are the tests above, with the dagger and learned charges."""
    from test_periodic import switched_on
    rung = replace(frozen(r_cut=3.0), bf_mutual=0)
    clusters = labelled([water_structure(cluster(n, seed=s)) for n, s in ((2, 1), (2, 2), (2, 3), (2, 4))], rung)
    held = switched_on(rung, key=4)["readout"]
    p, info = T.fit_mixed([(rung, clusters[:2]), (rung, clusters[2:])], seed=1, steps=2, lbfgs_steps=1,
                          w_energy=100.0, w_force=1.0, force_mode="rigid", readout_init=held, lbfgs_chunks=[2, 2])
    for a, b in zip(jax.tree_util.tree_leaves(p["readout"]), jax.tree_util.tree_leaves(held)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    p0 = M.init_params(jax.random.PRNGKey(1), rung, energy_scale=info["scale"])
    moved = [float(jnp.max(jnp.abs(a - b))) for a, b in zip(jax.tree_util.tree_leaves(p["e0"]),
                                                             jax.tree_util.tree_leaves(p0["e0"]))]
    assert max(moved) > 0 and info["training_options"]["readout_held"]
