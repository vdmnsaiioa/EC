"""alpha(geometry) (v0.0.55; sseft.flexible.with_alpha_geometry, model.py's C_add): the rigid limit (nothing changes at
the rigid geometry), a lone molecule's polarisability following the surface's, rotation, forces against finite
differences in a field (the correction's flux), a cell, and the training's loss on it."""
import os
import sys
from dataclasses import replace

import numpy as np
import jax
import jax.numpy as jnp
import pytest

import sseft  # noqa: F401  -- float64
from sseft import flexible as FX, model as M, monomer as MO, train as T
from sseft.structure import pad_batch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_flexible import SURF, flexed, frozen, in_cell, one, structure, switched_on   # noqa: E402
from sseft.units import ang_to_bohr as A2B, bohr_to_ang as B2A                        # noqa: E402

SA = FX.with_alpha_geometry(SURF)


def rigidified(pos_ang):
    """the same molecules (O and frame kept) at the rigid geometry exactly (in the harness's own units)."""
    p = jnp.asarray(A2B(np.asarray(pos_ang, float).reshape(-1, 3, 3)))
    return B2A(np.asarray(FX.rigid_in_frame(p)).reshape(-1, 3))


@pytest.fixture(scope="module")
def model():
    rung = frozen()
    p = switched_on(rung)
    return rung, p


def whole_alpha(params, rung, b):
    """-d^2 whole_energy / dE^2 (bohr^3): an open structure's whole polarisability."""
    z = jnp.zeros(3, b["positions"].dtype)
    return -jax.hessian(lambda e: M.whole_energy(params, rung, {**b, "E_ext": e}))(z)


def test_rigid_limit(model):
    rung, p = model
    st = structure(rigidified(flexed(3, 1)))
    b = one(st)
    C = FX.alpha_correction(p, rung, SA, b, b["positions"])
    assert float(jnp.abs(C).max()) < 1e-12
    e0, f0 = FX.flexible_energy_forces(p, rung, b, SURF)
    e1, f1 = FX.flexible_energy_forces(p, rung, b, SA)
    assert abs(float(e0) - float(e1)) < 1e-13
    # the forces differ by the correction's gradient, which moves no molecule as a whole: delta is zero at the rigid
    # geometry in every orientation and position, so only its intramolecular derivatives survive
    d = np.asarray(f1 - f0)[:st.n_atoms].reshape(-1, 3, 3)
    X = np.asarray(b["positions"])[:st.n_atoms].reshape(-1, 3, 3)
    assert np.abs(d).max() > 1e-6
    assert np.abs(d.sum(1)).max() < 1e-10 and np.abs(np.cross(X, d).sum(1)).max() < 1e-10


def test_lone_molecule_follows_the_surface(model):
    rung, p = model
    pos = flexed(1, 3)                                                   # one molecule off the rigid geometry
    b = one(structure(pos))
    a_flex = whole_alpha(p, rung, FX.flexible_batch(b, SA, params=p, rung=rung))
    b0 = one(structure(rigidified(pos)))
    a_rig = whole_alpha(p, rung, FX.flexible_batch(b0, SA, params=p, rung=rung))
    x = jnp.asarray(A2B(np.asarray(pos).reshape(1, 3, 3)))
    want = SURF.alpha(x)[0] - SURF.alpha(FX.rigid_in_frame(x))[0]
    assert float(jnp.abs((a_flex - a_rig) - want).max()) < 1e-8 * float(jnp.abs(want).max() + 1)
    assert float(jnp.abs(want).max()) > 1e-3                              # the surface does move alpha here
    # without alpha(geometry) the read-out's own extrapolation, which is not the surface's
    a0 = whole_alpha(p, rung, FX.flexible_batch(b, SURF)) - whole_alpha(p, rung, FX.flexible_batch(b0, SURF))
    assert float(jnp.abs(a0 - want).max()) > 1e-6


def test_rotation(model):
    rung, p = model
    pos = flexed(2, 5)
    R = np.linalg.qr(np.random.default_rng(2).normal(size=(3, 3)))[0]
    b, br = one(structure(pos)), one(structure(pos @ R.T))
    C, Cr = (FX.alpha_correction(p, rung, SA, x, x["positions"]) for x in (b, br))
    n = 6
    assert float(jnp.abs(jnp.einsum("ij,njk,lk->nil", R, C[:n], R) - Cr[:n]).max()) < 1e-10
    assert float(jnp.abs(C).max()) > 1e-4


def test_forces_in_a_field(model):
    rung, p = model
    rf = replace(rung, field_on_permanent=True)
    st = structure(flexed(3, 7))
    b = one(st)
    e = jnp.array([0.0, 0.01, 0.02])
    bE = {**b, "E_ext": e}
    E, F = FX.flexible_energy_forces(p, rf, bE, SA)
    en = lambda x: M.energy_single(p, rf, FX.flexible_batch(bE, SA, x, p, rf))[0]      # noqa: E731
    x = b["positions"]
    for i, c in ((1, 0), (4, 2), (8, 1)):
        h = 1e-4
        v = [float(en(x.at[i, c].add(k * h))) for k in (2, 1, -1, -2)]
        fd = -(-v[0] + 8 * v[1] - 8 * v[2] + v[3]) / (12 * h)
        assert abs(fd - float(F[i, c])) < 1e-8
    # the field's forces change with alpha(geometry): its d alpha / dx times the local field
    _, F0 = FX.flexible_energy_forces(p, rf, bE, SURF)
    _, Fz = FX.flexible_energy_forces(p, rf, b, SA)
    _, F0z = FX.flexible_energy_forces(p, rf, b, SURF)
    assert float(jnp.abs((F - Fz) - (F0 - F0z)).max()) > 1e-9


def test_cell(model):
    rung, p = model
    box = 7.0
    pos = flexed(8, 11, box=box, cell=True)
    rc = in_cell(rung, A2B(np.eye(3) * box))
    b = one(structure(pos, np.eye(3) * box))
    E, F = FX.flexible_energy_forces(p, rc, b, SA)
    E0, F0 = FX.flexible_energy_forces(p, rc, b, SURF)
    assert np.isfinite(float(E)) and bool(jnp.all(jnp.isfinite(F))) and abs(float(E) - float(E0)) > 1e-9
    br = one(structure(rigidified(pos), np.eye(3) * box))
    assert abs(float(FX.flexible_energy_forces(p, rc, br, SA)[0]) - float(FX.flexible_energy_forces(p, rc, br, SURF)[0])) \
        < 1e-12
    eps = M.dielectric_inf(p, rc, FX.flexible_batch(b, SA, params=p, rung=rc))
    eps0 = M.dielectric_inf(p, rc, FX.flexible_batch(b, SURF))
    assert float(jnp.abs(eps - eps0).max()) > 1e-6


def test_needs_params_and_training_loss(model):
    rung, p = model
    st = structure(flexed(2, 13))
    with pytest.raises(ValueError):
        FX.flexible_batch(one(st), SA)
    st.energy, st.forces = 0.0, np.zeros((st.n_atoms, 3))
    sums = T.make_loss_sums(rung, 1.0, 1.0, "atomic", SA)
    bb = pad_batch([st], n_freq=rung.K)
    g = jax.grad(lambda q: sum(sums(q, bb)[i] for i in (0, 2)))(p)
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(g))
    assert MO.R0 > 0
