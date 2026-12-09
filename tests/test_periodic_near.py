"""v0.0.52: the range-separated response in a cell (model._near_response with Rung.periodic; periodic.near_sources_pbc).
The near term in a cell is the open one's on the cell's environment: a cluster in a large cell is the open cluster; a
cell's per-atom term is its central copy's in an open replica (first order, where nothing couples beyond the taper);
a supercell has the cell's term twice; it does not move when a molecule is wrapped or every atom translated; forces
are its gradient; the dipoles and the response to a field do not change; a cell too narrow for its reach is NaN."""
from dataclasses import replace

import numpy as np
import jax
import jax.numpy as jnp

import sseft  # noqa: F401  (x64)
from sseft import model as M
from sseft.mbpol import random_box
from sseft.units import ang_to_bohr as A2B
from test_periodic import frozen, switched_on, water_structure, one, in_cell


def rs_rung(r_cut=3.0, mutual=-1, on=3.0, off=4.5):
    """E3's frozen model with the range-separated response (job 20's taper is 5-6 A at r_c = 6 A), here E_0 at 3 A and
    the near molecules weighted whole over 3-4.5 A, so that small cells (at least 9 A) hold it and a neighbour's three
    sites can all lie inside the taper."""
    return replace(frozen(r_cut=r_cut), name="rs", bf_mutual=mutual, bf_near_on=A2B(on), bf_near_off=A2B(off))


def cell_waters(n=6, L=9.5, seed=5):
    return random_box(n, np.eye(3) * L, np.random.default_rng(seed), min_oo=2.6, min_any=1.6)


def near(params, rung, b):
    E, aux = M.energy_single(params, rung, b)
    return E, aux


def test_cluster_in_a_large_cell_is_the_open_cluster():
    rung = rs_rung()
    params = switched_on(rung, key=7)
    pos = cell_waters(6, 9.5, 3)
    pos = pos - pos.mean(0) + 10.0
    bo = one(water_structure(pos))
    _, ao = jax.jit(lambda bb: M._total_energy(params, rung, bb, bb["mask"], subtract_atoms=False))(bo)
    bc = one(water_structure(pos, np.eye(3) * 20.0))
    rc = in_cell(rung, np.asarray(bc["cell"]), 4.0)
    _, ac = jax.jit(lambda bb: near(params, rc, bb))(bc)
    assert abs(float(ao["E_bf_near"])) > 1e-6
    np.testing.assert_allclose(np.asarray(ac["eps_bf_near"]), np.asarray(ao["eps_bf_near"]), rtol=1e-10, atol=1e-14)


def test_cell_is_its_central_copy_in_an_open_replica():
    """first order (bf_mutual 0): each atom's near term depends on its environment within the taper alone, so the cell's
    is its central copy's in the 3x3x3 open replica."""
    L = 9.5
    rung = rs_rung(mutual=0)
    params = switched_on(rung, key=8)
    pos = cell_waters(6, L, 5)
    shifts = [np.array([i, j, k]) * L for i in (0, -1, 1) for j in (0, -1, 1) for k in (0, -1, 1)]   # central first
    rep = np.concatenate([pos + s for s in shifts])
    bo = one(water_structure(rep))
    _, ao = jax.jit(lambda bb: M._total_energy(params, rung, bb, bb["mask"], subtract_atoms=False))(bo)
    bc = one(water_structure(pos, np.eye(3) * L))
    rc = in_cell(rung, np.asarray(bc["cell"]), 4.0)
    _, ac = jax.jit(lambda bb: near(params, rc, bb))(bc)
    n = len(pos)
    assert np.abs(np.asarray(ac["eps_bf_near"])).max() > 1e-7
    np.testing.assert_allclose(np.asarray(ac["eps_bf_near"])[:n], np.asarray(ao["eps_bf_near"])[:n], rtol=1e-9,
                               atol=1e-14)


def test_supercell_wrapping_translation_and_forces():
    """self-consistent (bf_mutual -1): a 2x1x1 supercell has twice the cell's near term and energy; wrapping a hydrogen
    across a face or translating every atom changes neither; forces against differences."""
    L = 9.5
    rung = rs_rung()
    params = switched_on(rung, key=9)
    pos = cell_waters(6, L, 5)
    b = one(water_structure(pos, np.eye(3) * L))
    rc = in_cell(rung, np.asarray(A2B(np.diag([2 * L, L, L]))), 4.0)
    E1, a1 = near(params, rc, b)
    assert abs(float(a1["E_bf_near"])) > 1e-7
    sup = np.concatenate([pos, pos + np.array([L, 0, 0])])
    E2, a2 = near(params, rc, one(water_structure(sup, np.diag([2 * L, L, L]))))
    np.testing.assert_allclose(float(a2["E_bf_near"]), 2 * float(a1["E_bf_near"]), rtol=1e-10)
    np.testing.assert_allclose(float(E2), 2 * float(E1), rtol=1e-10)
    p3 = pos.copy(); p3[1] += np.array([L, 0, 0])
    p4 = (pos + np.array([0.37, -2.1, 5.3])) % L
    for p in (p3, p4):
        E, a = near(params, rc, one(water_structure(p, np.eye(3) * L)))
        np.testing.assert_allclose(float(a["E_bf_near"]), float(a1["E_bf_near"]), rtol=1e-10)
        np.testing.assert_allclose(float(E), float(E1), rtol=1e-10)
    _, F = jax.jit(lambda bb: M.energy_forces_single(params, rc, bb))(b)
    Ef = jax.jit(lambda x: M.energy_single(params, rc, {**b, "positions": x})[0])
    h = 1e-5
    for i, c in [(0, 0), (4, 1), (17, 2)]:
        v = [float(Ef(b["positions"].at[i, c].add(k * h))) for k in (2, 1, -1, -2)]
        fd = -(-v[0] + 8 * v[1] - 8 * v[2] + v[3]) / (12 * h)
        assert abs(fd - float(F[i, c])) < 1e-6 * abs(fd) + 1e-9, (i, c, fd, float(F[i, c]))


def test_dipoles_and_field_response_unchanged_in_a_cell():
    """no external field enters the near term: the cell's induced dipole and its derivative in a uniform field (the
    clamped-nuclei dielectric) are the base model's."""
    L = 9.5
    rs = rs_rung()
    base = replace(rs, bf_near_on=0.0, bf_near_off=0.0)
    params = switched_on(rs, key=10)
    b = one(water_structure(cell_waters(6, L, 6), np.eye(3) * L))
    out = []
    for rg in (base, rs):
        rc = in_cell(rg, np.asarray(b["cell"]), 4.0)
        g = lambda ext, rc=rc: M.whole_induced_dipole(params, rc, {**b, "E_ext": ext})
        z = jnp.zeros(3)
        out.append((np.asarray(g(z)), np.asarray(jax.jacfwd(g)(z))))
    np.testing.assert_allclose(out[1][0], out[0][0], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(out[1][1], out[0][1], rtol=1e-12, atol=1e-12)


def test_a_cell_narrower_than_the_reach_is_nan():
    """the near term's minimum image holds in cells at least 2 bf_near_off wide: E_0's reach of 3 A with the near taper
    out to 4.5 A needs 9 A; an 8.5 A cell is NaN (E_0 alone would take it), a 9.2 A cell is not."""
    rung = rs_rung()
    params = switched_on(rung, key=11)
    for L, ok in ((8.5, False), (9.2, True)):
        b = one(water_structure(cell_waters(3, L, 2), np.eye(3) * L))
        E, _ = near(params, in_cell(rung, np.asarray(b["cell"]), 4.0), b)
        assert bool(np.isfinite(float(E))) == ok, (L, float(E))
