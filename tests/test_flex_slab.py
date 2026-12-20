"""Phase B's flexible model in a liquid-vapour slab (20 Dec, for B3 and Phase C): the slab's boundary condition
(Rung.slab_dipole_correction, v0.0.53) with v3's model parts: the flexible charges, alpha(geometry) and the
hydrogen-bond charge flux, the response switched on.  Forces against finite differences under a normal field (the field in the vacuum, VASP's EFIELD with the
dipole correction); the field's forces exactly linear in the field (central differences at E and 2E agree: the model's
response is linear, so B3's +-E differences read it without a quadratic part); the energy and forces unchanged when the
slab moves along its normal inside the box or is wrapped in the plane; and the speed bench's flexible supercell."""
import os
import sys
from dataclasses import replace

import numpy as np
import jax
import jax.numpy as jnp
import pytest

import sseft  # noqa: F401  -- float64
from sseft import flexible as FX, model as M, periodic as PB

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from test_flexible import SURF, flexed, frozen, one, structure, switched_on        # noqa: E402
from sseft.units import ang_to_bohr as A2B                                          # noqa: E402

SF = FX.with_alpha_geometry(FX.with_charge_flux(SURF, [4.3, 0.0]))   # v3's: alpha(geometry) and gamma_1 4.33's scale
LA, GAP = 6.5, 9.0                                        # A: the in-plane side, the vacuum


@pytest.fixture(scope="module")
def slab():
    rung = frozen()
    p = switched_on(rung)
    pos = flexed(4, seed=23, box=LA, cell=True)
    pos[:, 2] = pos[:, 2] * 0.7 + 1.0                     # a layer about 5 A thick, inside the box's lower part
    cell = np.diag([LA, LA, LA + GAP])
    st = structure(pos, cell, SF)
    b = one(st)
    cb = A2B(cell)
    rs = replace(rung, periodic=True, ewald_n_max=PB.n_max_for(cb, rung.l1, 4.0), ewald_b_max=4.0,
                 slab_dipole_correction=True)
    f = jax.jit(lambda bb: FX.flexible_energy_forces(p, rs, bb, SF))
    return rung, p, rs, b, pos, cell, f


def test_forces_against_differences_under_a_normal_field(slab):
    rung, p, rs, b, pos, cell, f = slab
    bE = {**b, "E_ext": jnp.array([0.0, 0.0, 0.004])}
    E, F = f(bE)
    assert np.isfinite(float(E)) and np.all(np.isfinite(np.asarray(F)))
    en = lambda x: f({**bE, "positions": x})[0]                                       # noqa: E731
    x = bE["positions"]
    for i, c in ((0, 2), (4, 0), (7, 2), (10, 1)):
        h = 1e-4
        v = [float(en(x.at[i, c].add(k * h))) for k in (2, 1, -1, -2)]
        fd = -(-v[0] + 8 * v[1] - 8 * v[2] + v[3]) / (12 * h)
        assert abs(fd - float(F[i, c])) < 1e-8 + 1e-6 * abs(fd), (i, c, fd, float(F[i, c]))


def test_field_forces_linear(slab):
    _, _, _, b, _, _, f = slab

    def dF(ez):
        fp = f({**b, "E_ext": jnp.array([0.0, 0.0, ez])})[1]
        fm = f({**b, "E_ext": jnp.array([0.0, 0.0, -ez])})[1]
        return np.asarray(fp - fm) / 2
    d1, d2 = dF(0.002), dF(0.004)
    assert np.abs(d1).max() > 1e-6                                      # the field moves the atoms
    assert np.abs(d2 - 2 * d1).max() < 1e-10 * np.abs(d2).max() + 1e-14  # no quadratic or cubic part
    assert np.abs(d1.sum(0)).max() < 1e-10 * np.abs(d1).max() + 1e-14   # neutral molecules: no net field force


def test_moved_along_the_normal_and_wrapped(slab):
    _, _, _, b, pos, cell, f = slab
    bE = {**b, "E_ext": jnp.array([0.0, 0.0, 0.003])}
    E0, F0 = f(bE)
    for shift in (np.array([0.0, 0.0, 2.5]), np.array([3.1, -4.4, 1.0])):
        moved = pos + shift
        moved[:, :2] %= LA                                              # wrapped in the plane: molecules split
        bm = {**bE, "positions": jnp.asarray(A2B(moved))}
        E1, F1 = f(bm)
        assert abs(float(E1) - float(E0)) < 1e-10 * abs(float(E0)) + 1e-13, (float(E1), float(E0))
        assert np.abs(np.asarray(F1) - np.asarray(F0)).max() < 1e-9


def test_speed_bench_flex_supercell(tmp_path):
    import speed_bench as SB
    rng = np.random.default_rng(1)
    L = 12.42
    W = flexed(64, seed=5, box=L, cell=True).reshape(-1, 3, 3)
    W[:5] += np.array([L, -L, 2 * L])                                    # some molecules an image away
    path = tmp_path / "cells.npz"
    np.savez(path, positions=np.stack([W.reshape(-1, 3), W.reshape(-1, 3)]), cell=np.eye(3) * L,
             valid=np.array([True, False]))
    P, cell = SB.flex_supercell((2, 1, 1), 30.0, str(path))
    assert P.shape == (2 * 192, 3) and np.allclose(np.diag(cell), [2 * L, L, L + 30.0])
    X = P.reshape(-1, 3, 3)
    assert np.all(np.linalg.norm(X[:, 1:] - X[:, :1], axis=-1) < 1.6)   # whole molecules
    assert X[:, :, 2].min() > 30.0 / 2 - 1.6 and X[:, :, 2].max() < L + 30.0 / 2 + 1.6
    assert rng is not None
