"""v0.0.54: D3's C6 and C8 as the dispersion bands' pins (sseft.water.d3_dispersion_pins, pin_d3_dispersion)."""
import json
import os

import numpy as np
import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

from sseft import water as W, kernels as kn, bands as B             # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PINS = os.path.join(REPO, "results", "e4_a1", "pins.json")
D3 = json.load(open(PINS))["d3"]
PAIRS = {(8, 8): "O-O", (8, 1): "O-H", (1, 8): "O-H", (1, 1): "H-H"}


@pytest.mark.parametrize("K,omega0", [(8, 0.3), (4, 0.3), (12, 0.5)])
def test_pair_coefficients_exact(K, omega0):
    a1, a2, rep = W.d3_dispersion_pins(D3, K, omega0)
    _, w = kn.casimir_polder_grid(K, omega0)
    s6, s8 = D3["damping"]["zero"]["s6"], D3["damping"]["zero"]["s8"]
    assert (s6, s8) == (1.0, 0.792)
    for (i, j), p in PAIRS.items():
        assert float(kn.c6_from_alpha(a1[i], a1[j], w)) == pytest.approx(s6 * D3["c6_au"][p], rel=1e-12)
        assert float(kn.c8_from_alpha(a1[i], a2[i], a1[j], a2[j], w)) == pytest.approx(s8 * D3["c8_au"][p], rel=1e-12)
    assert rep["c6_max_rel_error"] < 1e-12 and rep["c8_max_rel_error"] < 1e-12


def _monomer(shift):
    r, th = 0.9572, np.deg2rad(104.52)
    P = np.array([[0, 0, 0], [r * np.sin(th / 2), 0, r * np.cos(th / 2)], [-r * np.sin(th / 2), 0, r * np.cos(th / 2)]])
    return P + np.asarray(shift, float)


@pytest.mark.parametrize("R", [12.0, 20.0, 30.0])
def test_far_pair_is_d3s_tail(R):
    """two monomers R apart (A): the pinned bands' energy is D3's own far tail, -sum (s6 C6/r^6 + s8 C8/r^8), where
    the bands' kernels and D3's zero damping are both 1."""
    st = [W.water_structure(np.concatenate([_monomer([0, 0, 0]), _monomer([0.3, -0.7, R])]), pinned_q=False)]
    W.pin_d3_dispersion(st, D3, 8, 0.3)
    s = st[0]
    X = np.asarray(s.positions, float)                                           # bohr
    Z = [int(z) for z in s.numbers]
    D = X[:, None, :] - X[None, :, :]
    r = np.sqrt((D ** 2).sum(-1)) + np.eye(6)
    inter = np.zeros((6, 6), bool)
    inter[:3, 3:] = inter[3:, :3] = True
    _, w = kn.casimir_polder_grid(8, 0.3)
    l = W.ang_to_bohr(0.75)
    E = float(B.dispersion_band(jnp.asarray(s.pinned["alpha"]), w, jnp.asarray(r), jnp.asarray(inter), l)
              + B.dispersion8_band(jnp.asarray(s.pinned["alpha"]), jnp.asarray(s.pinned["alpha2"]), w, jnp.asarray(r),
                                   jnp.asarray(inter), l))
    s6, s8 = D3["damping"]["zero"]["s6"], D3["damping"]["zero"]["s8"]
    ref = -sum(s6 * D3["c6_au"][PAIRS[(Z[i], Z[j])]] / r[i, j] ** 6 + s8 * D3["c8_au"][PAIRS[(Z[i], Z[j])]] / r[i, j] ** 8
               for i in range(3) for j in range(3, 6))
    assert E == pytest.approx(ref, rel=1e-9)


def test_pins_shape_and_species():
    st = [W.water_structure(_monomer([0, 0, 0]), pinned_q=False)]
    W.pin_rigid_site_model(st, [0.0, 0.55, 0.55, -1.1], 0.4, 8, 0.3)            # MB-pol's C6 first ...
    W.pin_d3_dispersion(st, D3, 8, 0.3)                                           # ... replaced by D3's, C8 added
    assert st[0].pinned["alpha"].shape == (3, 8) and st[0].pinned["alpha2"].shape == (3, 8)
    np.testing.assert_array_equal(st[0].pinned["alpha"][1], st[0].pinned["alpha"][2])
    bad = W.water_structure(_monomer([0, 0, 0]), pinned_q=False)
    bad.numbers = np.array([8, 1, 11])
    with pytest.raises(ValueError, match="O and H"):
        W.pin_d3_dispersion([bad], D3)


def test_not_positive_definite_raises():
    d3 = json.loads(json.dumps(D3))
    d3["c6_au"]["O-H"] = 6.0                                                      # 36 > 10.41 x 3.09
    with pytest.raises(ValueError, match="positive definite"):
        W.d3_dispersion_pins(d3)
