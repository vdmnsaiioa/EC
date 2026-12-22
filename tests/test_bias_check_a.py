"""bias_check_a's geometry (no MBX needed): rotations, the molecular frame, and the bare rotational Born charges."""
import math
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
import bias_check_a as B  # noqa: E402
from sseft import mbpol as MB  # noqa: E402


def _dipoles():
    D = object.__new__(B.Dipoles)
    D.q = np.array([0.0, 0.57765, 0.57765, -1.1553])
    D.gamma = 0.42671
    D.mass = np.array([15.999, 1.008, 1.008])
    return D


def test_rotation_is_orthogonal_and_small_angle():
    Rm = B.rotation([0.3, -1.0, 0.5], 0.7)
    assert np.allclose(Rm @ Rm.T, np.eye(3), atol=1e-12)
    assert math.isclose(np.linalg.det(Rm), 1.0, abs_tol=1e-12)
    d = 1e-6
    Rs = B.rotation([0, 0, 1], d)
    assert np.allclose(Rs @ np.array([1.0, 0, 0]), [1.0, d, 0], atol=1e-11)


def test_bare_rotation_derivative_is_e_cross_mu():
    D = _dipoles()
    m = MB.monomer_ang()
    rng = np.random.default_rng(3)
    mol = np.stack([m @ B.rotation(rng.normal(size=3), rng.uniform(0, 3)).T + rng.uniform(0, 10, 3)
                    for _ in range(3)])
    mu = D.mol_dipoles(mol)
    assert np.allclose(np.linalg.norm(mu, axis=1), np.linalg.norm(mu[0]), atol=1e-10)
    assert math.isclose(np.linalg.norm(mu[0]) * B.DEBYE_PER_EA, 1.864, abs_tol=2e-3)
    assert B.self_check(D, mol.reshape(-1, 3), None, 1e-3) < 1e-6


def test_molecular_frame():
    m = MB.monomer_ang()
    Rm = B.mol_frame(m.reshape(1, 3, 3))[0]
    assert np.allclose(Rm @ Rm.T, np.eye(3), atol=1e-12)
    assert np.allclose(Rm[2], [0, 0, 1], atol=1e-12)        # the bisector of the harness's monomer is +z
