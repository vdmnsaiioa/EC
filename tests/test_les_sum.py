"""scripts/les_sum.py: its sum is LES's own at both cut-offs, charges and dipoles; the same cluster comes out lower in a
box than in the open at LES's default and not at the finer one, which is what the script is about; and the line through
the runs.  The first two run where torch and les are installed."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
import les_sum as LS                                                                   # noqa: E402

sys.path.pop(0)                                                        # baselines/mace has a phaseb_read.py as well


def cluster(n=6, seed=2):
    """(q, u, x) of n toy waters: neutral, random dipoles."""
    rng = np.random.default_rng(seed)
    O = np.array([[i, j, k] for i in range(2) for j in range(2) for k in range(2)][:n]) * 3.0
    O = O + 0.2 * rng.normal(size=(n, 3))
    v = rng.normal(size=(n, 2, 3))
    H = O[:, None] + 0.96 * v / np.linalg.norm(v, axis=-1, keepdims=True)
    x = np.concatenate([O[:, None], H], 1).reshape(-1, 3)
    return np.tile([-0.8, 0.4, 0.4], n), 0.08 * rng.normal(size=(3 * n, 3)), x


def les_energy(q, u, x, cell, dl):
    torch = pytest.importorskip("torch")
    ewald = pytest.importorskip("les.module.ewald")
    t = [torch.tensor(np.asarray(v, float), dtype=torch.float64) for v in (q, x, u)]
    c = None if cell is None else torch.tensor(cell, dtype=torch.float64)[None]
    return float(ewald.Ewald(sigma=1.0, dl=dl)(q=t[0], r=t[1], cell=c, u=t[2])[0])


def test_the_sum_is_les_own():
    q, u, x = cluster()
    cell = np.array([[9.0, 0, 0], [1.0, 10, 0], [0, 0.5, 12]])
    for dl in (LS.COARSE, LS.FINE):
        assert LS.energy(q, u, x, cell, dl) == pytest.approx(les_energy(q, u, x, cell, dl), abs=2e-5)


def test_a_cluster_is_lower_in_a_box():
    q, u, x = cluster()
    L, n = 40.0, len(q) // 3
    alone, M = les_energy(q, u, x, None, 2.0), q @ x + u.sum(0)
    images = 2 * np.pi * LS.K_E * M @ M / (3 * L ** 3)                                   # of a cube, to leading order
    off = {dl: 1000 * (LS.energy(q, u, x + 15, np.eye(3) * L, dl) + images - alone) / n for dl in (LS.COARSE, LS.FINE)}
    assert off[LS.COARSE] < -5 and abs(off[LS.FINE]) < 0.05, off


def test_the_line_through_the_runs():
    t = np.array([-5.0, -12.0, -17.0, -19.0])
    c, b, left, before = LS.follows(t, 1.1 * t)
    assert c == pytest.approx(1) and b == pytest.approx(1.1) and left < 1e-9 < before
