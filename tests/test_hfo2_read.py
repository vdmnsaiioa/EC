"""baselines/mace/hfo2_read.py's Born charges, on a tiny untrained uiu: LES's own routine word for word; the free one
against differences of the dipole of a cluster; the free one does not know the cell's size, and LES's comes to it as the
cell grows, its error falling as one over the length squared.  Runs where torch, les and mace-torch are installed."""
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("les")
pytest.importorskip("mace")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "baselines", "mace")]
from test_les_patch import les_args                                                    # noqa: E402
from test_les_uiu import BACKBONES, build, calculator                                  # noqa: E402

import hfo2_read as RD                                                                 # noqa: E402

A = 6.4


@pytest.fixture
def crystal(tmp_path, monkeypatch):
    """(a tiny uiu that knows O and H, positions, cell, which are O): a shaken cubic cell of 3 O and 6 H."""
    from ase import Atoms
    monkeypatch.setattr(RD, "atoms_of", lambda x, cell, hf: Atoms(numbers=np.where(hf, 8, 1), positions=x, cell=cell,
                                                                  pbc=True))
    calc, rng = calculator(build(les_args("les_uiu.yaml"), *BACKBONES["r45"]), tmp_path), np.random.default_rng(1)
    x = np.array([[i, j, k] for i in range(3) for j in range(3) for k in range(1)], float) * A / 3 + 0.4
    x[:, 2] += np.tile([0.0, 2.1, 4.2], 3)
    return calc, x + 0.15 * rng.normal(size=x.shape), np.eye(3) * A, np.arange(9) % 3 == 0


def repeated(x, cell, hf, m):
    g = np.stack(np.meshgrid(*[np.arange(v) for v in m], indexing="ij"), -1).reshape(-1, 3) @ cell
    return (x + g[:, None]).reshape(-1, 3), cell * np.array(m)[:, None], np.tile(hf, len(g))


def test_les_own_routine(crystal):
    calc, x, cell, hf = crystal
    batch = calc._atoms_to_batch(RD.atoms_of(x, cell, hf)).to_dict()
    Z = calc.models[0](batch, compute_force=False, compute_stress=False, compute_bec=True)["BEC"].detach().numpy()
    Z = (Z.sum(1) if Z.ndim == 4 else Z).transpose(1, 0, 2)
    assert np.allclose(RD.born(calc, x, cell, hf, as_les=True), Z, atol=1e-10) and np.abs(Z).max() > 1e-3


def test_the_free_one_is_the_dipoles_slope(crystal):
    """a cluster alone in a box: differences of its dipole, across a film with the charges less their mean, else as seen
    from the atom that moves, the own charge less the mean either way."""
    calc, x, _, hf = crystal
    cell, h = np.eye(3) * 30.0, 1e-4
    Z, Zf = RD.born(calc, x + 10, cell, hf), RD.born(calc, x + 10, cell, hf, film=True)
    mean = float(RD.latent(calc, RD.atoms_of(x + 10, cell, hf))[1].detach().mean())
    for i, d in ((0, 0), (4, 2), (7, 1)):
        M, far = [], (x + 10)[i]
        for s in (h, -h):
            y = x + 10
            y[i, d] += s
            _, q, u = RD.latent(calc, RD.atoms_of(y, cell, hf))
            q, u = q.detach().numpy()[:, None], u.detach().numpy()
            M.append([(q * (y - far) + u).sum(0), ((q - q.mean()) * y + u).sum(0)])
        near, less = (np.array(M[0]) - np.array(M[1])) / (2 * h)
        assert np.allclose(Z[:, i, d], near - mean * np.eye(3)[d], atol=1e-6)
        assert np.allclose(Zf[:, i, d], [*Z[:2, i, d], less[2]], atol=1e-6)


def test_only_les_knows_the_cells_size(crystal):
    calc, x, cell, hf = crystal
    Z = RD.born(calc, x, cell, hf)
    big = repeated(x, cell, hf, (2, 1, 1))
    assert np.allclose(RD.born(calc, *big)[:, :9], Z, atol=1e-7)
    off = [np.abs(RD.born(calc, *repeated(x, cell, hf, (m, 1, 1)), as_les=True)[0, :9] - Z[0]).max() for m in (1, 2, 4)]
    assert off[0] > 1e-4 and off[1] / off[2] == pytest.approx(4, rel=0.15) and off[0] > 2.5 * off[1]
