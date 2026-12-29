"""baselines/mace/large_cell.py's Born charges, on a tiny untrained uiu: LES's own routine word for word; the free one
against differences of the dipole of a cluster; the free one does not know the cell's size, and LES's comes to it as the
cell grows, its error falling as one over the length squared; and the water cells and films read end to end.  Runs where
torch, les and mace-torch are installed."""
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

import large_cell as LC                                                                # noqa: E402

A = 6.4


@pytest.fixture
def crystal(tmp_path):
    """(a tiny uiu that knows O and H, positions, cell, atomic numbers): a shaken cubic cell of 3 O and 6 H."""
    calc, rng = calculator(build(les_args("les_uiu.yaml"), *BACKBONES["r45"]), tmp_path), np.random.default_rng(1)
    x = np.array([[i, j, k] for i in range(3) for j in range(3) for k in range(1)], float) * A / 3 + 0.4
    x[:, 2] += np.tile([0.0, 2.1, 4.2], 3)
    return calc, x + 0.15 * rng.normal(size=x.shape), np.eye(3) * A, np.tile([8, 1, 1], 3)


def repeated(x, cell, kind, m):
    g = np.stack(np.meshgrid(*[np.arange(v) for v in m], indexing="ij"), -1).reshape(-1, 3) @ cell
    return (x + g[:, None]).reshape(-1, 3), cell * np.array(m)[:, None], np.tile(kind, len(g))


def test_les_own_routine(crystal):
    from ase import Atoms
    calc, x, cell, kind = crystal
    batch = calc._atoms_to_batch(Atoms(numbers=kind, positions=x, cell=cell, pbc=True)).to_dict()
    Z = calc.models[0](batch, compute_force=False, compute_stress=False, compute_bec=True)["BEC"].detach().numpy()
    Z = (Z.sum(1) if Z.ndim == 4 else Z).transpose(1, 0, 2)
    assert np.allclose(LC.born(calc, x, cell, kind, as_les=True), Z, atol=1e-10) and np.abs(Z).max() > 1e-3


def test_the_free_one_is_the_dipoles_slope(crystal):
    """a cluster alone in a box: differences of its dipole, across a film with the charges less their mean, else as seen
    from the atom that moves, the own charge less the mean either way."""
    calc, x, _, kind = crystal
    cell, h = np.eye(3) * 30.0, 1e-4
    Z, Zf = LC.born(calc, x + 10, cell, kind), LC.born(calc, x + 10, cell, kind, film=True)
    mean = float(LC.latent(calc, x + 10, cell, kind)[1].detach().mean())
    for i, d in ((0, 0), (4, 2), (7, 1)):
        M, far = [], (x + 10)[i]
        for s in (h, -h):
            y = x + 10
            y[i, d] += s
            _, q, u = LC.latent(calc, y, cell, kind)
            q, u = q.detach().numpy()[:, None], u.detach().numpy()
            M.append([(q * (y - far) + u).sum(0), ((q - q.mean()) * y + u).sum(0)])
        near, less = (np.array(M[0]) - np.array(M[1])) / (2 * h)
        assert np.allclose(Z[:, i, d], near - mean * np.eye(3)[d], atol=1e-6)
        assert np.allclose(Zf[:, i, d], [*Z[:2, i, d], less[2]], atol=1e-6)


def test_only_les_knows_the_cells_size(crystal):
    calc, x, cell, kind = crystal
    Z = LC.born(calc, x, cell, kind)
    big = repeated(x, cell, kind, (2, 1, 1))
    assert np.allclose(LC.born(calc, *big)[:, :9], Z, atol=1e-7)
    off = [np.abs(LC.born(calc, *repeated(x, cell, kind, (m, 1, 1)), as_les=True)[0, :9] - Z[0]).max()
           for m in (1, 2, 4)]
    assert off[0] > 1e-4 and off[1] / off[2] == pytest.approx(4, rel=0.15) and off[0] > 2.5 * off[1]


def test_the_files_end_to_end(crystal, tmp_path, monkeypatch):
    """a model's file: every structure's Born charges, atoms first, then the polarisation's index; read once."""
    calc, x, cell, kind = crystal
    film = cell * np.array([[1], [1], [3]])
    monkeypatch.setattr(LC, "structures", lambda: {"cell": (np.stack([x, x + 0.1]), cell, False),
                                                   "f1": (x[None], film, True)})
    monkeypatch.setattr(sys, "argv", ["large_cell.py", str(tmp_path / "toy.model"), "--out_dir", str(tmp_path / "out"),
                                      "--device", "cpu"])
    LC.main()
    p = tmp_path / "out" / "toy.npz"
    z, when = np.load(p), os.path.getmtime(p)
    assert z["cell_Z"].shape == (2, 9, 3, 3) and z["f1_Z"].shape == (1, 9, 3, 3)
    assert np.allclose(z["cell_Z"][0].transpose(1, 0, 2), LC.born(calc, x, cell, kind), atol=1e-5)
    assert np.allclose(z["cell_Z"][0], z["cell_Z"][1], atol=1e-5)                         # moved as a whole: the same
    assert np.allclose(z["f1_Z"][0].transpose(1, 0, 2), LC.born(calc, x, film, kind, film=True), atol=1e-5)
    LC.main()
    assert os.path.getmtime(p) == when


def test_the_real_structures():
    """the liquid's ten cells and the films, where their positions are."""
    if not os.path.exists(os.path.join(LC.REPO, "data", "e4", "flex", "b3_film1.npz")):
        pytest.skip("the structures are not here")
    S = LC.structures()
    assert S["cell"][0].shape == (10, 192, 3) and [S[f"f{f}"][0].shape for f in (1, 2, 3)] == [
        (4, 48 * f, 3) for f in (1, 2, 3)]
    assert not S["cell"][2] and S["f1"][2] and S["f1"][1][2, 2] > 15
