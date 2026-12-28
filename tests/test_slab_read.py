"""baselines/mace/slab_read.py on a tiny untrained uiu model and toy slabs: what it writes, and that a slab's latent
Born charges along the normal are linear in 1/V, which scripts/interface_read.py uses to take the box's own field out;
with the dipoles solved together (les_sc.py), that a slab reads the same in every box.
Runs where torch, les and mace-torch are installed (the mace-les / mace-polar envs); skipped elsewhere."""
import importlib.util
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("les")
pytest.importorskip("mace")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "baselines", "mace"))
from test_les_patch import BASE, les_args, waters                                      # noqa: E402
from test_les_uiu import BACKBONES, build                                              # noqa: E402


@pytest.fixture(scope="module")
def SR():
    spec = importlib.util.spec_from_file_location("slab_read", os.path.join(BASE, "slab_read.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


L = 6.2


def toy_slabs(SR, tmp_path, monkeypatch):
    """A3's files with toy slabs and cells in them, slab_read.py turned to them."""
    bulk = np.stack([waters(8, spacing=3.1, seed=s, jitter=0.1) + 0.8 for s in range(8)])
    gap = np.array([15.0] * 8 + [9.0, 24.0, 9.0, 24.0])
    frame = np.array([*range(8), 3, 3, 2, 2])
    np.savez(tmp_path / "slabs.npz", unit=np.arange(12), frame=frame, gap=gap,
             positions=np.stack([bulk[f] + [0, 0, g / 2] for f, g in zip(frame, gap)]),
             cell=np.stack([np.diag([L, L, L + g]) for g in gap]))
    np.savez(tmp_path / "bulk.npz", positions=bulk, cell=np.eye(3) * L, frame=np.arange(8))
    monkeypatch.setattr(SR, "SLABS", str(tmp_path / "slabs.npz"))
    monkeypatch.setattr(SR, "BULK", str(tmp_path / "bulk.npz"))
    monkeypatch.setattr(SR, "N_BULK", 2)
    return bulk


def test_slab_read(SR, tmp_path, monkeypatch):
    bulk = toy_slabs(SR, tmp_path, monkeypatch)
    p = str(tmp_path / "toy_s0_stagetwo.model")
    torch.save(build(les_args("les_uiu.yaml"), *BACKBONES["r6"]), p)
    SR.read(p, str(tmp_path / "out" / "toy.npz"), "cpu")
    z = np.load(tmp_path / "out" / "toy.npz")
    assert z["slab_E"].shape == (12,) and z["slab_F"].shape == (12, 24, 3) and z["bulk_E"].shape == (2,)
    assert z["slab_Z"].shape == (12, 24, 3, 3) and z["wide_dP"].shape == (8, 24, 3)
    assert z["bulk_alpha"].shape == (2, 3, 3) and z["bulk_Z"].shape == (2, 24, 3, 3)
    assert bool(z["les_induced"]) and str(z["les_neutral"]) == "none" and z["slab_u"].shape == (12, 24, 3)
    assert not bool(z["isolated"])
    assert z["bulk_volume"] == pytest.approx(L ** 3)
    # along z the box's own field: linear in 1/V.  Frame 3's Born charges at 24 A from those at 15 and 40 A
    v = lambda g: 1 / (L * L * (L + g))                                                               # noqa: E731
    a, w, mid = z["slab_dP"][3], z["wide_dP"][3], z["slab_dP"][9]
    line = a + (w - a) * (v(24.0) - v(15.0)) / (v(40.0) - v(15.0))
    assert np.abs(w - a).max() > 1e-7                                                                 # there is one
    assert np.abs(line - mid).max() < 0.05 * np.abs(w - a).max()
    # the derivative itself, against differences of the latent dipole
    from mace.calculators import MACECalculator
    from a3_periodic import atoms_cell
    calc = MACECalculator(model_paths=p, device="cpu", default_dtype="float64", compute_stress=False)
    s, h = np.load(tmp_path / "slabs.npz"), 1e-4
    for i, j in ((0, 2), (4, 0), (7, 1)):
        P = []
        for sg in (1, -1):
            x = s["positions"][3].copy()
            x[i, j] += sg * h
            _, q, u = SR.slab_derivative(calc.models[0], calc, atoms_cell(x, s["cell"][3]))
            P.append((q - q.mean()) @ x[:, 2] + u[:, 2].sum())
        assert z["slab_dP"][3][i, j] == pytest.approx((P[0] - P[1]) / (2 * h), abs=1e-7)
    pos, cell = SR.widened(bulk[0] + [0, 0, 7.5], np.diag([L, L, L + 15]), 15.0, 40.0)
    assert cell[2, 2] == pytest.approx(L + 40) and np.allclose(pos, bulk[0] + [0, 0, 20.0])
    SR.main.__globals__["sys"].argv = ["slab_read.py", p, "--out_dir", str(tmp_path / "again"), "--device", "cpu"]
    SR.main()
    assert os.path.exists(tmp_path / "again" / "toy_s0_stagetwo.npz")


def test_dipoles_solved_together(SR, tmp_path, monkeypatch):
    from test_les_sc import model
    toy_slabs(SR, tmp_path, monkeypatch)
    p = str(tmp_path / "toy.model")
    torch.save(model(seed=2, scale=8.0), p)
    SR.read(p, str(tmp_path / "toy.npz"), "cpu")
    z = np.load(tmp_path / "toy.npz")
    assert bool(z["isolated"]) and str(z["les_neutral"]) == "molecule"
    for a, b in ((3, 8), (3, 9), (2, 10), (2, 11)):                                  # a frame at 15 A and at 9 or 24 A
        assert z["slab_E"][a] == pytest.approx(z["slab_E"][b], abs=3e-4)               # LES's k grid is another one
        for k in ("slab_F", "slab_dP", "slab_alpha"):
            x, y = (z[k][i][2, 2] if k == "slab_alpha" else z[k][i] for i in (a, b))
            assert np.abs(x - y).max() < 2e-3 * np.abs(z[k]).max(), k
    assert np.abs(z["slab_dP"][:8] - z["wide_dP"]).max() < 2e-3 * np.abs(z["slab_dP"]).max()
