"""baselines/mace/b3_predict.py on tiny untrained models and toy films: what a file holds for each kind of model, that a
finished one is skipped, and that a set cut later is read.  Runs where torch, les and mace-torch are installed."""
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
from test_les_patch import BASE, les_args                                              # noqa: E402
from test_les_sc import model as together                                              # noqa: E402
from test_les_uiu import BACKBONES, build                                              # noqa: E402
from test_train_resp import neutral                                                    # noqa: E402

sys.path[:0] = [os.path.join(os.path.dirname(HERE), "scripts"), BASE]
import phaseb_interface as B3                                                          # noqa: E402

spec = importlib.util.spec_from_file_location("b3_predict", os.path.join(BASE, "b3_predict.py"))
BP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(BP)


def test_files(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(B3.FD, "DATA", str(tmp_path))
    monkeypatch.setattr(B3, "SLABS", str(tmp_path / "b3_slabs.npz"))
    monkeypatch.setattr(B3, "FILMS", {1: (4, 6.7), 2: (8, 9.5)})
    side = np.array([6.6, 6.6])

    def cut(film):
        Ls = np.r_[side, 3.1 * film + B3.GAP]
        P = np.stack([B3.film_start(film, Ls, 5 + u).reshape(-1, 3) for u in range(2)])
        np.savez(B3.slabs_file(film), positions=P, cell=np.diag(Ls))
        return P
    with pytest.raises(SystemExit):                                                     # nothing cut yet
        monkeypatch.setattr(sys, "argv", ["b3_predict.py", "x.model"])
        BP.main()
    cut(1)
    paths = {k: str(tmp_path / f"fs_both_{k}_s0_stagetwo.model") for k in ("uiun", "uiu", "uiunsc")}
    torch.save(neutral(), paths["uiun"])
    torch.save(together(scale=8.0), paths["uiunsc"])
    torch.save(build(les_args("les_uiu.yaml"), *BACKBONES["r6"]), paths["uiu"])
    argv = ["b3_predict.py", *paths.values(), "--out_dir", str(tmp_path / "o"), "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", argv)
    BP.main()
    z, u, w = (np.load(tmp_path / "o" / f"fs_both_{k}_s0_stagetwo.npz") for k in paths)
    assert not z["isolated"] and not u["isolated"] and w["isolated"] and w["film1_exact"].shape == (2, 2, 12, 3)
    assert np.abs(w["film1_dP"] - w["film1_wide_dP"]).max() < 2e-3 * np.abs(w["film1_dP"]).max()       # alone in both
    for x in (z, u):
        assert x["film1_E"].shape == (2,) and x["film1_F"].shape == x["film1_dP"].shape == (2, 12, 3)
        assert x["film1_wide_dP"].shape == (2, 12, 3) and x["film1_Z"].shape == (2, 12, 3, 3) and bool(x["les_induced"])
        assert x["film1_alpha"].shape == (2, 3, 3) and float(x["wide_gap"]) == 40.0
    assert z["film1_exact"].shape == (2, 2, 12, 3) and "film1_exact" not in u.files
    assert np.abs(z["film1_exact"].sum(2)).max() < 1e-9                               # neutral molecules: no net charge
    capsys.readouterr()
    BP.main()
    assert capsys.readouterr().out.count("written already") == 3
    P = cut(2)
    BP.main()                                                                          # a set cut later: read again
    y = np.load(tmp_path / "o" / "fs_both_uiun_s0_stagetwo.npz")
    assert y["film2_F"].shape == (2, 24, 3) and np.allclose(y["film1_E"], z["film1_E"])
    # wide_: the film's own box with more vacuum
    from mace.calculators import MACECalculator
    from a3_periodic import atoms_cell
    c = MACECalculator(model_paths=paths["uiun"], device="cpu", default_dtype="float64", compute_stress=False)
    at = atoms_cell(*BP.SR.widened(P[0], np.diag(np.r_[side, 21.2]), B3.GAP, BP.SR.WIDE))
    d = BP.SR.slab_derivative(c.models[0], c, at)
    assert np.allclose(d[0], y["film2_wide_dP"][0], atol=1e-10)
