"""baselines/mace/resp_read.py (notes/interface-comparison.md section 7) on tiny models: the exact Born charges are the
published formula's in a wide box and not in a small one, what a file holds, and which weight is kept.  Runs where
torch, les and mace-torch are installed; skipped elsewhere."""
import copy
import importlib.util
import json
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("les")
pytest.importorskip("mace")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_les_patch import BASE, _toy_labels, atoms, les_args, waters                  # noqa: E402
from test_les_uiu import BACKBONES, build                                              # noqa: E402
from test_train_resp import labels, neutral                                            # noqa: E402

sys.path[:0] = [os.path.join(os.path.dirname(HERE), "scripts"), BASE]                  # phaseb_read is scripts'
import ours_c as OC                                                                    # noqa: E402
import phaseb_read as PR                                                               # noqa: E402
import train_resp as TR                                                                # noqa: E402

spec = importlib.util.spec_from_file_location("resp_read", os.path.join(BASE, "resp_read.py"))
RR = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RR)


def cells(L, n=2):
    """n toy cells of 8 waters, the molecules cut by the box's faces, side L."""
    P = np.stack([waters(8, spacing=3.1, seed=50 + i, jitter=0.1) + 0.3 for i in range(n)])
    return {"positions": P - np.floor(P / L) * L, "cell": np.eye(3) * L, "eps": np.ones(n, bool)}


def test_exact_born_against_the_published_formula(tmp_path):
    from ase import Atoms
    from mace.calculators import MACECalculator
    p, d = str(tmp_path / "n.model"), {}
    m = neutral(seed=2)
    torch.save(m, p)
    calc = MACECalculator(model_paths=p, device="cpu", default_dtype="float64", compute_stress=False)
    for L in (6.2, 60.0, 120.0):
        c = cells(L)
        Z = RR.exact_born(calc.models[0], c, "cpu")
        assert Z.shape == (2, 24, 3, 3) and np.abs(Z.sum(1)).max() < 1e-9
        at = Atoms("OHH" * 8, positions=c["positions"][0], cell=c["cell"], pbc=True)
        out = calc.models[0](calc._atoms_to_batch(at).to_dict(), compute_force=False, compute_stress=False,
                             compute_bec=True)
        d[L] = np.abs(out["BEC"].detach().numpy().sum(1) - Z[0]).max() / np.abs(Z[0]).max()
    assert d[6.2] > 5 * d[60.0] and d[120.0] == pytest.approx(d[60.0] / 4, rel=0.1)              # goes as (dz / L)^2


def test_file(tmp_path, monkeypatch):
    from ase.io import write
    monkeypatch.setattr(PR, "test_cells", lambda path=None: cells(6.2))
    monkeypatch.setattr(OC, "DROPS", (4, 12))
    D = OC.drops(PR.test_cells())
    assert [n for n, _ in D] == [4, 12] * 2 and D[1][1].shape == (36, 3)
    oh = np.linalg.norm(D[1][1].reshape(-1, 3, 3)[:, 1:] - D[1][1].reshape(-1, 3, 3)[:, :1], axis=-1)
    assert oh.max() < 1.2                                                              # the molecules are whole
    lab, val, m = str(tmp_path / "r.npz"), str(tmp_path / "valid.extxyz"), neutral()
    labels(lab, m)
    write(val, _toy_labels([atoms(waters(n, seed=20 + n)) for n in (2, 3)]))
    p = [str(tmp_path / f"fs_both_{x}_s0_stagetwo.model") for x in ("uiunr10", "uiu")]
    torch.save(m, p[0])
    torch.save(build(les_args("les_uiu.yaml"), *BACKBONES["r6"]), p[1])
    monkeypatch.setattr(sys, "argv", ["resp_read.py", *p, "--out_dir", str(tmp_path / "o"), "--labels", lab, "--valid",
                                      val, "--device", "cpu"])
    RR.main()
    z, u = (np.load(tmp_path / "o" / os.path.basename(x).replace(".model", ".npz")) for x in p)
    assert z["exact_Z"].shape == (2, 24, 3, 3) and z["drop_alpha"].shape == (4, 3, 3) and float(z["valid_F"]) > 0
    assert float(z["held_loss"]) < 1e-18 and float(z["fit_Z"]) < 1e-9 and int(z["fit_clusters"]) == 4
    assert "drop_alpha" in u.files and "exact_Z" not in u.files and str(u["les_neutral"]) == "none"
    turned = copy.deepcopy(m)                                   # every charge and dipole the other way: the same energy
    turned.les_output_scale *= -1
    r = TR.Response(lab, turned, "cpu")
    assert r.errors(turned, False)["loss"] > 1
    r.sign = -1.0
    assert r.errors(turned, False)["loss"] < 1e-18
    O = lambda y: np.trace(y[:, 0::3], axis1=2, axis2=3).mean()                                       # noqa: E731, E741
    assert float(z["charge_sign"]) == (-1 if O(z["exact_Z"]) > 0 else 1) == 1
    one = TR.latents(m(TR.Batches([(D[0][1], None)], m)([0], "cpu").to_dict(), compute_force=False), 12)[2]
    assert np.allclose(z["drop_alpha"][0], one.detach().numpy().sum(0) * TR.K_E)


@pytest.mark.parametrize("loss, force, kept", [
    ((0.02, 0.01), (0.010, 0.0105), "100"), ((0.01, 0.02), (0.020, 0.0100), "100"),
    ((0.02, 0.01), (0.010, 0.0120), "10"), ((0.01, 0.02), (0.010, 0.0200), "10")])
def test_keep(tmp_path, loss, force, kept):
    f = [tmp_path / f"fs_both_uiunr{w}_s0_stagetwo.npz" for w in RR.WEIGHTS]
    np.savez(f[0], held_loss=loss[0], valid_F=force[0])
    assert RR.keep(str(tmp_path)) is None
    np.savez(f[1], held_loss=loss[1], valid_F=force[1])
    assert RR.keep(str(tmp_path)) == kept and json.load(open(tmp_path / "kept.json"))["weight"] == kept
