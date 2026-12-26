"""scripts/interface_read.py (notes/interface-comparison.md) on VASP's slabs and made-up arms: DFT's own check picks the
slabs, a latent-charge model that is DFT's answer up to its scalars reads zero by its recipe and at its best scale, the
box's own field is taken out, and the rule."""
import argparse
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
import interface_read as IR                                                            # noqa: E402
import ours_c as OC                                                                    # noqa: E402
import phaseb_read as PR                                                               # noqa: E402

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(REPO, IR.UNITS.format(0))), reason="no A3 slabs here")


def test_check_and_hydrogens(monkeypatch):
    monkeypatch.chdir(REPO)
    d = {u: IR.dft_check(np.load(IR.UNITS.format(u))) for u in range(8)}
    assert [u for u in d if abs(d[u]) <= IR.CHECK_EA] == [2, 3, 5, 6] and d[0] == pytest.approx(0.0485, abs=1e-3)
    s = np.load(OC.SLABS)
    h = [IR.hydrogens(s["positions"][u], s["cell"][u]) for u in range(8)]
    assert sum(len(a) for a, _ in h) == 58 and all(not set(a) & set(b) for a, b in h)      # B3's note, section 7


def test_the_box_field():
    """dP(V) = own + c (1/V - 1/(A t)) at two boxes gives own back."""
    own, c = np.random.default_rng(0).normal(size=(2, 9, 3))
    A, t = 154.5, 12.43
    f = lambda g: own + c * (1 / (A * (t + g)) - 1 / (A * t))                          # noqa: E731
    assert np.allclose(IR.no_field_inside(f(15.0), f(40.0), A, t, 15.0, 40.0), own, atol=1e-10)


def test_slabs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(REPO)
    out = tmp_path / "fs"
    monkeypatch.setattr(OC, "OUT", str(out))
    monkeypatch.setattr(IR, "OUT", str(out / "read"))
    s = np.load(OC.SLABS)
    T = np.stack([-(IR.unit(u)["f1_forces_eV_A"] - IR.unit(u)["f0_forces_eV_A"]) / IR.FIELD for u in range(8)])
    dmu = np.array([float(IR.unit(u)["f1_dipole_eA"][2] - IR.unit(u)["f0_dipole_eA"][2]) for u in range(8)])
    pad = lambda x: np.concatenate([x, np.zeros((4,) + x.shape[1:])])                 # noqa: E731
    os.makedirs(out / "lr" / "both")
    np.savez(out / "lr" / "both" / "slabs.npz", unit=np.arange(12), slab_Mz=pad(1.05 * T),
             slab_alpha_zz=pad(1.02 * dmu * 14.399645 / IR.FIELD))
    os.makedirs(out / "slabs")
    V, chi = 1920.3, 0.3
    eps_e = IR.EPS_INF / (1 + chi)
    rng, noise = np.random.default_rng(1), np.sqrt(np.mean(T ** 2))

    def arm(name, err):
        d = -(T + err * noise * rng.normal(size=T.shape)) * IR.EPS_INF / np.sqrt(eps_e)      # the sign is arbitrary
        np.savez(out / "slabs" / f"{name}_stagetwo.npz", unit=np.arange(12), gap=s["gap"], slab_dP=pad(d), wide_dP=d,
                 wide_gap=40.0, bulk_volume=V, bulk_alpha=np.eye(3)[None] * chi * V * PR.EPS0_E_V_A, les_induced=True)
    arm("fs_both_uiu_s0", 0.0)
    args = argparse.Namespace(slab_dir=str(out / "slabs"))
    IR.run_slabs(args)
    r = json.load(open(out / "read" / "slabs.json"))
    a = r["arms"]["fs_both_uiu"]
    assert r["units"] == [2, 3, 5, 6] and a["recipe"]["all"] < 1e-10 and a["best scale"]["free OH"] < 1e-10
    assert r["ours"]["both"]["all"] == pytest.approx(0.05) and r["ours"]["both"]["dipole"] == pytest.approx(0.02)
    assert r["rule"]["outcome"] == "loss" and a["seeds"][0]["eps_e"] == pytest.approx(eps_e)
    os.remove(out / "slabs" / "fs_both_uiu_s0_stagetwo.npz")
    arm("fs_both_uiu_s0", 0.10); arm("fs_both_uiu_s1", 0.12); arm("fs_bulk_uiun_s0", 0.09)               # noqa: E702
    IR.run_slabs(args)
    r = json.load(open(out / "read" / "slabs.json"))
    assert len(r["arms"]["fs_both_uiu"]["seeds"]) == 2 and r["rule"]["outcome"] == "win"
    assert r["rule"]["over_recipe"] == pytest.approx(0.05 / 0.09, abs=0.02) and "win" in capsys.readouterr().out


def test_rule():
    arm = lambda a, b: {"recipe": {"all": a}, "best scale": {"all": b}}                # noqa: E731
    f = lambda o, *x: IR.judge({"all": o}, {str(i): y for i, y in enumerate(x)})["outcome"]                 # noqa: E731
    assert f(0.07, arm(0.10, 0.09), arm(0.12, 0.11)) == "win"
    assert f(0.07, arm(0.10, 0.075)) == "tie"                                          # a better scalar would close it
    assert f(0.09, arm(0.10, 0.10)) == "tie" and f(0.13, arm(0.10, 0.09)) == "loss"
