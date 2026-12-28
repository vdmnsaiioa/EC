"""scripts/interface_read.py (notes/interface-comparison.md) on VASP's slabs and made-up arms: DFT's own check picks the
slabs, a latent-charge model that is DFT's answer up to its scalars reads zero by its recipe and at its best scale, the
box's own field is taken out, the rules, and section 7's control end to end where B2a's structures are."""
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
    """dP(V) = own + c (1/V - 1/(A t)) at two boxes gives own back, and the slab's alone in vacuum."""
    own, c = np.random.default_rng(0).normal(size=(2, 9, 3))
    A, t = 154.5, 12.43
    f = lambda g: own + c * (1 / (A * (t + g)) - 1 / (A * t))                          # noqa: E731
    assert np.allclose(IR.no_field_inside(f(15.0), f(40.0), A, t, 15.0, 40.0), own, atol=1e-10)
    assert np.allclose(IR.no_field_inside(f(15.0), f(40.0), A, t, 15.0, 40.0, 0.0), own - c / (A * t), atol=1e-10)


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
    # an arm that is not in the rule does not change it; the control is read as it comes, its two ways
    arm("fs_clusters_uiu_s0", 0.0)
    own = T * 1.7                                             # one step of screening: 1 - chi = 0.3 left in vacuum
    x = lambda g: own * (1 - 0.7 * g / (g + V ** (1 / 3)))                             # noqa: E731
    np.savez(out / "slabs" / "fs_both_uiunr10_s0_stagetwo.npz", unit=np.arange(12), gap=s["gap"], slab_dP=pad(x(15.0)),
             wide_dP=x(40.0), wide_gap=40.0, bulk_volume=V, bulk_alpha=np.eye(3)[None] * 0.7 * V * PR.EPS0_E_V_A,
             les_induced=True)
    IR.run_slabs(args)
    q = json.load(open(out / "read" / "slabs.json"))
    assert q["rule"] == r["rule"] and "fs_clusters_uiu" in q["arms"] and list(q["control"]) == ["fs_both_uiunr10"]
    c = q["control"]["fs_both_uiunr10"]
    assert c["inside"]["all"] < 1e-9 and c["vacuum"]["all"] == pytest.approx(1 - 1.7 * 0.3, abs=1e-9)


def test_rule():
    arm = lambda a, b: {"recipe": {"all": a}, "best scale": {"all": b}}                # noqa: E731
    f = lambda o, *x: IR.judge({"all": o}, {str(i): y for i, y in enumerate(x)})["outcome"]                 # noqa: E731
    assert f(0.07, arm(0.10, 0.09), arm(0.12, 0.11)) == "win"
    assert f(0.07, arm(0.10, 0.075)) == "tie"                                          # a better scalar would close it
    assert f(0.09, arm(0.10, 0.10)) == "tie" and f(0.13, arm(0.10, 0.09)) == "loss"


def test_control_rule():
    ok = {"T2": "pass", "T5b": "pass", "T1": "fail"}
    f = IR.judge_control
    assert f(ok, 0.10, 0.07) == "physics" and f({**ok, "T2": "fail"}, 0.05, 0.07) == "physics"
    assert f(ok, 0.08, 0.07) == "shape only" and f(ok, 0.05, 0.07) == "labels"
    assert f({"T5b": "pass"}, 0.05, 0.07) == "physics"                                 # T2 not read is not passed


@pytest.mark.skipif(not os.path.exists(os.path.join(REPO, PR.DATA, PR.FD.TEST_CELLS)), reason="no test structures here")
def test_control(tmp_path, monkeypatch, capsys):
    """a neutral uiu's file with DFT's own responses in it passes T2, T3a and T5 as the control, and T5 as a plain
    neutral arm once its Born charges are DFT's up to the recipe's scale and sign."""
    monkeypatch.chdir(REPO)
    out = tmp_path / "fs"
    src = "results/fs/mace/fs_both_uiun_s0_stagetwo.npz"
    if not os.path.exists(src):
        pytest.skip("no trained arm's file")
    T = IR.truths()["both"]
    z = dict(np.load(src, allow_pickle=False))
    monkeypatch.setattr(OC, "OUT", str(out))
    monkeypatch.setattr(IR, "OUT", str(out / "read"))
    for d in ("mace", "resp", "read", "lr/both"):
        os.makedirs(out / d)
    np.savez(out / "mace" / "fs_both_uiun_s0_stagetwo.npz", **z)
    root = np.sqrt(PR.les_born(z, T["eps_train"])[1])[:, None, None, None]
    born = np.asarray(T["born"], float)
    drops = dict(drop_n=np.array([32, 64]), drop_alpha=np.stack([32 * np.eye(3) * 1.5, 64 * np.eye(3) * 1.8]))
    np.savez(out / "resp" / "fs_both_uiun_s0_stagetwo.npz", exact_Z=-born / root, **drops)
    chi = np.trace(np.asarray(T["eps_inf"], float), axis1=1, axis2=2) / 3 - 1
    al = np.nan_to_num(np.asarray(T["item_alpha"], float)[z["alpha_index"]])
    cell = (chi * float(z["cell_volume"]) * PR.EPS0_E_V_A)[:, None, None] * np.eye(3)
    np.savez(out / "mace" / "fs_both_uiunr10_s0_stagetwo.npz", **{**z, "alpha": al, "les_alpha_cell": cell})
    held = {f"held_{k}": 0.01 for k in ("loss", "dipole", "alpha", "Z", "chi")}
    np.savez(out / "resp" / "fs_both_uiunr10_s0_stagetwo.npz", exact_Z=born, valid_F=0.01, **held, **drops)
    np.savez(out / "lr" / "both" / "drops.npz", n=np.array([32, 64]), alpha=np.stack([32 * np.eye(3), 64 * np.eye(3)]),
             own=np.stack([32 * np.eye(3), 64 * np.eye(3)]))
    json.dump({"weight": "10"}, open(out / "resp" / "kept.json", "w"))
    e = lambda x: {"all": x}                                                          # noqa: E731
    json.dump({"control": {"fs_both_uiunr10": {"inside": e(0.075), "vacuum": e(0.5)}}, "ours": {"both": e(0.07)}},
              open(out / "read" / "slabs.json", "w"))
    IR.run_control(None)
    r = json.load(open(out / "read" / "control.json"))
    assert r["verdicts"]["T2"] == r["verdicts"]["T5b"] == r["verdicts"]["T3a"] == r["verdicts"]["T1"] == "pass"
    assert r["tests"]["T2"] < 1e-9 and r["tests"]["T3a"] < 1e-9 and r["tests"]["T5b"] < 0.02
    assert max(r["neutral"]["fs_both_uiun_s0"]["exact"]) < 0.02 < 0.1 < r["neutral"]["fs_both_uiun_s0"]["published"][1]
    assert r["drops"]["fs_both_uiunr10_s0"] == pytest.approx([1.5, 1.8]) and r["drops"]["ours"] == [1.0, 1.0]
    assert r["outcome"] == "shape only" and "shape only" in capsys.readouterr().out
    IR.run_b2a(None)
    assert "uiunr10" in open(out / "read" / "b2a.txt").read()


def test_a_slab_alone():
    """fixed charges and atoms that answer once, the box's field of the slab's dipole included, in two boxes: alone
    gives back the energy and forces without the box; and the usual dipole term for charges alone."""
    rng, n = np.random.default_rng(3), 6
    q = rng.normal(size=(8, n))
    q -= q.mean(1, keepdims=True)
    pos, c, E0 = rng.normal(size=(8, n, 3)) * 3, rng.normal(size=(8, n, 3)), rng.normal(size=(8, n)) * 0.1
    al, V, W = rng.uniform(0.05, 0.1, size=(8, n)), np.full(8, 4000.0), np.full(8, 8000.0)      # e A^2 / V an atom
    zh, z = np.array([0, 0, 1.0]), {"les_induced": np.array(True)}

    def box(vol, induced=True):
        """(E, F, u, dP): the model's in a box; its energy alone is -c . x."""
        e, a = IR.FOUR_PI_K / vol, al.sum(1) * induced
        Mp = np.einsum("in,in->i", q, pos[..., 2])
        u = al * induced * (E0 + (e * Mp)[:, None])
        MV = Mp + u.sum(1)
        E = -np.einsum("ink,ink->i", c, pos) - e * Mp * (2 * MV - Mp) / 2 + a * (e * Mp) ** 2 / 2
        along = lambda s: s[:, None, None] * q[..., None] * zh                         # noqa: E731
        return E, c + along(e * MV), u[..., None] * zh, along(1 + a * e)
    E, F, u, d = box(V)
    _, _, wu, wd = box(W)
    z.update(slab_E=E, slab_F=F, slab_q=q, slab_u=u, slab_dP=d, wide_q=q, wide_u=wu, wide_dP=wd,
             slab_alpha=al.sum(1)[:, None, None] * np.eye(3))
    z = type("npz", (dict,), {"files": property(lambda s: list(s))})(z)
    f, e = IR.alone(z, V, pos, W)
    assert np.allclose(e, -np.einsum("ink,ink->i", c, pos), atol=1e-9) and np.allclose(f, c, atol=1e-9)
    E, F, u, d = box(V, False)
    z.update(slab_E=E, slab_F=F, slab_u=u, slab_dP=d, les_induced=np.array(False))
    f, e = IR.alone(z, V, pos, None)
    assert np.allclose(e, -np.einsum("ink,ink->i", c, pos), atol=1e-9) and np.allclose(f, c, atol=1e-9)


def test_zero(tmp_path, monkeypatch, capsys):
    """DFT's own forces and energies read zero; a wrong field inside and a wrong surface energy come back as put in; an
    arm on our electrostatics gets its own arm's added."""
    monkeypatch.chdir(REPO)
    out = tmp_path / "fs"
    monkeypatch.setattr(OC, "OUT", str(out))
    monkeypatch.setattr(IR, "OUT", str(out / "read"))
    os.makedirs(out / "slabs")
    D = IR.slabs_truth()
    pad = lambda x: np.concatenate([x, np.zeros((4,) + x.shape[1:])])                  # noqa: E731
    f = IR.FOUR_PI_K * D["M"] / D["volume"]
    F, up = D["F"] + 0.3 * f[:, None, None] * D["dM"], 5.0 * 2 * D["area"] / IR.MJ_M2
    H, FH = PR.EV_PER_HARTREE, PR.EV_A_PER_HARTREE_BOHR

    def save(name, k, F, E):
        np.savez(out / "slabs" / f"{name}_stagetwo.npz", slab_F=pad(k * F), slab_E=pad(k * E), bulk_F=k * D["bulk_F"],
                 bulk_E=k * D["bulk_E"])
    save("fs_both_mace_s0", 1, D["F"], D["E"])
    save("fs_both_mace_s1", 1, F, D["E"] + up)
    for arm, share in zip(OC.ARMS, (0.25, 0.5, 0.75)):                         # share: the electrostatics', by arm
        save(f"fs_both_{arm}_s0", 1 - share, D["F"], D["E"])
        os.makedirs(OC.lr_dir("both", arm))
        np.savez(os.path.join(OC.lr_dir("both", arm), "slabs.npz"), slab_F=pad(share * D["F"] / FH),
                 slab_E=pad(share * D["E"] / H), bulk_F=share * D["bulk_F"] / FH, bulk_E=share * D["bulk_E"] / H)
    IR.run_zero(argparse.Namespace(slab_dir=str(out / "slabs")))
    r = json.load(open(out / "read" / "zero.json"))["arms"]
    keys = ("net", "torque", "bulk_net", "bulk_torque", "field", "surface")
    a, b = r["fs_both_mace"]["seeds"]
    assert max(abs(a[k]) for k in keys) < 1e-6 and r["fs_both_mace"]["surface"] == pytest.approx(2.5, abs=1e-6)
    assert b["field"] == pytest.approx(0.3, abs=1e-6) and b["surface"] == pytest.approx(5.0, abs=1e-6)
    assert b["torque"] > 0.1 and b["bulk_net"] < 1e-9
    for arm in OC.ARMS:
        assert max(abs(r[f"fs_both_{arm}"][k]) for k in keys) < 1e-6
    assert "fs_both_oursd" in capsys.readouterr().out
