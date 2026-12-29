"""scripts/sc_read.py (notes/interface-comparison.md section 14): the reading rule on made-up numbers, and end to end a
made-up run of dipoles solved together that is DFT itself, all its charges the other way round (the same energy), beside
the one-step arm's own files."""
import json
import os
import shutil
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
import b3_read as B                                                                    # noqa: E402
import interface_read as IR                                                            # noqa: E402
import ours_c as OC                                                                    # noqa: E402
import phaseb_interface as B3                                                          # noqa: E402
import phaseb_read as PR                                                               # noqa: E402
import sc_read as SC                                                                   # noqa: E402

here = lambda p: os.path.exists(os.path.join(REPO, p))                                 # noqa: E731
LABELS = here(os.path.join(PR.CELLS_TEST, "cell_29.npz")) and here(os.path.join(PR.DATA, PR.FD.TEST_CELLS))


def test_judge():
    def arm(slabs, films, alpha, liquid=0.265, net=0.27):
        return {"surface": {"Phase A's slabs": 99.0, "fresh slabs": slabs, "films": films},
                "alpha": {"clusters of 6": alpha, "films": alpha / 2},
                "forces": {"liquid": liquid, "fresh slabs, net": net, "films, net": 0.26, "films, torque": 9.0}}
    one = arm(17.0, 11.0, -50.0)
    f = lambda *x: tuple(SC.judge(one, arm(*x)).values())                                             # noqa: E731
    assert f(5.0, 3.0, 10.0) == ("yes", "yes", "yes") and f(5.0, 4.5, -24.0) == ("partly", "partly", "yes")
    assert f(8.0, 6.0, -26.0) == ("no", "no", "yes") and f(5.0, 3.0, 10.0, 0.30) == ("yes", "yes", "no")
    assert f(5.0, 3.0, 10.0, 0.265, 0.30) == ("yes", "yes", "no")


@pytest.mark.skipif(not (LABELS and here("results/fs/read/slabs_dft.json")), reason="no fresh surfaces read here")
def test_dft_itself(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(REPO)
    real, fs = PR.test_cells(), tmp_path / "fs"
    monkeypatch.setattr(PR, "test_cells", lambda path=None: real)
    for f, n in ((None, 8), *((f, 4) for f in B3.FILMS)):                          # the cut structures, from the labels
        u = {k: np.load(p) for k in range(n)
             for p in (os.path.join(B3.OUT, B3.tag_of("normal", film=f), f"unit_{k}.npz"),) if os.path.exists(p)}
        P = np.stack([u.get(k, u[0])["positions"] for k in range(n)])
        q = tmp_path / os.path.basename(B3.slabs_file(f))
        np.savez(q, positions=P, cell=u[0]["cell"])
    monkeypatch.setattr(B3.FD, "DATA", str(tmp_path))
    monkeypatch.setattr(B3, "SLABS", str(tmp_path / "b3_slabs.npz"))
    for d in ("mace", "resp", "slabs", "films", "b3slabs"):
        os.makedirs(fs / d)
        for f in os.listdir(os.path.join(OC.OUT, d)):
            if f.startswith(("fs_both_uiun_s", "fs_both_oursd_s", "ours_both")):
                shutil.copy(os.path.join(OC.OUT, d, f), fs / d / f)
    os.symlink(os.path.abspath(os.path.join(OC.OUT, "lr")), fs / "lr")
    monkeypatch.setattr(OC, "OUT", str(fs))
    monkeypatch.setattr(IR, "OUT", str(fs / "read"))
    monkeypatch.setattr(B, "DRAWS", 10)
    monkeypatch.setattr(sys, "argv", ["sc_read.py"])
    SC.main()
    assert "not read yet" in capsys.readouterr().out
    old, new = "fs_both_uiun_s0_stagetwo.npz", f"fs_both_{IR.TOGETHER}_s0_stagetwo.npz"
    T, D, k = IR.truths()["both"], IR.slabs_truth(), IR.FOUR_PI_K / (4 * np.pi)
    z = dict(np.load(fs / "mace" / old, allow_pickle=False))
    chi = np.trace(np.asarray(T["eps_inf"], float), axis1=1, axis2=2) / 3 - 1
    z.update(alpha=np.nan_to_num(np.asarray(T["item_alpha"], float)[z["alpha_index"]]),
             les_alpha_cell=(chi * float(z["cell_volume"]) * PR.EPS0_E_V_A)[:, None, None] * np.eye(3))
    np.savez(fs / "mace" / new, **z)
    np.savez(fs / "resp" / new, exact_Z=-np.asarray(T["born"], float))
    bulk = float(np.mean(z["cell_E"])) / 64
    pad = lambda x: np.concatenate([x, np.zeros((4,) + x.shape[1:])])                  # noqa: E731
    zz = lambda a: np.asarray(a)[:, None, None] * np.diag([0, 0, 1.0]) / k             # noqa: E731
    tiny = 1e-7                                                                    # an error of exactly 0 has no ratio
    near = lambda x: x * (1 + tiny)                                                    # noqa: E731
    z = dict(np.load(fs / "slabs" / old, allow_pickle=False))
    dmu = np.array([float(IR.unit(u)["f1_dipole_eA"][2] - IR.unit(u)["f0_dipole_eA"][2]) for u in range(8)])
    z.update(slab_E=pad(D["E"] + tiny), slab_F=pad(near(D["F"])), bulk_E=D["bulk_E"], bulk_F=D["bulk_F"],
             slab_dP=-pad(near(D["dM"])), wide_dP=-near(D["dM"]), slab_alpha=pad(zz(dmu / IR.FIELD * k)), isolated=True)
    np.savez(fs / "slabs" / new, **z)
    sets = B.truths()
    for folder in ("films", "b3slabs"):
        z = dict(np.load(fs / folder / old, allow_pickle=False), isolated=True)
        for s, t in sets.items():
            d, key = B.FILES[s]
            if d != folder:
                continue
            n = t["P"].shape[1] // 3
            fill = lambda x: np.where(np.isfinite(x), x, 0.0)                          # noqa: E731
            dP = np.array(z[f"{key}_dP"])
            dP[:, 2] = -fill(near(t["across"]))
            z.update({f"{key}_E": fill((t["E"] - t["bulk"] + bulk) * n) + tiny, f"{key}_F": fill(near(t["F"])),
                      f"{key}_dP": dP, f"{key}_wide_dPz": dP[:, 2], f"{key}_alpha": zz(fill(t["alpha"]))})
        np.savez(fs / folder / new, **z)
    SC.main()
    r = json.load(open(fs / "read" / "together.json"))
    x, one = r["arms"][SC.SC], r["arms"][SC.ONE]
    assert r["outcome"] == {"surface": "yes", "alpha": "yes", "forces": "yes"}
    for k in ("surface", "alpha", "field"):
        assert max(abs(v) for v in x[k].values()) < 1e-3 and min(abs(v) for v in one[k].values()) > 0.05, k
    assert "fresh slabs, free O-H" in x["field"]
    assert set(x["alpha"]) == set(one["alpha"]) and set(x["surface"]) == {"Phase A's slabs", "fresh slabs", "films"}
    assert x["forces"]["films, net"] < 1e-5 and x["forces"]["liquid"] == pytest.approx(one["forces"]["liquid"], rel=0.1)
    monkeypatch.setattr(B, "write", lambda name, L, res: x.update(now=res))           # and in the fresh surfaces' table
    B.run_now(type("a", (), dict(ours="oursd", zero=None)))
    y = x["now"]["readings"][SC.SC]
    assert y["films"]["across"] < 1e-6 and y["slabs"]["surface"] < 1e-3 and x["now"]["outcome"] == "incomplete"
    IR.run_slabs(type("a", (), dict(slab_dir=str(fs / "slabs"))))
    IR.run_zero(type("a", (), dict(slab_dir=str(fs / "slabs"))))
    assert json.load(open(fs / "read" / "slabs.json"))["together"][SC.SC]["vacuum"]["all"] < 1e-6
    assert abs(json.load(open(fs / "read" / "zero.json"))["arms"][SC.SC]["surface"]) < 1e-3
    q = IR.quantities(f"{SC.SC}_s0", np.load(fs / "mace" / new), IR.truths())
    assert np.allclose(q["dF"], IR.field_forces(T["born"])) and np.allclose(np.trace(q["eps"][0]) / 3, 1 + chi[0])
    os.rename(fs / "films" / new, fs / "films.npz")                                 # one file short: said, not guessed
    capsys.readouterr()
    SC.main()
    assert "not read yet on: films, fresh slabs" in capsys.readouterr().out
    os.rename(fs / "films.npz", fs / "films" / new)
    np.savez(fs / "slabs" / new, **{**dict(np.load(fs / "slabs" / new)), "isolated": False})
    with pytest.raises(SystemExit):                                                    # read with its periodic images
        SC.main()
