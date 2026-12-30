"""scripts/b3_read.py, the blind test's scores (notes/phaseb-b3-registration.md): on Phase A's slabs it gives
interface_read.py's numbers; DFT's own check; the comparison and the rule on made-up errors; and made-up labels of slabs
and films read end to end, every arm's error coming back as it was put in."""
import argparse
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
import b3_read as R                                                                    # noqa: E402
import interface_read as IR                                                            # noqa: E402
import ours_c as OC                                                                    # noqa: E402
import phaseb_interface as B3                                                          # noqa: E402
import phaseb_read as PR                                                               # noqa: E402

here = lambda p: os.path.exists(os.path.join(REPO, p))                                 # noqa: E731
LABELS = here(os.path.join(PR.CELLS_TEST, "cell_29.npz")) and here(os.path.join(PR.DATA, PR.FD.TEST_CELLS))


@pytest.mark.skipif(not (here("results/fs/read/slabs.json") and here(IR.UNITS.format(0))), reason="no A3 readings here")
def test_the_rehearsal_is_the_reading_before(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO)
    monkeypatch.setattr(B3, "OUT", str(tmp_path))
    monkeypatch.setattr(R, "DRAWS", 50)
    R.run_rehearse(argparse.Namespace(ours="oursc"))
    r, old = json.load(open(tmp_path / "rehearsal_oursc.json")), json.load(open("results/fs/read/slabs.json"))
    assert r["readings"]["oursc"]["slabs"]["across"] == pytest.approx(old["ours"]["both"]["all"], abs=1e-9)
    for a in ("fs_both_uiu", "fs_both_uiun", "fs_both_uiu45"):
        for k in ("recipe", "best scale"):
            assert r["beside"][a][f"slab across {k}"] == pytest.approx(old["arms"][a][k]["all"], abs=1e-9)
        assert r["readings"][a]["slabs"]["across"] == pytest.approx(old["arms"][a]["recipe"]["all"], abs=1e-9)
    for a, c in old["control"].items():
        for k in ("inside", "vacuum"):
            assert r["beside"][a][f"slab across {k}"] == pytest.approx(c[k]["all"], abs=1e-9)
    assert abs(r["alpha"]["oursc"]["slab"]) < 0.02 and r["readings"]["fs_both_mace"]["slabs"]["across"] == 1
    assert r["against"]["fs_both_uiu"]["slabs"]["across"]["verdict"] == "better" and r["outcome"] == "incomplete"


@pytest.mark.skipif(not (LABELS and here("results/fs/read/slabs_dft.json")), reason="no fresh surfaces read here")
def test_now_is_the_niflheim_reading(tmp_path, monkeypatch):
    """now: the scores of film_read.py's files are film_dft.py's numbers where both have them, slabs and films."""
    monkeypatch.chdir(REPO)
    real, got = PR.test_cells(), {}
    monkeypatch.setattr(PR, "test_cells", lambda path=None: real)
    monkeypatch.setattr(B3.FD, "DATA", str(tmp_path))                           # the cut structures, from the labels
    monkeypatch.setattr(B3, "SLABS", str(tmp_path / "b3_slabs.npz"))
    for f, n in ((None, 8), *((f, 4) for f in B3.FILMS)):
        u = {k: np.load(p) for k in range(n)
             for p in (os.path.join(B3.OUT, B3.tag_of("normal", film=f), f"unit_{k}.npz"),) if os.path.exists(p)}
        P = np.stack([u.get(k, u[0])["positions"] for k in range(n)])
        np.savez(B3.slabs_file(f), positions=P, cell=u[0]["cell"])
    monkeypatch.setattr(R, "DRAWS", 20)
    monkeypatch.setattr(R, "write", lambda name, L, res: got.update(res, name=name))
    R.run_now(argparse.Namespace(ours="oursd", zero="maceles"))
    mix = {**got}
    assert mix["name"] == "now_oursd_zero_maceles" and mix["outcome"] != "incomplete"
    R.run_now(argparse.Namespace(ours="oursd", zero=None))
    me, x = mix["readings"]["oursd"], got["readings"]
    for g in ("slabs", "films"):
        assert me[g]["across"] == pytest.approx(x["oursd"][g]["across"])
        assert all(me[g][k] == pytest.approx(x["fs_both_maceles"][g][k]) for k in ("surface", "net", "torque"))
    old = {**json.load(open("results/fs/read/films_dft.json")), **json.load(open("results/fs/read/slabs_dft.json"))}
    assert got["name"] == "now_oursd" and got["outcome"] != "incomplete"
    there = [a for a in got["readings"] if "both " + a.removeprefix("fs_both_") in old["slabs"]]
    assert len(there) >= 8                                    # arms trained since film_dft.py last ran are not in it
    for arm in there:
        x = got["readings"][arm]
        for g, sets, theirs in (("slabs", ["slab"], ["slabs"]), ("films", *[[f"film{f}" for f in B3.FILMS]] * 2)):
            them = [old[s]["both " + arm.removeprefix("fs_both_")] for s in theirs]
            for k, q in (("net", "net_kcal_A"), ("torque", "torque_kcal")):
                assert x[g][k] == pytest.approx(np.mean([y[q] for y in them]), rel=1e-6)
            me = [old[s]["ours (response)"] for s in theirs] if arm == "oursd" else them
            if "across_raw" in me[0]:
                v = [got["beside"][arm][f"{s} across vacuum"] for s in sets]
                assert v == pytest.approx([y["across_raw"]["all"] for y in me], rel=1e-6) and max(v) < 0.6
    assert all(abs(v) < 0.02 for v in got["alpha"]["oursd"].values())
    assert 0.5 < got["readings"]["oursd"]["films"]["surface"] < 3


def test_the_charges_sign():
    import film_read as FR
    x = np.array([[0, 0, -0.9], [0, 0, 0.4], [0, 0, 0.5]])
    assert FR.charge_sign([x, x]) == 1 and FR.charge_sign([-x]) == -1


def unit_file(path, k, P, T, F0, M0=0.4, alpha=4.6, E0=-1000.0, E=0.1, wrong=0.0):
    """a normal unit as phaseb_interface.parse_unit writes it: forces F0 at zero field, response T, dipole M0, alpha."""
    z = {"unit": k, "positions": P, "field_V_A": E}
    for s, e in (("f0", 0.0), ("fp", E), ("fm", -E)):
        z.update({f"{s}_energy_eV": E0 - M0 * e - alpha * e ** 2 / 2, f"{s}_forces_eV_A": F0 - T * e,
                  f"{s}_dipole_eA": np.array([0, 0, M0 + alpha * e + wrong * (e > 0)])})
    np.savez(path, **z)
    return z


def response(rng, n):
    """a made-up dM_z / dx (3n, 3): O negative, H positive along z."""
    return np.tile(np.array([-0.9, 0.45, 0.45]), n)[:, None] * [0, 0, 1.0] + 0.1 * rng.normal(size=(3 * n, 3))


def test_label_check(tmp_path):
    rng = np.random.default_rng(0)
    P, T, F = rng.normal(size=(48, 3)), response(rng, 16), rng.normal(size=(48, 3))
    r = R.label_check(unit_file(tmp_path / "u.npz", 0, P, T, F))
    assert r["ok"] and abs(r["M"]) < 1e-9 and abs(r["alpha"]) < 1e-9 and r["sign"]
    assert not R.label_check(unit_file(tmp_path / "u.npz", 0, P, T, F, wrong=0.02))["ok"]       # an unconverged dipole
    r = R.label_check(unit_file(tmp_path / "u.npz", 0, P, -T, F))
    assert not r["sign"] and not r["ok"]


def test_the_rule():
    def S(across, net, film=None):
        one = lambda e, n=8: (np.full(n, e ** 2) * (1 + 0.02 * np.arange(n)), np.ones(n))              # noqa: E731
        return [{s: {"across": one(across), "net": one(net if s == "slab" or film is None else film)}
                 for s in ("slab", "film1", "film2")}]
    sets = {"slab": 0, "film1": 0, "film2": 0}

    def f(me, *rivals):
        them = {str(i): S(*x) for i, x in enumerate(rivals)}
        c = R.compare({"me": S(*me), **them}, "me", list(them), sets, 200)
        return c, R.tally(c), R.outcome(c, list(them))
    c, n, o = f((0.06, 0.25), (0.14, 0.24), (0.13, 0.33))
    assert c["1"]["slabs"]["across"]["ratio"] == pytest.approx(0.06 / 0.13)
    assert c["0"]["films"]["net"]["verdict"] == "level" and n == {"0": (2, 0), "1": (4, 0)} and o == "clear win"
    assert f((0.06, 0.40, 0.25), (0.14, 0.24))[1:] == ({"0": (2, 1)}, "win on balance")
    assert f((0.06, 0.40), (0.14, 0.24))[1:] == ({"0": (2, 2)}, "no win")
    assert f((0.12, 0.23), (0.14, 0.24))[1:] == ({"0": (0, 0)}, "no win")              # level is not a win
    assert f((0.06, 0.25), (0.14, 0.24), (0.05, 0.10))[2] == "no win"                  # every rival has to be beaten
    assert R.outcome(c, ["0", "1", "2"]) == "incomplete"                               # a rival is missing
    assert R.outcome({a: {"slabs": x["slabs"]} for a, x in c.items()}, ["0", "1"]) == "incomplete"      # or the films
    # a ratio that the choice of units decides is level
    one, two = (np.array([1e-6, 1.0]), np.ones(2)), (np.array([1.0, 0.6]), np.ones(2))
    c = R.compare({"me": [{"slab": {"across": one}}], "x": [{"slab": {"across": two}}]}, "me", ["x"], {"slab": 0}, 500)
    assert c["x"]["slabs"]["across"]["ratio"] < 0.8 and c["x"]["slabs"]["across"]["verdict"] == "level"


@pytest.mark.skipif(not LABELS, reason="no test cells here")
def test_made_up_labels_end_to_end(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(REPO)
    rng, out, fs = np.random.default_rng(7), tmp_path / "b3", tmp_path / "fs"
    real, eps = PR.test_cells(), PR.load_truth()["eps_train"]
    monkeypatch.setattr(PR, "test_cells", lambda path=None: real)
    monkeypatch.setattr(B3, "OUT", str(out))
    monkeypatch.setattr(B3.FD, "DATA", str(tmp_path))
    monkeypatch.setattr(B3, "SLABS", str(tmp_path / "b3_slabs.npz"))
    monkeypatch.setattr(OC, "OUT", str(fs))
    monkeypatch.setattr(R, "DRAWS", 100)
    for d in (out / "normal", out / "inplane", out / "film1_normal", out / "film1_inplane", fs / "b3", fs / "mace"):
        os.makedirs(d)
    os.makedirs(OC.lr_dir("both", "oursd"))
    H, FH, bulk = PR.EV_PER_HARTREE, PR.EV_A_PER_HARTREE_BOHR, R.bulk_energy()
    d3, lr, mine, uiu, mace = {}, {}, {}, {}, {}
    chi, eps_e = 0.3, eps / 1.3
    A3 = np.load(OC.SLABS)["positions"]
    for film, U in ((None, 3), (1, 3)):
        s, n, Ls = B3.set_name(film), B3.n_mol(film), B3.box_sides(film)
        V, area = float(np.prod(Ls)), Ls[0] * Ls[1]
        P = (np.stack([PR.whole(A3[u], np.diag(Ls)).reshape(-1, 3) for u in range(U)]) if film is None else
             np.stack([B3.film_start(film, Ls, 200 + u).reshape(-1, 3) for u in range(U)]))
        np.savez(B3.slabs_file(film), positions=P, cell=np.diag(Ls))
        T, F = np.stack([response(rng, n) for _ in range(U)]), rng.normal(size=P.shape)
        d3[f"{s}_energy"], d3[f"{s}_forces"] = 0.01 * rng.normal(size=U), 0.001 * rng.normal(size=P.shape)
        E0 = (bulk + 0.1 * rng.normal(size=U) - R.exchange(V)) * n
        for u in range(U):
            unit_file(out / B3.tag_of("normal", film=film) / f"unit_{u}.npz", u, P[u], T[u], F[u], E0=E0[u],
                      wrong=0.05 if u == 2 else 0.0)                                   # the last fails DFT's own check
        born = rng.normal(size=(3 * n, 3, 3))
        born -= born.mean(0)
        np.savez(out / B3.tag_of("inplane", film=film) / "unit_0.npz", unit=0, born=born, eps_inf=np.eye(3) * 1.5)
        # our arm: 5 % off across, 7 % along, every molecule pushed by 0.01 eV/A, 2 mJ/m^2 off; half of it MACE's
        E = (E0 / n + d3[f"{s}_energy"] * H / n + R.exchange(V) - bulk) * n
        Fm, Em = F + d3[f"{s}_forces"] * FH, E + 2.0 * 2 * area / IR.MJ_M2
        push = Fm + np.tile([[0.01, 0, 0], [0, 0, 0], [0, 0, 0]], (n, 1))
        many = lambda y: np.repeat(y[None], U, 0)                                       # noqa: E731
        lr.update({f"{s}_E": Em / 2 / H, f"{s}_F": push / 2 / FH, f"{s}_Mz": 1.05 * T,
                   f"{s}_alpha_zz": np.full(U, 4.6 * 14.3996), f"{s}_alpha_xy": np.ones((U, 2)),
                   f"{s}_Mxy": many(1.07 * np.moveaxis(born[:, :2], 1, 0))})
        mine.update({f"{s}_E": Em / 2, f"{s}_F": push / 2})
        mace.update({f"{s}_E": (E + Em) / 2, f"{s}_F": (Fm + push) / 2})      # half our errors at zero field, no answer
        x = lambda L: 1 / (area * L)                                                    # noqa: E731
        t, w = Ls[2] - 15.0, Ls[2] + 25.0
        own, c = -1.2 * T * eps / np.sqrt(eps_e), 50.0 * rng.normal(size=T.shape)       # the sign is arbitrary
        for k, L in (("", Ls[2]), ("wide_", w)):
            uiu.update({f"{s}_{k}dP": own + c * (x(L) - x(t)), f"{s}_{k}q": np.zeros((U, 3 * n)),
                        f"{s}_{k}u": np.zeros((U, 3 * n, 3))})
        uiu.update({f"{s}_E": 5 * Em - 4 * E, f"{s}_F": Fm + 0.05, f"{s}_alpha": many(np.eye(3)),
                    f"{s}_Z": many(-0.9 * born / np.sqrt(eps_e) + 0.3)})
    np.savez(out / "d3.npz", **d3)
    np.savez(os.path.join(OC.lr_dir("both", "oursd"), "b3.npz"), **lr)
    np.savez(os.path.join(OC.lr_dir("both", "oursd"), "cells.npz"), E=np.full(30, 0.5))
    cell, box = {"cell_F": np.zeros((30, 192, 3))}, float(abs(np.linalg.det(real["cell"])))
    al = np.repeat(np.eye(3)[None] * chi * box * PR.EPS0_E_V_A, 10, 0)
    for name, z, b in (("oursd", mine, {"cell_E": np.full(30, -0.5 * H)}), ("mace", mace, {"cell_E": np.zeros(30)}),
                       ("uiu", uiu, {"cell_E": np.zeros(30), "les_alpha_cell": al, "cell_volume": box})):
        np.savez(fs / "b3" / f"fs_both_{name}_s0_stagetwo.npz", wide_gap=40.0, les_induced=name == "uiu", **z)
        np.savez(fs / "mace" / f"fs_both_{name}_s0_stagetwo.npz", **cell, **b)
    R.run_check(None)
    assert capsys.readouterr().out.count("FAILS") == 2
    R.run_read(argparse.Namespace(ours="oursd"))
    r = json.load(open(out / "read.json"))
    for g in ("slabs", "films"):
        me, x, y = (r["readings"][a][g] for a in ("oursd", "fs_both_uiu", "fs_both_mace"))
        assert me["across"] == pytest.approx(0.05) and me["along"] == pytest.approx(0.07)
        assert me["surface"] == pytest.approx(2.0, abs=1e-5)
        assert me["net"] == pytest.approx(0.01 * PR.KCAL_PER_EV / np.sqrt(3), rel=1e-5) and me["torque"] > 0
        assert x["across"] == pytest.approx(0.2, abs=1e-6) and x["along"] == pytest.approx(0.1, abs=1e-6)
        assert y["across"] == y["along"] == 1 and y["surface"] == pytest.approx(1.0, abs=1e-5)
        x, y = (r["against"][a][g] for a in ("fs_both_uiu", "fs_both_mace"))
        assert all(v["verdict"] == "better" for v in x.values()) and y["net"]["verdict"] == "worse"
        assert y["net"]["ratio"] == pytest.approx(2) and y["surface"]["ratio"] == pytest.approx(2)
        assert y["across"]["ratio"] == pytest.approx(0.05) and y["along"]["ratio"] == pytest.approx(0.07)
    assert r["outcome"] == "incomplete" and "the rule: incomplete" in capsys.readouterr().out       # three rivals short
    assert abs(r["alpha"]["oursd"]["slab"]) < 1e-4
