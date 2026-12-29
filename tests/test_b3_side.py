"""b3_side.py: the readings beside the rule, against the Niflheim session's own tables and on made-up answers."""
import json
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "scripts")]
import b3_read as B                                                                    # noqa: E402
import b3_side as BS                                                                   # noqa: E402
import sc_read as SR                                                                   # noqa: E402
import phaseb_interface as B3                                                          # noqa: E402
import phaseb_read as PR                                                               # noqa: E402

NEEDS = [os.path.join(PR.DATA, PR.FD.TEST_CELLS), os.path.join(B3.OUT, "film1_inplane", "unit_0.npz"),
         *(B3.slabs_file(f) for f in (None, *B3.FILMS))]
pytestmark = pytest.mark.skipif(not all(os.path.exists(os.path.join(REPO, p)) for p in NEEDS),
                                reason="B3's structures (data/, not in the repository) or labels are not here")


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.chdir(REPO)
    return B.now_runs("oursd")


def test_the_niflheim_tables(fresh):
    """film_dft.py reads the same files by its own code: free O-H on the slabs, the polarisability along a film."""
    sets, runs = fresh
    t, on = sets["slab"], lambda s: {a: [p[s] for p in seeds] for a, seeds in runs.items()}
    h, n = BS.hydrogen(t, on("slab"), "oursd", draws=50)
    theirs = json.load(open("results/fs/read/slabs_dft.json"))["slabs"]
    assert n == [theirs["dft"]["free_OH"], theirs["dft"]["bonded_OH"]]
    d, _ = BS.directions(sets["film1"], on("film1")), BS.label_along(sets["film1"], on("film1"))
    along = json.load(open("results/fs/read/films_inplane_dft.json"))["film1"]
    for arm in ("uiu", "uiun", "uiu45", "uiunr100"):
        x = theirs[f"both {arm}"]["across_raw"]
        for kind in ("free", "bonded"):
            mine = h[f"{kind} O-H, on H"][f"fs_both_{arm}"]["told nothing"][0]
            assert mine == pytest.approx(x[f"{kind} OH"], abs=2e-3), (arm, kind)
        a = along[f"both {arm}"]["alpha_along"] / along["dft"]["alpha_along"]
        assert 1 + d[f"fs_both_{arm}"]["along"] == pytest.approx(a, abs=5e-3)
    assert "fs_both_maceles" not in d and d["oursd"]["ratio"] == pytest.approx(d["dft"]["ratio"], rel=0.02)


def test_home_and_away(fresh):
    """away: the scorer's own readings; home: B2a's reading of the same runs (T5b, by seed)."""
    H = BS.home_and_away(*fresh, SR.at_home("oursd"))
    now = json.load(open("results/phaseb_b3/now_oursd.json"))
    b2a = {}
    for line in open("results/fs/read/b2a.txt"):
        w = line.split()
        if w[0] == "both":
            b2a.setdefault(w[1], []).append(float(w[6]))
    for arm, x in now["readings"].items():
        short = arm.removeprefix("fs_both_")
        if short == "mace":
            assert set(H["forces in a field"][arm].values()) == {None}
            continue
        f = H["forces in a field"][arm]
        assert f["films across"] == pytest.approx(x["films"]["across"]) and f["films along"] < 0.2
        assert H["net force"][arm]["slabs"] == pytest.approx(x["slabs"]["net"])
        assert H["torque"][arm]["films"] == pytest.approx(x["films"]["torque"])
        if short != "maceles":                                                 # B2a's table leaves its field forces out
            assert f["liquid"] == pytest.approx(np.mean(b2a[short]), abs=6e-4)
            assert H["polarisability"][arm]["slabs across"] == pytest.approx(now["alpha"][arm]["slab"])


def test_the_large_cell_beside_les(monkeypatch):
    """large_cell.py's files with LES's own Born charges in them give LES's own errors; with some 1.1 times as large,
    others; and without the files nothing is said."""
    monkeypatch.chdir(REPO)
    f, T, one = "fs_both_uiu_s0_stagetwo.npz", SR.IR.truths(), {}
    z = np.load(os.path.join("results/fs/mace", f), allow_pickle=False)
    films = np.load(os.path.join("results/fs/films", f), allow_pickle=False)
    real = np.load

    def read(p, **kw):
        return one["large"] if "large_cell" in str(p) else real(p, **kw)
    exists = os.path.exists
    for scale in (1.0, 1.1):
        one["large"] = B.View({"cell_Z": scale * z["les_Z"],
                               **{f"f{k}_Z": scale * films[f"f{k}_Z"] for k in (1, 2, 3)}})
        monkeypatch.setattr(np, "load", read)
        monkeypatch.setattr(os.path, "exists", lambda p: "large_cell" in str(p) or exists(p))
        sets, runs = B.now_runs("oursd")
        got = BS.in_a_large_cell(sets, {"fs_both_uiu": runs["fs_both_uiu"][:1]}, {"fs_both_uiu": [SR.inside(
            "fs_both_uiu_s0", z, T, PR.test_items(), PR.test_cells(), one["large"])]})["fs_both_uiu"]
        monkeypatch.undo()
        monkeypatch.chdir(REPO)
        for k in ("liquid", "films along"):
            les, large = got[k]
            assert (large == pytest.approx(les, abs=1e-9)) == (scale == 1.0) and 0.06 < les < 0.1
    sets, runs = B.now_runs("oursd")
    assert BS.in_a_large_cell(sets, runs, SR.at_home("oursd")) == {} or exists("results/fs/large_cell")


def test_a_sheet_by_hand(fresh):
    """with polarisabilities put in that are a sheet's, no error is left; and DFT's own are within 5 % of a sheet's."""
    sets, _ = fresh
    e = PR.load_truth()["eps_train"]
    h = BS.by_hand(sets, e)
    assert all(abs(h[k]) < 0.05 for k in ("films along", "films across", "slabs across"))
    v = 30.012 / (4 * np.pi)
    fake = {s: {**t, "alpha": np.full(len(t["P"]), len(t["X"][0]) * v * (1 - 1 / e)),
                "alpha_xy": None if t["along"] is None else np.full((2, 2), len(t["X"][0]) * v * (e - 1))}
            for s, t in sets.items()}
    x = BS.by_hand(fake, e)
    assert all(abs(x[k]) < 1e-3 for k in ("films along", "films across", "slabs across"))


def test_dft_itself(fresh):
    """an arm that is DFT makes no error anywhere; one whose response DFT has with a miss on its O atoms is found."""
    sets, _ = fresh
    t = sets["film1"]
    n, k = t["along"].shape[-2], t["inplane"]
    alpha_xy, along = np.ones((len(t["P"]), 2)), np.zeros((len(t["P"]), *t["along"].shape[1:]))
    alpha_xy[k], along[k] = t["alpha_xy"], t["along"]
    clean = along - np.where((np.arange(n) % 3 == 0)[:, None], 3 * along.mean(-2, keepdims=True), 0.0)

    def arm(M):
        return [{"across": {"vacuum": t["across"]}, "along": {"applied": M}, "alpha": t["alpha"], "alpha_xy": alpha_xy}]
    runs = {"dft": arm(along), "summed": arm(clean)}
    d, (miss, e) = BS.directions(t, runs), BS.label_along(t, runs)
    assert d["summed"]["ratio"] == pytest.approx(d["dft"]["ratio"]) and abs(d["summed"]["along"]) < 1e-12
    assert miss == pytest.approx(np.sqrt((t["along"].mean(-2) ** 2).sum(-1).mean())) and miss > 0.01
    assert e["dft"]["left in"] == 0 < e["dft"]["over all"] < e["dft"]["on the O"]
    assert e["summed"]["on the O"] < 1e-12 < e["summed"]["left in"]
    s = sets["slab"]
    one = [{"across": {"vacuum": s["across"]}}]
    h, _ = BS.hydrogen(s, {"me": one, "half": [{"across": {"vacuum": 0.5 * s["across"]}}]}, "me", draws=20)
    for name, x in h.items():
        assert x["me"]["told nothing"][0] == 0 and x["half"]["told nothing"][0] == pytest.approx(0.5), name
