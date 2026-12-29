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
