"""scripts/ions_width.py: refitting the charge numbers alone is one linear step and finds what made the labels; a held
number does not move; a film among the cells is counted as said; the numbers behind the score give the score; what is
committed is what it says it is."""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(REPO, "scripts"), HERE]
import hfo2_score as S                                                                 # noqa: E402
import ions_c as I                                                                     # noqa: E402
import ions_width as W                                                                 # noqa: E402
from test_ions_c import sheet, some                                                    # noqa: E402


def labelled(p, n=2):
    out = []
    for s in range(n):
        c = sheet(0.0, 10 + s)
        Z, e = I.bulk(I.jnp.asarray(p), *I.args_of(c))
        out.append({**c, "Z": np.asarray(Z), "eps": np.asarray(e)})
    return out


def test_the_charges_alone():
    true = some(3, 0.15)
    C, off = labelled(true), true.copy()
    off[W.CHARGES] = 0.7
    p = W.turned(off, C, true[W.QD])
    keep = np.setdiff1d(np.arange(I.N_PAR), W.CHARGES)
    assert np.array_equal(p[keep], true[keep]) and W.CHARGES.tolist() == [0, *range(69, 77)]
    assert I.errors(p, C)["rms"] < 0.02 < I.errors(off, C)["rms"]
    # the same as the calibration when nothing but them may move
    q = I.fit(C, off, S=np.eye(I.N_PAR)[:, W.CHARGES], steps=8, tol=1e-9, lam=1e-6, say=lambda *a, **k: None)
    assert np.allclose(p, q, atol=1e-3)


def test_what_is_held():
    p = I.fit(labelled(some(3, 0.15)), S=np.delete(np.eye(I.N_PAR), W.QD, 1), steps=2, say=lambda *a, **k: None)
    assert p[W.QD] == I.start()[W.QD] and p[W.DD] != I.start()[W.DD]


def test_a_film_among_the_cells():
    """weights of its own, in the residual and in its slope alike"""
    c = labelled(some(3, 0.15), 1)[0]
    dZ, de = np.random.default_rng(0).normal(size=(2, 3, 12, 3)), np.random.default_rng(1).normal(size=(2, 3, 3))
    plain, f = I.scaled(dZ, de, c), {**c, "wZ": np.array([1.0, 1, 4])[:, None, None], "we": 3.0}
    w = I.scaled(dZ, de, f)
    assert w.shape == (2, 9 * 12 + 9) and np.allclose(w[:, :72], plain[:, :72])
    assert np.allclose(w[:, 72:108], 4 * plain[:, 72:108]) and np.allclose(w[:, 108:], 3 * plain[:, 108:])
    assert np.allclose(I.residual(c["Z"] + dZ[0], c["eps"] + de[0], f), w[0])


@pytest.mark.skipif(not os.path.exists(os.path.join(REPO, W.HF.DFT, "film_0.npz")), reason="no DFT of a film here")
def test_the_films_as_cells(monkeypatch):
    monkeypatch.chdir(REPO)
    f, = W.labelled([0])
    assert len(f["x"]) == 24 and 4 < f["wZ"][2, 0, 0] < 5 and 0.9 < f["wZ"][0, 0, 0] < 1.1
    T = S.truth()[0][0]                                          # eps - 1 undiluted: the film's own polarisability
    vol = abs(np.linalg.det(f["cell"])) / f["we"]
    assert (np.trace(f["eps"][:2, :2]) / 2 - 1) * f["we"] == pytest.approx(4 * np.pi * T["along"] / vol)


@pytest.mark.skipif(not os.path.exists(os.path.join(REPO, W.OUT + ".json")), reason="not made here")
def test_what_is_committed(monkeypatch):
    monkeypatch.chdir(REPO)
    d = json.load(open(W.OUT + ".json"))
    p = {n: np.array(v) for n, v in d["p"].items()}
    assert p["refit, held"][W.QD] == W.HELD and set(p) == {"refit, held", "refit, films"} | {
        f"charges alone, {w} A" for w in W.SCAN}
    now = I.params()
    for w in W.SCAN:
        q = p[f"charges alone, {w} A"]
        assert q[W.QD] == w and np.array_equal(np.delete(q, [W.QD, *W.CHARGES]), np.delete(now, [W.QD, *W.CHARGES]))
    T, _ = S.truth()
    r, s = W.judge(now, T), json.load(open("results/hfo2/score.json"))["all"]["ours"]
    for k in ("alpha along", "alpha across", "field along", "field across", "outer Hf"):
        assert r[k] == pytest.approx(s[k], rel=1e-6) and d["read"]["as it was scored"][k] == pytest.approx(s[k])
