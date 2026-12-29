"""scripts/ions_c.py, our electrostatics for HfO2 (notes/hfo2-films.md): three lone ions by hand; the Born charges
against differences of the dipole; a film's answers, the same in a longer box; the public file read; the calibration
finding again what made its labels; and the committed fit on held-out cells."""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
import hfo2_film as HF                                                                 # noqa: E402
import ions_c as I                                                                     # noqa: E402


def some(seed=0, size=0.3):
    """parameters away from the start, every kind of number in use."""
    p, rng = I.start(), np.random.default_rng(seed)
    p[I.AT["C"]], p[I.AT["flux"]] = size * rng.normal(size=8 * I.NR), 0.2 * rng.normal(size=I.NR)
    return p


def sheet(gap=12.0, seed=None):
    """two or four HfO2 units, vacuum along z: an O-Hf-O sheet with a centre of symmetry, or, with a seed, a shaken
    piece of fluorite with none."""
    a = 5.1
    if seed is None:
        x = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.25, 0.25, 0.25], [0.75, 0.75, 0.25], [0.75, 0.75, -0.25],
                      [0.25, 0.25, -0.25]]) * a + [0, 0, 4]
        return {"x": x, "cell": np.diag([a, a, a / 2 + gap]), "hf": np.arange(6) < 2}
    hf = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    o = np.array([[x, y, z] for x in (0.25, 0.75) for y in (0.25, 0.75) for z in (0.25, 0.75)])
    x = np.concatenate([hf, o]) * a + 0.08 * np.random.default_rng(seed).normal(size=(12, 3))
    return {"x": x + [0, 0, 2], "cell": np.diag([a, a, a + gap]), "hf": np.arange(12) < 4}


def test_three_lone_ions():
    """O, Hf and O on a line, beyond the reach of C and the flux: point charges and polarisable points by hand, with the
    field of their images in a cube under tin-foil, 4 pi M / 3 V."""
    p, L, z = I.start(), 40.0, np.array([20.0, 12.0, 29.0])
    x, cell = np.stack([np.full(3, 20.0), np.full(3, 20.0), z], 1), np.eye(3) * L
    hf = np.array([True, False, False])
    M, a = (np.asarray(v) for v in I.dipole(I.jnp.asarray(p), *I.args_of({"x": x, "cell": cell, "hf": hf})))
    q, al, im = p[0] * np.array([1, -0.5, -0.5]), p[I.AT["node"]][0], 4 * np.pi / (3 * L ** 3)
    d = z[:, None] - z[None] + np.eye(3)
    off = 1 - np.eye(3)
    bare = q @ z
    E = (off * q[None] * np.sign(d) / d ** 2).sum(1) + im * bare
    for t, axis in ((2, 2), (-1, 0)):                                       # along the line, and across it
        A = np.linalg.inv(np.eye(3) - al * (off * t / np.abs(d) ** 3 + im))
        assert a[axis, axis] == pytest.approx(al * A.sum(), rel=1e-3)
        if axis == 2:
            assert M[2] - bare == pytest.approx(al * (A @ E).sum(), rel=0.01)
    assert abs(M[0] - q.sum() * 20) < 1e-9 and np.allclose(a, np.diag(np.diag(a)), atol=1e-9)


def test_born_charges_are_the_dipoles_slope():
    c, p, h = sheet(8.0, 1), I.jnp.asarray(some()), 1e-4
    a = I.args_of(c)
    Z, eps = (np.asarray(v) for v in I.bulk(p, *a))
    for i, d in ((0, 2), (7, 0), (10, 2)):
        M = []
        for s in (h, -h):
            y = np.array(c["x"])
            y[i, d] += s
            M.append(np.asarray(I.dipole(p, I.jnp.asarray(y), *a[1:])[0]))
        assert np.allclose(Z[:, i, d], (M[0] - M[1]) / (2 * h), atol=1e-6)
    assert np.allclose(Z.sum(1), 0, atol=1e-9) and np.allclose(eps, eps.T, atol=1e-9)               # neutral; symmetric


def test_a_narrow_cell_is_the_wide_one():
    """5.1 A across, where an atom has a neighbour twice over, against the same sheet two by two."""
    p, c = I.jnp.asarray(some()), sheet(12.0)
    g = np.stack(np.meshgrid([0, 1], [0, 1], [0], indexing="ij"), -1).reshape(-1, 3) @ c["cell"]
    w = {"x": (c["x"] + g[:, None]).reshape(-1, 3), "cell": c["cell"] * [[2], [2], [1]], "hf": np.tile(c["hf"], 4)}
    assert len(I.images(c["cell"])) == 9 and len(I.images(w["cell"])) == 1
    (Z, e), (Zw, ew) = (I.bulk(p, *I.args_of(v)) for v in (c, w))
    assert np.allclose(e, ew, atol=2e-4) and np.allclose(Z, np.asarray(Zw)[:, :6], atol=2e-4)
    with pytest.raises(ValueError):
        I.images(np.diag([3.0, 12, 12]))


def test_a_films_answers_do_not_know_the_box():
    """hfo2_film.answers on a sheet with no dipole of its own: the same film whatever the vacuum, though its box's eps
    and Z are not; and it polarises more along than across."""
    p, r = I.jnp.asarray(some()), []
    for gap in (12.0, 30.0):
        c = sheet(gap)
        Z, eps = (np.asarray(v) for v in I.bulk(p, *I.args_of(c)))
        r.append({**HF.answers({**c, "Z": Z, "eps": eps}), "box": eps[2, 2]})
    a, b = r
    assert a["box"] - 1 > 1.5 * (b["box"] - 1)
    for w in ("along", "across"):
        assert a[w] == pytest.approx(b[w], rel=2e-3)
    assert np.allclose(a["Z"], b["Z"], atol=2e-3) and a["along"] > 1.3 * a["across"]


def test_the_public_files_format(tmp_path):
    n = 96
    rng = np.random.default_rng(2)
    x, Z, s = rng.normal(size=(n, 3)), rng.normal(size=(n, 3, 3)), np.array(["O", "Hf", "O"] * 32)
    head = ('Lattice="10 0 0 0 11 0 0 0 12" Properties=species:S:1:pos:R:3:born:R:9 '
            'eps_macro="_JSON [[5.0, 0.1, 0.0], [0.1, 5.5, 0.0], [0.0, 0.0, 6.0]]" pbc="T T T"')
    rows = [" ".join([s[i], *map(repr, x[i].tolist()), *map(repr, Z[i].ravel().tolist())]) for i in range(n)]
    text = "\n".join([str(n), head, *rows]) + "\n"
    small = "\n".join(["2", head, *rows[:2]]) + "\n"
    (tmp_path / "a.xyz").write_text(text + small)
    c, = I.read_public(str(tmp_path / "a.xyz"))                            # the cells of 96 atoms alone, Hf first
    o = np.argsort(s != "Hf", kind="stable")
    assert c["hf"].sum() == 32 and c["hf"][:32].all() and np.allclose(c["x"], x[o])
    assert np.allclose(c["Z"][1, :, 2], Z[o][:, 1, 2]) and c["eps"][1, 1] == 5.5 and c["cell"][2, 2] == 12


def test_the_fit_finds_what_made_the_labels():
    true, C = some(3, 0.15), []
    for s in range(4):
        c = sheet(0.0, 10 + s)
        Z, e = I.bulk(I.jnp.asarray(true), *I.args_of(c))
        C.append({**c, "Z": np.asarray(Z), "eps": np.asarray(e)})
    p = I.fit(C[:3], steps=6, say=lambda *a, **k: None)
    before, after = I.errors(I.start(), C[3:]), I.errors(p, C[3:])
    assert after["rms"] < 0.25 * before["rms"] and after["rms"] < 0.06
    assert abs(after["eps_mean"]) < 0.25 * abs(before["eps_mean"]) + 0.02
    assert I.softest(p, C[3]["x"], C[3]["cell"], C[3]["hf"]) > 0


@pytest.mark.skipif(not os.path.exists(os.path.join(REPO, I.FIT)), reason="no calibration here")
def test_the_committed_calibration(monkeypatch):
    monkeypatch.chdir(REPO)
    d, p = json.load(open(I.FIT)), I.params()
    assert len(p) == I.N_PAR == 77 and d["cells"] == I.N_CAL
    e = I.errors(p, I.cells("held")[:2])
    assert e["rel"] < 0.13 and abs(e["eps_mean"]) < 0.8
