"""scripts/ions_coord.py (notes/hfo2-films.md section 13): with the new numbers at zero it is ions_c.py; each term does
what its line says to an atom's polarisability; the counts of neighbours; the weights; and the new films' table."""
import json
import os
import sys

import numpy as np
import pytest

jnp = pytest.importorskip("jax.numpy")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import hfo2_film as HF                                                                 # noqa: E402
import ions_c as I                                                                     # noqa: E402
import ions_coord as K                                                                 # noqa: E402


@pytest.fixture
def extended(monkeypatch):
    monkeypatch.chdir(REPO)
    monkeypatch.setattr(I, "local", K.local)
    I.jax.clear_caches()
    yield
    I.jax.clear_caches()


def test_nothing_new_changes_nothing(monkeypatch):
    monkeypatch.chdir(REPO)
    u = HF.unit("film", 0)
    p, a = I.params(), I.args_of(u)
    Z, e = (np.asarray(v) for v in I.bulk(jnp.asarray(p), *a))
    monkeypatch.setattr(I, "local", K.local)
    I.jax.clear_caches()
    Y, f = (np.asarray(v) for v in I.bulk(jnp.asarray(K.pad(p)), *a))
    I.jax.clear_caches()
    assert np.abs(Y - Z).max() < 1e-10 and np.abs(f - e).max() < 1e-10


def test_the_terms(extended):
    u = HF.unit("film", 0)
    x, cell, hf, _, T = I.args_of(u)
    base = K.pad(I.params())
    N = K.coordination(u) - np.where(u["hf"], *K.REF)
    assert np.abs(K.coordination(u) - HF.neighbours(u["cell"], u["x"], u["hf"])).max() < 0.95   # one long bond at most

    def alpha(**new):
        p = base.copy()
        for k, v in new.items():
            p[K.NEW[k]] = v
        return np.asarray(I.local(jnp.asarray(p), x, cell, hf, T)[4])
    d = alpha(gamma=(0.1, -0.2)) - alpha()
    assert np.allclose(d, (np.where(u["hf"], 0.1, -0.2) * N ** 2)[:, None, None] * np.eye(3))
    d = np.linalg.eigvalsh(alpha(vv=(0.3, 0.3)) - alpha())
    assert np.abs(d[:, :2]).max() < 1e-12 and d[:, 2].max() > 0.05                        # one direction, v's
    q = base.copy()
    q[K.NEW["flux"]] = 0.01
    a, b = (np.asarray(I.local(jnp.asarray(v), x, cell, hf, T)[1]) for v in (q, base))
    assert abs((a - b).sum()) < 1e-10 and np.abs(a - b).max() > 1e-3                       # charge moves, none is made


def test_what_counts_more(extended, monkeypatch):
    one = {**HF.unit("bulk", 0), "Z": np.zeros((3, 12, 3)), "eps": np.eye(3)}
    monkeypatch.setattr(I, "cells", lambda part=None: [one])
    C = K.Calibration("bulk")
    r = C.residual(K.pad(I.params()))
    monkeypatch.setattr(K, "lacking", lambda c: np.arange(12) == 3)
    C.low()
    s = (C.residual(K.pad(I.params())) / r)[:108].reshape(3, 12, 3)
    assert np.allclose(np.delete(s, 3, 1), 1) and np.allclose(s[:, 3], 4) and np.allclose(C.weight[-9:], 1)


@pytest.mark.skipif(not os.path.exists(os.path.join(REPO, HF.DFT, "new_7.npz")), reason="no DFT of the new films here")
def test_the_new_films(extended, monkeypatch, tmp_path):
    """what was scored is scored the same here as by hfo2_blind.py."""
    json.dump({"p": {"films: gamma N^2": K.pad(I.params()).tolist()}}, open(tmp_path / "coord.json", "w"))
    monkeypatch.setattr(K, "OUT", str(tmp_path / "coord"))
    K.run_new(None)
    rows = (tmp_path / "coord_new.txt").read_text().split("\n")
    blind = json.load(open(os.path.join(REPO, "results", "hfo2", "blind.json")))["new"]
    for name, arm in (("bulk: as it was scored", "ours, bulk"), ("films: as it was scored", "ours, thin"),
                      ("sheet by hand", "by hand, -"), ("films: gamma N^2", "ours, bulk")):
        row = next(r for r in rows if r.startswith(name))[34:].split()
        want = [blind[arm][k] for k in ("alpha along", "alpha across", "field along", "field across", "edge")]
        assert np.all(np.abs(np.array(row[:5], float) - want) < [0.051, 0.051, 6e-4, 6e-4, 6e-4]) and len(row) == 9
