"""The flexible Born step's pieces (scripts/flex_born.py, 21 Dec): its torques are e4_a3_read's; on a small flexible
model with alpha(geometry) and the charge flux in a cell, the Born term vanishes at the read-out that made the truth,
its gradient in the read-out's output layers matches a finite difference, field_forces is the term's own field forces,
and gamma's closed-form refit at a fixed read-out recovers the gamma that made the truth."""
import os
import sys

import numpy as np
import jax
import pytest

import sseft  # noqa: F401  -- float64
from sseft import flexible as FX, linear as LIN

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from test_flexible import SURF, flexed, frozen, in_cell, one, structure, switched_on   # noqa: E402
import flex_born as FB                                                                   # noqa: E402
import phaseb_read as PR                                                                 # noqa: E402
from sseft.units import ang_to_bohr as A2B                                               # noqa: E402

BOX = 7.0


@pytest.fixture(scope="module")
def setup():
    from dataclasses import replace
    rung = frozen()
    p = switched_on(rung)
    rc = replace(in_cell(rung, A2B(np.eye(3) * BOX)), field_on_permanent=True)
    cell = np.eye(3) * BOX
    P = [PR.whole(flexed(8, 20 + k, box=BOX, cell=True), cell).reshape(-1, 3) for k in range(2)]
    batches = [one(structure(x, cell)) for x in P]
    n_all = int(p["readout"]["theta"][-1]["w"].shape[1])
    th0, unflat = LIN._flat_last(p["readout"], n_all)
    ro_of = lambda th: LIN._with_last({"readout": p["readout"]}, th, unflat)["readout"]   # noqa: E731
    SA = FX.with_alpha_geometry(SURF)
    return {"rung": rc, "p": p, "P": P, "batches": batches, "th0": np.asarray(th0), "ro_of": ro_of, "SA": SA}


def truth_at(s, fns, th):
    dF = FB.field_forces(fns, th, s["batches"], s["P"], [0, 1])
    import e4_a3_read as R
    tt = [np.stack([R.torques(dF[c][i], s["P"][c]) for i in range(3)]) for c in range(2)]
    tf = [dF[c].reshape(3, -1, 3, 3).sum(2) for c in range(2)]
    return list(dF), tt, tf


def test_born_term_and_gradient(setup):
    s = setup
    fns = FB.flex_fns(s["p"], s["rung"], s["ro_of"], FX.with_charge_flux(s["SA"], [4.3]))
    rng = np.random.default_rng(1)
    th_true = s["th0"] + 0.05 * np.abs(s["th0"]).mean() * rng.standard_normal(len(s["th0"]))
    ta, tt, tf = truth_at(s, fns, th_true)
    w = [1.0, 0.5, 2.0]
    L, _, out = FB.born_value_grad(fns, th_true, s["batches"], s["P"], tt, tf, ta, [0, 1], w, grad=False)
    assert L < 1e-20
    L0, g, _ = FB.born_value_grad(fns, s["th0"], s["batches"], s["P"], tt, tf, ta, [0, 1], w)
    assert L0 > 1e-12
    v = rng.standard_normal(len(s["th0"]))
    v *= 1e-4 * np.linalg.norm(s["th0"]) / np.linalg.norm(v)
    fd = (FB.born_value_grad(fns, s["th0"] + v, s["batches"], s["P"], tt, tf, ta, [0, 1], w, grad=False)[0]
          - FB.born_value_grad(fns, s["th0"] - v, s["batches"], s["P"], tt, tf, ta, [0, 1], w, grad=False)[0]) / 2
    assert abs(fd - g @ v) < 1e-4 * abs(g @ v)
    # its torques are e4_a3_read's
    import e4_a3_read as R
    tm = out[0][0]
    assert np.abs(tm[1] - R.torques(out[0][2][1], s["P"][0])).max() < 1e-12


def test_gamma_refit_at_fixed_readout(setup):
    s = setup
    th = s["th0"]
    f0 = FB.flex_fns(s["p"], s["rung"], s["ro_of"], s["SA"])
    f1 = FB.flex_fns(s["p"], s["rung"], s["ro_of"], FX.with_charge_flux(s["SA"], [1.0]))
    f3 = FB.flex_fns(s["p"], s["rung"], s["ro_of"], FX.with_charge_flux(s["SA"], [3.0]))
    d0, d1, d3 = (FB.field_forces(f, th, s["batches"], s["P"], [0, 1]) for f in (f0, f1, f3))
    g = FB.fit_gamma(d0, [d1 - d0], d3, np.arange(2))
    assert abs(g[0] - 3.0) < 1e-8 and np.abs(d1 - d0).max() > 1e-8


def test_linear_gamma(tmp_path):
    import json
    (tmp_path / "c.json").write_text(json.dumps({"linear_only": {"all_15": {"gamma": [4.31, 0.0]}}}))
    (tmp_path / "g.json").write_text(json.dumps({"gamma": [4.5, -4.6]}))
    assert FB.linear_gamma(str(tmp_path / "c.json")) == 4.31 and FB.linear_gamma(str(tmp_path / "g.json")) == 4.5
    assert jax is not None


def test_start_params(setup, tmp_path):
    import pickle
    import flex_train as FT
    p = setup["p"]
    p2 = jax.tree_util.tree_map(lambda x: np.asarray(x) * 1.5, p)
    with open(tmp_path / "seed1.pkl", "wb") as fh:
        pickle.dump(p2, fh)
    with open(tmp_path / "ro.pkl", "wb") as fh:
        pickle.dump(jax.tree_util.tree_map(lambda x: np.asarray(x) * 2.0, p["readout"]), fh)
    cfg = {"warm_start": str(tmp_path / "seed{seed}.pkl"), "model": {"readout": str(tmp_path / "ro.pkl")}}
    q, rec = FT.start_params(cfg, p, 1)
    a = jax.tree_util.tree_leaves(q["e0"])[0]
    assert np.allclose(np.asarray(a), 1.5 * np.asarray(jax.tree_util.tree_leaves(p["e0"])[0]))
    assert np.allclose(np.asarray(jax.tree_util.tree_leaves(q["readout"])[0]),
                       2.0 * np.asarray(jax.tree_util.tree_leaves(p["readout"])[0]))
    assert rec["from"].endswith("seed1.pkl") and "readout" in rec
    q0, rec0 = FT.start_params({}, p, 0)
    assert q0 is p and rec0 == {"from": "base"}
    with open(tmp_path / "bad.pkl", "wb") as fh:
        pickle.dump({"x": np.zeros(2)}, fh)
    with pytest.raises(SystemExit):
        FT.start_params({"model": {"readout": str(tmp_path / "bad.pkl")}}, p, 0)
