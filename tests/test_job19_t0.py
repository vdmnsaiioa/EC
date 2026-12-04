"""E4 job 19 (v0.0.50): T0 (K19.0: separability at 1000 A, rotation) and the decomposition of the test clusters'
interaction by term, for our model (scripts/e4_job19.py t0, decompose)."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, HERE)

import e4_job17 as J17                                    # noqa: E402
import e4_job19 as J                                      # noqa: E402
from test_job19_label import MONO, _test_inputs           # noqa: E402

SITE_Q, GAMMA = np.array([0.0, 0.5577, 0.5577, -1.1154]), 0.4061


def _model():
    """E4's model's rung (a mutual response) at initialisation, its read-out made to respond."""
    jax = pytest.importorskip("jax")
    import e4_water as E4
    from sseft import model as M, water as W
    cfg = E4.merge(E4.load_config(None), {"model": {"features": 8}})
    _, rung = E4.rungs_for("M_16C2pm_us_d20", cfg, np.eye(3) * 40.0)
    params = M.init_params(jax.random.PRNGKey(5), rung, energy_scale=1e-3)
    rng = np.random.default_rng(5)
    ro = params["readout"]
    ro["iso"][1]["b"] = ro["iso"][1]["b"] + 0.5
    ro["iso"][1]["w"] = ro["iso"][1]["w"] + 0.1 * rng.normal(size=ro["iso"][1]["w"].shape)
    ro["theta"][1]["w"] = ro["theta"][1]["w"] + 0.05 * rng.normal(size=ro["theta"][1]["w"].shape)
    pin = lambda P: W.pin_rigid_site_model([W.water_structure(p, pinned_q=False) for p in P], SITE_Q, GAMMA,
                                           int(rung.K), float(rung.omega0))
    return params, rung, pin


def _cluster(n, rng):
    out = []
    for k in range(n):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        out.append(MONO @ q.T + np.array([2.9 * k, 0.4 * (k % 2), 0.0]))
    return np.concatenate(out)


def test_rotations_and_frames(tmp_path):
    rot = J.rotated_monomers(MONO)
    D = lambda x: np.sort(np.linalg.norm(x[:, None] - x[None], axis=-1).ravel())
    assert len(rot) == 8 and all(np.allclose(D(r), D(MONO)) for r in rot)
    assert all(np.allclose(r.mean(0), MONO.mean(0)) for r in rot) and not np.allclose(rot[0], rot[1])
    _, _, pp = _test_inputs(tmp_path)
    F = J.t0_frames(pp)
    for n, (A, B) in F.items():
        assert all(abs(J17.min_distance(a, b) - J.T0_GAP) < 1e-6 for a, b in zip(A, B))


def test_decompose_and_t0():
    from sseft import train as T_
    params, rung, pin = _model()
    rng = np.random.default_rng(1)
    C = [_cluster(3, rng), _cluster(5, rng)]
    terms = J.decompose_terms(params, rung, pin(C))
    E = T_.predict_energies(params, rung, pin(C), chunk=1)
    np.testing.assert_allclose([t["total"] for t in terms], E, rtol=1e-9, atol=1e-12)   # energy_single's, term by term
    for t in terms:
        assert {"E_coul", "E_disp", "E_bf", "E_bf_first", "e0"} <= set(t)
        assert abs(t["E_bf"] - t["E_bf_first"]) > 1e-9                                 # a mutual part
        assert abs(sum(v for k, v in t.items() if k not in ("total", "E_bf_first")) - t["total"]) < 1e-12
    # T0: two clusters 1000 A apart interact by at most their dipoles' 1/R^3; a lone molecule's energy is invariant
    A = _cluster(4, rng)
    u = np.array([1.0, 0.0, 0.0])
    B = A + (A[:, 0].max() - A[:, 0].min() + J.T0_GAP) * u
    inter, rot = J.t0_ours(params, rung, pin, {4: (A[None], B[None])}, MONO)
    assert abs(inter[4]).max() < 1e-5 and len(rot) == 8
    assert np.ptp(rot) < 1e-8 * max(1.0, np.abs(rot).max())


def test_near_far():
    """the first-order response molecule by molecule: all the sources within R is all of them; none within R (bar its
    own) is the molecule alone; the molecules' interactions add up to decompose_terms' first-order response."""
    params, rung, pin = _model()
    rng = np.random.default_rng(2)
    C = [_cluster(4, rng)]
    nf = J.near_far(params, rung, pin(C), radii=(0.1, 100.0))[0]
    np.testing.assert_allclose(nf["near100"], nf["all"], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(nf["near0.1"], nf["alone"], rtol=1e-12, atol=1e-15)
    assert np.abs(nf["all"] - nf["alone"]).max() > 1e-8 and list(nf["coordination"]) == [1, 2, 2, 1]
    t = J.decompose_terms(params, rung, pin(C))[0]
    np.testing.assert_allclose(np.sum(nf["all"] - nf["alone"]), t["E_bf_first"], rtol=1e-6, atol=1e-12)


def test_read_diag(tmp_path, capsys):
    """read-diag: the training clusters' response and E_0's share cancelling it (against the dagger's), the test
    clusters near and far, by coordination."""
    import json
    from types import SimpleNamespace
    K = J.KCAL
    tr = [{"E_bf": -0.002 * n, "e0": 0.0019 * n, "E_field": 0.0, "total": -0.0001 * n} for n in (2, 3, 3)]
    trd = [{"e0": 0.0, "E_field": 0.0, "total": -0.0001 * n} for n in (2, 3, 3)]
    nf = [{"all": [-0.003, -0.004], "alone": [0.0, 0.0], "near6": [-0.0025, -0.003], "near12": [-0.003, -0.004],
           "coordination": [1, 1]}]
    base = {"rung": "M_16C2pm_us_d20", "seed": 0, "radii": [6.0, 12.0], "test_size": [6], "near_far": nf,
            "train_size": [2, 3, 3], "train_terms": tr}
    json.dump(base, open(tmp_path / "diag__e4_job19__M_16C2pm_us_d20__seed0.json", "w"))
    json.dump({**base, "rung": "M_16pm_us_d20", "near_far": [], "train_terms": trd},
              open(tmp_path / "diag__e4_job19__M_16pm_us_d20__seed0.json", "w"))
    old = J.TEST19_SIZES
    J.TEST19_SIZES = (6,)
    try:
        J.run_read_diag(SimpleNamespace(harness_dir=str(tmp_path)))
    finally:
        J.TEST19_SIZES = old
    out = capsys.readouterr().out
    assert f"2: {-0.002 * K:+.3f} (0.000)" in out                       # the training clusters' response per molecule
    assert "2: 0.950, 3: 0.950" in out                                   # 0.0019 / 0.002 cancelled
    assert f"within 6 A {(-0.0055 / 2) * K:+.3f}" in out and "1: " in out
