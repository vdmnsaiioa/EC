"""Exploratory, after A3's reading: the bulk diagnosis's driver (scripts/e4_a3_bulk.py, configs/e4_a3_bulk.yaml,
run_a3_bulk.sh) -- the variants' configurations, the rigid-body scores, the report's rules.  No training."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, REPO)

import e4_a3_bulk as B                                    # noqa: E402

CFG = os.path.join(REPO, B.BULK_CONFIG)


@pytest.fixture(autouse=True)
def _repo(monkeypatch):
    monkeypatch.chdir(REPO)


def test_every_variant_and_task():
    raw = B.load_bulk(CFG)
    for name in raw["variants"]:
        cfg, j18, a3, over = B.variant_config(name, CFG)
        assert a3["out"] == os.path.join("results/e4_a3_bulk", name)
        assert j18["clusters"] == B.A1_FILES["clusters"] and a3["cells"] == B.A1_FILES["cells"]
        for sec in ("model", "training"):
            for k, v in over.get(sec, {}).items():
                assert (cfg[sec][k] == v) if not isinstance(v, dict) else all(cfg[sec][k][kk] == vv
                                                                              for kk, vv in v.items())
    cfg, _, a3, _ = B.variant_config("f128", CFG)
    assert cfg["model"]["features"] == 128 and a3["cell_chunk"] == 1 and a3["lbfgs_max_hours"] == 40
    assert cfg["model"]["layers"] == 2 and cfg["training"]["adam"]["steps"] == 3000      # the rest is A3's
    cfg, _, a3, over = B.variant_config("a3", CFG)
    assert over == {} and a3["out"] == "results/e4_a3_train" and cfg["model"]["features"] == 32
    T = B.tasks(CFG)
    assert T[:6] == [("a3", arm, s) for arm in ("dagger", "ours_calibrated") for s in (0, 1, 2)]
    for v, arm, s in T:
        assert v == "a3" or v in raw["variants"]
        assert arm in B.variant_config(v, CFG)[2]["arms"]
    head = [ln for ln in open(os.path.join(REPO, "run_a3_bulk.sh")) if ln.startswith("#SBATCH --array=")][0]
    assert head.strip() == f"#SBATCH --array=0-{len(T) - 1}"
    assert subprocess.run(["bash", "-n", os.path.join(REPO, "run_a3_bulk.sh")]).returncode == 0


def test_refusals(tmp_path):
    raw = yaml.safe_load(open(CFG))
    bad = dict(raw, variants={"typo": {"model": {"feature": 64}}, "sec": {"loss": {}}, "a3x": {"a3": {"cell_chnk": 1}}})
    p = tmp_path / "b.yaml"
    yaml.safe_dump(bad, open(p, "w"))
    with pytest.raises(SystemExit, match="feature: no such key"):
        B.variant_config("typo", str(p))
    with pytest.raises(SystemExit, match="only"):
        B.variant_config("sec", str(p))
    with pytest.raises(SystemExit, match="cell_chnk: no such key"):
        B.variant_config("a3x", str(p))
    with pytest.raises(SystemExit, match="no variant"):
        B.variant_config("nope", str(p))
    yaml.safe_dump(dict(raw, variants={"a3": {}}), open(p, "w"))
    with pytest.raises(SystemExit, match="registered runs"):
        B.load_bulk(str(p))
    yaml.safe_dump(dict(raw, out="results", variants={"e4_a3_train": {}}), open(p, "w"))
    with pytest.raises(SystemExit, match="registered runs' directory"):
        B.variant_config("e4_a3_train", str(p))


def water(origin, angle=0.0):
    c, s = np.cos(angle), np.sin(angle)
    h = np.array([[0.7572, 0.5865, 0.0], [-0.7572, 0.5865, 0.0]]) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
    return np.vstack([np.zeros(3), h]) + origin


def test_rigid_terms():
    P = np.vstack([water([1.0, 1.0, 1.0]), water([5.0, 5.0, 5.0], 0.7)])
    rng = np.random.default_rng(0)
    F = rng.normal(size=(6, 3))
    net, tau = B.rigid_terms(F, P)
    np.testing.assert_allclose(net, F.reshape(2, 3, 3).sum(1))
    X = P.reshape(2, 3, 3)
    com = (B.MASS[None, :, None] * X).sum(1) / B.MASS.sum()
    np.testing.assert_allclose(tau[1], np.cross(X[1] - com[1], F[3:]).sum(0))
    cell = 10.0 * np.eye(3)
    Pw = P.copy()
    Pw[1] += [10.0, 0, 0]                                 # an H atom of molecule 0 wrapped into the next image
    net2, tau2 = B.rigid_terms(F, Pw, cell)
    np.testing.assert_allclose(net2, net)
    np.testing.assert_allclose(tau2, tau, atol=1e-12)
    T_ = np.tile(B.MASS, 2)[:, None] * [0.0, 0.0, 1.0]    # a force by mass (gravity's): no torque about the c.o.m.
    np.testing.assert_allclose(B.rigid_terms(T_, P)[1], 0.0, atol=1e-12)


def test_metrics():
    P = [np.vstack([water([1.0, 1.0, 1.0]), water([4.0, 1.0, 1.0], 0.3)])]
    rng = np.random.default_rng(1)
    Ft = [rng.normal(0, 1e-3, (6, 3))]
    m = B.metrics([-0.01], Ft, [-0.01], Ft, P, [2])
    assert m["energy_rmse_per_mol"] == 0 and m["net_force_rmse"] == 0 and m["torque_rmse"] == 0
    Fm = [Ft[0] * 1.1]
    m = B.metrics([-0.011], Fm, [-0.01], Ft, P, [2])
    assert m["energy_rmse_per_mol"] == pytest.approx(0.001 * B.KCAL / 2)
    assert m["net_force_rel"] == pytest.approx(0.1) and m["torque_rel"] == pytest.approx(0.1)
    assert m["net_force_rms_truth"] == pytest.approx(B._rms(B.rigid_terms(Ft[0] * B.KCAL_A, P[0])[0]))


def _score(v, arm, s, tr, va, frel=None):
    cells = lambda t, rel: {"energy_rmse_per_mol": 0.02, "net_force_rmse": t, "torque_rmse": t,     # noqa: E731
                            "net_force_rel": rel, "torque_rel": rel}
    cl = {"energy_rmse_per_mol": 0.03, "torque_rmse": 0.1}
    return {"variant": v, "arm": arm, "seed": s, "n_params": 1000, "training_hours": 2.0, "lbfgs_steps": 100,
            "lbfgs_stopped": "rule", "splits": {"train": {"cells": cells(tr, tr / 4.3), "clusters": cl},
                                                "valid": {"cells": cells(va, frel or va / 4.3), "clusters": cl}}}


def test_report_rules():
    S = {("a3", "dagger"): {s: _score("a3", "dagger", s, 0.36, 0.37) for s in (0, 1, 2)},
         ("a3", "ours_calibrated"): {0: _score("a3", "ours_calibrated", 0, 0.20, 0.45)},
         ("f128", "dagger"): {0: _score("f128", "dagger", 0, 0.10, 0.15, 0.035)},
         ("adam30k", "dagger"): {0: _score("adam30k", "dagger", 0, 0.34, 0.35)},
         ("f128", "ours_calibrated"): {0: _score("f128", "ours_calibrated", 0, 0.2, 0.30)}}
    lines, read = B.report(S)
    assert len(lines) == 1 + len(S)
    assert read["R1 a3 dagger: train/valid torque"].endswith("underfit (capacity or optimisation)")
    assert read["R1 a3 ours_calibrated: train/valid torque"].endswith("overfit (data)")
    assert read["R2 f128 dagger: valid torque against a3's"].endswith("-> matters")
    assert read["R2 adam30k dagger: valid torque against a3's"].endswith("does not matter")
    assert "R3 f128 dagger" in read and "R3 a3 dagger" not in read
    assert read["R4 f128: the response's added torque error (quadrature)"].endswith("a second problem (the near-range "
                                                                                   "response)")
    json.dumps(read)
