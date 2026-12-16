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


# ------------------------------------------------------------------------------------------------------- the recipe
def test_the_recipe_arm(tmp_path):
    _, _, a3, _ = B.variant_config("same", CFG)
    spec, cal = a3["arms"]["ours_born"], a3["arms"]["ours_calibrated"]
    assert {k: spec[k] for k in ("rung", "match", "calibration")} == {k: cal[k] for k in ("rung", "match", "calibration")}
    assert B.born_spec(spec)["w_born"] == 0.1 and B.born_spec(cal) is None
    assert "ours_born" not in B.variant_config("a3", CFG)[2]["arms"]          # never among the registered runs
    raw = yaml.safe_load(open(CFG))
    p = tmp_path / "b.yaml"
    yaml.safe_dump(dict(raw, variants={**raw["variants"], "w3": {"a3": {"arms": {"ours_born": {"born": {"w_born": 1e-3}}}}}}),
                   open(p, "w"))
    _, _, a3w, _ = B.variant_config("w3", str(p))
    assert a3w["arms"]["ours_born"]["born"]["w_born"] == 1e-3 and a3w["arms"]["ours_born"]["born"]["params"] == "last"
    yaml.safe_dump(dict(raw, arms={"dagger": {"rung": "M_16pm_us_d20"}}), open(p, "w"))
    with pytest.raises(SystemExit, match="registered arms"):
        B.variant_config("same", str(p))
    with pytest.raises(SystemExit, match="unknown settings"):
        B.born_spec({**spec, "born": {"w": 1}})
    with pytest.raises(SystemExit, match="matching and calibration"):
        B.born_spec({"rung": "M_16C2pm_us_d20_rs", "born": {}})
    assert B.born_paths({"out": "x"}, "ours_born")[0] == os.path.join("x", "ours_born.born.readout.pkl")
    yaml.safe_dump(dict(raw, tasks=["same:ours_born:born", "same:ours_born:1"]), open(p, "w"))
    assert B.tasks(str(p)) == [("same", "ours_born", "born"), ("same", "ours_born", 1)]


def test_report_recipe_rules():
    def sc(v, arm, t, field=None, probes=None, born=None):
        r = _score(v, arm, 0, t, t)
        if field is not None:
            r["field"] = {"held": {"torques": {"rel_rms": field}}}
        if probes is not None:
            r["far_probes"] = {"interaction_rel": probes}
        if born is not None:
            r["born"] = {"held_torque_rel_rms": born, "start_held_torque_rel_rms": 0.130,
                         "matching_start": {"probes": 2.87e-6, "calibration": 9.27e-7},
                         "matching_end": {"probes": 3.50e-6, "calibration": 2.0e-6},
                         "calibration_read_end": {"trace_ratio_mean": 0.9999}}
        return {0: r}
    S = {("a3", "ours_calibrated"): sc("a3", "ours_calibrated", 0.43, 0.130, 0.040),
         ("a3", "dagger"): sc("a3", "dagger", 0.37, 0.29, 0.30),
         ("same", "ours_born"): sc("same", "ours_born", 0.40, 0.023, 0.045, born=0.023)}
    _, read = B.report(S)
    assert read["R5 same ours_born: WP5's held-out torques"].endswith("holds -> fixed")
    r6 = "R6 same ours_born: the training far probes' matching error, after the Born step against before"
    assert "(1.22x) -> the anchors hold;" in read[r6] and "trace ratio 0.9999" in read[r6]
    assert "no zero-field cost" in read["R7 same ours_born: the zero-field forces"]
    S[("same", "ours_born")][0]["field"]["held"]["torques"]["rel_rms"] = 0.03     # E_0 moved the field's forces
    S[("same", "ours_born")][0]["born"]["matching_end"]["probes"] = 3.90e-6          # 1.36x
    _, read = B.report(S)
    assert "BROKEN" in read["R5 same ours_born: WP5's held-out torques"]
    assert "(1.36x) -> the far field gave way" in read[r6]


def test_energy_weight_keeps_a3_matching(tmp_path):
    """16 Dec: a variant that changes E_0's energy weight keeps A3's read-out, matched at A3's weight: the Born step's
    probe rows at that weight, and no matching again at the variant's own (its cache's key does not hold the weight)."""
    cfg, _, a3, _ = B.variant_config("ew1")
    assert float(cfg["training"]["loss"]["energy_weight"]) == 1.0 and a3["matching_energy_weight"] == 100.0
    assert "matching_energy_weight" not in B.variant_config("same")[2]
    a3x = {**a3, "out": str(tmp_path)}
    with pytest.raises(SystemExit, match="A3's matching"):
        B.matching_guard(a3x, "ours_born")
    B.matching_guard(a3x, "dagger")                                          # no read-out, nothing to match
    (tmp_path / "matched_M_16C2pm_us_d20_x.pkl").write_bytes(b"")
    B.matching_guard(a3x, "ours_born")
    B.matching_guard(a3x, "ours_calibrated")


def test_e0_of_reads_a_recipe_variant_against_its_e0(tmp_path):
    """16 Dec: a variant that changes only the recipe's settings (ew1w3: the Born step at 1e-3) is read against the runs
    of the variant whose E_0 it shares (its e0_of), and e0_of is refused where the E_0 settings differ."""
    cfg, _, a3, _ = B.variant_config("ew1w3")
    assert float(cfg["training"]["loss"]["energy_weight"]) == 1.0 and a3["arms"]["ours_born"]["born"]["w_born"] == 1e-3
    assert a3["matching_energy_weight"] == 100.0 and a3["out"].endswith("ew1w3")
    refs = B.e0_refs()
    assert refs["ew1w3"] == "ew1" and refs["same"] == "a3"
    raw = yaml.safe_load(open(CFG))
    p = tmp_path / "b.yaml"
    yaml.safe_dump(dict(raw, variants={**raw["variants"], "bad": {"e0_of": "ew10", "training": {"loss": {"energy_weight": 1.0}}}}),
                   open(p, "w"))
    with pytest.raises(SystemExit, match="same E_0 settings"):
        B.variant_config("bad", str(p))
    S = {("ew1", "ours_calibrated"): {0: _score("ew1", "ours_calibrated", 0, 0.30, 0.30)},
         ("ew1", "dagger"): {0: _score("ew1", "dagger", 0, 0.21, 0.21)},
         ("ew1w3", "ours_born"): {0: _score("ew1w3", "ours_born", 0, 0.25, 0.25)}}
    S[("ew1w3", "ours_born")][0]["born"] = {"held_torque_rel_rms": 0.03, "start_held_torque_rel_rms": 0.130,
                                            "matching_start": {"probes": 2.87e-6, "calibration": 9.27e-7},
                                            "matching_end": {"probes": 3.0e-6, "calibration": 8.7e-7}}
    _, read = B.report(S, refs)
    assert "no zero-field cost" in read["R7 ew1w3 ours_born: the zero-field forces"]
    _, read = B.report(S)                                                      # without the references: not read
    assert "R7 ew1w3 ours_born: the zero-field forces" not in read


def test_born_term_needs_no_e0():
    """the Born step runs on E_0 at its initialisation: a field's forces F(E) - F(0) are the same under two different
    E_0s with the same read-out (E_0 never sees the external field), while the zero-field forces differ."""
    from dataclasses import replace
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    import e4_a3_train as TR
    import e4_water as E4
    from sseft import model as M, water as W
    cfg, j18, a3 = TR.load_config(os.path.join(REPO, "configs/e4_a3.yaml"))
    K, om = int(cfg["model"]["K"]), float(cfg["model"]["omega0"])
    X = TR.cell_arrays(a3["cells"], a3["d3"])
    d3 = json.load(open(a3["pins"]))["d3"]
    rung_cell, rung_open = (TR.with_d3(r) for r in E4.rungs_for("M_16C2pm_us_d20_rs", cfg, W.ang_to_bohr(X["cell"])))
    rung = replace(rung_open, field_on_permanent=True)
    Q = X["positions"][0].reshape(-1, 3, 3)                                        # molecule 0 and its two nearest
    near = np.argsort(np.linalg.norm(Q[:, 0] - Q[0, 0], axis=1))[:3]                # (raw positions: whole, inside E_0's
    P = Q[near].reshape(-1, 3)                                                      # reach), open
    st = W.water_structure(P, pinned_q=False)
    W.pin_rigid_site_model([st], X["site_q"], X["site_gamma"], K, om)
    W.pin_d3_dispersion([st], d3, K, om)
    from sseft.structure import pad_batch
    b = {k: v[0] for k, v in pad_batch([st], n_freq=K).items()}
    p1 = M.init_params(jax.random.PRNGKey(1), rung, energy_scale=1e-3)
    p2 = M.init_params(jax.random.PRNGKey(2), rung, energy_scale=1e-3)
    rng = np.random.default_rng(0)
    ro = jax.tree_util.tree_map(lambda v: jnp.asarray(v) + 0.05 * rng.standard_normal(np.shape(v)), p1["readout"])
    # every parameter but the read-out's moved (E_0's output layers start at zero): two different E_0s, field heads too
    p2 = {k: (v if k == "readout" else jax.tree_util.tree_map(
        lambda x: jnp.asarray(x) + 0.1 * rng.standard_normal(np.shape(x)), v)) for k, v in p2.items()}
    p1, p2 = E4.with_readout(p1, ro), E4.with_readout(p2, ro)
    E = jnp.array([0.0, 0.0, 0.03 / 51.42206747632595])
    f = jax.jit(lambda p, e: M.energy_forces_single(p, rung, {**b, "E_ext": e})[1])
    z = jnp.zeros(3)
    d1, d2 = np.asarray(f(p1, E) - f(p1, z)), np.asarray(f(p2, E) - f(p2, z))
    assert np.abs(d1).max() > 1e-6                                                 # the field moves the forces
    assert np.abs(np.asarray(f(p1, z) - f(p2, z))).max() > 1e-4                    # the two E_0s differ
    np.testing.assert_allclose(d1, d2, rtol=0, atol=1e-12 * np.abs(d1).max())


# ------------------------------------------------------------------------------------------- the learning curves
def test_learning_curve_subsets():
    rng = np.random.default_rng(0)
    C = {"valid": rng.random(500) < 0.1}
    X = {"split": np.where(np.arange(210) % 7 == 0, "valid", "train")}
    sub = {p: B.fraction_subset(C, X, p) for p in (10, 25, 50, 100)}
    n_c, n_x = int((~C["valid"]).sum()), int((X["split"] == "train").sum())
    for p, (c, x) in sub.items():
        assert len(c) == int(np.ceil(p / 100 * n_c)) and len(x) == int(np.ceil(p / 100 * n_x))
        assert not any(C["valid"][i] for i in c) and all(X["split"][f] == "train" for f in x)
    assert sub[10][0] <= sub[25][0] <= sub[50][0] <= sub[100][0]                      # nested
    assert sub[10][1] <= sub[25][1] <= sub[50][1] <= sub[100][1]
    assert B.fraction_subset(C, X, 25) == sub[25]                                     # fixed


def test_learning_curve_variants():
    for v, pct in (("lc10", 10), ("lc25", 25), ("lc50", 50)):
        cfg, _, a3, _ = B.variant_config(v, CFG)
        assert a3["fraction"] == pct and B.born_source(a3)["out"] == "results/e4_a3_bulk/adam30kew1w3"
        ref = B.variant_config("adam30kew1", CFG)[0]
        assert cfg["training"] == ref["training"] and cfg["model"] == ref["model"]
    raw = yaml.safe_load(open(CFG))
    assert raw["variants"]["adam30kew1w3"]["a3"]["arms"] == raw["variants"]["lc10"]["a3"]["arms"]
    head = [ln for ln in open(os.path.join(REPO, "run_a3_lc_mace.sh")) if ln.startswith("#SBATCH --array=")][0]
    assert head.strip() == "#SBATCH --array=0-35"
    assert subprocess.run(["bash", "-n", os.path.join(REPO, "run_a3_lc_mace.sh")]).returncode == 0
