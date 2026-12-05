"""E4 job 20 (v0.0.51; notes/e4-job20-preregistration.md): the range-separated response (sseft.model.Rung.bf_near_on /
bf_near_off), its read-out held from another run (scripts/e4_job18.py held_matched) and the readings
(scripts/e4_job20.py read)."""
import json
import os
import pickle
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, HERE)

from test_job19_label import MONO, _test_inputs           # noqa: E402

SITE_Q, GAMMA = np.array([0.0, 0.5577, 0.5577, -1.1154]), 0.4061


def _model():
    """E4's model's rung and the range-separated one at initialisation, the read-out made to respond (test_job19_t0)."""
    jax = pytest.importorskip("jax")
    import e4_water as E4
    from sseft import model as M, water as W
    cfg = E4.merge(E4.load_config(None), {"model": {"features": 8}})
    _, base = E4.rungs_for("M_16C2pm_us_d20", cfg, np.eye(3) * 40.0)
    _, rs = E4.rungs_for(E4.RS_RUNG, cfg, np.eye(3) * 40.0)
    params = M.init_params(jax.random.PRNGKey(5), base, energy_scale=1e-3)
    rng = np.random.default_rng(5)
    ro = params["readout"]
    ro["iso"][1]["b"] = ro["iso"][1]["b"] + 0.5
    ro["iso"][1]["w"] = ro["iso"][1]["w"] + 0.1 * rng.normal(size=ro["iso"][1]["w"].shape)
    ro["theta"][1]["w"] = ro["theta"][1]["w"] + 0.05 * rng.normal(size=ro["theta"][1]["w"].shape)
    pin = lambda P: W.pin_rigid_site_model([W.water_structure(p, pinned_q=False) for p in P], SITE_Q, GAMMA,
                                           int(base.K), float(base.omega0))
    return params, base, rs, pin


def _chain(n, rng, step=2.9):
    out = []
    for k in range(n):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        out.append(MONO @ q.T + np.array([step * k, 0.4 * (k % 2), 0.0]))
    return np.concatenate(out)


def test_range_separated_response():
    """the energy less the near response (aux E_bf_near); the dipole and the polarisability unchanged; two clusters
    beyond the taper interact as without it; every source near: the response gone; none near: unchanged; first order
    too (bf_mutual 0); the forces finite."""
    import jax
    import jax.numpy as jnp
    from sseft import model as M, structure as S, train as T_
    params, base, rs, pin = _model()
    assert rs.bf_near_off > rs.bf_near_on > 0 and base.bf_near_off == 0 and rs.bf_mutual == -1
    rng = np.random.default_rng(1)
    A = _chain(4, rng)
    b = {k: v[0] for k, v in S.pad_batch(pin([A]), n_freq=base.K).items()}
    tot = lambda rg: jax.jit(lambda bb: M._total_energy(params, rg, bb, bb["mask"], subtract_atoms=False))
    Eb, axb = tot(base)(b)
    Er, axr = tot(rs)(b)
    assert "E_bf_near" not in axb and float(axr["E_bf_near"]) > 1e-5               # the near response is a binding
    np.testing.assert_allclose(float(Er - Eb), float(axr["E_bf_near"]), atol=1e-14)
    np.testing.assert_allclose(float(axr["E_bf"]), float(axb["E_bf"]), atol=1e-14)  # the whole response, as before
    z = jnp.zeros(3)
    for rg in (base, rs):
        g = lambda ext, rg=rg: M.whole_induced_dipole(params, rg, {**b, "E_ext": ext})
        if rg is base:
            mu0, al0 = np.asarray(g(z)), np.asarray(jax.jacfwd(g)(z))
        else:
            np.testing.assert_allclose(np.asarray(g(z)), mu0, rtol=1e-12, atol=1e-14)
            np.testing.assert_allclose(np.asarray(jax.jacfwd(g)(z)), al0, rtol=1e-12, atol=1e-12)
    every = replace(rs, bf_near_on=1e3, bf_near_off=2e3)
    Ee, _ = tot(every)(b)
    np.testing.assert_allclose(float(Ee), float(Eb - axb["E_bf"]), atol=1e-13)
    none = replace(rs, bf_near_on=1e-3, bf_near_off=2e-3)
    En, _ = tot(none)(b)
    np.testing.assert_allclose(float(En), float(Eb), atol=1e-13)
    for rg in (replace(base, bf_mutual=0), replace(rs, bf_mutual=0)):              # first order
        _, ax = tot(rg)(b)
        if rg.bf_near_off > 0:
            assert 0 < float(ax["E_bf_near"]) < -float(ax["E_bf"]) * 1.000001
    B = A + np.array([A[:, 0].max() - A[:, 0].min() + 7.0, 0.0, 0.0])             # 7 A: beyond the taper
    inter = {}
    for rg in (base, rs):
        e = lambda P: T_.predict_energies(params, rg, pin(P), chunk=1)
        inter[rg.name] = float((e([np.concatenate([A, B])]) - e([A]) - e([B]))[0])
    assert abs(inter[base.name]) > 1e-6
    np.testing.assert_allclose(inter[rs.name], inter[base.name], rtol=1e-9, atol=1e-15)
    E, F = jax.jit(lambda bb: M.energy_forces_single(params, rs, bb))(b)
    assert np.all(np.isfinite(np.asarray(F)))


def test_rung_and_held_readout(tmp_path):
    """the rung's key without the new fields is v0.0.50's; held_matched loads another rung's cached read-out and
    refuses a cache of another energy scale or probe set."""
    pytest.importorskip("jax")
    import e4_water as E4
    import e4_job18 as J18
    from sseft import model as M
    cfg, j18 = J18.load_config(os.path.join(REPO, "configs", "e4_job20c.yaml"))
    assert j18["readout_from"] == {"rung": "M_16C2pm_us_d20", "dir": "results/e4_job19c"}
    assert list(cfg["rungs"]) == [E4.RS_RUNG]
    cell = np.eye(3) * 40.0
    _, ref = E4.rungs_for("M_16C2pm_us_d20", cfg, cell)
    _, rs = E4.rungs_for(E4.RS_RUNG, cfg, cell)
    assert M.is_response_free(rs, replace(rs, band_fields=-1, bf_near_on=0.0, bf_near_off=0.0))
    old = E4.rung_key(ref)
    assert "bf_near" not in old and "bf_near_off=" in E4.rung_key(rs)
    assert E4.model_record(E4.RS_RUNG, cfg, rs)["near_response_removed_angstrom"] == [5.0, 6.0]
    probes, scale, block = {"hash": "abc"}, 1.25e-3, {"hash": "clxyz"}
    d = tmp_path / "e4_job19c"
    d.mkdir()
    with open(d / "matched_M_16C2pm_us_d20_abc_liqclxyz.pkl", "wb") as fh:
        pickle.dump({"rung": old + "_liqclxyz", "scale": scale, "readout": {"x": np.ones(2)},
                     "match": {"objective": [(1.0, 0.5)]}}, fh)
    held = {"rung": "M_16C2pm_us_d20", "dir": str(d)}
    ro, match = J18.held_matched(held, cfg, cell, probes, scale, [], block)
    assert np.allclose(ro["x"], 1.0) and match["held_from"]["rung"] == "M_16C2pm_us_d20"
    with pytest.raises(SystemExit):
        J18.held_matched(held, cfg, cell, probes, 2 * scale, [], block)            # another energy scale
    with pytest.raises(SystemExit):
        J18.held_matched(held, cfg, cell, probes, scale, [], None)                 # no calibration: another cache


def test_read20(tmp_path, capsys):
    """the readings on toy files: T8b from the pairs' single clusters, the training fit, the leftover over the dagger,
    and the verdicts K20.0-K20.6."""
    import e4_job17 as J17
    import e4_job17p as J17P
    import e4_job19 as J19
    import e4_job20 as J
    from test_job19_read import _labels
    c, q, pp = _test_inputs(tmp_path)
    lab = _labels(tmp_path, c, q, pp)
    data = tmp_path / "data"
    J19.run_assemble_test(SimpleNamespace(labels=lab, clusters=c, probes=q, pairs=pp, data=str(data), xc="wb97m_v",
                                          basis="def2-tzvppd"))
    T = J17.load_truth(str(data / "job17_wb97mv.npz"))
    tt = np.load(data / "job19_test_truth.npz")
    R = J17P.load_response(str(data / "job19_response.npz"))
    kc = J19.HARTREE_KCAL
    idx = np.asarray(tt["test_index"])
    tsz = np.asarray(tt["test_size"])
    hd = tmp_path / "harness"
    hd.mkdir()
    # per molecule (kcal/mol): T8's error, T8b's, the training fit; the dagger's decomposition at +0.1
    spec = {"ours": ("e4_job19", "M_16C2pm_us_d20", -0.4, -0.3, 0.031),
            "calibrated": ("e4_job19c", "M_16C2pm_us_d20", -0.15, -0.1, 0.030),
            "dagger": ("e4_job19", "M_16pm_us_d20", 0.1, 0.1, 0.017),
            "rs": ("e4_job20", "M_16C2pm_us_d20_rs", -0.1, -0.1, 0.018),
            "rs_calibrated": ("e4_job20c", "M_16C2pm_us_d20_rs", 0.05, 0.05, 0.019)}
    roles = {}
    for role, (dn, rung, e8, e8b, fit) in spec.items():
        d = tmp_path / dn
        d.mkdir(exist_ok=True)
        roles[role] = (str(d), rung)
        for seed in (0, 1):
            stem = d / f"{rung}_seed{seed}"
            E_test = np.full(len(idx) + 1, np.nan)
            E_test[idx] = np.asarray(tt["test_energy"]) + e8 * tsz / kc
            json.dump({"readings": {"test_energy": E_test.tolist(), "train_energy_rmse_per_molecule": fit}},
                      open(str(stem) + ".json", "w"))
            tag = J17.harness_tag(str(stem))
            cl = {str(n): {"E_A": (c_["E_A"] + e8b * n / kc).tolist(), "E_B": (c_["E_B"] + e8b * n / kc).tolist(),
                           "E_AB": np.nan_to_num(c_["E_AB"] + 2 * e8b * n / kc).tolist()}
                  for n, c_ in T["clusters"].items()}
            json.dump({"truth_hash": T["hash"], "clusters": cl}, open(hd / (tag + ".json"), "w"))
            json.dump({"response": (1.02 * R["response"]).tolist(), "dipole": R["dipole"].tolist()},
                      open(hd / ("response__" + tag + ".json"), "w"))
            json.dump({"sep_rms": 1e-7, "rot_spread": 1e-11}, open(hd / ("t0__" + tag + ".json"), "w"))
            terms = [{"total": float(e), "e0": 0.0, "E_bf": -0.001, "E_bf_near": 0.0009 if "rs" in role else 0.0}
                     for e in E_test[idx]]
            json.dump({"test_index": idx.tolist(), "terms": terms}, open(hd / ("decomp__" + tag + ".json"), "w"))
    md = tmp_path / "mace"
    md.mkdir()
    ev = J19.EV_PER_HARTREE
    np.savez(md / "maceles_job19_s0_stagetwo.npz", tag=np.array("maceles_job19_s0_stagetwo"), kind=np.array("MACELES"),
             **{f"n{n}_E_A": (c_["E_A"] + 0.2 * n / kc) * ev for n, c_ in T["clusters"].items()},
             **{f"n{n}_E_B": (c_["E_B"] + 0.2 * n / kc) * ev for n, c_ in T["clusters"].items()},
             **{f"n{n}_E_AB": np.nan_to_num(c_["E_AB"]) * ev for n, c_ in T["clusters"].items()},
             test_index=idx, test_E=(np.asarray(tt["test_energy"]) + 0.105 * tsz / kc) * ev, test_E_alone=np.zeros(len(idx)))
    e1 = -76.4 * ev                                                         # a foundation model: total energies
    np.savez(md / "polar-1-m.npz", tag=np.array("polar-1-m"), kind=np.array("MACEPolar"),
             **{f"n{n}_E_A": (c_["E_A"] + n * (-76.4 + 0.1 / kc)) * ev for n, c_ in T["clusters"].items()},
             **{f"n{n}_E_B": (c_["E_B"] + n * (-76.4 + 0.1 / kc)) * ev for n, c_ in T["clusters"].items()},
             **{f"n{n}_E_AB": np.nan_to_num(c_["E_AB"]) * ev for n, c_ in T["clusters"].items()},
             test_index=idx, test_E=np.asarray(tt["test_energy"]) * ev + tsz * e1, test_E_alone=tsz * e1)
    old_ours, old_arms = J19.OURS, J.ARMS20
    J19.OURS = {k: roles[k] for k in ("ours", "calibrated", "dagger")}
    J.ARMS20 = {"rs": (*roles["rs"], "ours"), "rs_calibrated": (*roles["rs_calibrated"], "calibrated")}
    try:
        out = J.run_read(SimpleNamespace(pairs19=str(data / "job17_wb97mv.npz"), truth=str(data / "job19_test_truth.npz"),
                                         resp=str(data / "job19_response.npz"), harness_dir=str(hd),
                                         mace=[str(md / "*.npz")], mace_t0=[], out=str(tmp_path / "r20.json")))
    finally:
        J19.OURS, J.ARMS20 = old_ours, old_arms
    t8b = out["t8b"]
    assert t8b["ours"]["0"]["16"][0] == pytest.approx(0.3) and t8b["ours"]["0"]["16"][1] == pytest.approx(-0.3)
    assert t8b["maceles"]["0"]["8"][1] == pytest.approx(0.2)
    assert t8b["polar-1-m"]["0"]["16"][1] == pytest.approx(0.1)            # its molecules' total energies taken off
    assert out["leftover"]["rs"]["32"] == pytest.approx(-0.2) and out["leftover"]["ours"]["32"] == pytest.approx(-0.5)
    K = out["K"]
    assert all(K[k][0] == "holds" for k in ("K20.0", "K20.1", "K20.2", "K20.3", "K20.4", "K20.5", "K20.6")), K
    assert "rs 0.018" in K["K20.1"][1]
    assert "K20.4" in capsys.readouterr().out
