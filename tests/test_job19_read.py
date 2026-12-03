"""E4 job 19, the readings (v0.0.50; notes/e4-job19-preregistration.md): the test labels into the readings' files
(scripts/e4_job19.py assemble-test) and the readings from our runs' and MACE's outputs (read).  NumPy only."""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
sys.path.insert(0, HERE)

import e4_job17 as J17                                    # noqa: E402
import e4_job17p as J17P                                  # noqa: E402
import e4_job19 as J                                      # noqa: E402
from test_job19_label import MONO, _test_inputs           # noqa: E402

E1 = -76.4


def _true_energy(key, pos):
    """a made-up reference: each molecule E1, plus -0.01 / (1 + distance between the first and last molecule)."""
    n = len(pos) // 3
    r = np.linalg.norm(pos[0] - pos[-3])
    return n * E1 - (0.01 / (1 + r) if n > 1 else 0.0)


def _labels(tmp_path, c, q, pp):
    """every test set's and the monomer's labels, in run_label's chunk format; polarisabilities n x 9 au + 0.1 n^2."""
    lab = tmp_path / "labels"
    for s in J.TEST_SETS:
        (lab / s).mkdir(parents=True)
        items = J.label_items(s, c, q, pp)
        recs = []
        for k, pos, what in items:
            n = len(pos) // 3
            al = np.eye(3) * (9.0 * n + 0.1 * n * n) if "alpha1" in what else np.full((3, 3), np.nan)
            recs.append((k, _true_energy(k, pos), np.array([0.1 * n, 0.0, 0.0]), al))
        np.savez(lab / s / "chunk_0000.npz", keys=np.array([r[0] for r in recs]), energy=np.array([r[1] for r in recs]),
                 dipole=np.array([r[2] for r in recs]), alpha=np.array([r[3] for r in recs]),
                 forces=np.zeros((0, 3)), offsets=np.zeros(len(recs) + 1, int), grid_response=np.zeros(len(recs), bool),
                 error=np.array([""] * len(recs)), seconds=np.ones(len(recs)))
    (lab / "match").mkdir()
    np.savez(lab / "match" / "chunk_0000.npz", keys=np.array(["monomer"]), energy=np.array([E1]),
             dipole=np.zeros((1, 3)), alpha=np.full((1, 3, 3), np.nan), forces=np.zeros((3, 3)),
             offsets=np.array([0, 3]),
             grid_response=np.zeros(1, bool), error=np.array([""]), seconds=np.ones(1))
    np.savez(lab / "match" / "monomer.npz", positions=MONO, dipole=np.array([0.0, 0.0, 0.73]), alpha=np.eye(3) * 9.79)
    return str(lab)


def test_assemble_test_and_read(tmp_path):
    c, q, pp = _test_inputs(tmp_path)
    lab = _labels(tmp_path, c, q, pp)
    data = tmp_path / "data"
    a = SimpleNamespace(labels=lab, clusters=c, probes=q, pairs=pp, data=str(data), xc="wb97m_v", basis="def2-tzvppd")
    J.run_assemble_test(a)
    T = J17.load_truth(str(data / "job17_wb97mv.npz"))
    gaps = T["gaps"]
    for n, cl in T["clusters"].items():
        P = len(cl["A"])
        ref = np.array([[_true_energy("", np.concatenate([cl["A"][p], cl["B"][p, g]])) - 2 * n * E1 for g in
                         range(len(gaps))] for p in range(P)])
        lab_g = gaps >= J.PAIR19_FROM[n] - 1e-9
        np.testing.assert_allclose(cl["E_AB"][:, lab_g], ref[:, lab_g], atol=1e-12)
        assert np.all(np.isnan(cl["E_AB"][:, ~lab_g]))
        np.testing.assert_allclose(cl["E_A"], [_true_energy("", A) - n * E1 for A in cl["A"]], atol=1e-12)
        np.testing.assert_allclose(cl["E_B"], [_true_energy("", B[0]) - n * E1 for B in cl["B"]], atol=1e-12)
    assert np.isnan(T["clusters"][16]["E_AB"][:, 0]).all() and np.isfinite(T["clusters"][8]["E_AB"][:, 0]).all()
    tt = np.load(data / "job19_test_truth.npz")
    assert list(tt["test_size"]) == [6] * 18 + [16] * 17 + [32] * 9
    assert np.isfinite(tt["test_alpha"][:, 0, 0]).sum() == 16 + 16 + 8
    assert len(tt["probe_keys"]) == 2 + 1 + 6 + 4
    R = J17P.load_response(str(data / "job19_response.npz"))
    assert list(R["kind"][:2]) == ["monomer", "test"] and len(R["kind"]) == 1 + 40
    np.testing.assert_allclose(R["response"][0], np.eye(3) * 9.79 * J.AU_TO_A3)
    assert len(J17P.read_xyz(str(data / "job19_response.extxyz"))) == 41
    with pytest.raises(SystemExit):                                         # a label missing: refused
        os.remove(os.path.join(lab, "test_large", "chunk_0000.npz"))
        J.run_assemble_test(a)

    # the readings: "ours" (two seeds) exact on the pairs and 2 % off on T2; a MACE model 30 % off on the pairs
    kc = J.HARTREE_KCAL
    idx = np.asarray(tt["test_index"])
    for seed in (0, 1):
        d = tmp_path / "e4_job19"
        d.mkdir(exist_ok=True)
        E_test = np.full(45, np.nan)
        E_test[idx] = np.asarray(tt["test_energy"]) + 0.001 * tt["test_size"] / kc
        stem = d / f"M_16C2pm_us_d20_seed{seed}"
        json.dump({"readings": {"test_energy": E_test.tolist()}}, open(str(stem) + ".json", "w"))
        hd = tmp_path / "harness"
        hd.mkdir(exist_ok=True)
        cl = {str(n): {"E_A": c_["E_A"].tolist(), "E_B": c_["E_B"].tolist(),
                       "E_AB": np.nan_to_num(c_["E_AB"]).tolist()} for n, c_ in T["clusters"].items()}
        json.dump({"truth_hash": T["hash"], "clusters": cl}, open(hd / (J17.harness_tag(str(stem)) + ".json"), "w"))
        json.dump({"response": (1.02 * R["response"]).tolist(), "dipole": R["dipole"].tolist()},
                  open(hd / ("response__" + J17.harness_tag(str(stem)) + ".json"), "w"))
        json.dump({"sep_rms": 1e-7, "rot_spread": 1e-11},                   # v0.0.50: T0 and the decomposition
                  open(hd / ("t0__" + J17.harness_tag(str(stem)) + ".json"), "w"))
        terms = [{"total": float(e), "e0": float(e) - 0.002, "E_coul": 0.001, "E_disp": 0.0, "E_bf": 0.001,
                  "E_bf_first": 0.0005} for e in E_test[idx]]
        json.dump({"test_index": idx.tolist(), "terms": terms},
                  open(hd / ("decomp__" + J17.harness_tag(str(stem)) + ".json"), "w"))
    md = tmp_path / "mace"
    md.mkdir()
    ev = J.EV_PER_HARTREE
    np.savez(md / "lesdip_job19_s0_stagetwo.npz", tag=np.array("lesdip_job19_s0_stagetwo"), kind=np.array("MACELES"),
             **{f"n{n}_E_A": c_["E_A"] * 1.3 * ev for n, c_ in T["clusters"].items()},
             **{f"n{n}_E_B": c_["E_B"] * 1.3 * ev for n, c_ in T["clusters"].items()},
             **{f"n{n}_E_AB": np.nan_to_num(c_["E_AB"]) * 1.3 * ev for n, c_ in T["clusters"].items()},
             test_index=idx, test_E=np.asarray(tt["test_energy"]) * ev, test_E_alone=np.zeros(len(idx)),
             resp_dipole=R["dipole"], resp_alpha=np.zeros_like(R["response"]))
    (tmp_path / "t0").mkdir()
    np.savez(tmp_path / "t0" / "polar-1-m.npz", tag=np.array("polar-1-m"), n8_inter=np.array([0.004]),
             n16_inter=np.array([0.005]), rot_E=np.array([0.0, 0.006]))
    old = J.OURS
    J.OURS = {"ours": (str(tmp_path / "e4_job19"), "M_16C2pm_us_d20")}
    try:
        r = SimpleNamespace(pairs19=str(data / "job17_wb97mv.npz"), truth=str(data / "job19_test_truth.npz"),
                            resp=str(data / "job19_response.npz"), harness_dir=str(tmp_path / "harness"),
                            mace=[str(md / "*.npz")], mace_t0=[str(tmp_path / "t0" / "*.npz")],
                            out=str(tmp_path / "readings.json"))
        J.run_read(r)
    finally:
        J.OURS = old
    out = json.load(open(tmp_path / "readings.json"))
    o = out["arms"]["ours"]["0"]
    assert max(o["t1"].values()) < 1e-12                                     # exact on every labelled gap
    np.testing.assert_allclose(o["t8"]["6"], [0.001, 0.001], atol=1e-9)    # +0.001 kcal/mol per molecule
    assert set(o["t2"]) == {"monomer1", "test2"}                             # the toy's clusters: 2 molecules
    assert abs(o["t2"]["test2"]["alpha_rel_rms"] - 0.02) < 1e-9
    les = out["arms"]["lesdip"]["0"]
    assert all(abs(v - 0.3) < 1e-9 for g, v in les["t1"].items() if float(g) >= 9)
    assert les["t2"]["test2"]["alpha_rel_rms"] == pytest.approx(1.0)
    assert out["K"]["K19.1"][0] == "holds" and out["K"]["K19.4"][0] == "holds"
    assert out["K"]["K19.3"][0] == "holds" and "provisional" in out["K"]["K19.3"][1]
    assert out["K"]["K19.0a"][1] == "holds for ours; fails for polar-1-m"
    assert out["K"]["K19.0b"][1] == "holds for ours; fails for polar-1-m"
    assert len(o["decomp"]) == len(idx)
