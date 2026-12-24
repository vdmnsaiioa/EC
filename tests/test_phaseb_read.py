"""scripts/phaseb_read.py (B2a's readings) on stand-in test sets: a small flexible model's predictions of every part, a
truth made from those same predictions (so every reading is zero and every verdict a pass), a MACE-like arm without a
response (qualitative failures by construction), the Born charges' index order, and T0's construction."""
import argparse
import json
import os
import shutil
import sys

import numpy as np
import pytest

import sseft  # noqa: F401  -- float64
from sseft import water as W

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from test_flexible import SURF, flexed, frozen, in_cell, structure, switched_on   # noqa: E402
import flex_data as FD                                                              # noqa: E402
import phaseb_read as PR                                                            # noqa: E402

GAPS = (12.0, 20.0, 30.0)


def write_test_sets(d, rng):
    items = []
    for name, n, k, al in (("test_6", 2, 2, True), ("test_16", 3, 1, True), ("test_32", 3, 1, False)):
        for j in range(k):
            items.append({"set": name, "positions": flexed(n, 100 + len(items)), "alpha": al, "pair": -1,
                          "gap": np.nan, "role": "cluster"})
    for p in range(2):
        A, B = flexed(2, 200 + p), flexed(2, 300 + p)
        B = (B - B.mean(0)) @ FD.random_rotation(rng).T
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        placed = [FD.place_at_gap(A, B, u, g) for g in GAPS]
        items.append({"set": "test_singles", "positions": A, "alpha": False, "pair": p, "gap": np.nan, "role": "A"})
        items.append({"set": "test_singles", "positions": placed[0], "alpha": False, "pair": p, "gap": np.nan,
                      "role": "B"})
        for g, Bg in zip(GAPS, placed):
            items.append({"set": "test_pairs", "positions": np.concatenate([A, Bg]), "alpha": False, "pair": p,
                          "gap": g, "role": "pair"})
    np.savez(os.path.join(d, FD.TEST_CLUSTERS), positions=np.concatenate([c["positions"] for c in items]),
             offsets=np.cumsum([0] + [len(c["positions"]) for c in items]),
             n=np.array([len(c["positions"]) // 3 for c in items]), set=np.array([c["set"] for c in items]),
             alpha=np.array([c["alpha"] for c in items]), pair=np.array([c["pair"] for c in items]),
             gap=np.array([c["gap"] for c in items]), role=np.array([c["role"] for c in items]),
             source=np.array(["fake"] * len(items)), meta=np.array("{}"))
    box = 7.0
    P = np.stack([flexed(8, 400 + k, box=box, cell=True) for k in range(2)])
    np.savez(os.path.join(d, FD.TEST_CELLS), positions=P, cell=np.eye(3) * box, source=np.array(["fake"] * 2),
             eps=np.array([True, False]), valid=np.array([False, False]), meta=np.array("{}"))


def fake_arm(rung, params, flexible=True):
    def pin(P_list, cell=None):
        if flexible:
            return [structure(p, cell) for p in P_list]
        sts = []
        for p in P_list:
            st = W.water_structure(np.asarray(p, float), pinned_q=False)
            if cell is not None:
                st.cell, st.pbc = W.ang_to_bohr(np.asarray(cell, float)), True
            sts.append(st)
        return W.pin_rigid_site_model(sts, [0.0, 0.55, 0.55, -1.1], SURF.gamma, 8, 0.3)
    return {"arm": "ours" if flexible else "rigid", "seed": 0, "params": params, "rung_open": rung, "S": SURF, "K": 8,
            "pin": pin, "flexible": flexible, "in_cell": lambda cb: in_cell(rung, cb)}


def self_truth(out, items, cells, q):
    """truth.npz from an arm's own predictions: the readings of that arm are zero."""
    n = len(items)
    al = np.full((n, 3, 3), np.nan)
    al[q["alpha_index"]] = q["alpha"]
    e1 = [PR.e1_terms(SURF, PR.whole(it["positions"], None)) for it in items]
    ce1 = [PR.e1_terms(SURF, PR.whole(p, cells["cell"])) for p in cells["positions"]]
    born = np.transpose(q["dF"], (0, 2, 1, 3)) / PR.FIELD_V_A                    # (C, atoms, field, force), e
    np.savez(os.path.join(out, "truth.npz"), item_E=q["item_E"], item_F=np.concatenate(q["item_F"]),
             item_offsets=np.cumsum([0] + [len(f) for f in q["item_F"]]), item_alpha=al,
             item_E1=np.array([x[0] for x in e1]), item_gE1=np.concatenate([x[1] for x in e1]),
             cell_E=q["cell_E"], cell_F=q["cell_F"], cell_E1=np.array([x[0] for x in ce1]),
             cell_gE1=np.stack([x[1] for x in ce1]), eps_index=np.flatnonzero(cells["eps"]), eps_inf=q["eps"],
             born=born, eps_ok=np.ones(len(born), bool), meta=np.array(json.dumps({"fake": True})))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("phaseb")
    data, out = d / "data", d / "out"
    data.mkdir(); out.mkdir()
    write_test_sets(str(data), np.random.default_rng(0))
    mp = pytest.MonkeyPatch()
    mp.setattr(PR, "DATA", str(data))
    rung = frozen()
    p0 = switched_on(rung)
    items, cells = PR.test_items(), PR.test_cells()
    m = fake_arm(rung, p0)
    PR.predict_parts(m, items, cells, PR.PARTS, str(out / "ours" / "ours_seed0"))
    yield {"out": str(out), "items": items, "cells": cells, "rung": rung, "p0": p0, "m": m}
    mp.undo()


def test_parts_and_units(run):
    q = PR.ours_quantities(os.path.join(run["out"], "ours", "ours_seed0"))
    items, cells = run["items"], run["cells"]
    assert len(q["item_E"]) == len(items) and all(f.shape == (3 * it["n"], 3) for f, it in zip(q["item_F"], items))
    assert list(q["alpha_index"]) == [i for i, it in enumerate(items) if it["alpha"]]
    assert np.all(np.trace(q["alpha"], axis1=1, axis2=2) > 0)                     # a response, A^3
    assert q["eps"].shape == (1, 3, 3) and np.trace(q["eps"][0]) > 3              # eps_inf > 1
    assert q["dF"].shape == (1, 3, 24, 3) and np.abs(q["dF"]).max() > 0
    assert np.abs(q["t0_inter"]).max() < 1e-6                                     # kcal/mol at 1000 A
    assert np.ptp(q["rot_E"].reshape(-1, PR.N_ROT), axis=1).max() < 1e-6
    # the field's forces are linear: half of them at half the field
    from dataclasses import replace
    m = run["m"]
    rung = replace(m["in_cell"](cells["cell"] / PR.BOHR), field_on_permanent=True)
    f = PR.ef_fn(m, rung)
    st = m["pin"]([cells["positions"][0]], cells["cell"])[0]
    b = PR._one(st, 8)
    e = np.array([0.0, 0.0, PR.FIELD_V_A / PR.V_A_PER_AU])
    dF = (np.asarray(f({**b, "E_ext": e})[1]) - np.asarray(f({**b, "E_ext": -e})[1]))[:st.n_atoms] / 2
    assert np.abs(dF * PR.EV_A_PER_HARTREE_BOHR - q["dF"][0, 2]).max() < 1e-12


def test_t0_frames(run):
    items = run["items"]
    T = PR.pair_table(items)
    assert list(T["gaps"]) == list(GAPS) and T["AB"].shape == (2, 3)
    for A, B in PR.t0_frames(items):
        d = np.linalg.norm(A[:, None] - B[None], axis=-1).min()
        assert abs(d - PR.T0_GAP) < 1e-4
    assert PR.rotation_frames(items).shape == (4 * PR.N_ROT, 3, 3)


def test_born_order():
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(2, 6, 3, 3))                                             # (cells, atoms, field, force)
    dF = PR.truth_field({"born": Z}, 0.03)
    for c, a, j in ((0, 1, 2), (1, 4, 0)):
        assert np.allclose(dF[c, j, a], 0.03 * Z[c, a, j])                        # the field's index first


def test_self_truth_reads_zero_and_passes(run):
    out, items, cells = run["out"], run["items"], run["cells"]
    q = PR.ours_quantities(os.path.join(out, "ours", "ours_seed0"))
    self_truth(out, items, cells, q)
    shutil.copytree(os.path.join(out, "ours", "ours_seed0"), os.path.join(out, "ours", "ours_seed1"))
    # a MACE-like arm without a response: the model's own totals (interaction + sum E1, eV), nothing under a field
    T = PR.load_truth(out)
    os.makedirs(os.path.join(out, "mace"), exist_ok=True)
    np.savez(os.path.join(out, "mace", "maceles_s0_stagetwo.npz"),
             item_E=(q["item_E"] + T["item_E1"]) * PR.EV_PER_HARTREE,
             item_F=np.concatenate([(f - g) * PR.EV_A_PER_HARTREE_BOHR for f, g in
                                    zip(q["item_F"], PR.unrag(T["item_gE1"], T["item_offsets"]))]),
             item_offsets=T["item_offsets"], alpha_index=q["alpha_index"], alpha=np.zeros_like(q["alpha"]),
             t0_E_AB=np.zeros(2), t0_E_A=np.zeros(2), t0_E_B=np.zeros(2), rot_E=np.zeros(4 * PR.N_ROT),
             cell_E=(q["cell_E"] + T["cell_E1"]) * PR.EV_PER_HARTREE,
             cell_F=(q["cell_F"] - T["cell_gE1"]) * PR.EV_A_PER_HARTREE_BOHR, external_field_sign=np.array(-1))
    PR.run_read(argparse.Namespace(out=out, tag=None))
    res = json.load(open(os.path.join(out, "readings.json")))
    with pytest.raises(SystemExit):                              # the first reading is the record: never written over
        PR.run_read(argparse.Namespace(out=out, tag=None))
    PR.run_read(argparse.Namespace(out=out, tag="later"))
    assert os.path.exists(os.path.join(out, "readings_later.json")) and "after the first" in open(
        os.path.join(out, "report_later.txt")).read()
    o = res["arms"]["ours"]
    assert o["seeds"] == [0, 1]
    assert all(o["verdicts"][t] == "pass" for t in ("T0", "T1", "T2", "T3a", "T5a", "T5b")), o["verdicts"]
    m = o["mean"]
    assert max(m["T1"]["rel"]) < 1e-12 and abs(m["T1"]["slope"][0] - 1) < 1e-12
    assert all(x["mean_abs"] < 1e-12 for x in m["T2"]["by_size"].values())
    assert m["T3a"]["mean_abs"] < 1e-12 and m["T5"]["T5a"]["rel"] < 1e-12 and m["T5"]["T5b"]["rel"] < 1e-12
    assert m["T5"]["intra"]["rel"] < 1e-12 and abs(m["T5"]["Z_O"]["iso_model"] - m["T5"]["Z_O"]["iso_truth"]) < 1e-12
    assert m["T3b"]["atomic_force_rmse"] < 1e-9 and m["T8"]["test_6"]["energy_rmse_per_mol"] < 1e-9
    assert o["seed_check"]["agree_1e-6"]
    assert o["as_predicted"]["T5b"] is False and o["as_predicted"]["T1"] is True   # ours predicted to fail T5b
    les = res["arms"]["maceles"]
    assert les["verdicts"]["T2"] == les["verdicts"]["T3a"] == les["verdicts"]["T5a"] == les["verdicts"]["T5b"] == "qual."
    assert les["verdicts"]["T1"] == "pass" and les["mean"]["T3b"]["atomic_force_rmse"] < 1e-9   # totals read back
    txt = open(os.path.join(out, "report.txt")).read()
    assert "T5b" in txt and "maceles" in txt


def test_rigid_arm_clusters(run, tmp_path):
    m = fake_arm(run["rung"], run["p0"], flexible=False)
    items = run["items"][:3]
    PR.predict_parts(m, items, run["cells"], ["clusters"], str(tmp_path))
    z = np.load(tmp_path / "clusters.npz")
    q = PR.ours_quantities(os.path.join(run["out"], "ours", "ours_seed0"))
    assert np.all(np.isfinite(z["E"])) and np.abs(z["E"] - q["item_E"][:3]).max() > 1e-8    # fixed charges differ


def test_uiu_reading(run, tmp_path):
    """the Born-charge route of the MACE-LES arms (24 Dec): latent Born charges and polarisabilities made from the truth
    read back as zero error whatever their sign, scale and net drift; one arm 20 % off in alpha is contested, not
    finished; monopoles only have no alpha; an arm's file must match its kind."""
    out, items, cells = str(tmp_path), run["items"], run["cells"]
    q = PR.ours_quantities(os.path.join(run["out"], "ours", "ours_seed0"))
    self_truth(out, items, cells, q)
    json.dump({"eps_inf": 1.75}, open(os.path.join(out, "eps_train.json"), "w"))
    T = PR.load_truth(out)
    os.makedirs(os.path.join(out, "mace"))
    V, born = 7.0 ** 3, T["born"] - T["born"].mean(1, keepdims=True)
    chi = 0.32
    al_cell = np.eye(3)[None] * chi * PR.EPS0_E_V_A * V

    def write(tag, sign=1.0, alpha=1.0, z=1.0, induced=True, **extra):
        c = chi if induced else 0.0
        les_Z = sign * z * born / np.sqrt(1.75 / (1 + c)) + 0.05                   # a net drift, taken off
        np.savez(os.path.join(out, "mace", f"{tag}_stagetwo.npz"),
                 item_E=(q["item_E"] + T["item_E1"]) * PR.EV_PER_HARTREE,
                 item_F=np.concatenate([(f - g) * PR.EV_A_PER_HARTREE_BOHR for f, g in
                                        zip(q["item_F"], PR.unrag(T["item_gE1"], T["item_offsets"]))]),
                 item_offsets=T["item_offsets"], alpha_index=q["alpha_index"], alpha=alpha * q["alpha"] * induced,
                 t0_E_AB=np.zeros(2), t0_E_A=np.zeros(2), t0_E_B=np.zeros(2), rot_E=np.zeros(4 * PR.N_ROT),
                 cell_E=(q["cell_E"] + T["cell_E1"]) * PR.EV_PER_HARTREE,
                 cell_F=(q["cell_F"] - T["cell_gE1"]) * PR.EV_A_PER_HARTREE_BOHR, external_field_sign=np.array(-1),
                 les_Z=les_Z, les_alpha_cell=al_cell * induced, cell_volume=np.array(V), les_induced=np.array(induced), **extra)

    T["born"] = born
    np.savez(os.path.join(out, "truth.npz"), **{k: v for k, v in T.items() if k not in ("meta", "eps_train")},
             meta=np.array(json.dumps(T["meta"])))
    write("maceles_uiu_r45_s0", sign=-1.0)
    write("maceles_uiu_r6_s0", alpha=0.8)
    write("maceles_z_s0", induced=False)
    PR.run_read(argparse.Namespace(out=out, tag="uiu"))
    res = json.load(open(os.path.join(out, "readings_uiu.json")))
    a, b, c = (res["arms"][x] for x in ("maceles_uiu_r45", "maceles_uiu_r6", "maceles_z"))
    assert all(a["verdicts"][t] == "pass" for t in ("T1", "T2", "T5a", "T5b")), a["verdicts"]
    assert a["mean"]["T5"]["T5b"]["rel"] < 1e-9 and abs(a["mean"]["eps_e"]["eps_e"] - 1.75 / 1.32) < 1e-9
    assert all(x["verdicts"]["T3a"] == "not read" for x in (a, b, c))
    assert b["verdicts"]["T2"] == "fail" and abs(b["mean"]["one_scale"]["T2"]["scale"] - 1.25) < 2e-3
    assert b["mean"]["one_scale"]["T2"]["rel"] < 1e-3 and "T2" not in c["mean"]["one_scale"]
    assert c["verdicts"]["T2"] == "qual." and c["verdicts"]["T5b"] == "pass"
    assert res["uiu"] == {"maceles_uiu_r45": "finished", "maceles_uiu_r6": "contested", "outcome": "finished"}
    txt = open(os.path.join(out, "report_uiu.txt")).read()
    assert "sqrt(eps_e)" in txt and "one scale" in txt and "outcome: finished" in txt
    write("maceles_uiu_r45_s0", induced=False)                                     # not a uiu model's file
    with pytest.raises(SystemExit):
        PR.run_read(argparse.Namespace(out=out, tag="wrong"))
    write("maceles_uiu_r45_s0")
    write("maceles_uiun_r6_s0", alpha=0.5, les_neutral=np.array("molecule"))       # section 9's arm
    PR.run_read(argparse.Namespace(out=out, tag="neutral"))
    r = json.load(open(os.path.join(out, "readings_neutral.json")))
    assert r["uiu"]["maceles_uiun_r6"] == "contested" and r["arms"]["maceles_uiun_r6"]["predicted"]["T5b"] == "pass"
    write("maceles_uiun_r6_s0", les_neutral=np.array("none"))                      # the unpatched model is not that arm
    with pytest.raises(SystemExit):
        PR.run_read(argparse.Namespace(out=out, tag="unpatched"))
    os.remove(os.path.join(out, "mace", "maceles_uiun_r6_s0_stagetwo.npz"))
    os.remove(os.path.join(out, "eps_train.json"))                                 # eps_inf is an input: never assumed
    with pytest.raises(SystemExit):
        PR.run_read(argparse.Namespace(out=out, tag="no_eps"))


def test_one_scale(run):
    """the scale fitted to the field's forces is the least-squares one, read off the slope and the rms ratio."""
    rng = np.random.default_rng(3)
    cells = run["cells"]
    P = cells["positions"][:1]
    t = rng.normal(size=(1, 3, P.shape[1], 3))
    m = 0.6 * t + 0.1 * rng.normal(size=t.shape)
    r = PR.read_t5(m, t, P, cells["cell"])
    s = PR.one_scale({}, None, None, r)["T5b"]
    k = np.sum(m * t) / np.sum(m * m)
    assert abs(s["scale"] - k) < 1e-9 and abs(s["rel"] - PR._rms(k * m - t) / PR._rms(t)) < 1e-9


def test_uiu_outcome():
    arm = lambda t1, t2, t5, s=(1, 1, 1): {"verdicts": {"T1": t1, "T2": t2, "T5b": t5}, "mean": {"one_scale": {   # noqa
        k: {"rel": x, "scale": 1.0} for k, x in zip(("T1", "T2", "T5b"), s)}}}
    R45, R6, R6N = PR.UIU_ARMS
    one = lambda x: PR.uiu_outcome({R45: x})[R45]                                   # noqa: E731
    assert one(arm("pass", "pass", "pass")) == "finished"
    assert one(arm("pass", "qual.", "pass")) == "contested"
    assert one(arm("fail", "qual.", "fail", (0.09, 0.04, 0.09))) == "contested"
    assert one(arm("fail", "pass", "pass", (0.2, 0.0, 0.0))) == "stands"
    assert one(arm("pass", "pass", "fail", (0.0, 0.0, 0.11))) == "stands"
    r = PR.uiu_outcome({R45: arm("fail", "fail", "fail"), R6: arm("pass", "fail", "pass")})
    assert r["outcome"] == "contested" and PR.uiu_outcome({"mace": {}}) == {}
    r = PR.uiu_outcome({R6: arm("fail", "fail", "pass"), R6N: arm("pass", "fail", "pass")})
    assert r == {R6: "stands", "outcome": "stands", R6N: "contested"}              # section 9's arm beside, not in it
    assert PR.uiu_outcome({R6N: arm("pass", "pass", "pass")}) == {R6N: "finished"}
