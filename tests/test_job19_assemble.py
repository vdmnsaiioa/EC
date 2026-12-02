"""E4 job 19, stage 1 (notes/e4-job19-plan.md section 6): the pins fitted to the reference's monomer and the training
files assembled from the labels (scripts/e4_job19.py assemble), read back by the training code (job 18's clusters, the
probes) with the reference's dispersion pins in place of MB-pol's."""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, REPO)

import e4_job19 as J                                      # noqa: E402

MONO = np.array([[0.0, 0.0, 0.0], [0.7572, 0.0, 0.5865], [-0.7572, 0.0, 0.5865]]) + np.array([1.0, 2.0, 3.0])
QH, GAMMA = 0.55, 0.40
LOR = {"O": (4.6, 0.9), "H": (1.8, 0.7)}                 # alpha(iu) = A / (w^2 + u^2): C6 analytic


def _c6(a, b):
    (Aa, wa), (Ab, wb) = LOR[a], LOR[b]
    return 1.5 * Aa * Ab / (wa * wb * (wa + wb))


def _monomer():
    """a monomer whose potential is a TTM site model's exactly (q_H 0.55, gamma 0.40), with Lorentzian dispersion."""
    P = MONO / J.BOHR
    R, q = J.site_model(P, 0.0, QH, GAMMA)
    X = J.mk_points(MONO)
    esp = (q[None, :] / np.linalg.norm(X[:, None] / J.BOHR - R[None], axis=-1)).sum(1)
    com = P.mean(0)
    S = np.einsum("i,ia,ib->ab", q, R - com, R - com)
    u = np.geomspace(1e-3, 1e3, 48)
    al = {k: A / (w ** 2 + u ** 2) for k, (A, w) in LOR.items()}
    C6 = np.array([[_c6(a, b) for b in "OHH"] for a in "OHH"])
    return {"positions": MONO, "dipole": (q[:, None] * R).sum(0), "second_moments": S, "com_bohr": com,
            "esp_points": X, "esp": esp, "vv10_u": u, "vv10_wu": np.ones_like(u),
            "vv10_alpha": np.stack([al["O"], al["H"], al["H"]]), "vv10_c6": C6, "vv10_c6_molecule": np.array(C6.sum())}


def _chunk(path, recs):
    """a label chunk (run_label's format) from [(key, energy, forces (n, 3) or None, dipole)]."""
    F = [np.asarray(f, float) if f is not None else np.zeros((0, 3)) for _, _, f, _ in recs]
    np.savez(path, keys=np.array([k for k, *_ in recs]), energy=np.array([e for _, e, _, _ in recs]),
             dipole=np.array([m for *_, m in recs]), alpha=np.full((len(recs), 3, 3), np.nan),
             forces=np.concatenate(F), offsets=np.concatenate([[0], np.cumsum([len(f) for f in F])]),
             grid_response=np.zeros(len(recs), bool), error=np.array([""] * len(recs)), seconds=np.ones(len(recs)))


def _inputs(tmp_path, rng, E1=-76.4):
    shift = lambda k: MONO + np.array([3.1 * k, 0.2 * k, 0.0])
    P = [MONO, MONO + 5.0, np.concatenate([shift(0), shift(1)]), np.concatenate([shift(0), shift(1)]) + 1.0]
    Ptest = [np.concatenate([shift(0), shift(1)]), np.concatenate([shift(0), shift(1), shift(2)])]
    rag = lambda L: (np.concatenate(L), np.concatenate([[0], np.cumsum([len(x) for x in L])]))
    tp, to = rag(P)
    ep, eo = rag(Ptest)
    c = str(tmp_path / "job18_clusters.npz")
    np.savez(c, meta=np.array(json.dumps({"hash": "h18", "train_source": "cells.npz"})), train_positions=tp,
             train_offsets=to, train_energy=np.zeros(4), train_forces=np.zeros((len(tp), 3)),
             train_valid=np.array([False, True, False, False]), train_kind=np.array(["mono", "mono", "compact", "sparse"]),
             train_source=np.zeros((4, 2)), calibration_index=np.array([2]), calibration_M=np.zeros((1, 3)),
             calibration_R=np.zeros((1, 3, 3)), test_positions=ep, test_offsets=eo, test_energy=np.zeros(2),
             test_size=np.array([2, 3]), test_source=np.zeros((2, 2)), test_pair_sum=np.zeros(2),
             site_q=np.array([0.0, 0.5777, 0.5777, -1.1554]), site_gamma=np.array(0.4267))
    core = np.concatenate([shift(0), shift(1)])
    probes = [np.concatenate([core, MONO + [0, 0, 10.0]]), np.concatenate([core, MONO + [0, 12.0, 0]])]
    pp, po = rag(probes)
    test_probe = np.concatenate([core, MONO + [0, 0, 9.0]])
    q = str(tmp_path / "probes_mbpol.npz")
    one = lambda v: np.array([v, v])
    np.savez(q, train_positions=pp, train_offsets=po, train_energy=np.zeros(2), train_forces=np.zeros((len(pp), 3)),
             train_E_core=np.zeros(2), train_F_core=np.zeros((12, 3)), train_d=np.array([10.0, 12.0]),
             train_core=one(0), train_core_id=one(7), train_n_core=one(2), train_k=np.array([0, 1]),
             test_positions=test_probe, test_offsets=np.array([0, 9]), test_energy=np.zeros(1),
             test_forces=np.zeros((9, 3)), test_E_core=np.zeros(1), test_F_core=np.zeros((6, 3)),
             test_d=np.array([9.0]), test_core=np.array([0]), test_core_id=np.array([7]), test_n_core=np.array([2]),
             test_k=np.array([0]), test_pair_energy=np.zeros(1), trimer_positions=np.stack([np.concatenate(
                 [MONO, MONO + [7.0, 0, 0], MONO + [0, 7.5, 0]])]), trimer_pairs=np.zeros((1, 3)),
             trimer_three_body=np.zeros(1), site_q=np.array([0.0, 0.5777, 0.5777, -1.1554]),
             site_gamma=np.array(0.4267), meta=np.array(json.dumps({"probes": {"seed": 1}, "hash": "p"})))
    lab = tmp_path / "labels"
    (lab / "train").mkdir(parents=True)
    (lab / "match").mkdir()
    e_int = np.array([0.0, 0.0, -0.008, -0.006])
    F = [rng.normal(scale=1e-3, size=(len(p), 3)) for p in P]
    _chunk(str(lab / "train" / "chunk_0000.npz"),
           [(f"train/{k}", len(p) // 3 * E1 + e_int[k], F[k], np.array([0.7, 0.0, 0.1 * k])) for k, p in enumerate(P)])
    Fp = [rng.normal(scale=1e-3, size=(9, 3)) for _ in probes]
    _chunk(str(lab / "match" / "chunk_0000.npz"),
           [("monomer", E1, np.zeros((3, 3)), np.array([0.73, 0, 0])), ("monomer_turned", E1 + 1e-7, None, np.zeros(3)),
            ("probe/0", 3 * E1 - 0.0101, Fp[0], np.ones(3)), ("probe/1", 3 * E1 - 0.0102, Fp[1], np.ones(3)),
            ("core/7", 2 * E1 - 0.0100, rng.normal(scale=1e-3, size=(6, 3)), np.zeros(3))])
    np.savez(str(lab / "match" / "monomer.npz"), **_monomer())
    return c, q, str(lab), e_int, F


def test_fit_pins():
    """the charges' fit recovers the site model that made the potential, the dipole exactly; the table carries the
    atoms' polarisabilities, the two H's averaged."""
    pins, rec = J.fit_pins(_monomer())
    assert abs(float(pins["site_gamma"]) - GAMMA) < 1e-5 and abs(pins["site_q"][1] - QH) < 1e-5
    np.testing.assert_allclose(pins["site_q"], [0.0, pins["site_q"][1], pins["site_q"][1], -2 * pins["site_q"][1]])
    assert rec["fit"]["esp_rel_rms"] < 1e-6 and abs(rec["fit"]["dipole_au"] - rec["reference"]["dipole_au"]) < 1e-9
    assert np.allclose(pins["disp_alpha_H"], LOR["H"][0] / (LOR["H"][1] ** 2 + pins["disp_u"] ** 2))


def test_assemble(tmp_path):
    jax = pytest.importorskip("jax")                                         # noqa: F841 -- the training code's
    import e4_job18 as J18
    import e4_water as E4
    from sseft import kernels as kn, water as W
    rng = np.random.default_rng(0)
    c, q, lab, e_int, F = _inputs(tmp_path, rng)
    a = SimpleNamespace(labels=lab, clusters=c, probes=q, data=str(tmp_path / "data"), xc="wb97m_v",
                        basis="def2-tzvppd", record=str(tmp_path / "pins.json"))
    J.run_assemble(a)
    C = J18.load_clusters(str(tmp_path / "data" / "job19_clusters.npz"))
    assert C["meta"]["job18_hash"] == "h18" and C["hash"] != "h18"
    np.testing.assert_allclose([e for _, e, _ in C["train"]], e_int[[0, 2, 3]], atol=1e-12)     # validation left out
    np.testing.assert_allclose(C["train"][1][2], F[2])
    assert np.all(np.isnan(C["test"]["energy"])) and len(C["test"]["positions"]) == 2
    assert abs(float(C["site_gamma"]) - GAMMA) < 1e-5
    # the reference's dispersion pins on the harness's grid: its C6 is the table's
    st = W.pin_rigid_site_model([W.water_structure(MONO, pinned_q=False)], C["site_q"], C["site_gamma"], 8, 0.3,
                                dispersion=C["dispersion"])[0]
    om, w = (np.asarray(x) for x in kn.casimir_polder_grid(8, 0.3))
    al = np.asarray(st.pinned["alpha"])
    c6 = 3 / np.pi * np.einsum("k,ak,bk->ab", w, al, al)
    np.testing.assert_allclose(c6.sum(), sum(_c6(x, y) for x in "OHH" for y in "OHH"), rtol=2e-3)
    mb = W.pin_rigid_site_model([W.water_structure(MONO, pinned_q=False)], C["site_q"], C["site_gamma"], 8, 0.3)[0]
    assert not np.allclose(np.asarray(mb.pinned["alpha"]), al)                # without the table: MB-pol's
    # the probes: the probe molecule's interaction with its core, the reference's pins on every structure
    pr = E4.load_probes(str(tmp_path / "data" / "probes_wb97mv.npz"), 8, 0.3)
    np.testing.assert_allclose([s.energy for s in pr["train"]], [-0.0001, -0.0002], atol=1e-12)
    assert np.allclose(np.asarray(pr["train"][0].pinned["alpha"]), np.asarray(
        W.pin_rigid_site_model([W.water_structure(pr["train"][0].positions * J.BOHR, pinned_q=False)],
                               C["site_q"], C["site_gamma"], 8, 0.3, dispersion=C["dispersion"])[0].pinned["alpha"]))
    assert pr["dispersion"] is not None and np.isnan(pr["test_ref"]["interaction"]).all()
    # MACE's files: three training clusters, two probes and their core once; one validation cluster; dipoles in e A
    import e4_job17p as J17P
    tr = J17P.read_xyz(str(tmp_path / "data" / "job19_train.extxyz"))
    va = J17P.read_xyz(str(tmp_path / "data" / "job19_valid.extxyz"))
    assert len(tr) == 6 and len(va) == 1
    assert [t["kind"] for *_, t in tr][-3:] == ["probe", "probe_core", "probe"]
    np.testing.assert_allclose(tr[1][1], e_int[2] * J.EV_PER_HARTREE)
    np.testing.assert_allclose(tr[1][2], F[2] * J.EV_ANG_PER_HARTREE_BOHR, atol=1e-9)
    rec = json.load(open(a.record))
    assert rec["train_frames"] == 6 and abs(rec["fit"]["gamma"] - GAMMA) < 1e-5
    # a missing label stops it
    os.remove(os.path.join(lab, "train", "chunk_0000.npz"))
    with pytest.raises(SystemExit):
        J.run_assemble(a)
