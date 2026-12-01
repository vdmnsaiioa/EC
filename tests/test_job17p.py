"""E4 job 17P (notes/e4-job17p-preregistration.md): the training sets with the truth's dipoles, the response set and its
truth, and the readings K17P.1-K17P.6 (scripts/e4_job17p.py)."""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, HERE)

import e4_job17p as J                                     # noqa: E402
from test_job18 import Q3, ALPHA, Truth18, small          # noqa: E402,F401  (job 18's stand-in truth and its fixture)


def _cluster(n, rng, shift=(0.0, 0.0, 0.0)):
    mono = np.array([[0.0, 0.0, 0.0], [0.7572, 0.0, 0.5865], [-0.7572, 0.0, 0.5865]])
    return np.concatenate([mono + np.array([3.1 * k, 0.4 * k, 0.0]) + rng.normal(scale=0.05, size=3) + shift
                           for k in range(n)])


def _inputs(tmp_path):
    """job 17's pairs (2 molecules a cluster, 2 pairs, 2 gaps) and the probes' training split (2 cores, 3 probes)."""
    rng = np.random.default_rng(3)
    A = np.stack([_cluster(2, rng) for _ in range(2)])
    B = np.stack([np.stack([_cluster(2, rng, (0, 0, 9.0 + 3 * g)) for g in range(2)]) for _ in range(2)])
    pairs = str(tmp_path / "pairs.npz")
    np.savez(pairs, gaps=np.array([9.0, 12.0]), c2_A=A, c2_B=B, c2_E_A=np.zeros(2))
    probes = [np.concatenate([_cluster(3, rng), _cluster(1, rng, (0, 0, 10.0))]) for _ in range(3)]
    off = np.concatenate([[0], np.cumsum([len(p) for p in probes])])
    pr = str(tmp_path / "probes.npz")
    np.savez(pr, train_positions=np.concatenate(probes), train_offsets=off, train_core_id=np.array([0, 0, 1]))
    return pairs, pr, probes


def test_job17p_make(small, tmp_path):
    """make: job 18's clusters with the truth's dipoles (the stand-in's charges, no induced dipole at zero field), the
    training probes and each core once added to training, the validation clusters as they were; the response set
    (monomer, pair clusters, test clusters of the chosen sizes) with the truth's dipole and response (ALPHA per atom);
    the done marker with every file's hash."""
    pairs, pr, probes = _inputs(tmp_path)
    a = SimpleNamespace(xyz_in={"train": small.xyz["train"], "valid": small.xyz["valid"]},
                        xyz={"train": str(tmp_path / "p_train.extxyz"), "valid": str(tmp_path / "p_valid.extxyz")},
                        probes=pr, clusters=small.out, pairs=pairs, sizes=(3, 6),
                        resp=str(tmp_path / "resp.npz"), resp_xyz=str(tmp_path / "resp.extxyz"),
                        done=str(tmp_path / "done.json"))
    J.make(Truth18(), a)
    tr18, tr = J.read_xyz(small.xyz["train"]), J.read_xyz(a.xyz["train"])
    assert len(tr) == len(tr18) + 3 + 2                    # three probes and their two cores
    for (p0, e0, f0, _), (p1, e1, f1, tags) in zip(tr18, tr):
        np.testing.assert_allclose(p1, p0, atol=1e-9)
        assert abs(e1 - e0) < 1e-9 and np.allclose(f1, f0, atol=1e-9)
    with open(a.xyz["train"]) as fh:
        heads = [ln for ln in fh.read().splitlines() if ln.startswith("Properties=")]
    mu = np.array([[float(x) for x in h.split('REF_dipole="')[1].split('"')[0].split()] for h in heads])
    pos = [f[0] for f in tr]
    np.testing.assert_allclose(mu, [(np.tile(Q3, len(p) // 3)[:, None] * p).sum(0) for p in pos], atol=1e-8)
    assert [t["kind"] for *_, t in tr[-5:]] == ["probe", "probe_core", "probe", "probe", "probe_core"]
    np.testing.assert_allclose(tr[-4][0], probes[0][:-3])
    assert len(J.read_xyz(a.xyz["valid"])) == len(J.read_xyz(small.xyz["valid"]))
    R = J.load_response(a.resp)
    assert list(R["kind"][:5]) == ["monomer", "pairA", "pairB", "pairA", "pairB"]
    assert set(R["size"][R["kind"] == "test"].tolist()) == {3, 6}
    for k, p in enumerate(R["positions"]):
        np.testing.assert_allclose(R["response"][k], ALPHA * len(p) * np.eye(3), atol=1e-6)
        np.testing.assert_allclose(R["dipole"][k], (np.tile(Q3, len(p) // 3)[:, None] * p).sum(0), atol=1e-8)
    with open(a.done) as fh:
        done = json.load(fh)
    assert {"p_train.extxyz", "p_valid.extxyz", "resp.extxyz", "resp.npz"} <= set(done)


def _truth(gaps=(9.0, 16.0, 30.0)):
    rng = np.random.default_rng(5)
    P, G = 3, len(gaps)
    E = rng.normal(size=(P, G)) * 1e-4 / np.arange(1, G + 1) ** 3
    terms = {"induced": 0.28 * E, "permanent": 0.70 * E, "dispersion": 0.02 * E}
    c = {"A": rng.normal(size=(P, 6, 3)), "B": rng.normal(size=(P, G, 6, 3)), "E_A": np.zeros(P), "E_B": np.zeros(P),
         "E_AB": E, "terms": terms}
    return {"sizes": [2], "gaps": np.array(gaps), "clusters": {2: c}, "hash": "t"}


def _mace_npz(path, T, factor, net=0.0, n_slab=4):
    """a MACE model's job 17 file: its interaction factor times the truth's, each cluster's net charge in AB +-net."""
    c = T["clusters"][2]
    P, G = c["E_AB"].shape
    E, Q = [], []
    for p in range(P):
        E += [0.0, 0.0]; Q += [np.zeros(6), np.zeros(6)]
        for g in range(G):
            E.append(factor * c["E_AB"][p, g] * J.EV_PER_HARTREE)
            q = np.zeros(12); q[0] += net; q[6] -= net
            Q.append(q)
    off = np.concatenate([[0], np.cumsum([len(q) for q in Q])])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, job17_clusters__energy=np.array(E), job17_clusters__q=np.concatenate(Q),
             job17_clusters__offsets=off, job17_slabs__energy=np.linspace(0, 1e-3, n_slab) * J.EV_PER_HARTREE)


def test_job17p_readings(tmp_path):
    """the readings on synthetic models: ours within 1 %, MACE-LES with dipoles 30 % off, PolarMACE 20 % (defaults) and
    3 % (with atomic dipoles: the better one), its polarisability 5 % and ours 8 % off, its net charge 0.005 e; the gate
    then reads that PolarMACE matches ours."""
    T = _truth()
    S = {"energy": np.linspace(0, 1e-3, 4), "slab_frame": np.array([0, 0, 1, 1]), "slab_gap": np.array([9.0, 24.0] * 2)}
    harness = {"ours": {s: {"clusters": {"2": {"E_A": [0.0] * 3, "E_B": [0.0] * 3,
                                               "E_AB": (T["clusters"][2]["E_AB"] * 1.01).tolist()}},
                            "slabs": S["energy"].tolist(), "source_readings": {}} for s in (0, 1)}}
    kinds = np.array(["monomer", "pairA", "pairB", "test"])
    sizes = np.array([1, 2, 2, 6])
    Rt = np.array([1.4 * n * np.eye(3) for n in sizes])
    mut = np.array([[0.4, 0.0, 0.0], [0.3, 0.2, 0.0], [0.1, 0.5, 0.2], [0.6, 0.1, 0.9]])
    truth_resp = {"kind": kinds, "size": sizes, "dipole": mut, "response": Rt}
    hresp = {"ours": {s: {"response": (Rt * 1.08).tolist(), "dipole": mut.tolist()} for s in (0, 1)}}
    mdir = str(tmp_path / "mace")
    for g, factor, net in (("lesdip", 0.70, 0.0), ("polarmace", 0.80, 0.02), ("polarmace1", 0.97, 0.005)):
        for s in (0, 1):
            _mace_npz(J.mace_paths(g, s, "job17", mdir), T, factor, net)
    for s in (0, 1):
        np.savez(J.mace_paths("polarmace1", s, "job17p", mdir), job17p_response__alpha=Rt * 1.05,
                 job17p_response__alpha_energy=Rt * 2.0, job17p_response__dipole=mut)
    ev = J.evaluate(T, S, truth_resp, harness, hresp, J.load_mace(mdir), far_path=str(tmp_path / "none.npz"))
    assert ev["better_polarmace"] == "polarmace1"
    assert ev["K17P.1"]["holds"] is True and ev["K17P.2"]["holds"] is True and ev["K17P.3"]["holds"] is True
    np.testing.assert_allclose(ev["K17P.2"]["seed_mean"], 0.30, rtol=1e-9)
    assert ev["K17P.4"]["holds"] is True and ev["K17P.5"]["holds"] is True
    np.testing.assert_allclose(list(ev["K17P.4"]["by_group"].values()), 0.05, rtol=1e-9)
    np.testing.assert_allclose(ev["K17P.6"]["net_charge_rms"], 0.005, rtol=1e-9)
    assert ev["K17P.6"]["holds"] is True
    assert ev["gate"].startswith("PolarMACE matches ours")
    np.testing.assert_allclose(ev["truth"]["induced_share"], 0.28, rtol=1e-9)
    r = ev["arms"]["polarmace1"][0]
    assert r["response"]["test6"]["alpha_model"] == pytest.approx(1.4 * 1.05)
    assert r["response_energy"]["monomer1"]["alpha_model"] == pytest.approx(2.8)
    text = J.report(ev)
    assert "K17P.3: holds (the better PolarMACE, polarmace1" in text and "gate: PolarMACE matches ours" in text
    # PolarMACE 12 % off instead: K17P.3 fails, and the gate reads Phase A as planned
    for s in (0, 1):
        _mace_npz(J.mace_paths("polarmace1", s, "job17", mdir), T, 0.88, 0.005)
    ev = J.evaluate(T, S, truth_resp, harness, hresp, J.load_mace(mdir), far_path=str(tmp_path / "none.npz"))
    assert ev["K17P.3"]["holds"] is False and ev["gate"].startswith("PolarMACE does not match ours")


def test_job17p_harness(small, tmp_path):
    """harness: a job 18 run read on the response set -- E4's model's rung (pins and a read-out) and E_0 alone, trained
    for a few steps on the stand-in's clusters: the dipole is its charges' plus the read-out's induced dipole, the
    response the read-out's (finite, symmetric); E_0 alone has neither charges (NaN) nor a response (zero)."""
    import yaml
    import e4_job18 as J18
    import e4_water as E4
    from test_e4_train import _small_cfg, FakeMBPol
    cfg = _small_cfg(tmp_path)
    E4.save_probes(cfg["data"]["probes"], E4.make_probes(FakeMBPol(), cfg), FakeMBPol(), cfg)
    raw = yaml.safe_load(open(os.path.join(REPO, "configs", "e4_job18p.yaml")))
    raw["data"]["probes"] = cfg["data"]["probes"]
    raw["probes"] = cfg["probes"]
    raw["model"]["features"] = 8
    raw["training"]["adam"].update(steps=2, batch_size=4)
    raw["training"]["lbfgs"].update(steps=1, chunk_size=8)
    raw["job18"]["clusters"] = small.out
    path = tmp_path / "c.yaml"
    yaml.safe_dump(raw, open(path, "w"))
    out = tmp_path / "e4_job18p"
    J18.run_train(SimpleNamespace(config=str(path), rungs="M_inf,M_16C2pm_us_d20", seeds="0", out_dir=str(out),
                                  chunk_atoms=3072))
    pairs, pr, _ = _inputs(tmp_path)
    a = SimpleNamespace(xyz_in={"train": small.xyz["train"], "valid": small.xyz["valid"]},
                        xyz={"train": str(tmp_path / "p_train.extxyz"), "valid": str(tmp_path / "p_valid.extxyz")},
                        probes=pr, clusters=small.out, pairs=pairs, sizes=(3,),
                        resp=str(tmp_path / "resp.npz"), resp_xyz=str(tmp_path / "resp.extxyz"),
                        done=str(tmp_path / "done.json"))
    J.make(Truth18(), a)
    R = J.load_response(a.resp)
    res = tmp_path / "res"
    for name in ("M_16C2pm_us_d20", "M_inf"):
        J.run_harness(SimpleNamespace(run=str(out / f"{name}_seed0"), clusters=small.out, resp=a.resp,
                                      out_dir=str(res)))
    hr = J.load_harness_response(str(res), a.resp, roles={"ours": (str(out), "M_16C2pm_us_d20", (0,)),
                                                          "cutoff": (str(out), "M_inf", (0,))})
    ours, cut = hr["ours"][0], hr["cutoff"][0]
    Ro, mu = np.array(ours["response"]), np.array(ours["dipole"])
    assert Ro.shape == (len(R["positions"]), 3, 3) and np.all(np.isfinite(Ro)) and np.all(np.isfinite(mu))
    np.testing.assert_allclose(Ro, np.transpose(Ro, (0, 2, 1)), atol=1e-6 * np.abs(Ro).max())
    assert np.all(np.isnan(np.array(cut["dipole"]))) and np.all(np.array(cut["response"]) == 0)
    errs = J.response_errors(Ro, mu, R)
    assert set(errs) == {"monomer1", "pair2", "test3"}
    # 30 Nov: the finite differences (one gradient each) equal the exact second derivative of the WHOLE energy (jacfwd),
    # on a structure of each kind; a lone molecule responds; and the whole response is the interaction's
    # (induced_response, energy_single's) plus every molecule's alone
    import jax
    from sseft import model as M, structure as S, water as W
    params, rung, C, _, _ = J.load_run(str(out / "M_16C2pm_us_d20_seed0"), small.out)
    pin = lambda p: W.pin_rigid_site_model([W.water_structure(p, pinned_q=False)], C["site_q"], C["site_gamma"],
                                           int(rung.K), float(rung.omega0))[0]
    batch = lambda st: {kk: v[0] for kk, v in S.pad_batch([st], n_freq=rung.K).items()}

    def whole(p):
        b = batch(pin(p))
        g = lambda ext: M.whole_induced_dipole(params, rung, {**b, "E_ext": ext})
        z = jax.numpy.zeros(3, b["positions"].dtype)
        return np.asarray(g(z)), np.asarray(jax.jacfwd(g)(z)) / J.BOHR_PER_ANGSTROM ** 3
    for k in (0, 1, len(R["positions"]) - 1):
        Mw, Rw = whole(R["positions"][k])
        assert np.abs(Rw).max() > 1e-3                               # a lone molecule too (k = 0); this stand-in's
                                                                     # read-out, matched on a toy truth, need not be positive
        np.testing.assert_allclose(Ro[k], Rw, rtol=1e-6, atol=1e-9 * np.abs(Rw).max())
        np.testing.assert_allclose(ours["induced"][k], Mw / J.BOHR_PER_ANGSTROM, atol=1e-10)
    p = R["positions"][-1]
    _, Ri = M.induced_response(params, rung, batch(pin(p)))           # energy_single's: the interaction's alone
    Ri = np.asarray(Ri) / J.BOHR_PER_ANGSTROM ** 3
    alone = sum(whole(p[3 * i:3 * i + 3])[1] for i in range(len(p) // 3))
    np.testing.assert_allclose(whole(p)[1], Ri + alone, rtol=1e-8, atol=1e-10)
    _, R0 = M.induced_response(params, rung, batch(pin(p[:3])))
    assert np.abs(np.asarray(R0)).max() == 0.0                        # energy_single's response of a lone molecule
    assert ours["failed"] == [] and cut["failed"] == []
    # 1 Dec: the permanent dipole counts the M-sites' charges -- the structure neutral, its dipole the same wherever it
    # is, a molecule's about a water molecule's -- and the harness's dipole is that plus the induced one
    assert rung.msites
    for k in (0, len(R["positions"]) - 1):
        p = np.asarray(R["positions"][k])
        b = batch(pin(p))
        q = np.asarray(M.energy_single(params, rung, b)[1]["q"])
        on = np.asarray(b["vs_mask"], bool)
        assert abs(q[np.asarray(b["mask"], bool)].sum() + np.asarray(b["vs_q"])[on].sum()) < 1e-9
        perm = J.permanent_dipole(b, q, p, True)
        np.testing.assert_allclose(J.permanent_dipole(b, q, p + np.array([40.0, -25.0, 13.0]), True), perm, atol=1e-9)
        np.testing.assert_allclose(mu[k], perm + np.asarray(ours["induced"][k]), atol=1e-9)
        if k == 0:
            assert 0.2 < np.linalg.norm(perm) < 0.8                    # e A; water's is about 0.39
        assert np.linalg.norm(J.permanent_dipole(b, q, p, False) - perm) > 1.0   # without the sites: wrong
