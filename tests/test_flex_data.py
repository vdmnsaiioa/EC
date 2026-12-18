"""scripts/flex_data.py: q-TIP4P/F as built against a hand sum (the parameters' units), a short ring-polymer run, the
cut's clusters and cells (whole, inside the surfaces' range, the test seeds refused), and refs, label and assemble on
CPU PySCF at a small basis."""
import argparse
import importlib.util
import json
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, REPO)


def load():
    spec = importlib.util.spec_from_file_location("flex_data", os.path.join(REPO, "scripts", "flex_data.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def water(r1, r2, theta_deg, rot=np.eye(3), at=(0.0, 0.0, 0.0)):
    t = math.radians(theta_deg) / 2
    w = np.array([[0, 0, 0], [r1 * math.sin(t), 0, r1 * math.cos(t)], [-r2 * math.sin(t), 0, r2 * math.cos(t)]])
    return w @ rot.T + np.asarray(at)


def openmm_energy_kcal(m, W, L, cutoff=9.0):
    mm = pytest.importorskip("openmm")
    import openmm.unit as u
    s = m.qtip4pf_system(len(W), L, cutoff=cutoff, contract=0)
    ctx = mm.Context(s, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(m.with_m(W).reshape(-1, 3) / 10.0 * u.nanometer)
    ctx.computeVirtualSites()
    return ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilocalorie_per_mole)


def test_qtip4pf_against_a_hand_sum():
    m = load()
    p = m.QTIP4PF
    assert p == {"D_r": 116.09, "a_r": 2.287, "r_eq": 0.9419, "k_theta": 87.85, "theta_eq": 107.4, "epsilon": 0.1852,
                 "sigma": 3.1589, "q_M": 1.1128, "gamma": 0.73612}
    W = m.with_m(water(0.9572, 0.9572, 104.52)[None])[0]          # TIP4P/2005's geometry: O-M 0.1546 A
    assert abs(np.linalg.norm(W[3] - W[0]) - 0.1546) < 2e-4
    L = 60.0                                                      # a lone molecule's own images: ~1e-3 kcal/mol,
    rot = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])            # so energies are compared as differences

    def intra(w):
        e = 0.0
        for h in (1, 2):
            dr = np.linalg.norm(w[h] - w[0]) - p["r_eq"]
            e += p["D_r"] * (p["a_r"] ** 2 * dr ** 2 - p["a_r"] ** 3 * dr ** 3 + 7 / 12 * p["a_r"] ** 4 * dr ** 4)
        c = np.dot(w[1] - w[0], w[2] - w[0]) / np.linalg.norm(w[1] - w[0]) / np.linalg.norm(w[2] - w[0])
        return e + 0.5 * p["k_theta"] * (math.acos(c) - math.radians(p["theta_eq"])) ** 2

    def inter(A, B):
        SA, SB = m.with_m(np.array([A, B]))
        q = np.array([0.0, p["q_M"] / 2, p["q_M"] / 2, -p["q_M"]])
        coul = sum(332.0637 * q[i] * q[j] / np.linalg.norm(SA[i] - SB[j]) for i in range(4) for j in range(4))
        r = np.linalg.norm(SA[0] - SB[0])
        return coul + 4 * p["epsilon"] * ((p["sigma"] / r) ** 12 - (p["sigma"] / r) ** 6)

    eq = water(p["r_eq"], p["r_eq"], p["theta_eq"])
    bent = water(0.99, 0.92, 99.0)
    d_intra = openmm_energy_kcal(m, bent[None], L) - openmm_energy_kcal(m, eq[None], L)
    assert abs(d_intra - intra(bent)) < 5e-4, (d_intra, intra(bent))   # the bonds and the angle, nothing else
    A = water(0.97, 0.95, 104.0)
    B = water(0.96, 0.99, 110.0, rot, (2.9, 0.3, 0.2))
    far = B + np.array([20.0, 0.0, 0.0])                          # beyond the 9 A cut-off: PME's part
    d = openmm_energy_kcal(m, np.array([A, B]), L) - openmm_energy_kcal(m, np.array([A, far]), L)
    hand = inter(A, B) - inter(A, far)
    assert abs(d - hand) < 1e-3, (d, hand)                        # LJ on O-O, the four sites' Coulomb, kcal/mol


def test_sample_runs_and_refuses_test_seeds(tmp_path, monkeypatch):
    pytest.importorskip("openmm")
    m = load()
    monkeypatch.chdir(tmp_path)
    a = argparse.Namespace(size=64, seed=0, test=False, ps=1.0, every=0.5, beads=4, temperature=300.0, dt=0.5,
                           friction=1.0, contract=1, equil_ps=0.2, classical_ps=0.2, platform="CPU", threads=2,
                           ckpt_min=15.0, max_hours=1.0)
    m.run_sample(a)
    d = np.load(os.path.join(m.DATA, "md_n64_s0.npz"))
    B = d["beads"]
    assert B.shape == (2, 4, 64, 3, 3) and abs(float(d["box"]) - m.box_side(64)) < 1e-9
    r = np.linalg.norm(B[..., 1:, :] - B[..., :1, :], axis=-1)
    assert 0.93 < r.mean() < 1.01 and r.max() < 1.3                # flexible, whole, near q-TIP4P/F's lengths
    with pytest.raises(SystemExit):
        m.run_sample(argparse.Namespace(**{**vars(a), "seed": m.TEST_SEED}))


def fake_runs(m, rng, size, n_frames, beads=3):
    """bead frames of rigid-ish waters on a jittered grid (inside the surfaces' range), molecules whole."""
    L = m.box_side(size)
    g = int(math.ceil(size ** (1 / 3)))
    sites = [(i, j, k) for i in range(g) for j in range(g) for k in range(g)][:size]
    F = []
    for _ in range(n_frames):
        Bs = []
        for _ in range(beads):
            W = []
            for s in sites:
                o = (np.array(s) + 0.5) * L / g + rng.uniform(-0.3, 0.3, 3)
                q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
                W.append(water(rng.uniform(0.93, 1.02), rng.uniform(0.93, 1.02), rng.uniform(98, 112), q, o))
            Bs.append(W)
        F.append(Bs)
    return np.asarray(F, np.float32), L


def test_cut(tmp_path, monkeypatch):
    m = load()
    monkeypatch.chdir(tmp_path)
    os.makedirs(os.path.join("results", "flex"))
    for f in ("fit_revpbe0.json", "fit_revpbe0_report.json"):
        with open(os.path.join(REPO, "results", "flex", f)) as src, open(os.path.join("results", "flex", f), "w") as dst:
            dst.write(src.read())
    os.makedirs(m.DATA)
    rng = np.random.default_rng(3)
    for size, seed, nf in ((256, 0, 3), (64, 0, 8), (64, 1, 8), (64, m.TEST_SEED, 8)):
        B, L = fake_runs(m, rng, size, nf)
        np.savez(os.path.join(m.DATA, f"md_n{size}_s{seed}.npz"), beads=B, box=np.array(L),
                 time_ps=np.arange(1, nf + 1) * 0.5)
    monkeypatch.setattr(m, "SETS", {"train": {"sizes": (2, 3), "per": 6, "compact_share": 0.5},
                                    "large": {"sizes": (16,), "per": 3, "compact_share": 1.0},
                                    "calibration": {"sizes": (4,), "per": 2, "compact_share": 1.0, "alpha": True}})
    monkeypatch.setattr(m, "N_CELLS", 4)
    m.run_cut(argparse.Namespace(seed=1))
    C = m.load_clusters()
    assert [c["set"] for c in C].count("train") == 12 and len(C) == 12 + 3 + 2
    S = m.surfaces()
    for c in C:
        P = c["positions"].reshape(-1, 3, 3)
        assert len(P) == c["n"] and np.allclose(P[0, 0], 0) and m.inside(S, P)
        O = P[:, 0]
        assert np.linalg.norm(O[1:], axis=1).max() < (m.SPARSE_R if c["n"] <= 3 else 7.0)
    d = np.load(os.path.join(m.DATA, "cells.npz"))
    assert d["positions"].shape == (4, 192, 3) and np.allclose(d["cell"], np.eye(3) * m.box_side(64))
    assert all(f"_s{m.TEST_SEED}." not in s for s in d["source"])  # the test seed's run is never cut
    frames = [int(s.split(":")[1]) for s in d["source"]]
    assert all(f % 4 == 3 for f in frames)                          # 2 ps apart at 0.5 ps a frame
    O = d["positions"][:, 0::3]
    assert (O >= 0).all() and (O < m.box_side(64)).all()


def test_label_refs_assemble(tmp_path, monkeypatch):
    pytest.importorskip("pyscf")
    m = load()
    monkeypatch.chdir(tmp_path)
    os.makedirs(os.path.join("results", "flex"))
    for f in ("fit_revpbe0.json", "fit_revpbe0_report.json"):
        with open(os.path.join(REPO, "results", "flex", f)) as src, open(os.path.join("results", "flex", f), "w") as dst:
            dst.write(src.read())
    os.makedirs(m.DATA)
    rot = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    A = water(0.962, 0.975, 104.0)                                 # a flexed dimer near the minimum
    B = water(0.958, 0.958, 105.0, rot, (2.95, 0.0, 0.0))
    P = np.concatenate([A, B])
    np.savez(os.path.join(m.DATA, "clusters.npz"), positions=P, offsets=np.array([0, 6]), n=np.array([2]),
             set=np.array(["calibration"]), kind=np.array(["compact"]), valid=np.array([False]), source=np.array(["t"]))
    a = argparse.Namespace(backend="cpu", basis="def2-svp", grid=2, max_memory=2000, shard=0, shards=1, limit=0,
                           sets="")
    m.run_refs(a)
    m.run_label(a)
    m.run_assemble(a)
    d = np.load(os.path.join(m.OUT, "labels_def2-svp.npz"))
    e = float(d["energy_int"][0]) * 627.5095
    assert -10 < e < -1, e                                        # bound (-2.3: B's H atoms point away from A)
    F = d["forces_int"]
    assert np.abs(F.sum(0)).max() < 2e-3                           # no net interaction force
    assert np.isfinite(d["alpha"][0]).all()                        # calibration: alpha labelled
    meta = json.loads(str(d["meta"]))
    assert meta["labelled"] == 1 and meta["failed"] == []
    if meta["d3"]:
        assert -1.0 < float(d["d3zero_energy"][0]) * 627.5095 < 0
        assert np.abs(d["d3zero_forces"].sum(0)).max() < 1e-8


def test_cell_inputs(tmp_path, monkeypatch):
    m = load()
    monkeypatch.chdir(tmp_path)
    os.makedirs(m.DATA)
    rng = np.random.default_rng(5)
    B, L = fake_runs(m, rng, 64, 1, beads=1)
    np.savez(os.path.join(m.DATA, "cells.npz"), positions=B[:1, 0].reshape(1, -1, 3).astype(float),
             cell=np.eye(3) * L, source=np.array(["md_n64_s0.npz:3:0"]), valid=np.array([False]))
    pot = tmp_path / "potpaw"
    for el in ("O", "H"):
        (pot / f"{el}_h").mkdir(parents=True)
        (pot / f"{el}_h" / "POTCAR").write_text(f"  PAW_PBE {el}_h fake\n   TITEL  = PAW_PBE {el}_h fake\n"
                                                f"   ENMAX  =  700.000\n")
    m.run_cell_inputs(argparse.Namespace(cell=0, potcars=str(pot)))
    d = os.path.join(m.OUT, "vasp", "cell_0")
    assert sorted(os.listdir(d)) == ["INCAR.revpbe", "INCAR.revpbe0", "KPOINTS", "POSCAR", "POTCAR", "cell.json"]
    poscar = open(os.path.join(d, "POSCAR")).read().split("\n")
    assert poscar[5].split() == ["O", "H"] and poscar[6].split() == ["64", "128"]
    h = open(os.path.join(d, "INCAR.revpbe0")).read()
    assert "LHFCALC" in h and "1000" in h
    rec = json.load(open(os.path.join(d, "cell.json")))
    assert rec["source"] == "md_n64_s0.npz:3:0" and len(rec["order"]) == 192
    m.run_cell_inputs(argparse.Namespace(cell=0, potcars=str(pot)))      # the same inputs again: kept


def test_cut_test_and_the_guard(tmp_path, monkeypatch):
    m = load()
    monkeypatch.chdir(tmp_path)
    os.makedirs(os.path.join("results", "flex"))
    for f in ("fit_revpbe0.json", "fit_revpbe0_report.json"):
        with open(os.path.join(REPO, "results", "flex", f)) as src, open(os.path.join("results", "flex", f), "w") as dst:
            dst.write(src.read())
    os.makedirs(m.DATA)
    rng = np.random.default_rng(7)
    for size, seed, nf in ((256, 0, 4), (256, m.TEST_SEED, 6), (256, m.TEST_SEED + 1, 6), (64, 0, 8),
                           (64, m.TEST_SEED, 8)):
        B, L = fake_runs(m, rng, size, nf, beads=2)
        np.savez(os.path.join(m.DATA, f"md_n{size}_s{seed}.npz"), beads=B, box=np.array(L),
                 time_ps=np.arange(1, nf + 1) * 0.5, meta=np.array(json.dumps({"complete": True})))
    monkeypatch.setattr(m, "TEST_SETS", {"test_6": {"n": 6, "count": 3, "alpha": 3},
                                         "test_16": {"n": 16, "count": 2, "alpha": 1}})
    monkeypatch.setattr(m, "TEST_PAIRS", {"n": 8, "pairs": 2, "gaps_A": (12.0, 30.0)})
    monkeypatch.setattr(m, "N_TEST_CELLS", 2)
    monkeypatch.setattr(m, "N_TEST_EPS", 1)
    m.run_cut_test(argparse.Namespace(seed=3))
    d = np.load(os.path.join(m.DATA, m.TEST_CLUSTERS))
    import re
    seeds = [int(x) for src in d["source"] for x in re.findall(r"_s(\d+)\.npz", str(src))]
    assert seeds and min(seeds) >= m.TEST_SEED                          # the test seeds' runs only
    assert list(d["alpha"]).count(True) == 4
    C = m.load_clusters(os.path.join(m.DATA, m.TEST_CLUSTERS))
    S = m.surfaces()
    for c in C:
        assert m.inside(S, c["positions"].reshape(-1, 3, 3))
    sets = list(d["set"])
    assert sets.count("test_6") == 3 and sets.count("test_pairs") == 4 and sets.count("test_singles") == 4
    off = d["offsets"]
    for i in np.flatnonzero(d["set"] == "test_pairs"):
        P = d["positions"][off[i]:off[i + 1]]
        A, B = P[:24], P[24:]
        gap = np.linalg.norm(A[:, None] - B[None], axis=-1).min()
        assert abs(gap - d["gap"][i]) < 1e-4                            # the closest atoms at the gap
        p = d["pair"][i]
        a = [j for j in range(len(sets)) if sets[j] == "test_singles" and d["pair"][j] == p and d["role"][j] == "A"][0]
        assert np.allclose(d["positions"][off[a]:off[a + 1]], A)        # A's single is A as in its pairs
        b = [j for j in range(len(sets)) if sets[j] == "test_singles" and d["pair"][j] == p and d["role"][j] == "B"][0]
        Bs = d["positions"][off[b]:off[b + 1]]
        assert np.allclose(B - B.mean(0), Bs - Bs.mean(0))              # B's single: B translated, not turned
    t = np.load(os.path.join(m.DATA, m.TEST_CELLS))
    assert t["positions"].shape == (2, 192, 3) and list(t["eps"]) == [True, False]
    assert all(int(re.findall(r"_s(\d+)\.npz", str(s_))[0]) >= m.TEST_SEED for s_ in t["source"])
    a = argparse.Namespace(backend="cpu", basis="def2-svp", grid=2, max_memory=2000, shard=0, shards=1, limit=0,
                           sets="", test=True)
    monkeypatch.setattr(m, "REPO", str(tmp_path))                      # no registration note here
    with pytest.raises(SystemExit, match="registration"):
        m.run_label(a)
    with pytest.raises(SystemExit, match="registration"):
        m.run_cell_inputs(argparse.Namespace(cell=0, potcars="x", test=True))
    with pytest.raises(SystemExit, match="registration"):
        m.run_eps_inputs(argparse.Namespace(cell=0, potcars="x"))
