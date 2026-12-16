"""scripts/e4_ions.py: the clusters cut from a synthetic box (whole, rigid, the ion at the origin, the nearest waters
for compact, the other ion far), the cut's sets end to end, and a label, its reference and the assembly on CPU PySCF
at a small basis (the labeller is job 19's; A1's settings otherwise)."""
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


def load():
    spec = importlib.util.spec_from_file_location("e4_ions", os.path.join(REPO, "scripts", "e4_ions.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def rot(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
                     [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
                     [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d]])


def box_frame(m, rng, n=60, L=19.4, na=(1.0, 1.0, 1.0), cl=(11.0, 11.0, 11.0)):
    """n rigid waters at random orientations on a jittered grid, wrapped atom by atom into [0, L) (so some are split by
    the boundary), and Na+, Cl- at the given places."""
    mono = m.water_monomer()
    g = int(math.ceil(n ** (1 / 3)))
    sites = [(i, j, k) for i in range(g) for j in range(g) for k in range(g)][:n]
    W = []
    for s in sites:
        o = (np.array(s) + 0.5) * L / g + rng.uniform(-0.3, 0.3, 3)
        W.append(o + mono @ rot(rng).T)
    W = np.mod(np.asarray(W), L)
    return W, np.array([na, cl], float), np.full(3, L)


def test_settings_are_a1s():
    m = load()
    import e4_a0
    assert m.A1_SETTINGS["xc"] == e4_a0.XC
    assert m.A1_SETTINGS == {"xc": e4_a0.XC, "basis": "def2-qzvppd", "auxbasis": "def2-universal-jkfit", "grid": 4,
                             "conv_tol": 1e-9}
    import e4_job19
    a = argparse.Namespace(backend="cpu", basis=None, grid=None, max_memory=4000)
    s = m.settings(a)
    assert (s.xc, s.basis, s.auxbasis, s.grid, s.conv_tol, s.direct, s.grid_response) == \
        (e4_a0.XC, "def2-qzvppd", "def2-universal-jkfit", 4, 1e-9, False, False)
    assert e4_job19.FIELD == 1e-3


def test_single_and_pair_clusters():
    m = load()
    rng = np.random.default_rng(0)
    W, I, box = box_frame(m, rng)
    fr = (W, I, box)
    for ion in ("Na+", "Cl-"):
        k = 0 if ion == "Na+" else 1
        c = m.make_single(fr, ion, 4, True, rng)
        P = c["positions"]
        assert c["symbols"] == [m.IONS[ion][0]] + ["O", "H", "H"] * 4 and c["charge"] == m.IONS[ion][1]
        assert np.allclose(P[0], 0)
        m.check_rigid(P[1:])                                  # whole: wrapped atoms are put back
        d = W[:, 0] - I[k]
        d -= np.round(d / box) * box
        r = np.sort(np.linalg.norm(d, axis=1))[:4]
        assert np.allclose(np.sort(np.linalg.norm(P[1::3], axis=1)), r)      # compact: the nearest four
        s = m.make_single(fr, ion, 4, False, rng)
        assert np.all(np.linalg.norm(s["positions"][1::3], axis=1) < m.SPARSE_R)
        m.check_rigid(s["positions"][1:])
    near = (W, np.array([[1.0, 1, 1], [5.0, 1, 1]]), box)     # the other ion within 9 A: no single cluster
    assert m.make_single(near, "Na+", 2, True, rng) is None
    p = m.make_pair(near, 3)
    assert p["symbols"][:2] == ["Na", "Cl"] and p["charge"] == 0 and abs(p["r_pair"] - 4.0) < 1e-12
    assert np.allclose(p["positions"][0], 0) and np.allclose(p["positions"][1], [4.0, 0, 0])
    m.check_rigid(p["positions"][2:])
    assert m.make_pair(fr, 2) is None                         # 17 A apart: outside the pair's 2.2-7 A
    mono = m.water_monomer()                                  # a water 3 A beyond Cl, 10 A from Na: more than L/2
    far = (np.array([mono + [10.0, 5.0, 5.0]]), np.array([[0.0, 5.0, 5.0], [7.0, 5.0, 5.0]]), np.full(3, 19.4))
    p1 = m.make_pair(far, 1)
    assert np.allclose(p1["positions"][2], [10.0, 0, 0])       # not Na's minimum image, -9.4 A
    assert np.allclose(p1["positions"][2:], mono + [10.0, 0, 0])
    L = box[0]
    across = (W, np.array([[0.5, 1, 1], [L - 2.0, 1, 1]]), box)   # paired across the boundary
    q = m.make_pair(across, 0)
    assert abs(q["r_pair"] - 2.5) < 1e-12 and q["symbols"] == ["Na", "Cl"]
    with pytest.raises(SystemExit):
        bad = m.make_single(fr, "Na+", 2, True, rng)["positions"][1:].copy()
        bad[1] *= 1.01
        m.check_rigid(bad)


def test_cut_sets(tmp_path, monkeypatch):
    m = load()
    monkeypatch.chdir(tmp_path)
    os.makedirs(m.DATA)
    rng = np.random.default_rng(1)
    for part, cl in (("single", (11.0, 11.0, 11.0)), ("pair", (4.5, 1.0, 1.0))):
        frames = [box_frame(m, rng, cl=cl) for _ in range(30)]
        np.savez(os.path.join(m.DATA, f"md_{part}_s0.npz"), waters=np.array([f[0] for f in frames]),
                 ions=np.array([f[1] for f in frames]), box=np.array([f[2] for f in frames]))
    monkeypatch.setattr(m, "SETS", {
        "single": {"ions": ("Na+", "Cl-"), "sizes": (1, 3), "per": 6, "compact_share": 0.5},
        "pair": {"sizes": (0, 2), "per": 5},
        "calibration": {"ions": ("Na+", "Cl-"), "sizes": (3,), "per": 2, "compact_share": 1.0, "alpha": True}})
    m.run_cut(argparse.Namespace(seed=5))
    C = m.load_clusters()
    assert len(C) == 2 * 2 * 6 + 2 * 5 + 2 * 2
    sets = [c["set"] for c in C]
    assert sets.count("single") == 24 and sets.count("pair") == 10 and sets.count("calibration") == 4
    single = [c for c in C if c["set"] == "single"]
    assert [c["valid"] for c in single].count(True) == 2              # every tenth
    assert sum(c["kind"] == "compact" for c in single) == 12
    d = np.load(os.path.join(m.DATA, "clusters.npz"))
    keys = {(str(i), int(n), str(k), int(f)) for i, n, k, f in zip(d["ion"], d["n_water"], d["kind"], d["frame"])
            if str(k) == "compact"}
    assert len(keys) == sum(str(k) == "compact" for k in d["kind"])   # no frame twice for one ion, size, kind
    for c in C:
        assert np.allclose(c["positions"][0], 0)
        assert c["charge"] == {"Na+": 1, "Cl-": -1, "Na+Cl-": 0}[c["ion"]]
    bare = [c for c in C if c["kind"] == "pair" and c["n_water"] == 0]       # the scan, not frames
    r = [np.linalg.norm(c["positions"][1]) for c in bare]
    assert len(bare) == 5 and all(m.PAIR_R[0] <= x <= m.PAIR_R[1] for x in r) and len(set(np.round(r, 6))) == 5


def test_label_refs_assemble(tmp_path, monkeypatch):
    pytest.importorskip("pyscf")
    m = load()
    monkeypatch.chdir(tmp_path)
    os.makedirs(m.DATA)
    mono = m.water_monomer()
    w = mono @ np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]).T + [2.35, 0, 0]   # O 2.35 A from Na, the H atoms beyond
    pos = [np.concatenate([np.zeros((1, 3)), w]), np.array([[0.0, 0, 0], [0, 0, 5.5]])]  # Na+...OH2; bare pair 5.5 A
    np.savez(os.path.join(m.DATA, "clusters.npz"), positions=np.concatenate(pos), offsets=np.array([0, 4, 6]),
             symbols=np.array(["Na", "O", "H", "H", "Na", "Cl"]), charge=np.array([1, 0]), n_water=np.array([1, 0]),
             kind=np.array(["compact", "pair"]), ion=np.array(["Na+", "Na+Cl-"]), set=np.array(["calibration", "pair"]),
             valid=np.array([False, False]))
    a = argparse.Namespace(backend="cpu", basis="def2-svp", grid=2, max_memory=2000, shard=0, shards=1, limit=0,
                           sets="")
    m.run_refs(a)
    m.run_label(a)
    m.run_label(a)                                                # done: skipped
    m.run_check(a)                                                # the bare pair: ionic below the neutral atoms?
    chk = json.load(open(os.path.join(m.LABELS, "check_pairs_def2-svp.json")))
    assert list(chk) == ["1"] and all(chk["1"]["converged"])
    assert chk["1"]["q_na_rks"] > 0.5                             # the closed shell is ionic
    # def2-SVP at 5.5 A (16 Dec): a singlet with about half an electron moved lies 4.7 kcal/mol below the ionic one,
    # revPBE0's delocalisation error (job 17R found the same in wB97M-V at 10 A); the check catches it
    assert chk["1"]["lower"] and 0.2 < chk["1"]["q_na_bs"] < 0.8, chk["1"]
    m.run_assemble(a)
    d = np.load(os.path.join(m.DATA, "ions_def2-svp.npz"))
    e_kcal = float(d["energy"][0]) * 627.5095
    assert -35 < e_kcal < -15, e_kcal                             # Na+...OH2: about -24 kcal/mol at a large basis
    assert list(d["index"]) == [0]                                # the flagged pair dropped
    assert json.loads(str(d["meta"]))["dropped_by_check"] == [1]
    F = d["forces"][:4]
    assert np.abs(F.sum(0)).max() < 1e-3                          # no net force (DF, a coarse grid)
    assert F[0, 0] > 0 and F[1, 0] < 0                            # pulled together: Na along +x, O along -x
    mu = d["dipole"][0]
    assert np.all(np.isfinite(mu)) and np.isfinite(d["alpha"][0]).all()
    assert np.allclose(d["alpha"][0], d["alpha"][0].T, atol=0.05 * np.abs(d["alpha"][0]).max())
    if "d3zero_energy" in d.files:
        assert -2 < float(d["d3zero_energy"][0]) * 627.5095 < 0          # -0.58: D3 takes Na+ for a neutral Na
        assert d["d3bj_forces"].shape == d["forces"].shape
