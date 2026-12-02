"""E4 job 19, stage 1 (notes/e4-job19-plan.md): the labels' structures, their chunks and resumption, and VV10's atomic
dispersion (scripts/e4_job19.py label).  PySCF in a minimal basis on the CPU; skipped without PySCF."""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))

import e4_job19 as J                                      # noqa: E402

MONO = np.array([[0.0, 0.0, 0.0], [0.7572, 0.0, 0.5865], [-0.7572, 0.0, 0.5865]])


def _inputs(tmp_path):
    P = [MONO, MONO[[0, 2, 1]] * np.array([1, 1, 1]), np.concatenate([MONO, MONO + [2.9, 0.2, 0.0]])]
    off = np.concatenate([[0], np.cumsum([len(p) for p in P])])
    c = str(tmp_path / "clusters.npz")
    np.savez(c, meta=np.array(json.dumps({"hash": "t"})), train_positions=np.concatenate(P), train_offsets=off,
             train_energy=np.array([-0.01, -0.01, -0.03]), calibration_index=np.array([2]),
             train_valid=np.zeros(3, bool))
    core = np.concatenate([MONO, MONO + [2.9, 0.2, 0.0]])
    pr = [np.concatenate([core, MONO + [0, 0, 10.0]]), np.concatenate([core, MONO + [0, 11.0, 0]])]
    poff = np.concatenate([[0], np.cumsum([len(p) for p in pr])])
    q = str(tmp_path / "probes.npz")
    np.savez(q, train_positions=np.concatenate(pr), train_offsets=poff, train_core_id=np.array([3, 3]))
    return c, q


def test_items(tmp_path):
    """the sets' structures: the training clusters in order; the matching set's monomer, dimers at their O-O distances,
    calibration clusters and probes with one entry per core."""
    c, q = _inputs(tmp_path)
    tr = J.label_items("train", c, q)
    assert [k for k, _, _ in tr] == ["train/0", "train/1", "train/2"] and tr[0][2] == ("E", "F", "mu")
    m = {k: (p, w) for k, p, w in J.label_items("match", c, q)}
    assert np.allclose(m["monomer"][0], MONO)
    for name in ("parallel", "turned"):
        for r in J.DIMER_OO:
            p = m[f"dimer/{name}/{r:g}"][0]
            assert np.isclose(np.linalg.norm(p[3] - p[0]), r)
    t = m["monomer_turned"][0]
    D = lambda x: np.sort(np.linalg.norm(x[:, None] - x[None], axis=-1).ravel())
    assert np.allclose(D(t), D(MONO)) and not np.allclose(t, MONO)
    assert not any(k.startswith("calibration/") for k in m)                # deferred to their own set
    cal = J.label_items("calibration", c, q)
    assert [k for k, _, _ in cal] == ["calibration/2"] and cal[0][2] == ("E", "mu", "alpha1")
    assert {k for k in m if k.startswith(("probe/", "core/"))} == {"probe/0", "probe/1", "core/3"}
    assert len(m["core/3"][0]) == 6
    with pytest.raises(ValueError):
        J.label_items("test", c, q)


def test_esp_points():
    pts = J.mk_points(MONO)
    d = np.linalg.norm(pts[:, None] - MONO[None], axis=-1)
    r = np.array([J.VDW["O"], J.VDW["H"], J.VDW["H"]])
    assert (d / r[None, :]).min() >= min(J.ESP_SCALES) - 1e-9 and len(pts) > 500


def test_label_run_and_vv10(tmp_path):
    pytest.importorskip("pyscf")
    c, q = _inputs(tmp_path)
    a = SimpleNamespace(set="train", backend="cpu", xc="wb97m_v", basis="sto-3g", auxbasis="def2-universal-jkfit",
                        direct=False, grid=1, nlc_level=1, conv_tol=1e-9, max_memory=2000, clusters=c, probes=q,
                        chunk=2, grid_response=True, out_dir=str(tmp_path / "labels"), shard="0/1")
    for sh in ("1/2", "0/2"):                                              # two shards fill one folder
        J.run_label(SimpleNamespace(**{**vars(a), "shard": sh}))
    assert sorted(os.listdir(os.path.join(a.out_dir, "train"))) == ["chunk_0000.npz", "chunk_0001.npz",
                                                                     "manifest.json"]
    L = J.load_labels("train", a.out_dir)
    assert set(L) == {"train/0", "train/1", "train/2"}
    assert all(np.isfinite(v["energy"]) and v["forces"].shape == (3 * (1 + (k == "train/2")), 3) for k, v in L.items())
    assert abs(L["train/0"]["forces"].sum(axis=0)).max() < 1e-3            # no net force on a lone molecule
    assert all(v["grid_response"] for v in L.values() if len(v["forces"]))  # asked for here
    with pytest.raises(SystemExit):                                         # another chunk size: refused
        J.run_label(SimpleNamespace(**{**vars(a), "chunk": 3}))
    mt = os.path.getmtime(os.path.join(a.out_dir, "train", "chunk_0000.npz"))
    J.run_label(a)                                                          # done chunks are not redone
    assert os.path.getmtime(os.path.join(a.out_dir, "train", "chunk_0000.npz")) == mt
    # VV10's atomic C6 by the frequency quadrature equals the exact double integral on the same grid
    from pyscf.dft import gen_grid, libxc, numint
    mol = J.molecule(MONO, "sto-3g", 2000)
    dm = np.asarray(J.scf(mol, a).make_rdm1())
    u, wu, A, C6 = J.vv10_atomic(mol, dm, "wb97m_v", level=1)
    (b, Cc), _ = libxc.nlc_coeff("wb97m_v")[0]
    g = gen_grid.Grids(mol)
    g.level = 1
    tab = g.gen_atomic_grids(mol, g.atom_grid, g.radi_method, g.level, g.prune)
    co, we = gen_grid.get_partition(mol, tab, g.radii_adjust, g.atomic_radii, g.becke_scheme, concat=False)
    data = []
    for cc, w in zip(co, we):
        rho = numint.eval_rho(mol, numint.eval_ao(mol, cc, deriv=1), dm, xctype="GGA")
        ok = rho[0] > 1e-12
        n = rho[0][ok]
        om = np.sqrt(Cc * (np.sum(rho[1:4, ok] ** 2, 0) / n ** 2) ** 2 + 4 * np.pi * n / 3)
        data.append((w[ok] * n, om))
    ex = np.array([[1.5 * np.einsum("p,q,pq->", wi, wj, 1 / (oi[:, None] * oj[None] * (oi[:, None] + oj[None])))
                    for wj, oj in data] for wi, oi in data])
    np.testing.assert_allclose(C6, ex, rtol=1e-8)
    assert np.allclose(C6, C6.T) and 10 < C6.sum() < 80                    # water's C6 is about 45 au


def _test_inputs(tmp_path, n_pairs=1):
    """job 18's test clusters (sizes 6, 16, 32, 64; two molecules each here), job 17's pairs (8 and 16; 7 gaps), the
    far probes' test split and trimers."""
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
    import e4_job17 as J17
    two = np.concatenate([MONO, MONO + [2.9, 0.2, 0.0]])
    sizes = [6] * 18 + [16] * 17 + [32] * 9 + [64]
    T = [two + 0.01 * k for k in range(len(sizes))]
    c = str(tmp_path / "clusters_t.npz")
    np.savez(c, meta=np.array(json.dumps({"hash": "t"})), train_positions=MONO, train_offsets=np.array([0, 3]),
             calibration_index=np.array([0]), test_positions=np.concatenate(T),
             test_offsets=np.concatenate([[0], np.cumsum([len(t) for t in T])]), test_size=np.array(sizes))
    gaps = np.array([7.0, 9.0, 12.0, 16.0, 20.0, 25.0, 30.0])
    arr = {"meta": np.array(json.dumps({"sizes": [8, 16], "hash": "p"})), "gaps": gaps}
    for n in (8, 16):
        A = np.stack([np.concatenate([MONO + [3.0 * m, 0, 0] for m in range(n)])] * n_pairs)
        B = np.stack([np.stack([A[0] + [0, 0, 20.0 + g] for g in range(len(gaps))])] * n_pairs)
        arr.update({f"c{n}_A": A, f"c{n}_B": B, f"c{n}_R": np.zeros((n_pairs, len(gaps))),
                    f"c{n}_u": np.tile([0, 0, 1.0], (n_pairs, 1)), f"c{n}_src": np.zeros((n_pairs, 4)),
                    f"c{n}_E_A": np.zeros(n_pairs), f"c{n}_E_B": np.zeros(n_pairs),
                    f"c{n}_E_AB": np.zeros((n_pairs, len(gaps))),
                    **{f"c{n}_int_{t}": np.zeros((n_pairs, len(gaps))) for t in J17.TERMS}})
    pp = str(tmp_path / "pairs.npz")
    np.savez(pp, **arr)
    core = np.concatenate([MONO, MONO + [2.9, 0.2, 0.0], MONO + [0, 3.0, 0]])
    tp = [np.concatenate([core, MONO + [0, 0, 9.0]]), np.concatenate([core, MONO + [0, 0, 11.0]])]
    q = str(tmp_path / "probes_t.npz")
    np.savez(q, test_positions=np.concatenate(tp), test_offsets=np.array([0, 12, 24]), test_core_id=np.array([5, 5]),
             trimer_positions=np.stack([np.concatenate([MONO, MONO + [7.0, 0, 0], MONO + [0, 7.5, 0]])]))
    return c, q, pp


def test_test_sets(tmp_path):
    """the test set: every structure once, in the tier its size needs; the polarisability on 16, 16 and 8 of the
    sizes 6, 16 and 32; job 17's 16 + 16 pairs from 9 A, its 8 + 8 from 7 A; nothing of 64 molecules."""
    c, q, pp = _test_inputs(tmp_path)
    S = {t: J.label_items(t, c, q, pp) for t in J.TEST_SETS}
    keys = [k for t in S.values() for k, _, _ in t]
    assert len(keys) == len(set(keys))
    tests = {t: [(k, w) for k, _, w in S[t] if k.startswith("test/")] for t in S}
    assert [len(tests[t]) for t in J.TEST_SETS] == [18, 17, 9]                # 64 left out
    assert [sum("alpha1" in w for _, w in tests[t]) for t in J.TEST_SETS] == [16, 16, 8]
    pairs = {t: [k for k, _, _ in S[t] if k.startswith("pair/")] for t in S}
    assert len(pairs["test_medium"]) == 7 and len(pairs["test_large"]) == 6           # 8 + 8 from 7 A, 16 + 16 from 9
    assert {k for k, _, _ in S["test_small"] if k.startswith(("pairA/", "pairB/"))} == {"pairA/8/0", "pairB/8/0"}
    assert {k for k, _, _ in S["test_medium"] if k.startswith(("pairA/", "pairB/"))} == {"pairA/16/0", "pairB/16/0"}
    assert all(w == ("E", "mu") for t in S.values() for k, _, w in t if k.startswith(("pairA/", "pairB/")))
    small = {k: p for k, p, _ in S["test_small"]}
    assert {k for k in small if k.startswith(("tprobe/", "tcore/"))} == {"tprobe/0", "tprobe/1", "tcore/5"}
    assert sum(k.startswith("tpair/") for k in small) == 6 and len(small["tpair/1/2"]) == 6
    assert sum(k.startswith("trimer") for k in small) == 4


def test_one_sided_polarisability(tmp_path):
    """alpha1 (three SCFs, each from the field-free density) agrees with the central differences to O(field)."""
    pytest.importorskip("pyscf")
    a = SimpleNamespace(backend="cpu", xc="wb97m_v", basis="sto-3g", auxbasis="def2-universal-jkfit", direct=False,
                        grid=1, nlc_level=1, conv_tol=1e-10, max_memory=2000)
    one = J.label_one(MONO, ("E", "mu", "alpha1"), a)
    two = J.label_one(MONO, ("E", "alpha"), a)
    np.testing.assert_allclose(one["alpha"], two["alpha"], atol=2e-3 * np.abs(two["alpha"]).max())
    assert np.isfinite(one["dipole"]).all()
