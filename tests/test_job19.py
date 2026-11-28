"""E4 job 19, stage 0 (v0.0.48; notes/e4-job19-plan.md): the dry run's structures, their order, and (with PySCF) the
density-fitting estimate and one small calculation (scripts/e4_job19.py)."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import e4_job19 as J                                      # noqa: E402

MONO = np.array([[0.0, 0.0, 0.0], [0.7572, 0.0, 0.5865], [-0.7572, 0.0, 0.5865]])


def _cluster(n, rng, spacing=3.2):
    """n rigid waters on a line, spacing A apart, randomly rotated."""
    out = []
    for k in range(n):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        out.append(MONO @ q.T + np.array([spacing * k, 0.0, 0.0]))
    return np.concatenate(out)


def _ragged(clusters):
    off = np.cumsum([0] + [len(c) for c in clusters])
    return np.concatenate(clusters), off


def _files(tmp_path):
    rng = np.random.default_rng(19)
    train = [_cluster(n, rng) for n in (2, 1, 6, 3, 6)]
    six = train[2].copy()
    six[9:12] = six[3:6] + np.array([0.0, 2.8, 0.0])  # molecules 1 and 3 the closest, 2.8 A
    train[2] = six
    test = [_cluster(n, rng) for n in (6, 16, 16, 32)]
    P, off = _ragged(train)
    T, toff = _ragged(test)
    cl = tmp_path / "clusters.npz"
    np.savez(cl, train_positions=P, train_offsets=off, test_positions=T, test_offsets=toff,
             test_size=np.array([6, 16, 16, 32]))
    A = _cluster(16, rng)[None]
    B = np.stack([_cluster(16, rng) + np.array([0.0, g, 0.0]) for g in (40.0, 50.0)])[None]
    pr = tmp_path / "pairs.npz"
    np.savez(pr, gaps=np.array([7.0, 12.0]), c16_A=A, c16_B=B)
    return str(cl), str(pr), train, test, A, B


def test_structures(tmp_path):
    cl, pr, train, test, A, B = _files(tmp_path)
    S = J.structures(cl, pr, sizes=(16, 32, 64))
    assert set(S) == {"monomer", "dimer_far", "cluster6", "polar6", "nlc_check", "test16", "test32", "pair16"}
    np.testing.assert_array_equal(S["monomer"], train[1])
    np.testing.assert_allclose(S["dimer_far"][3:] - S["dimer_far"][:3], np.tile([10.0, 0.0, 0.0], (3, 1)))
    np.testing.assert_array_equal(S["cluster6"], train[2])
    np.testing.assert_array_equal(S["nlc_check"], np.concatenate([train[2][3:6], train[2][9:12]]))
    np.testing.assert_array_equal(S["test16"], test[1])            # the first of its size
    np.testing.assert_array_equal(S["test32"], test[3])
    np.testing.assert_array_equal(S["pair16"], np.concatenate([A[0], B[0, 1]]))   # the 12 A gap
    assert "test64" not in S                                        # none in the file: skipped, not an error
    assert "pair16" not in J.structures(cl, pr, sizes=(16,), pair_gap=9.0)
    assert "pair16" not in J.structures(cl, str(tmp_path / "absent.npz"), sizes=(16,))


def test_order(tmp_path):
    """the smallest first and the largest last: a calculation the scheduler kills takes nothing smaller with it."""
    cl, pr, *_ = _files(tmp_path)
    S = J.structures(cl, pr, sizes=(16, 32))
    names = sorted(S, key=lambda n: len(S[n]))
    assert names[0] == "monomer" and names[-1] in ("test32", "pair16")
    assert [len(S[n]) for n in names] == sorted(len(S[n]) for n in names)


def test_df_estimate():
    pytest.importorskip("pyscf")
    a = SimpleNamespace(basis="def2-tzvppd", auxbasis="def2-universal-jkfit", xc="wb97m_v", direct=False,
                        max_memory=1000)
    mol = J.molecule(MONO, a.basis, a.max_memory)
    assert mol.nao == 74
    e1 = J.df_estimate_gb(mol, a)
    assert e1 == pytest.approx(2 * 113 * 74 * 75 / 2 * 8 / 1e9)    # two tensors: range separated
    assert J.df_estimate_gb(mol, SimpleNamespace(**{**vars(a), "xc": "b3lyp"})) == pytest.approx(e1 / 2)
    assert J.df_estimate_gb(mol, SimpleNamespace(**{**vars(a), "direct": True})) == 0.0


def test_monomer_small(tmp_path):
    """the monomer's calculation in a small basis (about 20 s): VV10 on, the gradient's net force zero, alpha
    positive."""
    pytest.importorskip("pyscf")
    a = SimpleNamespace(backend="cpu", basis="def2-svp", auxbasis="def2-universal-jkfit", xc="wb97m_v", direct=False,
                        grid=2, nlc_level=0, conv_tol=1e-9, max_memory=2000)
    rec = J.run_one("monomer", MONO, a)
    assert rec["vv10"] is True and rec["nlc_grid_points"] > 0 and rec["nlc_level"] == 0
    assert rec["gradient_net_force"] < 1e-4
    assert 0.5 < rec["alpha_iso_A3"] < 1.2 and 1.8 < rec["dipole_debye"] < 2.2
