"""Phase A, A3: the training driver's data (scripts/e4_a3_train.py): D3 added to A1's labels, the splits, the MACE
files' units and format, the arms' rungs with D3's C8 band, the registration guard.  NumPy only (no training)."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, REPO)

import e4_a3_train as A                                   # noqa: E402

CELLS = os.path.join(REPO, "results", "e4_a1", "a1_cells_n64.npz")


def fake_clusters(path, n=12, seed=0):
    rng = np.random.default_rng(seed)
    sizes = [1 + k % 3 for k in range(n)]
    P = [rng.normal(0, 2.0, (3 * m, 3)) for m in sizes]
    off = np.cumsum([0] + [len(p) for p in P])
    cat = np.concatenate(P)
    arr = dict(train_positions=cat, train_offsets=off, train_forces=rng.normal(0, 1e-3, cat.shape),
               train_energy=rng.normal(0, 1e-3, n), train_dipole=rng.normal(0, 0.3, (n, 3)),
               train_valid=np.array([k % 10 == 9 for k in range(n)]), calibration_index=np.array([2, 4]),
               train_d3zero_energy=rng.normal(0, 1e-4, n), train_d3zero_forces=rng.normal(0, 1e-5, cat.shape),
               site_q=np.array([0.0, 0.5532, 0.5532, -1.1064]), site_gamma=np.array(0.40722),
               meta=np.array(json.dumps({"hash": "h"})))
    np.savez(path, **arr)
    return arr


def test_d3_is_added_and_the_splits_kept(tmp_path):
    arr = fake_clusters(str(tmp_path / "c.npz"))
    C = A.cluster_arrays(str(tmp_path / "c.npz"))
    np.testing.assert_allclose(C["energy"], arr["train_energy"] + arr["train_d3zero_energy"], rtol=0, atol=0)
    off = arr["train_offsets"]
    np.testing.assert_allclose(C["forces"][3], (arr["train_forces"] + arr["train_d3zero_forces"])[off[3]:off[4]])
    assert C["hash"] == "h_d3zero" and C["valid"].sum() == 1
    X = A.cell_arrays(CELLS)
    d = np.load(CELLS)
    np.testing.assert_allclose(X["energy"], d["energy"] + d["d3zero_energy"])
    c = A.counts(C, X)
    assert (c["cells_train"], c["cells_valid"], c["clusters_train"], c["clusters_valid"]) == (180, 30, 11, 1)
    with pytest.raises(SystemExit, match="no train_d3bj_energy"):
        A.cluster_arrays(str(tmp_path / "c.npz"), "d3bj")


def test_mace_files(tmp_path):
    fake_clusters(str(tmp_path / "c.npz"))
    C, X = A.cluster_arrays(str(tmp_path / "c.npz")), A.cell_arrays(CELLS)
    tr, va = A.mace_frames(C, X, "train"), A.mace_frames(C, X, "valid")
    assert (len(tr), len(va)) == (11 + 180, 1 + 30)
    f = np.flatnonzero(X["split"] == "train")[0]
    cell_frame = [t for t in tr if t[5]["kind"] == "cell"][0]
    assert cell_frame[1] == pytest.approx(X["energy"][f] * 27.211386245988, rel=1e-14)
    np.testing.assert_allclose(cell_frame[2], X["forces"][f] * 27.211386245988 / 0.529177210903, rtol=1e-14)
    path = A.write_xyz(str(tmp_path / "t.extxyz"), [tr[0], cell_frame])
    lines = open(path).read().splitlines()
    assert lines[0] == str(len(tr[0][0])) and 'pbc="F F F"' in lines[1] and "REF_energy=" in lines[1]
    head2 = lines[2 + len(tr[0][0]) + 1]
    assert 'pbc="T T T"' in head2 and 'Lattice="12.4' in head2 and "kind=cell" in head2
    ase = pytest.importorskip("ase.io")
    frames = ase.read(path, ":")
    assert frames[1].pbc.all() and not frames[0].pbc.any()
    assert frames[1].info["REF_energy"] == pytest.approx(cell_frame[1], rel=1e-12)


def test_config_and_rungs():
    cfg, j18, a3 = A.load_config(os.path.join(REPO, A.CONFIG))
    assert set(a3["arms"]) == {"ours", "ours_calibrated", "dagger", "learned_q"}
    assert a3["d3"] == "d3zero" and a3["lbfgs_stop"] == {"window": 10, "rel": 1.0e-3}
    assert cfg["training"]["adam"]["steps"] == 3000 and cfg["training"]["loss"]["forces"] == "rigid"
    import e4_water as E4
    from sseft.units import ang_to_bohr
    for arm, spec in a3["arms"].items():
        _, o = E4.rungs_for(spec["rung"], cfg, ang_to_bohr(np.eye(3) * 12.42))
        d = A.with_d3(o)
        assert d.dispersion8 == d.pin_alpha2 == (o.dispersion and o.pin_alpha)
    assert a3["arms"]["ours_calibrated"]["calibration"]["alpha_ref_angstrom3"] == 1.4298


def test_train_is_refused_before_the_registration():
    r = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "e4_a3_train.py"), "guard"], capture_output=True,
                       text=True)
    import e4_a3 as A3
    assert r.returncode == (0 if A3.registration(REPO)["registered"] else 3)
