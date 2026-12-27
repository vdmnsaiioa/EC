"""Phase B, B3 (scripts/phaseb_interface.py, run_b3_vasp.sh; 20 Dec): the slab helpers (centring, the checks, the
interfacial layer, the free O-H), the effect sizes on Phase A's rigid test slabs, the INCARs (A3's slab chain at +-0.1
V/A, LCALCEPS), and run_b3_vasp.sh end to end with a fake VASP: the dry slab's normal chain in three passes (fp and fm
from f0's wavefunctions), parsed; the guard refusing a B3 unit before the registration, nothing run."""
import argparse
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
import phaseb_interface as B3                                       # noqa: E402
from test_e4_a3 import FAKE_VASP, _git, _pot                        # noqa: E402
from test_flexible import flexed                                    # noqa: E402

DRAFT = "# Phase B, B3 — DRAFT\n\n*Not registered.*\n\n## 1. What\n\nRegistered 1 Jan 2020 (below the first lines).\n"


def slab(seed=0, n=64):
    """a synthetic slab bead: n flexible waters in the 12.42 A square, about 12 A thick, unwrapped and off-centre."""
    L = B3.box_sides()
    W = flexed(n, seed=seed, box=L[0], cell=True).reshape(-1, 3, 3)
    W[..., :2] += np.array([L[0], -2 * L[0]])                          # unwrapped in the plane
    return W + np.array([0.0, 0.0, 2.0]), L


def test_centring_and_checks():
    W, L = slab()
    C = B3.centred_slab(W, L)
    assert np.all((C[:, 0, :2] >= 0) & (C[:, 0, :2] < L[:2]))          # O in the box in the plane
    assert abs(C[:, 0, 2].mean() - L[2] / 2) < 1e-12
    assert np.allclose(C - C[:, :1], W - W[:, :1])                      # molecules whole, unchanged
    S = B3.FD.surfaces()
    ok, why = B3.slab_ok(C, L, S)
    assert ok, why
    far = C.copy()
    far[int(np.argmax(C[:, 0, 2]))] += np.array([0.0, 0.0, 6.0])        # the top molecule leaves into the vacuum
    assert not B3.slab_ok(far, L, S)[0]
    hi = C + np.array([0.0, 0.0, 7.0])
    assert B3.slab_ok(hi, L, S) == (False, "the slab comes within the margin of a face")


def test_layer_and_free_oh():
    W, L = slab(seed=2)
    C = B3.centred_slab(W, L)
    m = B3.interface_mask(C.reshape(-1, 3))
    assert 0 < m.sum() < len(C)
    lone = C.copy()                                                     # an outermost molecule, its O-H straight up
    top = int(np.argmax(C[:, 0, 2]))
    lone[top] = C[top, 0] + np.array([[0, 0, 0], [0.0, 0.0, 0.96], [0.93, 0.0, -0.24]])
    lone[top] += np.array([0.0, 0.0, 3.0])
    fo = B3.free_oh(lone.reshape(-1, 3), np.diag(L))
    assert (top, 1) in fo


def test_effect_sizes_on_phase_a_slabs(tmp_path, monkeypatch):
    t4 = os.path.join(REPO, "results", "e4_a3", "a3_t4.npz")
    if not os.path.exists(t4):
        pytest.skip("A3's t4 labels are not here")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(B3, "OUT", str(tmp_path / "b3"))
    B3.run_effect_sizes(argparse.Namespace(t4=t4, eps_inf=1.7532, bulk_t5_rms=1.12e-2, bulk_t5_field=0.03))
    import json
    r = json.load(open(tmp_path / "b3" / "effect_sizes.json"))
    assert r["field_forces"]["signal_over_noise"] > 1e3
    assert all(x["O_dFz_over_E"] > 0 > x["H_dFz_over_E"] for x in r["rows"])  # EFIELD > 0: O up, H down
    assert r["free_oh"]["n"] > 30 and r["free_oh"]["difference_in_se"] > 3
    assert 0.40 < r["dmu_z"]["mean_eA"] < 0.55 and r["dmu_z"]["unscreened_eA"] > 1.5 * r["dmu_z"]["mean_eA"]


def test_stages_and_incars():
    st = B3.stages("normal", 3)
    assert [(s, e, seed) for s, e, seed, _ in st] == [("gga", "gam", None), ("f0", "gam", "gga"), ("fp", "gam", "f0"),
                                                     ("fm", "gam", "f0")]
    tags = {s: dict(ln.split(" = ", 1) for ln in inc.splitlines() if " = " in ln) for s, _, _, inc in st}
    assert all(t["LDIPOL"] == ".TRUE." and t["IDIPOL"] == "3" for t in tags.values())
    assert (tags["fp"]["EFIELD"], tags["fm"]["EFIELD"], tags["f0"]["EFIELD"]) == ("0.1000", "-0.1000", "0.0000")
    assert "LHFCALC" not in tags["gga"] and tags["fp"]["ALGO"] == "All" and tags["fp"]["AEXX"] == "0.25"
    (s, e, seed, inc), = B3.stages("inplane", 0)
    t = dict(ln.split(" = ", 1) for ln in inc.splitlines() if " = " in ln)
    assert (s, e, seed) == ("eps", "std", None) and t["LCALCEPS"] == ".TRUE." and "LDIPOL" not in t


def test_film_starts():
    """the films' boxes and start structures: their molecules, in as many layers, none on another."""
    assert np.allclose(B3.box_sides(1), [12.42, 12.42, 18.1], atol=0.01) and B3.box_sides()[2] == B3.box_sides()[0] + 15
    assert [B3.tag_of("normal"), B3.tag_of("normal", True, 2)] == ["normal", "dry_film2_normal"]
    for film, (n, h) in B3.FILMS.items():
        Ls = B3.box_sides(film)
        W = B3.film_start(film, Ls, 200)
        assert W.shape == (n, 3, 3) and np.allclose(np.linalg.norm(W[:, 1:] - W[:, :1], axis=-1), 0.9572)
        z = np.unique(np.round(W[:, 0, 2], 6))
        assert len(z) == film and np.abs(z - Ls[2] / 2).max() < h / 2 - 2.5
        d = W[:, None, 0] - W[None, :, 0]
        d[..., :2] -= np.round(d[..., :2] / Ls[:2]) * Ls[:2]
        assert (np.linalg.norm(d, axis=-1) + 9 * np.eye(n)).min() > 2.4
    t = {s: inc for s, _, _, inc in B3.stages("normal", 0, film=2)}
    assert "b3_film2_normal_0_f0" in t["f0"]


def test_a_film_between_its_walls(tmp_path, monkeypatch):
    """a short run of the one-layer film: a flat layer that stays between the walls, cut into units."""
    pytest.importorskip("openmm")
    monkeypatch.setattr(B3.FD, "DATA", str(tmp_path))
    monkeypatch.setattr(B3, "FRAME_PS", 0.1)
    for seed in B3.SEEDS:
        B3.run_sample(argparse.Namespace(seed=seed, film=1, ps=0.3, equil_ps=0.1, classical_ps=0.5, beads=4, dt=0.5,
                                         temperature=300.0, friction=1.0, contract=1, platform="CPU", threads=1))
        B = np.load(B3.sampled_file(seed, 1))["beads"]
        assert B.shape == (3, 4, 16, 3, 3)
        assert np.abs(B[:, :, :, 0, 2] - B3.box_sides(1)[2] / 2).max() < 1.5
    B3.run_cut(argparse.Namespace(film=1))
    d = np.load(B3.slabs_file(1))
    assert d["positions"].shape == (4, 48, 3) and d["inplane"].tolist() == [True, False, True, False]
    assert str(d["source"][2]).startswith("film1_s201 frame 0") and np.isclose(d["cell"][2, 2], 18.1)
    assert B3.unit_structure(3, film=1)["positions"].shape == (48, 3)


def _work(tmp_path):
    w = tmp_path / "work"
    (w / "notes").mkdir(parents=True)
    (w / "notes" / "phaseb-b3-registration.md").write_text(DRAFT)
    os.symlink(os.path.join(REPO, "scripts"), w / "scripts")
    os.symlink(os.path.join(REPO, "results", "flex"), tmp_path / "flex_fit")
    (w / "results").mkdir()
    os.symlink(tmp_path / "flex_fit", w / "results" / "flex")
    shutil.copy(os.path.join(REPO, "run_b3_vasp.sh"), w / "run_b3_vasp.sh")
    _git(w, "init", "-q")
    _git(w, "add", "notes")
    _git(w, "commit", "-q", "-m", "draft")
    L = 12.42
    cells = np.stack([flexed(64, seed=s, box=L, cell=True) for s in (1, 2)])
    (w / "data" / "e4" / "flex").mkdir(parents=True)
    np.savez(w / "data" / "e4" / "flex" / "cells.npz", positions=cells, cell=np.eye(3) * L,
             source=np.array(["s0", "s1"]), valid=np.array([False, True]))
    b = tmp_path / "bin"
    b.mkdir()
    (b / "fake_vasp.py").write_text(FAKE_VASP)
    (b / "mpiexec").write_text('#!/bin/bash\nshift 2\nexec "$@"\n')
    for exe in ("vasp_gam", "vasp_std"):
        (b / exe).write_text(f'#!/bin/bash\nexec "{sys.executable}" "{b / "fake_vasp.py"}"\n')
    for f in ("mpiexec", "vasp_gam", "vasp_std"):
        os.chmod(b / f, 0o755)
    env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "SLURM_SUBMIT_DIR": str(w), "SLURM_NTASKS": "2",
           "B3_PY": sys.executable, "B3_NO_MODULES": "1", "B3_POTCARS": _pot(tmp_path),
           "FAKE_LOG": str(tmp_path / "ran"), "OMP_NUM_THREADS": "1"}
    for k in ("SLURM_ARRAY_TASK_ID", "B3_DRY", "B3_ONLY", "B3_STOP_AFTER", "B3_SET", "B3_FILM"):
        env.pop(k, None)
    return w, env


def test_vasp_body_end_to_end(tmp_path):
    w, env = _work(tmp_path)

    def run(**kw):
        return subprocess.run(["bash", "run_b3_vasp.sh"], cwd=w, env={**env, **kw}, capture_output=True, text=True,
                              timeout=300)
    r = run(B3_UNIT="0", B3_DRY="1")                                    # pass 1: gga and f0
    assert r.returncode == 0, r.stdout + r.stderr
    d = w / "results" / "phaseb_b3" / "vasp" / "dry_normal" / "unit_0"
    assert (d / "OUTCAR.gga").exists() and (d / "WAVECAR.f0").exists() and not (d / "OUTCAR.fp").exists()
    assert "not parsed" in r.stdout
    assert (tmp_path / "ran").read_text().split("\n")[:2] == ["b3_normal_0_gga -", "b3_normal_0_f0 b3_normal_0_gga"]
    r = run(B3_UNIT="0", B3_DRY="1", B3_ONLY="fp")
    assert r.returncode == 0 and "not parsed" in r.stdout, r.stdout + r.stderr
    r = run(B3_UNIT="0", B3_DRY="1", B3_ONLY="fm")
    assert r.returncode == 0, r.stdout + r.stderr
    ran = (tmp_path / "ran").read_text().split("\n")
    assert ran[2:4] == ["b3_normal_0_fp b3_normal_0_f0", "b3_normal_0_fm b3_normal_0_f0"]
    a = np.load(w / "results" / "phaseb_b3" / "dry_normal" / "unit_0.npz")
    assert abs((float(a["fp_dipole_eA"][2]) - float(a["fm_dipole_eA"][2])) / 2 - 0.375) < 1e-9
    assert a["positions"].shape == (192, 3) and np.isclose(a["cell"][2, 2], 12.42 + B3.GAP)
    assert not list(d.glob("WAVECAR*"))
    r = run(B3_UNIT="0", B3_DRY="1")
    assert r.returncode == 0 and "done before, skipped" in r.stdout
    before = (tmp_path / "ran").read_text()
    for s in ("normal", "inplane"):                                     # the guard: a B3 unit, nothing runs
        r = run(B3_UNIT="0", B3_SET=s)
        assert r.returncode == 1 and "wait for" in r.stdout + r.stderr, r.stdout + r.stderr
        assert not (w / "results" / "phaseb_b3" / "vasp" / s).exists()
    assert (tmp_path / "ran").read_text() == before
    r = run(B3_UNIT="1", B3_DRY="1")                                    # a validation cell is never a dry slab
    assert r.returncode == 1 and "validation cell" in r.stdout + r.stderr


def test_a_film_end_to_end(tmp_path):
    """B3_FILM: the dry film from the training cell's lowest molecules, its chain and its files, and the guard."""
    w, env = _work(tmp_path)

    def run(**kw):
        return subprocess.run(["bash", "run_b3_vasp.sh"], cwd=w, env={**env, "B3_UNIT": "0", "B3_FILM": "1", **kw},
                              capture_output=True, text=True, timeout=300)
    for kw in ({}, {"B3_ONLY": "fp"}, {"B3_ONLY": "fm"}):
        r = run(B3_DRY="1", **kw)
        assert r.returncode == 0, r.stdout + r.stderr
    ran = (tmp_path / "ran").read_text().split("\n")
    assert ran[0] == "b3_film1_normal_0_gga -" and ran[3] == "b3_film1_normal_0_fm b3_film1_normal_0_f0"
    a = np.load(w / "results" / "phaseb_b3" / "dry_film1_normal" / "unit_0.npz")
    assert a["positions"].shape == a["f0_forces_eV_A"].shape == (48, 3) and np.isclose(a["cell"][2, 2], 18.1)
    z = a["positions"].reshape(-1, 3, 3)[:, 0, 2]
    assert np.isclose(z.mean(), 9.05, atol=1e-6) and np.ptp(z) < 6
    r = run()
    assert r.returncode == 1 and "wait for" in r.stdout + r.stderr
    assert not (w / "results" / "phaseb_b3" / "vasp" / "film1_normal").exists()
