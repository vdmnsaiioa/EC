"""HfO2's films (notes/hfo2-films.md): the cut; VASP's inputs by set and stage; run_hfo2_vasp.sh end to end with a
stand-in for VASP; the readers' limits; the held dipole's spring; and the scores of arms whose errors were put in."""
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(REPO, "scripts"), os.path.join(REPO, "baselines", "mace")]
import hfo2_film as HF                                                                 # noqa: E402
import hfo2_read as RD                                                                 # noqa: E402
import hfo2_score as S                                                                 # noqa: E402

FAKE = r'''
import os, sys
import numpy as np
inc = dict(l.split(" = ") for l in open("INCAR").read().splitlines())
P = open("POSCAR").read().splitlines()
n = [int(v) for v in P[6].split()]
N = sum(n)
assert P[5].split() == ["Hf", "O"] and open("POTCAR").read().index("Hf_sv") < open("POTCAR").read().index("PAW_PBE O ")
mesh = open("KPOINTS").read().split()[0] if os.path.exists("KPOINTS") else "-"
assert (mesh == "-") == ("KSPACING" in inc)
open(os.environ["FAKE_LOG"], "a").write(f"{inc['SYSTEM']} {mesh}\n")
bar = " " + "-" * 60
L = [" running   24 mpi-ranks, with    1 threads/rank, on    1 nodes",
     "      LOOP:  cpu time     10.0: real time     10.1",
     "  free  energy   TOTEN  =       %.8f eV" % (-11.0 * N), " aborting loop because EDIFF is reached",
     " dipolmoment           0.100000      0.200000      0.300000 electrons x Angstroem",
     " POSITION                                       TOTAL-FORCE (eV/Angst)", bar,
     *("  0.0 0.0 0.0  %.6f %.6f %.6f" % (i, 0, -i) for i in range(N)), bar]
if "LEPSILON" in inc:
    L += [" MACROSCOPIC STATIC DIELECTRIC TENSOR (including local field effects in DFT)", bar,
          " 2.0 0.0 0.0", " 0.0 2.2 0.0", " 0.0 0.0 1.5", bar,
          " BORN EFFECTIVE CHARGES (including local field effects) (in |e|, cummulative output)", bar]
    for i in range(N):
        z = 5.0 if i < n[0] else -2.5
        L += [f" ion   {i + 1}", f"    1  {z} 0.1 0.0", f"    2  0.0 {z} 0.0", f"    3  0.3 0.0 {z}"]
L += [" General timing and accounting informations for this job:", "  Elapsed time (sec):     3600.0"]
open("OUTCAR", "w").write("\n".join(L) + "\n")
'''


def test_the_cut():
    for n in HF.LAYERS:
        cell, x, hf, layer, area = HF.build(n)
        d = x[:, None] - x[None]
        d -= np.round(d @ np.linalg.inv(cell)) @ cell
        r = np.linalg.norm(d, axis=-1) + 9 * np.eye(len(x))
        assert len(x) == 12 * n and hf.sum() == 4 * n and hf[:4 * n].all()                      # whole formula units
        assert 1.9 < r.min() < 2.15 and np.allclose(area, 44.71, atol=0.02) and np.allclose(layer, 2.931, atol=0.002)
        near = (r < 2.6)[hf][:, ~hf].sum(1)
        assert near.min() >= 5 and near.max() == 7                                   # Hf has 7 O inside, less at a face
        z = np.sort(x[hf][:, 2])
        assert np.allclose(np.diff(z.reshape(n, 4).mean(1)), layer, atol=1e-6)
        assert cell[2, 2] - np.ptp(x[:, 2]) > 19 and abs(x[:, 2].mean() - cell[2, 2] / 2) < 0.3


def _pots(root):
    for folder, titel in HF.PAW.values():
        os.makedirs(os.path.join(root, folder))
        open(os.path.join(root, folder, "POTCAR"), "w").write(f"  TITEL  = {titel}\n End of Dataset\n")


@pytest.mark.skipif(not os.path.exists(os.path.join(REPO, HF.FILMS)), reason="no films here")
def test_the_runner_end_to_end(tmp_path):
    repo, b = tmp_path / "repo", tmp_path / "bin"
    shutil.copytree(os.path.join(REPO, "scripts"), repo / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(os.path.join(REPO, "sseft"), repo / "sseft", ignore=shutil.ignore_patterns("__pycache__"))
    os.makedirs(repo / HF.OUT)
    for f in (HF.FILMS, HF.BULK, HF.CHECK):
        shutil.copy(os.path.join(REPO, f), repo / f)
    shutil.copy(os.path.join(REPO, "run_hfo2_vasp.sh"), repo)
    _pots(str(tmp_path / "pots"))
    b.mkdir()
    (b / "fake.py").write_text(FAKE)
    (b / "mpiexec").write_text('#!/bin/bash\nshift 2\nexec "$@"\n')
    (b / "vasp").write_text(f'#!/bin/bash\nexec "{sys.executable}" "{b / "fake.py"}"\n')
    for f in ("mpiexec", "vasp"):
        os.chmod(b / f, 0o755)
    env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "HFO2_VASP": str(b / "vasp"), "HFO2_PY": sys.executable,
           "HFO2_POTCARS": str(tmp_path / "pots"), "HFO2_NO_MODULES": "1", "FAKE_LOG": str(tmp_path / "ran")}

    def run(task):
        r = subprocess.run(["bash", "run_hfo2_vasp.sh"], cwd=repo, env={**env, "HFO2_TASK": str(task)}, text=True,
                           capture_output=True)
        assert r.returncode == 0 and "FAILED" not in r.stdout, r.stdout + r.stderr
        return r.stdout
    for t in (0, 1, 12):
        run(t)
    assert (tmp_path / "ran").read_text().split("\n")[:-1] == [
        "hfo2_bulk_e -", "hfo2_bulk_r -", "hfo2_check_e -", "hfo2_film_e 5", "hfo2_film_r 3"]
    assert "skipped" in run(12)
    z = np.load(repo / HF.DFT / "film_10.npz")
    x = np.load(repo / HF.FILMS)["x4"][2]
    assert np.allclose(z["x"], x) and z["e_E"] == -11.0 * 48 and np.allclose(z["e_F"][7], [7, 0, -7])
    assert np.allclose(z["Z"][0, 3], [5.0, 0.1, 0.0]) and np.allclose(z["Z"][2, 20], [0.3, 0, -2.5])
    a, V = HF.answers(z), np.linalg.det(z["cell"])
    assert np.isclose(a["along"], V * 1.1 / (4 * np.pi)) and np.isclose(a["across"], V / 3 / (4 * np.pi))
    assert np.allclose(a["Z"][2, 3, 2], 5 / 1.5) and np.allclose(a["Z"].sum(1), 0, atol=1e-9)
    r = subprocess.run([sys.executable, "scripts/hfo2_film.py", "status"], cwd=repo, text=True, capture_output=True)
    assert "film: 1 of 12 parsed, 48 core-hours each" in r.stdout and "the check cell against" in r.stdout, r.stderr


def test_the_boxes_taken_off():
    L = [9 + g for g in RD.GAPS]
    y = [np.array([3 - 2 / v, 1 + 1 / v]) for v in L]
    assert np.allclose(RD.limits(9.0, L, y), [[3, 1], [3 - 2 / 9, 1 + 1 / 9]])


def test_the_held_dipole():
    pytest.importorskip("ase")
    from ase.calculators.lj import LennardJones
    cell, x, hf, _, _ = HF.build(2)
    at = RD.atoms_of(x, cell, hf)
    at.calc = RD.held(LennardJones(sigma=1.8, epsilon=0.1, rc=4.0), hf, 1.6)
    F, e = at.get_forces(), []
    for s in (1e-4, -1e-4):
        at.positions[3, 2] = x[3, 2] + s
        e.append(at.get_potential_energy())
    assert F[3, 2] == pytest.approx(-(e[0] - e[1]) / 2e-4, abs=1e-4)
    assert at.calc.target == 1.6


@pytest.mark.skipif(not (os.path.exists(os.path.join(REPO, HF.FILMS)) and os.path.exists(os.path.join(REPO, HF.CELLS))),
                    reason="no films here")
def test_the_scores_give_back_what_was_put_in(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(REPO)
    for k in ("PRED", "DFT", "OUT"):
        monkeypatch.setattr(HF, k, str(tmp_path / k))
        os.makedirs(tmp_path / k)
    rng, films, eps_e = np.random.default_rng(0), range(12), S.EPS_INF / 1.5
    ours, uiu = {}, {"eps_inf": S.EPS_INF, "bulk_E": -4 * 33.0, "bulk_alpha": 0.5 * 130 / (4 * np.pi), "bulk_V": 130.0}
    for n, K in S.KINDS:
        rows = {q: [] for q in ("eps", "Z", "alpha", "ZL", "F", "E")}
        for k in K:
            u = HF.unit("film", k)
            m = len(u["x"])
            q = np.where(u["hf"], 5.0, -2.5)
            Z = q[None, :, None] * np.eye(3)[:, None] + 0.3 * rng.normal(size=(3, m, 3))
            Z -= Z.mean(1, keepdims=True)
            z = {**u, "eps": np.diag([1.9 + 0.1 * n, 2.0 + 0.1 * n, 1.3 + 0.05 * n]), "Z": Z,
                 "e_F": rng.normal(size=(m, 3)), "e_E": -33.0 * m / 3 + 5.0}
            np.savez(tmp_path / "DFT" / f"film_{k}.npz", **z)
            a = HF.answers(z)
            rows["eps"].append(z["eps"])
            rows["Z"].append(Z)
            rows["alpha"].append(0.9 * a["along"] / eps_e)
            rows["ZL"].append(-np.concatenate([a["Z"], 1.1 * a["Z"][2:] * S.EPS_INF]) / np.sqrt(eps_e))
            rows["F"].append(z["e_F"] + 0.05 * a["Z"][2])
            rows["E"].append(z["e_E"] + 0.1)
        ours.update({f"eps{n}": np.array(rows["eps"]), f"Z{n}": np.array(rows["Z"])})
        uiu.update({f"alpha{n}": rows["alpha"], f"Z{n}": rows["ZL"], f"F{n}": rows["F"], f"E{n}": rows["E"]})
    np.savez(tmp_path / "DFT" / "bulk_0.npz", e_E=-4 * 33.0)
    np.savez(tmp_path / "PRED" / "ours.npz", **ours)
    np.savez(tmp_path / "PRED" / "uiu.npz", **uiu)
    T, bulk = S.truth()
    r = S.score(T, bulk, S.arms_there())
    assert list(T) == list(films) and set(r) == {"ours", "by hand", "uiu"}
    assert all(abs(r["ours"][c]) < 1e-9 for c in ("alpha along", "alpha across", "alpha apart", "field along",
                                                  "field across")) and "forces" not in r["ours"]
    ratio = np.mean([T[k]["along"] / T[k]["across"] for k in T])
    assert r["uiu"]["alpha along"] == pytest.approx(-10) and r["uiu"]["field along"] < 1e-9 > r["uiu"]["field across"]
    assert r["uiu"]["alpha across"] == pytest.approx(100 * (0.9 * ratio - 1))
    assert r["uiu"]["alpha across, told"] == pytest.approx(100 * (0.9 * ratio / S.EPS_INF - 1))
    assert r["uiu"]["field across, told"] == pytest.approx(0.1) and r["uiu"]["missing field"] == pytest.approx(0.05)
    A = S.area(0)
    assert r["uiu"]["surface"] == pytest.approx(HF.MJ_M2 * 0.1 / (2 * A)) == pytest.approx(r["uiu"]["surface, mean"])
    assert S.surface(0, T[0]["E"], bulk) == pytest.approx(HF.MJ_M2 * 5 / (2 * A))
    assert r["ours"]["outer Hf"] == pytest.approx(S.outer(T, {k: T[k]["Z"] for k in T})) == pytest.approx(1, abs=0.1)
    assert S.outer([0], {0: T[0]["Z"]}) is None                                    # two layers have no inner Hf
    u = HF.unit("film", 8)
    z, Z = np.sort(u["x"][u["hf"], 2]), np.zeros((3, 48, 3))
    Z[2, :, 2] = np.where((u["x"][:, 2] <= z[3]) | (u["x"][:, 2] >= z[-4]), 3.0, 2.0)
    assert S.outer([8], {8: Z}) == 1.5
    h = S.by_hand()
    assert h[0]["along"] / h[0]["across"] == pytest.approx(S.EPS_INF)
    assert h[11]["along"] == pytest.approx(2 * h[0]["along"], rel=1e-6)
    # where: a line through DFT's own polarisabilities, the kinds of atoms, and 0.3 of a film's own field missed
    b = np.trace(np.diag([5.0, 5.0, 5.0])) / 3
    np.savez(tmp_path / "DFT" / "bulk_0.npz", e_E=-4 * 33.0, eps=np.eye(3) * b)
    A3, layer = S.arms_there(), float(np.load(HF.FILMS)["layer"])
    for k in T:
        T[k]["M"] = 0.1 * (k - 5)
        own = -4 * np.pi * S.K_E * T[k]["M"] * b / (S.area(k) * HF.LAYERS[k // HF.FRAMES] * layer)
        A3["uiu"][k]["F"] = T[k]["F"] - 0.3 * own * T[k]["Z"][2]
    w = S.where(T, A3)[1]
    assert w["own field missed"]["uiu"] == pytest.approx(0.3) and w["grows"]["ours"] == w["grows"]["DFT"]
    a = [np.mean([T[k]["along"] for k in K]) for _, K in S.KINDS]
    assert w["grows"]["DFT"][0][0] == pytest.approx((a[2] - a[0]) / 2)
    assert w["kinds"]["ours"] == pytest.approx(w["kinds"]["DFT"]) and 4 < w["kinds"]["DFT"]["outer Hf"] * 1.4 < 6
    k = S.kinds(8)
    assert sorted(np.concatenate(list(k.values()))) == list(range(48)) and [len(v) for v in k.values()] == [8, 24, 8, 8]
    S.run_score(None)
    S.run_predicted(None)
    out = capsys.readouterr().out
    assert "12 of 12" in out and "4 layers, 4 films" in out and os.path.exists(tmp_path / "OUT" / "score.json")
