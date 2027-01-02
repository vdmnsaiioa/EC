"""The blind test on HfO2 (notes/hfo2-films.md section 14): the faces are whole, balanced and lack more neighbours than
(111); the k meshes are (111)'s density; the runner with the new sets; the training files; the scorer gives back what
was put in, and the rule says what it should."""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(REPO, "scripts"), HERE]
import hfo2_blind as BL                                                                # noqa: E402
import hfo2_film as HF                                                                 # noqa: E402
import hfo2_train as TR                                                                # noqa: E402

FACES = pytest.mark.skipif(not os.path.exists(os.path.join(REPO, HF.NEW)), reason="no faces here")


@pytest.fixture(autouse=True)
def here(monkeypatch):
    monkeypatch.chdir(REPO)


def test_the_faces():
    for phase, hkl, rep in HF.FACES:
        A, _, hf0 = HF.crystal(phase)
        cell, x, hf, h, area = HF.cut(phase, hkl, rep)
        V = abs(np.linalg.det(A)) / hf0.sum()
        assert hf.sum() * 2 == (~hf).sum() and hf[:hf.sum()].all()
        assert area * h * rep == pytest.approx(V * hf.sum()) and cell[2, 2] == pytest.approx(rep * h + 20)
        N = HF.neighbours(cell, x, hf)
        assert N[hf].min() <= 5 and N[hf].max() == 7 and N[hf].sum() == N[~hf].sum()          # (111): 6 at the least
        assert abs(np.where(hf, *HF.NOMINAL) @ x[:, 2]) < 1e-6
        d = x[:, None] - x[None]
        d -= np.round(d @ np.linalg.inv(cell)) @ cell
        assert np.linalg.norm(d, axis=-1)[np.triu_indices(len(x), 1)].min() > 1.95
    cell, x, hf, h, area = HF.cut("Pca2_1", (1, 1, 1), 3)                                # the old films' own cut
    c, y, w, layer, a0 = HF.build(3)
    assert (h, area) == (pytest.approx(layer), pytest.approx(a0)) and len(x) == len(y)
    assert sorted(HF.neighbours(cell, x, hf)) == sorted(HF.neighbours(c, y, w))


def test_the_meshes():
    u = {"cell": HF.build(2)[0]}
    assert [HF.mesh(u, s) for s in "erf"] == [[5, 5], [3, 3], [3, 3]]                      # as the first twelve films
    for phase, hkl, rep in HF.FACES:
        c = HF.cut(phase, hkl, rep)[0]
        k = np.linalg.norm(2 * np.pi * np.linalg.inv(c).T[:2], axis=1)
        for s in "er":
            m = HF.mesh({"cell": c}, s)
            assert np.all(k / m <= HF.SPACING[s] + 1e-9) and np.all(k / (np.array(m) - 1) > HF.SPACING[s])


@FACES
def test_the_sampled_films():
    ref = [HF.neighbours(*(HF.unit("film", k)[q] for q in ("cell", "x", "hf"))) for k in range(4, 12)]
    low = np.mean([(n[HF.unit("film", k)["hf"]] <= 5).mean() for n, k in zip(ref, range(4, 12))])
    seen = []
    for k in range(HF.SETS["new"]):
        u = HF.unit("new", k)
        N, z = HF.neighbours(u["cell"], u["x"], u["hf"]), u["x"][:, 2]
        assert N[u["hf"]].min() >= 3 and N[~u["hf"]].min() >= 1                              # nothing has come off
        assert u["cell"][2, 2] - np.ptp(z) > 17 and np.ptp(z) == pytest.approx(HF.thick("new", k), abs=1.5)
        seen.append((N[u["hf"]] <= 5).mean())
    assert np.mean(seen) > 0.12 > low
    assert len(HF.unit("thin", 39)["x"]) == 24 and HF.thick("thin", 0) == HF.thick("film", 0)


@FACES
def test_the_runner_with_the_new_sets(tmp_path):
    from test_hfo2_film import FAKE, _pots
    repo, b = tmp_path / "repo", tmp_path / "bin"
    for d in ("scripts", "sseft"):
        shutil.copytree(os.path.join(REPO, d), repo / d, ignore=shutil.ignore_patterns("__pycache__"))
    os.makedirs(repo / HF.OUT)
    for f in (HF.FILMS, HF.BULK, HF.CHECK, HF.MONO, HF.NEW):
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
    for t in (14, 22, 24, 24):
        r = subprocess.run(["bash", "run_hfo2_vasp.sh"], cwd=repo, env={**env, "HFO2_TASK": str(t)}, text=True,
                           capture_output=True)
        assert r.returncode == 0 and "FAILED" not in r.stdout, r.stdout + r.stderr
    assert r.stdout.count("skipped") == 20                                                   # the second time over
    ran = (tmp_path / "ran").read_text().split("\n")[:-1]
    e, m = (HF.mesh(HF.unit("new", 0), s)[0] for s in "er")
    assert ran == [f"hfo2_new_e {e}", f"hfo2_new_r {m}", "hfo2_bulk_e -", "hfo2_bulk_r -", *["hfo2_thin_f 3"] * 20]
    z, u = np.load(repo / HF.DFT / "thin_20.npz"), HF.unit("thin", 20)
    assert np.allclose(z["x"], u["x"]) and z["f_E"] == -11.0 * 24 and "eps" not in z.files
    assert "LDIPOL" not in (repo / HF.RUNS / "thin_20" / "INCAR.f").read_text()
    assert "LDIPOL" in (repo / HF.RUNS / "new_0" / "INCAR.e").read_text()
    assert np.load(repo / HF.DFT / "bulk_1.npz")["cell"][2, 0] < -0.5                         # the monoclinic one


def test_the_training_files(tmp_path, monkeypatch):
    read = pytest.importorskip("ase.io").read
    rng, pub = np.random.default_rng(0), tmp_path / "public" / "data-sets"
    os.makedirs(pub)
    with open(pub / "train_HfO2.xyz", "w") as fh:
        for i in range(40):
            fh.write('6\nLattice="5 0 0 0 5 0 0 0 5" Properties=species:S:1:pos:R:3:forces:R:3:new_forces:R:3:Z:I:1 '
                     f'energy=0 Force_consistent_energy={-60 - i} pbc="T T T"\n')
            fh.writelines(f"{s} " + " ".join(map(str, [*rng.random(3), 9, 9, 9, i, 0, -i])) + " 1\n"
                          for s in ["Hf", "O", "O"] * 2)
    monkeypatch.setattr(TR, "DATA", str(tmp_path / "data"))
    monkeypatch.setattr(HF, "DFT", str(tmp_path / "dft"))
    os.makedirs(tmp_path / "dft")
    u = {"cell": np.eye(3) * 9, "hf": np.arange(24) < 8, "x": rng.random((24, 3))}
    for k in range(4):
        np.savez(tmp_path / "dft" / f"film_{k}.npz", **u, r_E=-100.0 - k, r_F=np.full((24, 3), k), e_E=0)
    monkeypatch.setattr(sys, "argv", ["x", "thin", "--public", str(tmp_path / "public")])
    with pytest.raises(SystemExit, match="0 of 40"):
        TR.main()
    for k in range(40):
        np.savez(tmp_path / "dft" / f"thin_{k}.npz", **u, f_E=-200.0 - k, f_F=np.full((24, 3), 10 + k))
    monkeypatch.chdir(REPO)
    for side, n, m in (("bulk", 38, 2), ("thin", 38 + 40 * TR.COPIES, 6)):
        monkeypatch.setattr(sys, "argv", ["x", side, "--public", str(tmp_path / "public")])
        TR.main()
        t, v = (read(tmp_path / "data" / f"{side}_{p}.extxyz", index=":") for p in ("train", "valid"))
        assert (len(t), len(v)) == (n, m)
        E = {a.info["REF_energy"] for a in t} | {a.info["REF_energy"] for a in v}
        assert len(E) == (40 if side == "bulk" else 84)                                 # nothing lost, nothing in both
        assert not {a.info["REF_energy"] for a in t} & {a.info["REF_energy"] for a in v}
        a = next(a for a in t if len(a) == 6)
        assert a.arrays["REF_forces"][0].tolist() == [-60 - a.info["REF_energy"], 0, 60 + a.info["REF_energy"]]
    f = [a for a in t if len(a) == 24]
    assert {a.info["config_weight"] for a in f} == {TR.WEIGHT}
    assert {a.info["config_weight"] for a in t if len(a) == 6} == {1}
    assert {a.info["REF_energy"] for a in f} == {-100.0 - k for k in range(4)} | {-200.0 - k for k in range(36)}


@FACES
def test_the_scores_and_the_rule(tmp_path, monkeypatch, capsys):
    """DFT made of one arm: that one is right and has no error; one read by the recipe, one that is off by a known
    amount on the new faces; and the rule from them."""
    for k in ("PRED", "DFT"):
        monkeypatch.setattr(HF, k, str(tmp_path / k))
        os.makedirs(tmp_path / k)
    monkeypatch.setattr(BL, "OUT", str(tmp_path / "blind"))
    rng, units = np.random.default_rng(1), BL.SETS["new"] + BL.SETS["thicker"]
    good, bad, step = ({"together": t, "eps_inf": 5.365} for t in (True, True, False))
    for i in (0, 1):
        np.savez(tmp_path / "DFT" / f"bulk_{i}.npz", e_E=-120.0 - i)
        for f in (good, bad, step):
            f.update({f"bulk{i}_E": -100.0 - i, f"bulk{i}_alpha": 20.0, f"bulk{i}_V": 130.0})
    for w, k in units:
        u, n = HF.unit(w, k), f"{w}{k}"
        Z = np.where(u["hf"], 5.0, -2.5)[None, :, None] * np.eye(3)[:, None]
        Z = Z + 0.1 * rng.normal(size=(3, len(u["x"]), 3))
        Z -= Z.mean(1, keepdims=True)
        F, E, eps = rng.normal(size=(len(u["x"]), 3)), -30.0 * u["hf"].sum() + 1.0, np.diag([2.0, 2.2, 1.5])
        np.savez(tmp_path / "DFT" / f"{w}_{k}.npz", x=u["x"], cell=u["cell"], eps=eps, Z=Z, r_F=F, r_E=E)
        for f, s in ((good, 1.0), (bad, 1.4)):
            f.update({f"{n}_eps": eps, f"{n}_Z": Z * [[[1.0]], [[1.0]], [[s]]], f"{n}_F": F + 0.2,
                      f"{n}_E": E + 5.0 * u["hf"].sum() + 0.5})
        step.update({f"{n}_alphas": np.array([30.0, 24.0]), f"{n}_Z": np.concatenate([Z, Z[2:]]), f"{n}_F": F,
                     f"{n}_E": E})
    for name, f in (("hf_bulk_sc_s0", bad), ("hf_thin_sc_s0", good), ("ours_bulk", bad), ("ours_thin", bad),
                    ("hf_bulk_one_s0", step), ("hf_thin_one_s0", step), ("hf_thin_scr_s0", good),
                    ("hf_bulk_oner_s0", {**step, "physical": True})):
        np.savez(tmp_path / "PRED" / f"{name}.npz", **f)
    monkeypatch.setattr(sys, "argv", ["x"])
    BL.main()
    r = json.load(open(tmp_path / "blind.json"))
    g, b, s = (r["new"][k] for k in ("self-consistent, thin", "self-consistent, bulk", "one step, bulk"))
    assert max(abs(g[k]) for k in ("alpha along", "alpha across", "field along", "field across", "edge")) < 1e-9
    assert b["field across"] == pytest.approx(0.4) == b["edge"] and b["field along"] < 1e-9
    assert g["forces"] == pytest.approx(0.2)
    A = [BL.area(u) for u in BL.SETS["new"]]
    assert g["surface"] == pytest.approx(HF.MJ_M2 * np.sqrt(np.mean([(0.5 / (2 * q)) ** 2 for q in A])))
    T = BL.truth()[0]
    a = 5.365 / (1 + 4 * np.pi * 20 / 130) * 30
    assert s["alpha along"] == pytest.approx(100 * np.mean([a / T[u]["along"] - 1 for u in BL.SETS["new"]]))
    told = [0.8 * a / 5.365 / T[u]["across"] - 1 for u in BL.SETS["new"]]
    assert s["alpha across, told"] == pytest.approx(100 * np.mean(told))
    o, own = r["new"]["one step, our labels, bulk"], 1 + 4 * np.pi * 20 / 130               # physical: as it comes
    assert o["alpha along"] == pytest.approx(100 * np.mean([30 / T[u]["along"] - 1 for u in BL.SETS["new"]]))
    told = [24 / own / T[u]["across"] - 1 for u in BL.SETS["new"]]
    assert o["alpha across, told"] == pytest.approx(100 * np.mean(told))
    assert o["field along"] < 1e-9 and r["new"]["self-consistent, our labels, thin"] == pytest.approx(g)
    v = r["rule"]
    assert v["the learned model needs the edge"] and v["the learned model is right with it"]
    assert not v["ours needs the edge"] and not v["ours is right with it"]
    assert v["one step is wrong, with an edge and without"] and v["and when told the field inside"]
    fine = {"alpha along": 5.0, "alpha across": -9.0, "field along": 0.1, "field across": 0.1,
            "alpha across, told": 3.0, "field across, told": 0.2}
    sheet = {"field along": 0.19, "field across": 0.17}
    assert BL.right(fine, sheet) and not BL.right(fine, sheet, True)
    assert not BL.right({**fine, "alpha across": -11.0}, sheet) and not BL.right({**fine, "field along": 0.16}, sheet)
    assert not BL.right(fine, {**sheet, "field along": 0.09})                         # a sheet by hand does better
    monkeypatch.setattr(sys, "argv", ["x", "predicted"])
    BL.main()
    assert "by hand, -" in capsys.readouterr().out


@FACES
def test_given_one_number():
    """a model that is DFT but for the number energies and forces leave open comes out as DFT once it is given; one step
    gets its charges' size by what its energy means."""
    u, s2 = ("new", 6), 1.8
    f, p = HF.unit(*u), BL.phase(u)
    rng, V = np.random.default_rng(0), HF.thick(*u) * BL.area(u)
    box = abs(np.linalg.det(f["cell"]))
    Z = np.where(f["hf"], 5.0, -2.5)[None, :, None] * np.eye(3)[:, None] + 0.1 * rng.normal(size=(3, len(f["x"]), 3))
    Z -= Z.mean(1, keepdims=True)
    true = {"along": 5.0, "across": 4.6}                                          # the film's own eps, and the model's
    own = {k: e / s2 for k, e in true.items()}
    eps = np.diag([1 + V / box * (own["along"] - 1)] * 2 + [1 / (1 - V / box * (1 - 1 / own["across"]))])
    vacuum = Z / np.array([1, 1, 4.0])[:, None, None]                                  # the forces a field makes, DFT's
    mine = vacuum * np.array([s2 ** -0.5, s2 ** -0.5, s2 ** 0.5])[:, None, None]
    chi = 5.365 / s2 - 1
    z = {"together": True, "eps_inf": 5.365, f"bulk{p}_alpha": chi * 130 / (4 * np.pi), f"bulk{p}_V": 130.0,
         "new6_eps": eps, "new6_Z": mine * np.array([1, 1, eps[2, 2]])[:, None, None]}
    r = BL.given(z, u)
    assert np.allclose(r["fields"]["told nothing"], vacuum)
    assert r["along"] == pytest.approx(V * (true["along"] - 1) / (4 * np.pi))
    assert r["across"] == pytest.approx(V * (1 - 1 / true["across"]) / (4 * np.pi))

    class File(dict):
        files = ("new6_Z",)
    chi = 0.48
    z = File(together=False, eps_inf=5.365, new6_Z=np.concatenate([Z, Z[2:]]) / np.sqrt(5.365 * (1 - chi)),
             new6_alphas=np.array([chi, chi]) * V / (4 * np.pi))
    z.update({f"bulk{p}_alpha": chi * 130 / (4 * np.pi), f"bulk{p}_V": 130.0})
    r = BL.given(z, u)
    assert np.allclose(r["fields"]["told"][:2], Z[:2]) and np.allclose(r["fields"]["told"][2], Z[2] / 5.365)
    assert r["along"] == pytest.approx(V * 4.365 / (4 * np.pi)) == pytest.approx(5.365 * r["told"])


def test_what_a_model_has_learned():
    import grid as G
    rng = np.random.default_rng(0)
    true, eps = rng.normal(size=(4, 3, 6, 3)), np.array([5.0, 5.2, 4.9, 5.4])
    r = G.scales(0.7 * true, true, 0.49 * eps, eps, False)
    assert r["Z"] == pytest.approx(0.7) and r["screened"] == pytest.approx(1.0) and r["pattern left"] < 1e-9
    chi = 0.4
    r = G.scales(true / np.sqrt(eps * (1 - chi))[:, None, None, None], true, np.full(4, 1 + chi), eps, True)
    assert r["screened"] == pytest.approx(1.0) and r["eps_inf"] == pytest.approx(1.4)
