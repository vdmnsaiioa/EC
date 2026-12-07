"""Phase A, A1 (notes/e4-a1-runbook.md): the labelling code.  scripts/e4_job19.py's two A1 changes (no VV10 in
revPBE0's monomer properties; assemble --tag), in STO-3G on a toy cluster as tests/test_job19_label.py does, and
scripts/e4_a1.py: the cells' order, their VASP inputs, synthetic OUTCARs parsed (no VASP), WP2's checks, WP6's
decision and WP1's checks."""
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

import e4_a0 as A                                         # noqa: E402
import e4_a1 as B                                         # noqa: E402
import e4_job19 as J                                      # noqa: E402

MONO = np.array([[0.0, 0.0, 0.0], [0.7572, 0.0, 0.5865], [-0.7572, 0.0, 0.5865]])
REVPBE0 = "0.25*HF + 0.75*GGA_X_PBE_R, GGA_C_PBE"


# ------------------------------------------------------------------------------------- e4_job19's A1 changes
def _toy_sets(tmp_path):
    P = [MONO, np.concatenate([MONO, MONO + [2.9, 0.2, 0.0]])]
    off = np.concatenate([[0], np.cumsum([len(p) for p in P])])
    c = str(tmp_path / "clusters.npz")
    np.savez(c, meta=np.array(json.dumps({"hash": "t"})), train_positions=np.concatenate(P), train_offsets=off,
             train_energy=np.array([-0.01, -0.03]), calibration_index=np.array([1]), train_valid=np.zeros(2, bool))
    core = np.concatenate([MONO, MONO + [2.9, 0.2, 0.0]])
    pr = [np.concatenate([core, MONO + [0, 0, 10.0]])]
    q = str(tmp_path / "probes.npz")
    np.savez(q, train_positions=np.concatenate(pr), train_offsets=np.array([0, 9]), train_core_id=np.array([3]))
    return c, q


def test_monomer_properties_without_vv10(tmp_path):
    """revPBE0 has no VV10: the monomer's properties skip its C6 (vv10_c6 None) and monomer.npz carries none; wB97M-V
    keeps them; the match set runs through with revPBE0."""
    pytest.importorskip("pyscf")
    a = SimpleNamespace(set="match", backend="cpu", xc=REVPBE0, basis="sto-3g", auxbasis="def2-universal-jkfit",
                        direct=False, grid=1, nlc_level=1, conv_tol=1e-9, max_memory=2000)
    mp = J.monomer_properties(MONO, a)
    assert mp["vv10_c6"] is None and "vv10_alpha" not in mp and np.isfinite(mp["alpha"]).all()
    mv = J.monomer_properties(MONO, SimpleNamespace(**{**vars(a), "xc": "wb97m_v"}))
    assert mv["vv10_c6"].shape == (3, 3) and "vv10_alpha" in mv
    c, q = _toy_sets(tmp_path)
    b = SimpleNamespace(**{**vars(a), "clusters": c, "probes": q, "chunk": 40, "grid_response": False,
                           "out_dir": str(tmp_path / "labels"), "shard": "0/1"})
    J.run_label(b)
    m = np.load(str(tmp_path / "labels" / "match" / "monomer.npz"), allow_pickle=False)
    assert "vv10_c6" not in m.files and "esp" in m.files and m["alpha"].shape == (3, 3)
    L = J.load_labels("match", b.out_dir)
    assert {"monomer", "probe/0", "core/3"} <= set(L) and all(np.isfinite(v["energy"]) for v in L.values())
    pins, rec = J.fit_pins(m)                               # the pins without VV10: charges, no dispersion table
    assert rec["dispersion"] is None and set(pins) == {"site_q", "site_gamma"}


def test_fit_pins_without_vv10():
    import test_job19_assemble as T
    mono = {k: v for k, v in T._monomer().items() if not k.startswith("vv10_")}
    pins, rec = J.fit_pins(mono | {"alpha": np.eye(3) * 9.6})
    assert set(pins) == {"site_q", "site_gamma"} and rec["dispersion"] is None
    assert abs(float(pins["site_gamma"]) - T.GAMMA) < 1e-5
    full, rec2 = J.fit_pins(T._monomer())                   # job 19's, unchanged
    assert "disp_alpha_O" in full and rec2["dispersion"]["c6_molecule_au"] > 0


def test_assemble_tag(tmp_path):
    """--tag a1 writes a1_* files and results/e4_a1/pins.json (with the polarisability), never over an existing file;
    without --tag, job 19's names, as before."""
    import test_job19_assemble as T
    rng = np.random.default_rng(0)
    c, q, lab, e_int, F = T._inputs(tmp_path, rng)
    mono = dict(np.load(os.path.join(lab, "match", "monomer.npz")))
    mono = {k: v for k, v in mono.items() if not k.startswith("vv10_")}
    mono["alpha"] = np.diag([9.98, 9.34, 9.62])
    np.savez(os.path.join(lab, "match", "monomer.npz"), **mono)
    data = tmp_path / "data"
    a = SimpleNamespace(labels=lab, clusters=c, probes=q, data=str(data), xc=REVPBE0, basis="def2-qzvppd",
                        record=str(tmp_path / "results" / "e4_job19" / "pins.json"), tag="a1")
    J.run_assemble(a)
    names = sorted(os.listdir(data))
    assert names == ["a1_clusters.npz", "a1_probes.npz", "a1_train.extxyz", "a1_valid.extxyz"]
    rec = json.load(open(tmp_path / "results" / "e4_a1" / "pins.json"))
    assert rec["dispersion"] is None and np.isclose(rec["polarisability"]["alpha_iso_A3"],
                                                    (9.98 + 9.34 + 9.62) / 3 * J.AU_TO_A3)
    assert not os.path.exists(a.record)                     # job 19's record untouched
    d = np.load(data / "a1_clusters.npz")
    assert "(E4 a1)" in json.loads(str(d["meta"]))["truth"] and "disp_u" not in d.files
    np.testing.assert_allclose(d["train_energy"], e_int, atol=1e-12)
    mt = os.path.getmtime(data / "a1_clusters.npz")
    with pytest.raises(SystemExit):                         # never over an existing file
        J.run_assemble(a)
    assert os.path.getmtime(data / "a1_clusters.npz") == mt
    J.run_assemble(SimpleNamespace(**{**vars(a), "tag": ""}))   # job 19's names
    assert {"job19_clusters.npz", "probes_wb97mv.npz", "job19_train.extxyz"} <= set(os.listdir(data))
    assert os.path.exists(a.record)


# ---------------------------------------------------------------------------------------------- e4_a1: cells
def _frames(tmp_path, n_train=180, n_valid=30):
    rng = np.random.default_rng(1)
    L = 12.42
    out = []
    for name, n in (("train", n_train), ("valid", n_valid)):
        P = rng.uniform(0, L, size=(n, 192, 3))
        p = str(tmp_path / f"{name}_n64.npz")
        np.savez(p, positions=P, cell=np.eye(3) * L, time_ps=np.arange(n) * 0.5, source=np.full(n, 3 if name ==
                                                                                                 "valid" else 1))
        out.append((name, p))
    return tuple(out)


def _pot(tmp_path):
    for el in ("O_h", "H_h"):
        d = tmp_path / "pot" / el
        d.mkdir(parents=True)
        (d / "POTCAR").write_text(f"  PAW_PBE {el}\n   TITEL  = PAW_PBE {el} 2021\n   ENMAX  =  700.0; ENMIN\n")
    return str(tmp_path / "pot")


def test_order_and_sources(tmp_path):
    perm = B.cell_order()
    assert sorted(perm) == list(range(210)) and np.array_equal(perm, np.random.default_rng(20261207).permutation(210))
    F = B.frames(_frames(tmp_path))
    s = [B.cell_source(k, F) for k in range(210)]
    assert {(x["split"], x["frame"]) for x in s} == {("train", j) for j in range(180)} | {("valid", j)
                                                                                          for j in range(30)}
    j0 = int(perm[0])
    assert (s[0]["split"], s[0]["frame"]) == (("train", j0) if j0 < 180 else ("valid", j0 - 180))
    with pytest.raises(SystemExit):
        B.cell_source(210, F)
    with pytest.raises(SystemExit):                        # never a test split
        B.frames((("test", str(tmp_path / "test_n64.npz")),))
    (tmp_path / "short").mkdir()
    with pytest.raises(SystemExit):                        # 180 + 30 or nothing
        B.cell_source(0, B.frames(_frames(tmp_path / "short", 179, 30)))


def test_cell_inputs(tmp_path):
    F = B.frames(_frames(tmp_path))
    pot = _pot(tmp_path)
    out = str(tmp_path / "a1")
    r = B.write_cell_inputs(0, out, pot, F)
    d = os.path.join(out, "vasp", "cell_0")
    assert r["lcalcpol"] and set(os.listdir(d)) == {"POSCAR", "KPOINTS", "POTCAR", "INCAR.revpbe", "INCAR.revpbe0",
                                                    "cell.json"}
    g = open(os.path.join(d, "INCAR.revpbe")).read()
    h = open(os.path.join(d, "INCAR.revpbe0")).read()
    assert g == A.incar("a1_cell_0_revpbe", False, 1000, 64, extra={"LWAVE": ".TRUE."})
    assert h == A.incar("a1_cell_0_revpbe0", True, 1000, 64, extra={"PRECFOCK": "Normal", "ISTART": 1,
                                                                    "ALGO": "Normal", "LCALCPOL": ".TRUE."})
    for tag in ("ENCUT = 1000", "PREC = Accurate", "NBANDS = 272", "GGA = RE", "ISYM = 0", "LREAL = .FALSE."):
        assert tag in g and tag in h
    for tag in ("LHFCALC = .TRUE.", "AEXX = 0.25", "AGGAX = 0.75", "PRECFOCK = Normal", "ALGO = Normal", "ISTART = 1"):
        assert tag in h
    assert "ALGO = All" not in h and "LHFCALC" not in g
    assert "O_h" in open(os.path.join(d, "POTCAR")).read().split("H_h")[0]          # O then H, the hard sets
    pos = open(os.path.join(d, "POSCAR")).read().splitlines()
    assert pos[5].split() == ["O", "H"] and pos[6].split() == ["64", "128"]
    s = B.cell_source(0, F)
    xyz = np.array([[float(x) for x in l.split()] for l in pos[8:8 + 192]])
    np.testing.assert_allclose(xyz, s["positions"][A.vasp_order(192)], atol=1e-9)
    B.write_cell_inputs(0, out, pot, F)                    # the same again: kept
    with pytest.raises(SystemExit):                        # cell 1 waits for WP6
        B.write_cell_inputs(1, out, pot, F)
    with open(os.path.join(out, "wp6.json"), "w") as fh:
        json.dump({"lcalcpol": False, "works": False}, fh)
    r1 = B.write_cell_inputs(1, out, pot, F)
    assert not r1["lcalcpol"] and "LCALCPOL" not in open(os.path.join(out, "vasp", "cell_1", "INCAR.revpbe0")).read()
    with pytest.raises(SystemExit):                        # cell 0's inputs would change now: refused
        B.write_cell_inputs(0, out, pot, F)
    B.write_cell_inputs(0, out, pot, F, replace=True)
    assert os.path.exists(os.path.join(d, "INCAR.revpbe0.prev")) and "LCALCPOL" not in open(
        os.path.join(d, "INCAR.revpbe0")).read()


def _outcar(E, F_poscar, steps=16, converged=True, elapsed=7000.0, pol=False, loop=400.0, plus_extra=250.0,
            done=True):
    lines = [" running   12 mpi-ranks, on    1 nodes"]
    if pol:
        lines.append("   LCALCPOL =      T    calculate macroscopic polarization")
    lines += [f"      LOOP:  cpu time   {loop:.4f}: real time   {loop:.4f}"] * steps
    lines.append("------------------------ aborting loop because EDIFF is reached ---------------------------"
                 if converged else "------------------------ aborting loop EDIFF was not reached (unconverged) ----")
    lines += [f"  free  energy   TOTEN  =  {E:.8f} eV",
              " POSITION                                       TOTAL-FORCE (eV/Angst)",
              " -----------------------------------------------------------------------------------"]
    lines += [f"      0.00000      0.00000      0.00000    {f[0]:.6f}  {f[1]:.6f}  {f[2]:.6f}" for f in F_poscar]
    lines += [" -----------------------------------------------------------------------------------",
              "    total drift:                                0.0 0.0 0.0"]
    if pol:
        lines += ["            Ionic dipole moment: p[ion]=(    -12.34567     0.12345    50.00000 ) electrons Angst",
                  " Total electronic dipole moment: p[elc]=(     1.00000    -2.50000     3.25000 ) electrons Angst"]
    lines.append(f"     LOOP+:  cpu time   {steps * loop + plus_extra:.4f}: real time   {steps * loop + plus_extra:.4f}")
    if done:
        lines += ["                  General timing and accounting informations for this job:",
                  f"                            Elapsed time (sec):     {elapsed:.3f}",
                  "                   Maximum memory used (kb):     5018176."]
    return "\n".join(lines) + "\n"


def test_parse_run(tmp_path):
    rng = np.random.default_rng(2)
    F = rng.normal(size=(192, 3))
    o = A.vasp_order(192)
    p = tmp_path / "OUTCAR"
    p.write_text(_outcar(-900.5, F[o], pol=True))
    r = B.parse_run(str(p), o)
    assert r["converged"] and r["lcalcpol"] and r["energy_eV"] == -900.5 and r["scf_steps"] == 16
    np.testing.assert_allclose(r["forces_eV_A"], F, atol=1e-6)
    np.testing.assert_allclose(r["dipole_ion_eA"], [-12.34567, 0.12345, 50.0])
    np.testing.assert_allclose(r["dipole_elc_eA"], [1.0, -2.5, 3.25])
    assert r["loop_s"] == 16 * 400.0 and r["loop_plus_s"] == 16 * 400.0 + 250.0 and r["max_memory_kb"] == 5018176
    p.write_text(_outcar(-900.5, F[o], steps=150, converged=False))
    r = B.parse_run(str(p), o)
    assert not r["converged"] and r["dipole_elc_eA"] is None and not r["lcalcpol"]
    p.write_text(_outcar(-900.5, F[o], steps=150, converged=True))       # EDIFF at the NELM'th step: not trusted
    assert not B.parse_run(str(p), o)["converged"]


def _cell_run(out, k, F, E0=-1000.0, E1=-1100.0, pol=True, **kw):
    d = os.path.join(out, "vasp", f"cell_{k}")
    o = A.vasp_order(192)
    open(os.path.join(d, "OUTCAR.revpbe"), "w").write(_outcar(E0, F[o], steps=26, elapsed=1700.0))
    open(os.path.join(d, "OUTCAR"), "w").write(_outcar(E1, F[o], pol=pol, **kw))


def test_parse_cell_and_checks(tmp_path, monkeypatch):
    frames = _frames(tmp_path)
    Fr = B.frames(frames)
    monkeypatch.setattr(B, "frames", lambda splits=None: Fr)
    pot = _pot(tmp_path)
    out = str(tmp_path / "a1")
    rng = np.random.default_rng(4)
    F = rng.normal(scale=0.3, size=(192, 3))
    B.write_cell_inputs(0, out, pot, Fr)
    _cell_run(out, 0, F, pol=True)
    ok, r = B.parse_cell(0, out)
    assert ok
    c = np.load(os.path.join(out, "cells", "cell_0.npz"))
    assert float(c["energy_eV"]) == -1100.0 and float(c["energy_revpbe_eV"]) == -1000.0 and bool(c["lcalcpol"])
    np.testing.assert_allclose(c["forces_eV_A"], F, atol=1e-6)
    np.testing.assert_allclose(c["positions"], B.cell_source(0, Fr)["positions"])
    np.testing.assert_allclose(c["dipole_elc_eA"], [1.0, -2.5, 3.25])
    assert str(c["split"]) in ("train", "valid") and np.isclose(float(c["elapsed_revpbe0_s"]), 7000.0)
    # an unconverged revPBE0 run: failed, no npz
    with open(os.path.join(out, "wp6.json"), "w") as fh:
        json.dump({"lcalcpol": True, "works": True}, fh)
    B.write_cell_inputs(1, out, pot, Fr)
    _cell_run(out, 1, F, pol=True, steps=150, converged=False)
    ok, r = B.parse_cell(1, out)
    assert not ok and "not converged" in r["why"][0] and not os.path.exists(os.path.join(out, "cells", "cell_1.npz"))
    assert os.path.exists(os.path.join(out, "cells", "cell_1.failed.json"))
    # LCALCPOL asked for but not in the run: failed
    B.write_cell_inputs(2, out, pot, Fr)
    _cell_run(out, 2, F, pol=False)
    assert not B.parse_cell(2, out)[0]
    # WP2's checks on a batch: one cell's energy far out, one force too large, one too slow
    Em = -14.0
    C = {}
    for k in range(30):
        e = 64 * Em + 64 * (-10.0 + 0.1 * np.sin(k)) / B.EV_KCAL
        C[k] = {"energy_eV": np.array(e), "forces_eV_A": F, "elapsed_revpbe_s": np.array(1700.0),
                "elapsed_revpbe0_s": np.array(7400.0)}
    rep = B.check_cells(C, Em)
    assert len(rep) == 1 and rep[0]["pass"] and rep[0]["complete"] and abs(rep[0]["inter_mean"] + 10.0) < 0.1
    C[5]["energy_eV"] = np.array(64 * Em + 64 * -15.0 / B.EV_KCAL)
    C[6]["forces_eV_A"] = F + np.eye(192, 3) * 60 / B.EV_KCAL * 3
    C[7]["elapsed_revpbe0_s"] = np.array(4 * 3600.0)
    rep = B.check_cells(C, Em)[0]
    assert not rep["pass"] and rep["bad"]["force"] == [6] and rep["bad"]["time"] == [7]
    assert rep["bad"]["energy"] == [5]                     # each cell against the other 29
    C[8]["energy_eV"] = C[5]["energy_eV"]                  # two alike outliers: both still caught
    assert B.check_cells(C, Em)[0]["bad"]["energy"] == [5, 8]


def test_wp6(tmp_path, monkeypatch):
    out = str(tmp_path / "a1")
    d = os.path.join(out, "vasp", "cell_0")
    os.makedirs(d)
    F = np.zeros((192, 3))
    ref = tmp_path / "A0_OUTCAR"
    ref.write_text(_outcar(-1100.0, F, steps=21, loop=341.0, plus_extra=243.0, elapsed=7426.0))
    monkeypatch.setattr(B, "A0_CELL", (str(ref),))
    # cheap: the Berry phase adds 300 s to a 7700 s run
    open(os.path.join(d, "OUTCAR"), "w").write(_outcar(-1100.0, F, steps=21, loop=341.0, plus_extra=543.0,
                                                       elapsed=7726.0, pol=True))
    r = B.run_wp6(out)
    assert r["works"] and r["cheap"] and r["lcalcpol"] and np.isclose(r["added_s"], 300.0)
    assert json.load(open(os.path.join(out, "wp6.json")))["lcalcpol"]
    # dear: 2000 s more
    open(os.path.join(d, "OUTCAR"), "w").write(_outcar(-1100.0, F, steps=21, loop=341.0, plus_extra=2243.0,
                                                       elapsed=9426.0, pol=True))
    r = B.run_wp6(out)
    assert r["works"] and not r["cheap"] and not r["lcalcpol"]
    # no dipole in the run (it failed in vasp_gam): off
    open(os.path.join(d, "OUTCAR"), "w").write(_outcar(-1100.0, F, steps=21, loop=341.0, plus_extra=243.0,
                                                       elapsed=7426.0, pol=False))
    r = B.run_wp6(out)
    assert not r["works"] and not r["lcalcpol"]


def test_check_labels(tmp_path):
    """WP1's checks: complete and none failed; the monomer against A0's PySCF; train/1620 against A0's cluster6."""
    import test_job19_assemble as T
    lab = tmp_path / "labels"
    (lab / "match").mkdir(parents=True)
    (lab / "train").mkdir()
    E1 = -76.43235
    T._chunk(str(lab / "match" / "chunk_0000.npz"), [("monomer", E1, np.zeros((3, 3)), np.zeros(3)),
                                                    ("probe/0", 3 * E1, np.zeros((9, 3)), np.zeros(3))])
    json.dump({"keys": ["monomer", "probe/0"]}, open(lab / "match" / "manifest.json", "w"))
    mu0, al0 = 0.7261459, np.diag([9.983, 9.343, 9.6195])
    np.savez(str(lab / "match" / "monomer.npz"), dipole=np.array([0, 0, mu0 * 1.0005]), alpha=al0 * 1.005)
    e6 = -1.7973
    T._chunk(str(lab / "train" / "chunk_0000.npz"), [("train/0", E1, np.zeros((3, 3)), np.zeros(3)),
                                                    ("train/1", 6 * E1 + 6 * (e6 + 0.003) / J.HARTREE_KCAL,
                                                     np.zeros((18, 3)), np.zeros(3))])
    json.dump({"keys": ["train/0", "train/1"]}, open(lab / "train" / "manifest.json", "w"))
    q = {"def2-qzvppd/monomer": {"energy_Eh": -76.4323, "dipole_au": [0, 0, mu0], "alpha_au": al0.tolist()},
         "def2-qzvppd/cluster6": {"energy_Eh": 6 * -76.4323 + 6 * e6 / J.HARTREE_KCAL}}
    a0 = str(tmp_path / "pyscf.json")
    json.dump(q, open(a0, "w"))
    st = str(tmp_path / "structures.npz")
    np.savez(st, meta=np.array(json.dumps({"cluster6_index": 1})))
    r = B.check_labels("match", str(lab), a0, st)
    assert r["pass"] and abs(r["monomer"]["dipole_rel"] - 5e-4) < 1e-6 and not r["monomer"]["vv10_c6"]
    r = B.check_labels("train", str(lab), a0, st)
    assert r["pass"] and abs(r["cluster6"]["diff"] - 0.003) < 1e-6
    np.savez(str(lab / "match" / "monomer.npz"), dipole=np.array([0, 0, mu0 * 1.002]), alpha=al0)
    assert not B.check_labels("match", str(lab), a0, st)["pass"]                       # 0.2 % off: fails
    json.dump({"keys": ["monomer", "probe/0", "probe/1"]}, open(lab / "match" / "manifest.json", "w"))
    r = B.check_labels("match", str(lab), a0, st)
    assert not r["complete"] and not r["pass"]
