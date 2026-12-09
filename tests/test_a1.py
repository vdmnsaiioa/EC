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
    with pytest.raises(SystemExit):                         # --pins_only needs a tag
        J.run_assemble(SimpleNamespace(**{**vars(a), "tag": "", "pins_only": True}))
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
    with open(os.path.join(out, "vasp", "cell_0", "node.txt"), "w") as fh:          # written by the batch script
        fh.write("x999.nifl.fysik.dtu.dk\nIntel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz\n")
    ok, r = B.parse_cell(0, out)
    assert ok
    c = np.load(os.path.join(out, "cells", "cell_0.npz"))
    assert str(c["node"]) == "x999.nifl.fysik.dtu.dk" and B.cpu_class({"cpu_model": str(c["cpu_model"])}) == "Gold 6348"
    os.remove(os.path.join(out, "vasp", "cell_0", "node.txt"))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)                             # by hand, outside a job: unknown
    assert B.parse_cell(0, out)[0] and str(np.load(os.path.join(out, "cells", "cell_0.npz"))["cpu_model"]) == "unknown"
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
    # WP2's checks (Vadic, 7 Dec): against MB-pol on the same frame, robust over all cells so far; absolute limits
    Em = -14.0
    rng = np.random.default_rng(5)
    Emb = rng.normal(-1.0, 0.003, size=40)                                         # MB-pol, hartree a cell
    Fmb = rng.normal(scale=0.004, size=(40, 192, 3))                               # hartree/bohr
    M = {"train": (Emb, Fmb), "valid": (Emb[:5], Fmb[:5])}
    C = {}
    for k in range(40):
        d = 0.3 + 0.02 * rng.normal()                                              # revPBE0 - MB-pol, kcal/mol/mol
        e = 64 * Em + 64 * (Emb[k] / 64 * B.HARTREE_KCAL + d) / B.EV_KCAL
        F = Fmb[k] * B.HARTREE_KCAL / B.BOHR / B.EV_KCAL + rng.normal(scale=1.0 / B.EV_KCAL, size=(192, 3))
        C[k] = {"energy_eV": np.array(e), "forces_eV_A": F, "elapsed_revpbe_s": np.array(1700.0),
                "elapsed_revpbe0_s": np.array(7400.0), "split": np.array("train"), "frame": np.array(k)}
    D0 = {v: {k: {"energy": 0.0, "gradient": np.zeros((192, 3))} for k in range(40)} for v in ("zero", "bj")}
    rep = B.check_cells(C, Em, M, d3=D0)
    assert rep["pass"] and rep["cells"] == 40 and abs(rep["energy_vs_mbpol"]["zero"]["median"] - 0.3) < 0.02
    assert abs(rep["force_vs_mbpol"]["bj"]["median"] - 1.0) < 0.05
    assert rep["energy_vs_mbpol"]["zero"]["robust_sd"] < 0.04
    C[5]["energy_eV"] = C[5]["energy_eV"] + 64 * 0.5 / B.EV_KCAL                  # 0.5 kcal/mol per molecule off
    C[9]["forces_eV_A"] = C[9]["forces_eV_A"] * 1.0 + rng.normal(scale=3.0 / B.EV_KCAL, size=(192, 3))
    C[6]["forces_eV_A"] = C[6]["forces_eV_A"] + np.eye(192, 3) * 60 / B.EV_KCAL * 3
    C[8]["forces_eV_A"][10] = np.array([33.0, 33.0, 33.0]) / B.EV_KCAL            # each component < 50, |F| 57
    C[7]["elapsed_revpbe0_s"] = np.array(4 * 3600.0)
    rep = B.check_cells(C, Em, M, d3=D0)
    assert not rep["pass"] and rep["bad"]["energy_vs_mbpol"] == [5] and 9 in rep["bad"]["force_vs_mbpol"]
    assert rep["bad"]["force_max"] == [6, 8] and rep["bad"]["time"] == [7]   # the atom's |F|, not a component
    # a constant offset from MB-pol is no flag; a cell far from the rest of all cells is, whichever batch it is in
    for k in C:
        C[k]["energy_eV"] = C[k]["energy_eV"] + 64 * 2.0 / B.EV_KCAL
    assert B.check_cells(C, Em, M, d3=D0)["bad"]["energy_vs_mbpol"] == [5]
    two = {k: C[k] for k in (0, 1)}                                                 # too few cells: no robust flags
    r2 = B.check_cells(two, Em, M, d3=D0)
    assert not r2["robust_active"] and r2["bad"]["energy_vs_mbpol"] == []
    # the cell's MB-pol frame: valid cells read the valid split
    C[3]["split"] = np.array("valid")
    C[3]["frame"] = np.array(3)
    per = lambda MM: B.check_cells({3: C[3]}, Em, MM, d3=D0)["energy_vs_mbpol"]["zero"]["per_cell"][3]
    assert np.isclose(per(M), per({"valid": (Emb, Fmb)}))
    # the D3 energy is the interaction's: 64 times the monomer's own D3 comes off, a shift of every cell by the same
    # amount, so the means move by exactly the monomer's D3 and no z or flag changes
    D1 = {v: {k: {"energy": 64 * e, "gradient": np.zeros((192, 3))} for k in range(40)}
          for v, e in (("zero", -1.6e-5), ("bj", -8.7e-4))}
    r0, r1 = B.check_cells(C, Em, M, d3=D0), B.check_cells(C, Em, M, d3=D1, d3_mono={"zero": -1.6e-5, "bj": -8.7e-4})
    r2 = B.check_cells(C, Em, M, d3=D1)                                          # the monomer's D3 left in
    for v, e in (("zero", -1.6e-5), ("bj", -8.7e-4)):
        assert np.isclose(r1["energy_vs_mbpol"][v]["median"], r0["energy_vs_mbpol"][v]["median"])
        assert np.isclose(r2["energy_vs_mbpol"][v]["median"] - r0["energy_vs_mbpol"][v]["median"], e * B.HARTREE_KCAL)
        assert np.isclose(r2["energy_vs_mbpol"][v]["z_max"], r0["energy_vs_mbpol"][v]["z_max"])
    assert r1["bad"] == r0["bad"] == r2["bad"]
    # Vadic, 8 Dec (after cell 2's flag): the checks against MB-pol include two-body D3; a flag under either damping
    # holds the queue; the versions without D3 are reported for information only
    C2 = {k: dict(C[k]) for k in range(40) if k not in (3, 5, 6, 7, 8, 9)}          # the clean train cells
    rng = np.random.default_rng(6)
    e3 = {k: rng.normal(-4.0, 0.05) for k in C2}                                   # D3, kcal/mol per molecule
    e3[11] = -4.6                                                                  # cell 2's case: dispersion-heavy
    for k in C2:                                                                   # revPBE0 lacks D3: its gap tracks it
        C2[k]["energy_eV"] = C2[k]["energy_eV"] - 64 * e3[k] / B.EV_KCAL
    D = {v: {k: {"energy": 64 * e3[k] / B.HARTREE_KCAL, "gradient": np.zeros((192, 3))} for k in C2}
         for v in ("zero", "bj")}
    rep = B.check_cells(C2, Em, M, d3=D)
    assert rep["pass"] and rep["without_d3"]["would_flag"]["energy_vs_mbpol"] == [11]   # information only
    assert abs(rep["energy_vs_mbpol"]["zero"]["per_cell"][11] - rep["energy_vs_mbpol"]["zero"]["median"]) < 0.1
    D["bj"][12] = {"energy": D["bj"][12]["energy"] + 64 * 0.5 / B.HARTREE_KCAL, "gradient": np.zeros((192, 3))}
    D["zero"][13] = {"energy": D["zero"][13]["energy"],                            # its D3 forces far from MB-pol's
                     "gradient": rng.normal(scale=3.0 * B.BOHR / B.HARTREE_KCAL, size=(192, 3))}
    rep = B.check_cells(C2, Em, M, d3=D)
    assert rep["bad"]["energy_vs_mbpol"] == [12] and rep["bad"]["force_vs_mbpol"] == [13]   # either damping flags
    assert 12 not in [k for k, z in zip(C2, B.robust(rep["energy_vs_mbpol"]["zero"]["per_cell"].values())["z"])
                      if z > 5]
    # the D3 must be there for every cell, and computed on the cell's own positions
    with pytest.raises(SystemExit):
        B.check_cells(C2, Em, M, d3={"zero": {}, "bj": {}})
    C2[10]["positions"] = np.zeros((192, 3))
    D["zero"][10]["positions"] = np.ones((192, 3))
    with pytest.raises(SystemExit):
        B.check_cells(C2, Em, M, d3=D)
    del C2[10]["positions"]
    # the time band per CPU model (Vadic, 8 Dec): E5-2650 v4 (and cells without a model) within 1.5x of 2.6 h; another
    # model within 1.5x of its own median once it has 3 cells, before that only below 1.5 x 2.6 h
    D = {v: {k: {"energy": 64 * e3[k] / B.HARTREE_KCAL, "gradient": np.zeros((192, 3))} for k in C2} for v in D}
    fast = lambda c, h: {**c, "cpu_model": np.array("Intel(R) Xeon(R) Gold 6348 CPU @ 2.60GHz"), "cores": np.array(14),
                         "elapsed_revpbe_s": np.array(0.2 * h * 3600), "elapsed_revpbe0_s": np.array(0.8 * h * 3600)}
    C3 = {k: dict(C2[k]) for k in C2}
    C3[14], C3[15] = fast(C2[14], 1.2), fast(C2[15], 1.3)                         # two fast cells: no lower bound yet
    rep = B.check_cells(C3, Em, M, d3=D)
    G = "Gold 6348, 14 ranks"                                                     # four cells a node: 14 ranks each
    assert rep["pass"] and rep["time_bands"][G]["reference_h"] is None and rep["cpu"][14] == G
    C3[16], C3[17] = fast(C2[16], 1.25), fast(C2[17], 0.5)                        # four: band about their median
    C3[18] = {**C2[18], "elapsed_revpbe0_s": np.array(1.2 * 3600 - 1700.0)}         # an E5 cell at 1.2 h
    rep = B.check_cells(C3, Em, M, d3=D)
    g = rep["time_bands"][G]
    assert g["cells"] == 4 and abs(g["reference_h"] - 1.225) < 1e-6
    assert rep["bad"]["time"] == [17, 18] and rep["time_bands"]["E5-2650 v4"]["band_h"][0] == pytest.approx(2.6 / 1.5)
    # Vadic, 8 Dec (cell 174): a cell above 50 kcal/mol/A passes if MB-pol's largest force on the same frame is on the
    # same atom and the checks against MB-pol pass
    k = 19
    Fmb2 = Fmb.copy()
    Fmb2[k, 20] = np.array([30.0, 0.0, 30.0]) * B.BOHR / B.HARTREE_KCAL              # MB-pol 42.4 on atom 20
    C4 = {j: dict(C2[j]) for j in C2}
    F4 = np.array(C4[k]["forces_eV_A"], float).copy()
    F4[20] = np.array([36.0, 0.0, 36.0]) / B.EV_KCAL                                 # revPBE0 50.9 on the same atom
    C4[k]["forces_eV_A"] = F4
    rep = B.check_cells(C4, Em, {"train": (Emb, Fmb2), "valid": (Emb[:5], Fmb2[:5])}, d3=D)
    assert rep["pass"] and list(rep["force_max_passed"]) == [k] and rep["force_max_passed"][k]["atom"] == 20
    Fmb3 = Fmb2.copy()
    Fmb3[k, 40] = np.array([32.0, 0.0, 32.0]) * B.BOHR / B.HARTREE_KCAL              # MB-pol's largest elsewhere (45.3)
    F4 = F4.copy()
    F4[40] = np.array([32.0, 0.0, 32.0]) / B.EV_KCAL                                 # revPBE0 agrees there (45.3 < 50.9)
    C4[k]["forces_eV_A"] = F4
    rep = B.check_cells(C4, Em, {"train": (Emb, Fmb3), "valid": (Emb[:5], Fmb3[:5])}, d3=D)
    assert rep["bad"]["force_max"] == [k] and rep["force_max_passed"] == {} and not rep["bad"]["force_vs_mbpol"]
    # above the limit and off from MB-pol (cell 6 above): flagged, whatever the atom
    assert 6 in B.check_cells(C, Em, M, d3=D0)["bad"]["force_max"]


def test_wp5_eps(tmp_path, monkeypatch):
    """WP5 (Vadic, 9 Dec): the first 20 cells, A0's cell_eps settings (revPBE0 + LCALCEPS from scratch, vasp_std at
    Gamma); the tensor parsed, a run without it failed."""
    Fr = B.frames(_frames(tmp_path))
    monkeypatch.setattr(B, "frames", lambda splits=None: Fr)
    pot = _pot(tmp_path)
    out = str(tmp_path / "a1")
    r = B.write_eps_inputs(3, out, pot, Fr)
    d = os.path.join(out, "eps", "cell_3")
    inc = open(os.path.join(d, "INCAR")).read()
    assert "LCALCEPS = .TRUE." in inc and "LHFCALC = .TRUE." in inc and "PRECFOCK = Normal" in inc
    assert "ISTART" not in inc and "LCALCPOL" not in inc and "ALGO = Normal" in inc and "NBANDS = 272" in inc
    assert open(os.path.join(d, "KPOINTS")).read() == A.GAMMA and r["frame"] == B.cell_source(3, Fr)["frame"]
    assert B.write_eps_inputs(3, out, pot, Fr)["incar_sha"] == r["incar_sha"]          # the same again: kept
    with pytest.raises(SystemExit):
        B.write_eps_inputs(20, out, pot, Fr)                                            # only the first 20 cells
    F = np.zeros((192, 3))
    eps = ("\n MACROSCOPIC STATIC DIELECTRIC TENSOR (including local field effects)\n"
           " ------------------------------------------------------\n"
           "           1.716719    -0.000205     0.005281\n"
           "          -0.000098     1.716314     0.004062\n"
           "           0.005182     0.004033     1.716763\n"
           " ------------------------------------------------------\n")
    text = _outcar(-1180.2, F, steps=83, elapsed=35341.4)
    i = text.index("     LOOP+")
    open(os.path.join(d, "OUTCAR"), "w").write(text[:i] + eps + text[i:])
    ok, rec = B.parse_eps(3, out)
    assert ok and abs(rec["eps_iso"] - 1.716599) < 1e-6 and abs(rec["hours"] - 9.817) < 1e-3
    assert json.load(open(os.path.join(out, "eps", "eps_3.json")))["eps_inf"][0][2] == 0.005281
    B.write_eps_inputs(4, out, pot, Fr)
    open(os.path.join(out, "eps", "cell_4", "OUTCAR"), "w").write(_outcar(-1180.2, F, steps=83))   # no tensor
    ok, rec = B.parse_eps(4, out)
    assert not ok and "no dielectric tensor" in rec["why"] and os.path.exists(os.path.join(out, "eps",
                                                                                         "eps_4.failed.json"))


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


def test_assemble_pins_only(tmp_path):
    """WP4: --tag a1 --pins_only fits the pins from the match set alone (no training labels yet) into pins.json; the
    full run later completes that record, keeping what was added to it, and only if the fit is the same."""
    import test_job19_assemble as T
    rng = np.random.default_rng(0)
    c, q, lab, e_int, F = T._inputs(tmp_path, rng)
    mono = {k: v for k, v in dict(np.load(os.path.join(lab, "match", "monomer.npz"))).items()
            if not k.startswith("vv10_")}
    mono["alpha"] = np.diag([9.98, 9.34, 9.62])
    np.savez(os.path.join(lab, "match", "monomer.npz"), **mono)
    train = os.path.join(lab, "train", "chunk_0000.npz")
    os.rename(train, train + ".aside")                      # the training labels not there yet
    a = SimpleNamespace(labels=lab, clusters=c, probes=q, data=str(tmp_path / "data"), xc=REVPBE0, basis="def2-qzvppd",
                        record=str(tmp_path / "results" / "e4_job19" / "pins.json"), tag="a1", pins_only=True)
    rec = J.run_assemble(a)
    path = tmp_path / "results" / "e4_a1" / "pins.json"
    assert rec["pins_only"] and abs(rec["fit"]["gamma"] - T.GAMMA) < 1e-5 and not (tmp_path / "data").exists()
    with pytest.raises(SystemExit):                         # never over itself
        J.run_assemble(a)
    r = json.load(open(path))
    r["d3"] = {"c6_OO_au": 12.3}                             # WP4 adds D3's C6
    json.dump(r, open(path, "w"))
    full = SimpleNamespace(**{**vars(a), "pins_only": False})
    with pytest.raises(SystemExit):                         # the full run needs the training labels
        J.run_assemble(full)
    os.rename(train + ".aside", train)
    J.run_assemble(full)
    r = json.load(open(path))
    assert not r["pins_only"] and r["d3"] == {"c6_OO_au": 12.3} and r["train_frames"] == 6
    assert sorted(os.listdir(tmp_path / "data")) == ["a1_clusters.npz", "a1_probes.npz", "a1_train.extxyz",
                                                     "a1_valid.extxyz"]
    with pytest.raises(SystemExit):                         # now complete: never again
        J.run_assemble(full)
    # a pins-only record whose fit differs in the last digit: the full run stops
    for f in os.listdir(tmp_path / "data"):
        os.remove(tmp_path / "data" / f)
    r["pins_only"] = True
    r["fit"]["gamma"] = r["fit"]["gamma"] * (1 + 1e-15) + 1e-16
    json.dump(r, open(path, "w"))
    with pytest.raises(SystemExit, match="not identical"):
        J.run_assemble(full)
    assert os.listdir(tmp_path / "data") == []


def test_d3(tmp_path):
    """WP3: four variants (zero, BJ, each with and without ATM) of revPBE0's D3 for clusters and a periodic cell; the
    gradient is the energy's; the monomer's C6 and C8 read back the two monomers' dispersion at long range."""
    pytest.importorskip("dftd3")
    from dftd3.interface import DispersionModel, ZeroDampingParam
    L = 9.0
    cell = np.concatenate([MONO + [x, y, z] for x in (0.5, 3.5, 6.5) for y in (0.5, 4.5) for z in (1.0, 5.0)])
    dimer = np.concatenate([MONO, MONO + [2.9, 0.3, 0.1]])
    items = [("monomer", MONO, None), ("dimer", dimer, None), ("cell/0", cell, np.eye(3) * L)]
    path, r = B.run_d3("match", str(tmp_path), items)
    assert list(r["variants"]) == ["zero", "zero_atm", "bj", "bj_atm"] and r["energy"].shape == (3, 4)
    assert np.all(r["energy"] < 0) and np.all(np.isfinite(r["gradient"]))
    assert not np.allclose(r["energy"][:, 0], r["energy"][:, 2])                  # zero and BJ differ
    g = r["gradient"][r["offsets"][1]:r["offsets"][2]]                             # the dimer's, (6, 4, 3)
    assert np.abs(g.sum(axis=0)).max() < 1e-10                                     # no net force
    h = 1e-4                                                                       # A: the gradient is the energy's
    plus, minus = dimer.copy(), dimer.copy()
    plus[3, 0] += h
    minus[3, 0] -= h
    _, rp = B.run_d3("match", str(tmp_path / "p"), [("monomer", MONO, None), ("dimer", plus, None)])
    _, rm = B.run_d3("match", str(tmp_path / "m"), [("monomer", MONO, None), ("dimer", minus, None)])
    num = (rp["energy"][1] - rm["energy"][1]) / (2 * h / B.BOHR)
    np.testing.assert_allclose(g[3, :, 0], num, rtol=1e-5, atol=1e-10)
    # the cell is periodic: a molecule moved by a lattice vector changes nothing
    c2 = cell.copy()
    c2[:3] += [L, 0, 0]
    _, r2 = B.run_d3("match", str(tmp_path / "c"), [("monomer", MONO, None), ("cell/0", c2, np.eye(3) * L)])
    np.testing.assert_allclose(r2["energy"][1], r["energy"][2], rtol=1e-10)
    # C6 and C8: two monomers far apart, no damping at that range, read back from them
    c6, c8 = r["monomer_c6"], r["monomer_c8"]
    assert np.allclose(c6, c6.T) and 30 < c6.sum() < 60 and np.allclose(c6[1, 1], c6[1, 2])
    R = 40.0 / B.BOHR
    P = MONO / B.BOHR
    two = np.concatenate([P, P + [R, 0, 0]])
    par = ZeroDampingParam(s6=1.0, s8=0.5, s9=0.0, rs6=1.0, rs8=1.0, alp=14.0)     # damped inside a molecule,
    # undamped at 40 A (undamped inside, each monomer's own energy is large and the difference all rounding)
    m2 = DispersionModel(np.array([8, 1, 1, 8, 1, 1]), two)
    m2.set_realspace_cutoff(disp2=400.0, disp3=40.0, cn=40.0)                     # past the default 60 bohr
    e = m2.get_dispersion(par, grad=False)["energy"] \
        - 2 * DispersionModel(np.array([8, 1, 1]), P).get_dispersion(par, grad=False)["energy"]
    rr = np.linalg.norm(two[:3, None] - two[None, 3:], axis=-1)
    np.testing.assert_allclose(e, -(c6 / rr ** 6 + 0.5 * c8 / rr ** 8).sum(), rtol=1e-8)
    assert os.path.exists(path) and "monomer_c_method" in np.load(path).files
    rec = json.loads(str(np.load(path)["monomer_d3"]))
    assert set(rec["c6_au"]) == {"O-O", "O-H", "H-H"} and rec["checks"]["pass"]
    assert np.isclose(rec["c6_au"]["O-O"] + 4 * rec["c6_au"]["O-H"] + 4 * rec["c6_au"]["H-H"], c6.sum())
    assert rec["damping"]["zero"]["s8"] == 0.792 and rec["damping"]["bj"]["s8"] == 1.7588
    assert rec["lsq"]["c6_max_rel_diff"] < 1e-6 and rec["lsq"]["c8_max_rel_diff"] < 1e-4
    assert max(json.loads(str(np.load(path)["params"]))["verified_max_diff"].values()) == 0.0


def test_pins(tmp_path):
    """WP4: D3's C6 and C8 added to the pins-only record; q_H checked against 0.50-0.62 e."""
    out = tmp_path / "a1"
    (out / "d3").mkdir(parents=True)
    rec = {"fit": {"q_H": 0.56, "gamma": 0.41, "esp_rel_rms": 0.06, "esp_rms_kcal_per_e": 1.2}, "pins_only": True}
    json.dump(rec, open(out / "pins.json", "w"))
    c6 = np.array([[10.4, 5.4, 5.4], [5.4, 3.1, 3.1], [5.4, 3.1, 3.1]])
    d3 = {"c6_au": {"O-O": 10.4, "O-H": 5.4, "H-H": 3.1}, "c6_molecule_au": 44.4, "checks": {"pass": True},
          "damping": {"zero": {"s6": 1.0, "s8": 0.792}, "bj": {"s6": 1.0, "s8": 1.7588}}}
    np.savez(out / "d3" / "match.npz", monomer_c6=c6, monomer_c8=c6 * 20, monomer_c_method=np.array("m"),
             dftd3_version=np.array("1.7.0"), monomer_d3=np.array(json.dumps(d3)))
    j19 = tmp_path / "j19.json"
    json.dump({"fit": {"q_H": 0.5577}}, open(j19, "w"))
    r = B.run_pins(str(out), str(j19))
    assert r["wp4_check"]["pass"] and r["d3"]["c6_molecule_au"] == 44.4 and r["pins_only"]
    assert r["d3"]["damping"]["bj"]["s8"] == 1.7588
    assert np.isclose(r["wp4_check"]["q_H_minus_job19"], 0.56 - 0.5577)
    assert json.load(open(out / "pins.json"))["d3"]["c6_au"]["H-H"] == 3.1
    rec["fit"]["q_H"] = 0.65
    json.dump(rec, open(out / "pins.json", "w"))
    assert not B.run_pins(str(out), str(j19))["wp4_check"]["pass"]


# ------------------------------------------------------------------------------------------- the training files (WP7)
VAR = ("zero", "zero_atm", "bj", "bj_atm")


def _d3_file(path, items, rng):
    """a WP3-like file: per structure four energies and gradients (random), its positions."""
    E = rng.normal(scale=1e-3, size=(len(items), len(VAR)))
    G = [rng.normal(scale=1e-4, size=(len(p), len(VAR), 3)) for _, p in items]
    off = np.concatenate([[0], np.cumsum([len(p) for _, p in items])])
    np.savez(path, keys=np.array([k for k, _ in items]), energy=E, gradient=np.concatenate(G), offsets=off,
             variants=np.array(VAR), positions=np.concatenate([np.asarray(p, float) for _, p in items]))
    return E, G


def test_wp7_d3_clusters(tmp_path):
    """WP7: WP3's D3 into assemble --tag a1's clusters and probes files, relative to the monomer as their energies
    are, forces = -gradient in the files' atom order; once (equal arrays leave the file alone, different ones stop);
    the revPBE0 fields untouched; positions that are not the structure's stop."""
    import test_job19_assemble as T
    rng = np.random.default_rng(3)
    c, q, lab, e_int, F = T._inputs(tmp_path, rng)
    mono = {k: v for k, v in dict(np.load(os.path.join(lab, "match", "monomer.npz"))).items()
            if not k.startswith("vv10_")}
    mono["alpha"] = np.diag([9.98, 9.34, 9.62])
    np.savez(os.path.join(lab, "match", "monomer.npz"), **mono)
    data = tmp_path / "data"
    J.run_assemble(SimpleNamespace(labels=lab, clusters=c, probes=q, data=str(data), xc=REVPBE0, basis="def2-qzvppd",
                                   record=str(tmp_path / "results" / "e4_job19" / "pins.json"), tag="a1"))
    z = np.load(data / "a1_clusters.npz")
    P = J.unragged(z["train_positions"], z["train_offsets"])
    n = np.array([len(p) // 3 for p in P])
    qq = np.load(data / "a1_probes.npz")
    off = qq["train_offsets"]
    Pp = [qq["train_positions"][off[i]:off[i + 1]] for i in range(len(off) - 1)]
    d3 = tmp_path / "d3"
    d3.mkdir()
    Et, Gt = _d3_file(d3 / "train.npz", [(f"train/{k}", p) for k, p in enumerate(P)], rng)
    Em, Gm = _d3_file(d3 / "match.npz", [("monomer", T.MONO), ("probe/0", Pp[0]), ("probe/1", Pp[1]),
                                         ("core/7", Pp[0][:-3])], rng)
    r = B.add_d3_clusters(str(data), str(d3), "a1")
    assert all(r.values())
    z = np.load(data / "a1_clusters.npz")
    for j, v in enumerate(VAR):
        np.testing.assert_allclose(z[f"train_{B.D3_NAME[v]}_energy"], Et[:, j] - n * Em[0, j], rtol=0, atol=1e-15)
        np.testing.assert_array_equal(z[f"train_{B.D3_NAME[v]}_forces"], -np.concatenate([g[:, j] for g in Gt]))
    np.testing.assert_allclose(z["train_energy"], e_int, atol=1e-12)          # revPBE0 without D3, as before
    assert "d3" in json.loads(str(z["meta"])) and z["train_d3bj_forces"].shape == z["train_forces"].shape
    p = np.load(data / "a1_probes.npz")
    np.testing.assert_allclose(p["train_d3zero_energy"], Em[1:3, 0] - 3 * Em[0, 0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(p["train_d3bj_atm_E_core"], [Em[3, 3] - 2 * Em[0, 3]] * 2, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(p["train_d3zero_F_core"], -np.concatenate([Gm[3][:, 0], Gm[3][:, 0]]))
    np.testing.assert_array_equal(p["train_d3bj_forces"], -np.concatenate([Gm[1][:, 2], Gm[2][:, 2]]))
    mt = os.path.getmtime(data / "a1_clusters.npz")
    assert not any(B.add_d3_clusters(str(data), str(d3), "a1").values())      # once
    assert os.path.getmtime(data / "a1_clusters.npz") == mt
    _d3_file(d3 / "train.npz", [(f"train/{k}", p) for k, p in enumerate(P)], np.random.default_rng(9))
    with pytest.raises(SystemExit, match="different"):
        B.add_d3_clusters(str(data), str(d3), "a1")
    _d3_file(d3 / "train.npz", [(f"train/{k}", p + 0.01) for k, p in enumerate(P)], rng)
    with pytest.raises(SystemExit, match="not the structure's"):
        B.add_d3_clusters(str(data), str(d3), "a1")


def _cells(rng, n_cells=3, L=9.0, s=1.4):
    base = np.concatenate([MONO + np.array(x) for x in ((1, 1, 1), (5, 1, 1), (1, 5, 5), (5, 5, 1))])
    pins = {"q_H": 0.55, "q_M": -1.10, "gamma": 0.41}
    C, true = {}, []
    for k in range(n_cells):
        P = base + rng.normal(scale=0.05, size=base.shape)
        X = P.reshape(-1, 3, 3)
        M = X[:, 0] + pins["gamma"] / 2 * (X[:, 1] + X[:, 2] - 2 * X[:, 0])
        model = (pins["q_H"] * (X[:, 1] + X[:, 2]) + pins["q_M"] * M).sum(0)
        t = s * model + rng.normal(scale=0.05, size=3)
        p_ion = rng.normal(scale=50.0, size=3)
        C[k] = {"positions": P, "cell": np.eye(3) * L, "energy_eV": 4 * -470.0 - 0.3 * k,
                "forces_eV_A": rng.normal(size=(12, 3)), "source": 2, "time_ps": 1.5 * k, "split": "train",
                "frame": 10 + k, "incar_revpbe_sha": "a", "incar_revpbe0_sha": "b", "lcalcpol": True,
                "dipole_ion_eA": p_ion, "dipole_elc_eA": t - p_ion + L * rng.integers(-3, 4, size=3)}
        true.append(t)
    return C, pins, np.array(true)


def test_wp7_cells(tmp_path):
    """WP7: the cells' file in E4's frame format, read by sseft.water.e4_structures: the interaction energy in hartree
    (E_cell - n E_monomer), forces in hartree/bohr, D3 relative to the monomer; the Berry-phase dipole on the branch
    nearest the scaled point-charge model; never over itself; an unclear branch stops; verify_wp7 passes."""
    pytest.importorskip("jax")
    from sseft.water import e4_structures
    rng = np.random.default_rng(5)
    C, pins, true = _cells(rng)
    d3 = tmp_path / "d3"
    d3.mkdir()
    Ec, Gc = _d3_file(d3 / "cells.npz", [(f"cell/{k}", C[k]["positions"]) for k in range(3)], rng)
    Em, _ = _d3_file(d3 / "match.npz", [("monomer", MONO)], rng)
    mono = dict(zip(VAR, Em[0]))
    path = str(tmp_path / "a1_cells.npz")
    kw = dict(cells=C, E_mono=-470.0, d3_path=str(d3 / "cells.npz"), d3_mono=mono, pins=pins, n_cells=3,
              incars=False)
    B.assemble_cells(path, **kw)
    S = e4_structures(path)
    assert len(S) == 3 and S[1].pbc and S[1].info["time_ps"] == 1.5
    assert abs(S[1].energy - (-0.3 / J.EV_PER_HARTREE)) < 1e-14
    np.testing.assert_allclose(S[2].forces, C[2]["forces_eV_A"] / J.EV_ANG_PER_HARTREE_BOHR, rtol=1e-14)
    np.testing.assert_allclose(S[0].positions * B.BOHR, C[0]["positions"], atol=1e-12)
    z = np.load(path)
    for j, v in enumerate(VAR):
        np.testing.assert_allclose(z[f"{B.D3_NAME[v]}_energy"], Ec[:, j] - 4 * Em[0, j], rtol=0, atol=1e-15)
        np.testing.assert_array_equal(z[f"{B.D3_NAME[v]}_forces"], -np.stack([g[:, j] for g in Gc]))
    np.testing.assert_allclose(z["dipole"], true, atol=1e-9)
    meta = json.loads(str(z["meta"]))
    assert abs(meta["dipole"]["s"] - 1.4) < 0.05 and meta["dipole"]["worst_lattice_lengths"] < 0.05
    np.testing.assert_allclose(z["site_q"], [0, 0.55, 0.55, -1.10])
    assert list(z["cell_index"]) == [0, 1, 2] and list(z["split"]) == ["train"] * 3
    with pytest.raises(SystemExit, match="exists"):
        B.assemble_cells(path, **kw)
    rec = B.verify_wp7(path, data=str(tmp_path / "no_data"), tag="a1", d3dir=str(d3), C=C, E_mono=-470.0)
    assert rec["cells"]["frames"] == 3 and rec["cells"]["dipole"]
    C[0]["dipole_elc_eA"] = C[0]["dipole_elc_eA"] + np.array([4.5, 0.0, 0.0])    # half a lattice length off
    with pytest.raises(SystemExit, match="branch"):
        B.assemble_cells(str(tmp_path / "b.npz"), **kw)


def test_wp7_files(monkeypatch):
    """WP7's files themselves, once `e4_a1.py assemble` has written them on Niflheim: they load and agree with the
    per-item files."""
    if not os.path.exists(os.path.join(REPO, B.WP7["cells"])) or not os.path.exists(os.path.join(REPO, B.MONOMER_OUTCAR)):
        pytest.skip("WP7's files (or A0's monomer OUTCAR) are not here")
    pytest.importorskip("jax")
    monkeypatch.chdir(REPO)
    rec = B.verify_wp7()
    assert rec["cells"]["frames"] == 210 and rec["cells"]["atoms"] == 192
