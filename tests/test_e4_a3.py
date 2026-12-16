"""Phase A, A3 (scripts/e4_a3.py, run_e4_a3_*.sh): the test labels' code, before the registration.  The registration
guard (a git repository in tmp_path whose note is a draft, then registered in the working copy, then committed), the
INCARs against A1's, WP5's, A0's and the T5 dry run's, the slabs' gap, section 5's frames, the parsers and the
assembled files on synthetic OUTCARs and labels (no VASP, no PySCF run), the PySCF command against A1's, and the batch
scripts (bash -n; the VASP body end to end with a fake VASP)."""
import json
import os
import shlex
import shutil
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import e4_a0 as A                                         # noqa: E402
import e4_a1 as A1                                        # noqa: E402
import e4_a2 as A2                                        # noqa: E402
import e4_a3 as T                                         # noqa: E402

L64 = 12.42
# the draft's first lines as they stand before the registration (notes/e4-a2-registration.md, 9-10 Dec)
DRAFT = """# Phase A, A2a: the registration of the neutral battery — DRAFT

*Draft of 9 Dec 2026, the planning session, for Vadic. **Not registered.** It is registered by the commit that turns
this line into "Registered <date>" after §10's list is done; that commit's time is the registration. Until then
anything here can change; after it, nothing in §§2–8 changes, and anything added later is labelled exploratory.*

## 1. What A2 is

The tests. Registered 1 Jan 2020 (a date below the first lines does not count).
"""
_OLD = DRAFT.split("\n\n")[1].split(" after it,")[0]          # the italic lines up to "anything here can change;"
REGISTERED = DRAFT.replace("— DRAFT", "— Registered 11 Dec 2026").replace(
    _OLD, "*Registered 11 Dec 2026 by this commit (drafted 9 Dec). The gate (section 8) is not registered;")


# ------------------------------------------------------------------------------------------------------- helpers
def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True,
                   capture_output=True)


def _repo(tmp_path, text=DRAFT):
    """a git repository holding the note, committed."""
    r = tmp_path / "repo"
    (r / "notes").mkdir(parents=True)
    (r / "notes" / "e4-a2-registration.md").write_text(text)
    _git(r, "init", "-q")
    _git(r, "add", "notes")
    _git(r, "commit", "-q", "-m", "draft")
    return str(r)


def _register(repo, commit=True):
    open(os.path.join(repo, T.REGISTRATION), "w").write(REGISTERED)
    if commit:
        _git(repo, "commit", "-q", "-am", "Registered")


def _molecules(rng, n, L):
    """n whole molecules, every O inside [0, L)^3 (E4's frames), H within a bond of it."""
    O = rng.uniform(0, L, size=(n, 3))
    u = rng.normal(size=(n, 2, 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    return np.concatenate([O[:, None], O[:, None] + 0.9572 * u], axis=1).reshape(3 * n, 3)


SYNTH = {"test_n64": (30, 64, L64, 1000), "train_n64": (40, 64, L64, 0)}


def _frames(tmp_path, short=None):
    """synthetic frame files; time_ps = an offset per file + the frame, so a unit's frame can be told."""
    rng = np.random.default_rng(3)
    d = tmp_path / "data"
    d.mkdir(exist_ok=True)
    files = {}
    for key, (nf, nm, L, t0) in SYNTH.items():
        nf = nf - 1 if key == short else nf
        P = np.stack([_molecules(rng, nm, L) for _ in range(nf)])
        files[key] = str(d / f"{key}.npz")
        np.savez(files[key], positions=P, cell=np.eye(3) * L, time_ps=t0 + np.arange(nf, dtype=float),
                 source=np.full(nf, 3))
    return files


def _pot(tmp_path):
    for el in ("O_h", "H_h"):
        d = tmp_path / "pot" / el
        d.mkdir(parents=True)
        (d / "POTCAR").write_text(f"  PAW_PBE {el}\n   TITEL  = PAW_PBE {el} 2021\n   ENMAX  =  700.0; ENMIN\n")
    return str(tmp_path / "pot")


def _keep_read(tmp_path, keep=True):
    p = tmp_path / ("read_keep.json" if keep else "read_drop.json")
    p.write_text(json.dumps({"converged": True, "chi_check": keep, "torque_signal_over_noise": 7.0}))
    return str(p)


def _outcar(E, F_ours, steps=20, converged=True, done=True, pol=False, dip=None, eps=None, first=None):
    """a synthetic OUTCAR: forces given in our atom order and written in VASP's; first = (E, F) printed before (an
    LCALCEPS run's ground state), dip the dipole correction's dipole, eps a dielectric tensor."""
    o = A.vasp_order(len(F_ours))
    block = lambda e, F: [f"  free  energy   TOTEN  =  {e:.8f} eV",                                    # noqa: E731
                          " POSITION                                       TOTAL-FORCE (eV/Angst)",
                          " " + "-" * 83] + [f"      0.00000      0.00000      0.00000    {f[0]:.6f}  {f[1]:.6f}  "
                                             f"{f[2]:.6f}" for f in F[o]] + [" " + "-" * 83]
    lines = [" running   12 mpi-ranks, on    1 nodes"]
    if pol:
        lines.append("   LCALCPOL =      T    calculate macroscopic polarization")
    lines += ["      LOOP:  cpu time   100.0000: real time   100.0000"] * steps
    lines.append("------------------------ aborting loop because EDIFF is reached ---------------------------"
                 if converged else "------------------------ aborting loop EDIFF was not reached (unconverged) ----")
    if dip is not None:
        lines.append(f" dipolmoment           {dip[0]:.6f}     {dip[1]:.6f}     {dip[2]:.6f} electrons x Angstroem")
    if first is not None:
        lines += block(*first)
    lines += block(E, F_ours)
    if eps is not None:
        lines += [" MACROSCOPIC STATIC DIELECTRIC TENSOR (including local field effects in DFT)", " " + "-" * 54]
        lines += ["   " + "  ".join(f"{x:.6f}" for x in row) for row in eps] + [" " + "-" * 54]
    if pol:
        lines += ["            Ionic dipole moment: p[ion]=(    -12.34567     0.12345    50.00000 ) electrons Angst",
                  " Total electronic dipole moment: p[elc]=(     1.00000    -2.50000     3.25000 ) electrons Angst"]
    if done:
        lines += ["                  General timing and accounting informations for this job:",
                  "                            Elapsed time (sec):     3600.000",
                  "                   Maximum memory used (kb):     5018176."]
    return "\n".join(lines) + "\n"


def _d3_file(path, keys, positions, rng):
    """a WP3-like D3 file (e4_a1.run_d3's format): four variants' energies and gradients, the positions."""
    var = ("zero", "zero_atm", "bj", "bj_atm")
    E = rng.normal(scale=1e-3, size=(len(keys), 4))
    G = [rng.normal(scale=1e-4, size=(len(p), 4, 3)) for p in positions]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, keys=np.array(keys), energy=E, gradient=np.concatenate(G),
             offsets=np.concatenate([[0], np.cumsum([len(p) for p in positions])]), variants=np.array(var),
             positions=np.concatenate([np.asarray(p, float) for p in positions]))
    return E, G


MONO_D3 = {"zero": 1e-4, "zero_atm": 1e-4, "bj": 2e-4, "bj_atm": 2e-4}
PINS = {"q_H": 0.5532, "q_M": -1.1064, "gamma": 0.4072}


# ------------------------------------------------------------------------------------------------------- the guard
def test_registered_text():
    assert "Not registered" not in REGISTERED and "DRAFT" not in REGISTERED
    assert T.registered_text(DRAFT) == (False, "its first lines say DRAFT")
    assert T.registered_text(REGISTERED) == (True, "Registered 11 Dec 2026")
    assert not T.registered_text(DRAFT.replace("— DRAFT", ""))[0]                       # still "Not registered."
    quoted = DRAFT.replace("— DRAFT", "").replace("**Not registered.** ", "")
    assert T.registered_text(quoted)[1] == 'its first lines do not say "Registered <date>"'  # the draft's own quote
    assert T.registered_text("# A2a — Registered 2026-12-11\n\n## 1\n")[0]
    assert T.registered_text("# A2a\n\n*Registered on 11 December 2026.*\n")[0]
    assert not T.registered_text("# A2a — DRAFT\n\n*Registered 11 Dec 2026*\n")[0]       # both: still a draft
    assert not T.registered_text("# A2a\n\n## 1\nRegistered 11 Dec 2026\n")[0]          # not in its first lines


def test_guard_refuses_until_committed(tmp_path):
    """every command on a test structure refuses while the note is a draft, and while it is registered in the working
    copy only; once committed, inputs are written and carry the registration's commit.  --dry never asks."""
    repo = _repo(tmp_path)
    files, pot, out = _frames(tmp_path), _pot(tmp_path), str(tmp_path / "out")
    r = T.registration(repo)
    assert not r["registered"] and "DRAFT" in r["why"]
    for which in T.TEST_VASP:
        with pytest.raises(SystemExit, match="REFUSED"):
            T.write_inputs(which, 0, out, pot, files, repo, field=0.03, dry_read=_keep_read(tmp_path))
        with pytest.raises(SystemExit, match="REFUSED"):
            T.parse_unit(which, 0, out, repo)
    for which in T.TEST_VASP:
        with pytest.raises(SystemExit, match="REFUSED"):
            T.assemble_vasp(which, out, repo)
    for which in T.PYSCF_SETS:
        with pytest.raises(SystemExit, match="REFUSED"):
            T.run_pyscf_label(which, 0, repo=repo, out=out, run=False)
        with pytest.raises(SystemExit, match="REFUSED"):
            T.assemble_pyscf(which, out, repo, items=[])
    for which in T.D3_SETS:
        with pytest.raises(SystemExit, match="REFUSED"):
            T.run_d3(which, out, repo, files)
    assert not os.path.exists(out)                                                       # nothing written
    rec = T.write_inputs("t4", 0, out, pot, files, repo, dry=True)                      # exempt: --dry
    assert rec["key"] == "train_n64" and rec["registration"] is None
    assert sorted(os.listdir(os.path.join(out, "vasp"))) == ["dry_t4"]
    _register(repo, commit=False)
    r = T.registration(repo)
    assert not r["registered"] and "working copy only" in r["why"]
    with pytest.raises(SystemExit, match="REFUSED"):
        T.write_inputs("t3a", 0, out, pot, files, repo)
    _git(repo, "commit", "-q", "-am", "Registered")
    r = T.registration(repo)
    head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert r["registered"] and r["commit"] == head and r["why"] == "Registered 11 Dec 2026"
    rec = T.write_inputs("t3a", 0, out, pot, files, repo)
    assert rec["registration"]["commit"] == head
    assert json.load(open(os.path.join(out, "vasp", "t3a", "unit_0", "unit.json")))["registration"]["commit"] == head
    open(os.path.join(repo, T.REGISTRATION), "w").write(DRAFT)                           # turned back: refused again
    with pytest.raises(SystemExit, match="REFUSED"):
        T.write_inputs("t3a", 1, out, pot, files, repo)


# ------------------------------------------------------------------------------------------------------- the INCARs
def _written(out, tag, k):
    d = os.path.join(out, "vasp", tag, f"unit_{k}")
    return {f: open(os.path.join(d, f)).read() for f in os.listdir(d) if f != "unit.json"}


def test_incars_against_a1_wp5_a0_and_the_dry_run(tmp_path):
    repo = _repo(tmp_path, REGISTERED)
    files, pot, out = _frames(tmp_path), _pot(tmp_path), str(tmp_path / "out")
    keep = _keep_read(tmp_path)
    diff = lambda a, b: set(T.incar_diff(a, b))                                          # noqa: E731
    g1, h1 = A1.cell_incars(0, True)                                                     # A1's cells
    for which, k, n in (("t3b64", 0, 64), ("t3b64", 29, 64)):
        T.write_inputs(which, k, out, pot, files, repo)
        w = _written(out, which, k)
        assert w["stages.list"] == "revpbe gam -\nrevpbe0 gam revpbe\n"
        extra = set() if n == 64 else {"NBANDS"}
        assert diff(w["INCAR.revpbe"], g1) == {"SYSTEM"} | extra
        assert diff(w["INCAR.revpbe0"], h1) == {"SYSTEM"} | extra
        assert T.incar_tags(w["INCAR.revpbe0"])["NBANDS"] == str(4 * n + 16)
        assert w["KPOINTS"] == A.GAMMA and w["POTCAR"].index("O_h") < w["POTCAR"].index("H_h")
        pos = w["POSCAR"].splitlines()
        assert pos[5].split() == ["O", "H"] and pos[6].split() == [str(n), str(2 * n)]
    for tag in ("ENCUT", "PREC", "GGA", "PRECFOCK", "ALGO", "AEXX", "LHFCALC", "ISTART", "LCALCPOL"):
        assert tag in T.incar_tags(_written(out, "t3b64", 0)["INCAR.revpbe0"])
    t = T.incar_tags(_written(out, "t3b64", 0)["INCAR.revpbe0"])
    assert (t["ENCUT"], t["PREC"], t["GGA"], t["PRECFOCK"], t["ALGO"], t["AEXX"]) == ("1000", "Accurate", "RE",
                                                                                        "Normal", "Normal", "0.25")
    T.write_inputs("t3a", 3, out, pot, files, repo)                                      # WP5's
    w = _written(out, "t3a", 3)
    assert w["stages.list"] == "eps std -\n" and diff(w["INCAR.eps"], A1.eps_incar(0)) == {"SYSTEM"}
    assert "LCALCEPS = .TRUE." in w["INCAR.eps"] and "ISTART" not in w["INCAR.eps"]
    a0 = T.a0_slab_incars()                                                              # A0's slab
    T.write_inputs("t4", 0, out, pot, files, repo)
    w = _written(out, "t4", 0)
    assert w["stages.list"] == "gga gam -\nf0 gam gga\nf1 gam f0\n"
    assert T.incar_diff(w["INCAR.f0"], a0["slab_f0"]).keys() == {"SYSTEM", "ISTART"}
    assert T.incar_diff(w["INCAR.f1"], a0["slab_f1"]) == {"SYSTEM": (T.incar_tags(w["INCAR.f1"])["SYSTEM"], "slab_f1"),
                                                          "LWAVE": (".TRUE.", ".FALSE.")}
    hybrid = {"LHFCALC", "AEXX", "AGGAX", "AGGAC", "ALDAC", "TIME", "PRECFOCK"}
    assert diff(w["INCAR.gga"], a0["slab_f0"]) == {"SYSTEM"} | hybrid
    assert all(v[0] is None for k, v in T.incar_diff(w["INCAR.gga"], a0["slab_f0"]).items() if k in hybrid)
    for s, fld in (("gga", "0.0000"), ("f0", "0.0000"), ("f1", "0.1000")):
        t = T.incar_tags(w[f"INCAR.{s}"])
        assert (t["LDIPOL"], t["IDIPOL"], t["DIPOL"], t["EFIELD"]) == (".TRUE.", "3", "0.5 0.5 0.5", fld)
    T.write_inputs("t4", 9, out, pot, files, repo)
    assert _written(out, "t4", 9)["stages.list"] == "gga gam -\nf0 gam gga\n"            # T4a: zero field only
    T.write_inputs("t5", 2, out, pot, files, repo, field=0.03, dry_read=keep)            # the dry run's
    w = _written(out, "t5", 2)
    assert w["stages.list"] == "field std -\n" and diff(w["INCAR.field"], A2.dry_incar(0.03)) == {"SYSTEM"}
    assert T.incar_tags(w["INCAR.field"])["EFIELD_PEAD"] == "0.0 0.0 0.0300"
    for bad in (dict(field=None, dry_read=keep), dict(field=0.06, dry_read=keep), dict(field=0.0, dry_read=keep),
                dict(field=0.03, dry_read=str(tmp_path / "none.json")),
                dict(field=0.03, dry_read=_keep_read(tmp_path, keep=False))):
        with pytest.raises(SystemExit):
            T.write_inputs("t5", 3, out, pot, files, repo, **bad)
    T.write_inputs("t5", 2, out, pot, files, repo, field=0.03, dry_read=keep)            # the same again: kept
    with pytest.raises(SystemExit, match="differ"):                                      # another field: refused
        T.write_inputs("t5", 2, out, pot, files, repo, field=0.04, dry_read=keep)
    T.write_inputs("t5", 2, out, pot, files, repo, field=0.04, dry_read=keep, replace=True)
    assert os.path.exists(os.path.join(out, "vasp", "t5", "unit_2", "INCAR.field.prev"))


# -------------------------------------------------------------------------------------------------- the slabs' gap
def test_slab_geometry_has_the_gap(tmp_path):
    files = _frames(tmp_path)
    F = T.load_frames("test_n64", files)
    for k, d in enumerate(T.unit_defs("t4")):
        u = T.unit_structure("t4", k, files)
        g = d["gap"]
        P0 = F["positions"][d["frame"]]
        assert np.allclose(u["cell"], np.diag([L64, L64, L64 + g]))
        np.testing.assert_allclose(u["positions"], P0 + [0, 0, g / 2])                   # A0's: moved up by half
        zO = u["positions"][0::3, 2]
        assert zO.min() >= g / 2 and zO.max() < L64 + g / 2                               # the slab in the middle
        assert (zO.min() + u["cell"][2, 2]) - zO.max() >= g                               # the O layers' vacuum
        assert np.allclose(u["positions"].reshape(-1, 3, 3).mean(1)[:, :2], P0.reshape(-1, 3, 3).mean(1)[:, :2])
    assert [d["gap"] for d in T.unit_defs("t4")] == [15.0] * 8 + [9.0, 24.0, 9.0, 24.0]
    with pytest.raises(SystemExit):                                                       # A0's slab: orthorhombic
        T.slab(np.zeros((3, 3)), [[L64, 1.0, 0], [0, L64, 0], [0, 0, L64]], 15.0)
    repo = _repo(tmp_path, REGISTERED)
    out = str(tmp_path / "out")
    T.write_inputs("t4", 9, out, _pot(tmp_path), files, repo)                            # frame 3 at 24 A
    cell = T._poscar_cell(os.path.join(out, "vasp", "t4", "unit_9", "POSCAR"))
    assert np.allclose(cell, np.diag([L64, L64, L64 + 24.0]))


# ------------------------------------------------------------------------------------------- section 5's frames
def test_frame_selection(tmp_path):
    defs = {w: [(d["key"], d["frame"]) for d in T.unit_defs(w)] for w in T.VASP_SETS}
    assert defs["t3a"] == [("test_n64", j) for j in range(10)]                           # "the first 10"
    assert defs["t3b64"] == [("test_n64", j) for j in range(30)]                         # all 30
    assert T.VASP_SETS == T.TEST_VASP == ("t3a", "t3b64", "t4", "t5", "t5p")             # T3b at 128 dropped (s. 7)
    assert "t3b128" not in T.D3_SETS and not any("128" in k for k in T.FILES)
    t4 = T.unit_defs("t4")
    assert [(d["frame"], d["gap"], d["fields"]) for d in t4[:8]] == [(j, 15.0, (0.0, 0.1)) for j in range(8)]
    assert [(d["frame"], d["gap"], d["fields"]) for d in t4[8:]] == [(3, 9.0, (0.0,)), (3, 24.0, (0.0,)),
                                                                      (2, 9.0, (0.0,)), (2, 24.0, (0.0,))]
    assert {d["frame"] for d in t4[8:]} <= {d["frame"] for d in t4[:8]}                  # 2 of those 8
    assert {d["frame"] for d in t4[8:]} == set(A2.T4A_FRAMES)                             # the effect-size job's
    assert sum(len(T.stages("t4", {**d, "unit": k, "n_mol": 64})) - 1 for k, d in enumerate(t4)) == 20   # revPBE0 runs
    assert defs["t5"] == defs["t3a"] and len(defs["t5"]) == 10
    assert defs["t5p"] == [("test_n64", j) for j in range(10, 20)]                     # T5′: cells no field run saw
    files = _frames(tmp_path)
    for which in T.VASP_SETS:                                                            # the right file and frame
        for k, (key, j) in enumerate(defs[which]):
            u = T.unit_structure(which, k, files)
            assert u["time_ps"] == SYNTH[key][3] + j and u["n_mol"] == SYNTH[key][1]
            assert u["split"] == key.split("_")[0] and u["key"] == key
    hidden = {**files, "test_n64": "/no/such.npz"}
    assert T.unit_structure("t4", 9, hidden, dry=True)["key"] == "train_n64"              # --dry: training frames
    assert [T.unit_structure("t3b64", k, hidden, dry=True)["time_ps"] for k in (0, 29)] == [0, 29]
    with pytest.raises(SystemExit):
        T.unit_structure("t3a", 10, files)
    (tmp_path / "x").mkdir()
    short = _frames(tmp_path / "x", short="test_n64")
    with pytest.raises(SystemExit, match="29 frames"):                                   # section 5's 30, or nothing
        T.unit_structure("t3b64", 0, short)


# ------------------------------------------------------------------------------------------- parsing and assembly
def _run_unit(out, tag, k, outcars):
    d = os.path.join(out, "vasp", tag, f"unit_{k}")
    for s, text in outcars.items():
        open(os.path.join(d, f"OUTCAR.{s}"), "w").write(text)


def test_parse_and_assemble_vasp(tmp_path):
    """T3b, T3a, T4 and T5 parsed from synthetic OUTCARs and assembled: energies in hartree relative to the VASP
    monomer, forces in hartree/bohr in our order, T3a's ground state, the slabs' dipoles, T5's zero-field forces from
    T3a and T3b; a unit that did not converge fails; D3 added to a file written without it, and nothing else."""
    repo = _repo(tmp_path, REGISTERED)
    files, pot, out = _frames(tmp_path), _pot(tmp_path), str(tmp_path / "out")
    rng = np.random.default_rng(5)
    Em = -14.2
    F = {k: rng.normal(size=(192, 3)) for k in range(4)}
    for k in (0, 1, 2):
        T.write_inputs("t3b64", k, out, pot, files, repo)
        _run_unit(out, "t3b64", k, {"revpbe": _outcar(-900.0 - k, F[3]),
                                    "revpbe0": _outcar(-1000.0 - k, F[k], pol=True, converged=k != 2)})
    assert T.parse_unit("t3b64", 0, out, repo)[0] and T.parse_unit("t3b64", 1, out, repo)[0]
    ok, rec = T.parse_unit("t3b64", 2, out, repo)
    assert not ok and "EDIFF never reached" in rec["why"][0]
    assert os.path.exists(os.path.join(out, "t3b64", "unit_2.failed.json"))
    u0 = T.load_units("t3b64", out)[0]
    np.testing.assert_allclose(u0["revpbe0_forces_eV_A"], F[0], atol=1e-6)               # our order
    np.testing.assert_allclose(u0["positions"], T.unit_structure("t3b64", 0, files)["positions"], atol=1e-9)
    assert float(u0["hours"]) == 2.0 and str(u0["registration_commit"])
    with pytest.raises(SystemExit, match="not parsed"):
        T.assemble_vasp("t3b64", out, repo, E_mono=Em, d3_mono=MONO_D3, pins=PINS)
    path, st = T.assemble_vasp("t3b64", out, repo, prefix=2, E_mono=Em, d3_mono=MONO_D3, pins=PINS)
    a = np.load(path)
    assert st == "written" and not bool(a["d3_included"]) and a["positions"].shape == (2, 192, 3)
    np.testing.assert_allclose(a["energy"], [(-1000.0 - 64 * Em) / T.EV_PER_HARTREE,
                                             (-1001.0 - 64 * Em) / T.EV_PER_HARTREE], rtol=0, atol=1e-12)
    np.testing.assert_allclose(a["forces"][1], F[1] / T.EV_ANG_PER_HARTREE_BOHR, atol=1e-7)
    np.testing.assert_allclose(a["dipole_ion"][0], [-12.34567, 0.12345, 50.0])
    assert np.allclose(a["cell"], np.eye(3) * L64) and list(a["split"]) == ["test", "test"]
    keys = ["unit/0", "unit/1"]
    E3, G3 = _d3_file(os.path.join(out, "d3", "t3b64.npz"), keys, [a["positions"][0], a["positions"][1]], rng)
    path, st = T.assemble_vasp("t3b64", out, repo, prefix=2, E_mono=Em, d3_mono=MONO_D3, pins=PINS)
    a = np.load(path)
    assert st == "d3 added" and bool(a["d3_included"])
    np.testing.assert_allclose(a["d3zero_energy"], E3[:, 0] - 64 * MONO_D3["zero"], atol=1e-15)
    np.testing.assert_allclose(a["d3zero_forces"][1], -G3[1][:, 0], atol=1e-15)
    assert T.assemble_vasp("t3b64", out, repo, prefix=2, E_mono=Em, d3_mono=MONO_D3, pins=PINS)[1] == "unchanged"
    with pytest.raises(SystemExit, match="nothing is overwritten"):
        T.assemble_vasp("t3b64", out, repo, prefix=2, E_mono=Em + 1, d3_mono=MONO_D3, pins=PINS)
    # T3a: the tensor, and the ground state (the first TOTEN and forces; the last are a field step's)
    eps = np.array([[1.7167, -0.0002, 0.0053], [-0.0001, 1.7163, 0.0041], [0.0052, 0.0040, 1.7168]])
    T.write_inputs("t3a", 0, out, pot, files, repo)
    _run_unit(out, "t3a", 0, {"eps": _outcar(-1180.9, F[3], steps=83, eps=eps, first=(-1180.2, F[0]))})
    assert T.parse_unit("t3a", 0, out, repo)[0]
    path, _ = T.assemble_vasp("t3a", out, repo, prefix=1, E_mono=Em)
    a = np.load(path)
    np.testing.assert_allclose(a["eps_inf"][0], eps)
    np.testing.assert_allclose(a["eps_iso"], [np.trace(eps) / 3])
    np.testing.assert_allclose(a["ground_energy"], [(-1180.2 - 64 * Em) / T.EV_PER_HARTREE], atol=1e-12)
    np.testing.assert_allclose(a["ground_forces"][0], F[0] / T.EV_ANG_PER_HARTREE_BOHR, atol=1e-7)
    T.write_inputs("t3a", 1, out, pot, files, repo)
    _run_unit(out, "t3a", 1, {"eps": _outcar(-1180.9, F[3], steps=83)})
    assert "OUTCAR.eps: no dielectric tensor" in T.parse_unit("t3a", 1, out, repo)[1]["why"]
    # T4: the slab's dipoles, dmu_z; T4a's unit has no field run
    T.write_inputs("t4", 0, out, pot, files, repo)
    _run_unit(out, "t4", 0, {"gga": _outcar(-950.0, F[3]), "f0": _outcar(-990.0, F[0], dip=(0.01, 0.02, 1.25)),
                             "f1": _outcar(-991.0, F[1], dip=(0.01, 0.02, 1.625), steps=77)})
    assert T.parse_unit("t4", 0, out, repo)[0]
    T.write_inputs("t4", 1, out, pot, files, repo)
    _run_unit(out, "t4", 1, {"gga": _outcar(-950.0, F[3]), "f0": _outcar(-990.0, F[0])})   # no dipole: failed
    assert "OUTCAR.f0: no dipole (LDIPOL)" in T.parse_unit("t4", 1, out, repo)[1]["why"]
    path, _ = T.assemble_vasp("t4", out, repo, prefix=1, E_mono=Em, d3_mono=MONO_D3)
    a = np.load(path)
    np.testing.assert_allclose(a["dmu_z"], [0.375])
    np.testing.assert_allclose(a["gap"], [15.0])
    assert a["cell"].shape == (1, 3, 3) and a["cell"][0, 2, 2] == L64 + 15.0 and a["field"][0] == 0.1
    np.testing.assert_allclose(a["energy_f1"], [(-991.0 - 64 * Em) / T.EV_PER_HARTREE], atol=1e-12)
    # T5: the field run, with the same cells' zero-field forces from T3a (vasp_std) and T3b (vasp_gam)
    T.write_inputs("t5", 0, out, pot, files, repo, field=0.03, dry_read=_keep_read(tmp_path))
    _run_unit(out, "t5", 0, {"field": _outcar(-1000.3, F[2], pol=True)})
    assert T.parse_unit("t5", 0, out, repo)[0]
    path, _ = T.assemble_vasp("t5", out, repo, prefix=1, E_mono=Em, d3_mono=MONO_D3)
    a = np.load(path)
    assert a["field"][0] == 0.03
    np.testing.assert_allclose(a["forces"][0], F[2] / T.EV_ANG_PER_HARTREE_BOHR, atol=1e-7)
    np.testing.assert_allclose(a["forces_zero_std"][0], F[0] / T.EV_ANG_PER_HARTREE_BOHR, atol=1e-7)
    np.testing.assert_allclose(a["forces_zero_gam"][0], F[0] / T.EV_ANG_PER_HARTREE_BOHR, atol=1e-7)
    s = T.status(out, repo, str(tmp_path / "labels"))                                     # counts, never a value
    assert "t3b64: 2 of 30 done, failed [2]" in s and "REGISTERED" in s and "-1000" not in s


def test_t5p_needs_its_own_registration_and_reads_its_zero_run(tmp_path):
    """T5′ (16 Dec 2026): test_n64 frames 10-19, refused while only A2a's note is registered, and while its own is
    written but not committed; two stages from T5's INCAR, the zero-field one without the field's two tags; parsed and
    assembled with F(0) from its own zero-field run, T3b's carried beside (NaN where not parsed)."""
    repo = _repo(tmp_path, REGISTERED)
    files, pot, out = _frames(tmp_path), _pot(tmp_path), str(tmp_path / "out")
    keep = _keep_read(tmp_path)
    with pytest.raises(SystemExit, match="e4-a3-t5p-registration.md is missing"):
        T.write_inputs("t5p", 0, out, pot, files, repo, field=0.03, dry_read=keep)
    open(os.path.join(repo, T.REGISTRATION_T5P), "w").write(
        "# T5′ — Registered 16 Dec 2026\n\n*Registered 16 Dec 2026 by this commit.*\n\n## 1. The test\n")
    with pytest.raises(SystemExit, match="in no commit"):
        T.write_inputs("t5p", 0, out, pot, files, repo, field=0.03, dry_read=keep)
    assert not os.path.exists(os.path.join(out, "vasp", "t5p"))                          # nothing written
    _git(repo, "add", "notes")
    _git(repo, "commit", "-q", "-m", "T5′ registered")
    rec = T.write_inputs("t5p", 0, out, pot, files, repo, field=0.03, dry_read=keep)
    assert rec["frame"] == 10 and rec["registration"]["t5p"]["registered"] and rec["field_pead_V_A"] == 0.03
    w = _written(out, "t5p", 0)
    assert w["stages.list"] == "zero std -\nfield std -\n"
    assert set(T.incar_diff(w["INCAR.zero"], w["INCAR.field"])) == {"SYSTEM", "EFIELD_PEAD", "LPEAD_RELAX"}
    assert set(T.incar_diff(w["INCAR.field"], A2.dry_incar(0.03))) == {"SYSTEM"}           # T5's, exactly
    rng = np.random.default_rng(11)
    Em, F0, F1 = -14.2, rng.normal(size=(192, 3)), rng.normal(size=(192, 3))
    _run_unit(out, "t5p", 0, {"zero": _outcar(-1000.0, F0, pol=True), "field": _outcar(-1000.3, F1, pol=True)})
    assert T.parse_unit("t5p", 0, out, repo)[0]
    path, _ = T.assemble_vasp("t5p", out, repo, prefix=1, E_mono=Em, d3_mono=MONO_D3)
    a = np.load(path)
    assert a["field"][0] == 0.03 and a["frame"][0] == 10
    np.testing.assert_allclose(a["forces"][0], F1 / T.EV_ANG_PER_HARTREE_BOHR, atol=1e-7)
    np.testing.assert_allclose(a["forces_zero"][0], F0 / T.EV_ANG_PER_HARTREE_BOHR, atol=1e-7)
    np.testing.assert_allclose(a["energy_zero"], [(-1000.0 - 64 * Em) / T.EV_PER_HARTREE], atol=1e-12)
    assert np.isnan(a["forces_zero_gam"]).all()


# ----------------------------------------------------------------------------------------------------------- PySCF
def test_pyscf_command_is_a1s(tmp_path):
    """job 19's labeller at A1's settings, as run_e4_a1_label.sh ran it, into results/e4_a3/labels; the set's shards,
    chunk and backend; only the test sets; guarded."""
    text = open(os.path.join(REPO, "run_e4_a1_label.sh")).read()
    line = text[text.index("python -u scripts/e4_job19.py label"):].split("\nSTATUS")[0]
    cmd = shlex.split(line.replace("\\\n", " "))
    a1 = {cmd[i]: cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i] in ("--xc", "--basis", "--grid", "--conv_tol")}
    assert len(a1) == 4
    for which in T.PYSCF_SETS:
        argv = T.pyscf_argv(which, 1, python="python")
        got = {argv[i]: argv[i + 1] for i in range(len(argv) - 1) if argv[i].startswith("--")}
        assert {k: got[k] for k in a1} == a1                                              # A1's settings exactly
        assert float(got["--conv_tol"]) == 1e-9 and got["--auxbasis"] == "def2-universal-jkfit"
        assert got["--set"] == which and got["--out_dir"] == "results/e4_a3/labels"
        assert got["--shard"] == f"1/{T.SHARDS[which]}" and got["--chunk"] == str(T.CHUNK[which])
        assert argv[2:4] == [os.path.join("scripts", "e4_job19.py"), "label"]
    assert T.pyscf_argv("test_large", 0)[T.pyscf_argv("test_large", 0).index("--backend") + 1] == "gpu"   # D4
    assert T.pyscf_argv("test_medium", 0)[T.pyscf_argv("test_medium", 0).index("--backend") + 1] == "cpu"
    for bad in (("match", 0), ("train", 0), ("test_small", 2), ("test_medium", -1)):
        with pytest.raises(SystemExit):
            T.pyscf_argv(*bad)
    repo = _repo(tmp_path, REGISTERED)
    rec = T.run_pyscf_label("test_medium", 5, repo=repo, out=str(tmp_path / "out"), run=False)
    assert rec["registration"]["registered"] and rec["argv"][-3] == "5/6"
    assert os.path.exists(tmp_path / "out" / "pyscf" / "test_medium_shard5.json")


def test_assemble_pyscf(tmp_path):
    import e4_job19 as J
    repo = _repo(tmp_path, REGISTERED)
    mono = np.array([[0.0, 0.0, 0.0], [0.7572, 0.0, 0.5865], [-0.7572, 0.0, 0.5865]])
    items = [("test/3", np.concatenate([mono + [3.0 * i, 0, 0] for i in range(2)]), ("E", "mu", "alpha1")),
             ("pairA/8/0", mono, ("E", "mu")), ("pair/8/0/2", np.concatenate([mono, mono + [9.0, 0, 0]]), ("E",))]
    E = np.array([-152.9, -76.43, -152.87])
    lab, a1 = tmp_path / "labels", tmp_path / "a1"

    def chunk(folder, keys, energy, dip, alpha, err=None):
        folder.mkdir(parents=True, exist_ok=True)
        n = len(keys)
        np.savez(folder / "chunk_0000.npz", keys=np.array(keys), energy=np.array(energy), dipole=np.array(dip),
                 alpha=np.array(alpha), forces=np.zeros((0, 3)), offsets=np.zeros(n + 1, int),
                 grid_response=np.zeros(n, bool), error=np.array(err or [""] * n), seconds=np.full(n, 9.0))
    nan3, nan33 = [np.nan] * 3, np.full((3, 3), np.nan)
    chunk(lab / "test_small", [k for k, _, _ in items], E, [[0.1, 0.2, 0.3], [0.0, 0.0, 0.7], nan3],
          [np.eye(3) * 9.6, nan33, nan33])
    chunk(a1 / "match", ["monomer"], [-76.4], [[0.0, 0.0, 0.73]], [nan33])
    out = str(tmp_path / "out")
    path, st = T.assemble_pyscf("test_small", out, repo, str(lab), str(a1), items=items, d3_mono=MONO_D3)
    a = np.load(path)
    assert st == "written" and not bool(a["d3_included"]) and list(a["n_mol"]) == [2, 1, 2]
    np.testing.assert_allclose(a["energy"], E - np.array([2, 1, 2]) * -76.4, atol=1e-12)
    np.testing.assert_allclose(a["dipole"][1], [0.0, 0.0, 0.7 * A.BOHR])
    np.testing.assert_allclose(a["alpha"][0], np.eye(3) * 9.6 * A.BOHR ** 3)
    assert np.isnan(a["alpha"][1]).all() and np.isnan(a["dipole"][2]).all() and list(a["what"]) == [
        "E,mu,alpha1", "E,mu", "E"]
    np.testing.assert_array_equal(a["positions"][a["offsets"][2]:a["offsets"][3]], items[2][1])
    E3, _ = _d3_file(os.path.join(out, "d3", "test_small.npz"), [k for k, _, _ in items], [p for _, p, _ in items],
                     np.random.default_rng(0))
    path, st = T.assemble_pyscf("test_small", out, repo, str(lab), str(a1), items=items, d3_mono=MONO_D3)
    a = np.load(path)
    assert st == "d3 added" and "d3zero_forces" not in a.files
    np.testing.assert_allclose(a["d3zero_energy"], E3[:, 0] - np.array([2, 1, 2]) * MONO_D3["zero"], atol=1e-15)
    chunk(lab / "test_small", [k for k, _, _ in items], E, [nan3] * 3, [nan33] * 3, err=["", "", "RuntimeError: x"])
    with pytest.raises(SystemExit, match="without a label"):
        T.assemble_pyscf("test_small", out, repo, str(lab), str(a1), items=items)
    assert J.load_labels("test_small", str(lab))["pair/8/0/2"]["error"]


# --------------------------------------------------------------------------------------------- the batch scripts
SCRIPTS = sorted(f for f in os.listdir(REPO) if f.startswith("run_e4_a3_") and f.endswith(".sh"))
WRAPPERS = {"run_e4_a3_t3a.sh": "t3a", "run_e4_a3_t3b64.sh": "t3b64", "run_e4_a3_t4.sh": "t4", "run_e4_a3_t5.sh": "t5",
            "run_e4_a3_t5p.sh": "t5p"}
# exploratory, after the reading (15 Dec): the Born-charge comparison (CPU) and the read-out's refit (a 3090)
EXPLORATORY = {"run_e4_a3_born.sh": ("e4_a3_born", {"xeon24el9", "xeon24el9_512", "xeon24el9_week"}),
               "run_e4_a3_born_fit.sh": ("e4_a3_bornfit", {"sm3090el9"}),
               "run_e4_a3_born_bulk.sh": ("e4_a3_bornbulk", {"xeon24el9_512", "xeon24el9_week", "xeon24el9"})}             # 16 Dec


def test_batch_scripts():
    assert set(WRAPPERS) | {"run_e4_a3_vasp.sh", "run_e4_a3_pyscf.sh", "run_e4_a3_gpu.sh", "run_e4_a3_d3.sh",
                            "run_e4_a3_read.sh", "run_e4_a3_t4_guard.sh"} | set(EXPLORATORY) == set(SCRIPTS)
    names = {n for v in T.JOBS.values() for n in v} | {"e4_a3_read"}
    for f in SCRIPTS:
        path = os.path.join(REPO, f)
        r = subprocess.run(["bash", "-n", path], capture_output=True, text=True)
        assert r.returncode == 0, (f, r.stderr)
        text = open(path).read()
        if f in ("run_e4_a3_vasp.sh", "run_e4_a3_t4_guard.sh"):          # the guard: a one-core helper, no partition
            continue
        sb = dict(ln[len("#SBATCH --"):].split("=", 1) for ln in text.splitlines() if ln.startswith("#SBATCH --")
                  and "=" in ln)
        parts = set(sb["partition"].split(","))
        if f in EXPLORATORY:
            assert sb["job-name"] == EXPLORATORY[f][0] and "logs/" in sb["output"] and "logs_error/" in sb["error"]
            assert parts <= EXPLORATORY[f][1], f
            continue
        assert sb["job-name"] in names and "logs/" in sb["output"] and "logs_error/" in sb["error"]
        allowed = {"xeon24el9", "xeon24el9_512"} | ({"xeon24el9_week"} if f == "run_e4_a3_read.sh" else set())
        assert parts <= ({"a100el9"} if f == "run_e4_a3_gpu.sh" else allowed), f
        if f in WRAPPERS:
            assert f"export A3_SET={WRAPPERS[f]}" in text and "exec bash run_e4_a3_vasp.sh" in text
            assert sb["ntasks"] == "12" and sb["cpus-per-task"] == "1"
            gb = int(sb["mem"].rstrip("G"))
            assert gb / 12 <= (21.5 if parts == {"xeon24el9_512"} else 10.75)               # under MaxMemPerCPU
    body = open(os.path.join(REPO, "run_e4_a3_vasp.sh")).read()
    assert body.index("scripts/e4_a3.py inputs") < body.index("mpiexec")                 # the guard before VASP
    assert all("< /dev/null" in ln for ln in body.splitlines() if "mpiexec -n" in ln)
    assert "module load VASP/6.5.1-intel-2025b" in body and "scripts/e4_a3.py parse" in body
    for f in ("run_e4_a3_pyscf.sh", "run_e4_a3_gpu.sh"):
        text = open(os.path.join(REPO, f)).read()
        code = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))
        assert "scripts/e4_a3.py pyscf-label" in code and "e4_job19.py" not in code       # only through the guard
    code = "\n".join(ln for ln in open(os.path.join(REPO, "run_e4_a3_d3.sh")).read().splitlines()
                     if not ln.lstrip().startswith("#"))
    assert "scripts/e4_a3.py d3" in code and "conda activate d3" in code


FAKE_VASP = r'''
import os, sys
inc = dict(l.split(" = ", 1) for l in open("INCAR").read().splitlines() if " = " in l)
pos = open("POSCAR").read().splitlines()
n = sum(int(x) for x in pos[6].split())
seed = open("WAVECAR").read().strip() if os.path.exists("WAVECAR") else "-"
open(os.path.join(os.environ["FAKE_LOG"]), "a").write(f"{inc['SYSTEM']} {seed}\n")
L = [" running    2 mpi-ranks, on    1 nodes"]
pol = inc.get("LCALCPOL") == ".TRUE."
if pol:
    L.append("   LCALCPOL =      T    calculate macroscopic polarization")
L += ["      LOOP:  cpu time   10.0000: real time   10.0000"] * 5
L.append("------------------------ aborting loop because EDIFF is reached ---------------------------")
if inc.get("LDIPOL") == ".TRUE.":
    L.append(f" dipolmoment     0.0  0.0  {1.0 + 3.75 * float(inc['EFIELD']):.6f} electrons x Angstroem")
L += ["  free  energy   TOTEN  =  -990.00000000 eV", " POSITION        TOTAL-FORCE (eV/Angst)", " " + "-" * 40]
L += ["      0.0 0.0 0.0    0.100000  0.200000  0.300000"] * n + [" " + "-" * 40]
if pol:
    L += [" p[ion]=(  1.0  2.0  3.0 )", " p[elc]=(  0.5  0.5  0.5 )"]
L += [" General timing and accounting informations for this job:", "   Elapsed time (sec):  60.0",
      "   Maximum memory used (kb):  1000."]
open("OUTCAR", "w").write("\n".join(L) + "\n")
if inc.get("LWAVE") == ".TRUE.":
    open("WAVECAR", "w").write(inc["SYSTEM"])
'''


def _work(tmp_path):
    """a clone-like directory: scripts (a link to this repository's), the note committed as a draft, frame files."""
    w = tmp_path / "work"
    (w / "notes").mkdir(parents=True)
    (w / "notes" / "e4-a2-registration.md").write_text(DRAFT)
    os.symlink(os.path.join(REPO, "scripts"), w / "scripts")
    for f in ("run_e4_a3_vasp.sh", "run_e4_a3_t4.sh"):
        shutil.copy(os.path.join(REPO, f), w / f)
    _git(w, "init", "-q")
    _git(w, "add", "notes")
    _git(w, "commit", "-q", "-m", "draft")
    files = _frames(tmp_path)
    (w / "data" / "e4").mkdir(parents=True)
    for key, p in files.items():
        shutil.copy(p, w / "data" / "e4" / f"{key}.npz")
    b = tmp_path / "bin"
    b.mkdir()
    (b / "fake_vasp.py").write_text(FAKE_VASP)
    (b / "mpiexec").write_text('#!/bin/bash\nshift 2\nexec "$@"\n')
    for exe in ("vasp_gam", "vasp_std"):
        (b / exe).write_text(f'#!/bin/bash\nexec "{sys.executable}" "{b / "fake_vasp.py"}"\n')
    for f in ("mpiexec", "vasp_gam", "vasp_std"):
        os.chmod(b / f, 0o755)
    env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "SLURM_SUBMIT_DIR": str(w), "SLURM_NTASKS": "2",
           "A3_PY": sys.executable, "A3_NO_MODULES": "1", "A3_POTCARS": _pot(tmp_path),
           "FAKE_LOG": str(tmp_path / "ran"), "OMP_NUM_THREADS": "1"}
    for k in ("SLURM_ARRAY_TASK_ID", "A3_DRY", "A3_STOP_AFTER", "A3_PASS"):
        env.pop(k, None)
    return w, env


def test_vasp_body_end_to_end(tmp_path):
    """run_e4_a3_vasp.sh with a fake VASP: T4's chain on a training frame (--dry) in two passes, each stage started
    from its seed's wavefunctions, parsed, the wavefunctions removed; then skipped; a test set before the registration
    stops at the guard and runs nothing."""
    w, env = _work(tmp_path)
    def run(**kw):
        return subprocess.run(["bash", "run_e4_a3_vasp.sh"], cwd=w, env={**env, **kw}, capture_output=True, text=True,
                              timeout=300)
    r = run(A3_SET="t4", A3_UNIT="0", A3_DRY="1", A3_STOP_AFTER="f0")                     # pass 1
    assert r.returncode == 0, r.stdout + r.stderr
    d = w / "results" / "e4_a3" / "vasp" / "dry_t4" / "unit_0"
    assert (d / "OUTCAR.gga").exists() and (d / "OUTCAR.f0").exists() and (d / "WAVECAR.f0").exists()
    assert not (d / "OUTCAR.f1").exists() and "not parsed" in r.stdout and not (d / "LOCK").exists()
    assert (tmp_path / "ran").read_text().split("\n")[:2] == ["a3_t4_0_gga -", "a3_t4_0_f0 a3_t4_0_gga"]
    r = run(A3_SET="t4", A3_UNIT="0", A3_DRY="1", A3_STOP_AFTER="f0")                     # pass 1 again: nothing to run
    assert r.returncode == 0 and len((tmp_path / "ran").read_text().split()) == 4
    r = run(A3_SET="t4", A3_UNIT="0", A3_DRY="1")                                         # pass 2
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / "ran").read_text().split("\n")[2] == "a3_t4_0_f1 a3_t4_0_f0"       # f1 from f0's wavefunctions
    p = w / "results" / "e4_a3" / "dry_t4" / "unit_0.npz"
    a = np.load(p)
    assert abs(float(a["f1_dipole_eA"][2] - a["f0_dipole_eA"][2]) - 0.375) < 1e-9 and str(a["key"]) == "train_n64"
    assert not list(d.glob("WAVECAR*"))
    r = run(A3_SET="t4", A3_UNIT="0", A3_DRY="1")
    assert r.returncode == 0 and "done before, skipped" in r.stdout
    r = run(A3_SET="t4", A3_UNIT="8", A3_DRY="1", A3_STOP_AFTER="f0")                     # T4a: its last stage is f0
    assert r.returncode == 0 and (w / "results" / "e4_a3" / "dry_t4" / "unit_8.npz").exists()
    os.remove(p)                                       # f1 to run again, its seeds' wavefunctions gone: all three
    os.remove(d / "OUTCAR.f1")
    r = run(A3_SET="t4", A3_UNIT="0", A3_DRY="1")
    assert r.returncode == 0 and p.exists()
    assert (tmp_path / "ran").read_text().split("\n")[-4:-1] == ["a3_t4_0_gga -", "a3_t4_0_f0 a3_t4_0_gga",
                                                                "a3_t4_0_f1 a3_t4_0_f0"]
    before = (tmp_path / "ran").read_text()
    for s in ("t3a", "t3b64", "t4"):                                                      # the guard: nothing runs
        r = run(A3_SET=s, A3_UNIT="0")
        assert r.returncode == 1 and "REFUSED" in r.stdout + r.stderr, r.stdout + r.stderr
        assert not (w / "results" / "e4_a3" / "vasp" / s).exists()
    r = run(A3_SET="t5", A3_UNIT="0", A3_FIELD="0.03")
    assert r.returncode == 1 and "REFUSED" in r.stdout + r.stderr
    assert (tmp_path / "ran").read_text() == before
    r = subprocess.run(["bash", "run_e4_a3_t4.sh"], cwd=w, env={**env, "SLURM_ARRAY_TASK_ID": "3"}, capture_output=True,
                       text=True, timeout=300)                                            # the wrapper: the same guard
    assert r.returncode == 1 and "REFUSED" in r.stdout + r.stderr and (tmp_path / "ran").read_text() == before
