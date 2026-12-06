"""Phase A's dry run A0 (scripts/e4_a0.py; notes/e4-a0-plan.md): the structures, VASP's inputs and outputs, PySCF's
side in a minimal basis, and the cross-code reading.  No VASP here: its outputs are synthetic OUTCAR text."""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))

import e4_a0 as A                                         # noqa: E402

MONO = np.array([[0.0, 0.0, 0.0], [0.7572, 0.0, 0.5865], [-0.7572, 0.0, 0.5865]])


def _rot(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
                     [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
                     [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d]])


def _fake(tmp_path):
    rng = np.random.default_rng(3)
    turned = MONO @ _rot(rng).T + [1.0, 2.0, 3.0]
    sites = np.array([[0, 0, 0], [2.9, 0, 0], [0, 2.9, 0], [2.9, 2.9, 0.3], [0, 0, 3.1], [3.2, 0, 2.9]])
    six = np.concatenate([MONO @ _rot(rng).T + s for s in sites])
    P = [turned, six]
    off = np.concatenate([[0], np.cumsum([len(p) for p in P])])
    c = str(tmp_path / "clusters.npz")
    np.savez(c, train_positions=np.concatenate(P), train_offsets=off)
    L = 6.2
    grid = np.array([[i, j, k] for i in (0.5, 3.6) for j in (0.5, 3.6) for k in (0.5, 3.6)])
    frames = np.stack([np.concatenate([MONO @ _rot(rng).T + g for g in grid]) for _ in range(2)])
    b = str(tmp_path / "bulk.npz")
    np.savez(b, positions=frames, cell=np.eye(3) * L)
    return c, b, six


def test_structures(tmp_path):
    c, b, six = _fake(tmp_path)
    S, src = A.build_structures(c, b, gap=10.0)
    m = S["monomer"]["positions"]
    assert np.allclose(A.internal(m), A.internal(MONO))
    assert np.allclose(m[0], 0) and np.allclose(m[1, 1:2], 0) and np.allclose(m[2, 1], 0)    # the xz plane
    bis = (m[1] + m[2]) / 2
    assert np.allclose(bis[:2], 0) and bis[2] > 0 and m[1, 0] > 0
    O = six[0::3]
    i, j = src["dimer_molecules"]
    assert np.isclose(np.linalg.norm(O[i] - O[j]), src["dimer_OO_A"])
    D = np.linalg.norm(O[:, None] - O[None], axis=-1)
    assert np.isclose(src["dimer_OO_A"], D[np.triu_indices(6, 1)].min())
    assert len(S["cluster6"]["positions"]) == 18 and S["bulk64"]["cell"][0, 0] == 6.2
    assert np.isclose(S["slab64"]["cell"][2, 2], 16.2)
    assert np.allclose(S["slab64"]["positions"], S["bulk64"]["positions"] + [0, 0, 5.0])
    A.save_structures(S, src, str(tmp_path / "s.npz"))
    S2, src2 = A.load_structures(str(tmp_path / "s.npz"))
    assert S2["monomer"]["cell"] is None and np.allclose(S2["slab64"]["cell"], S["slab64"]["cell"])
    assert src2["dimer_molecules"] == [int(i), int(j)]
    bad = np.load(c)
    P = np.array(bad["train_positions"])
    P[5] += 0.05                                                  # a molecule of the six-cluster bent
    np.savez(c, train_positions=P, train_offsets=bad["train_offsets"])
    with pytest.raises(ValueError):
        A.build_structures(c, b)


def _potcars(tmp_path):
    for el, enmax in (("O", 400.0), ("H", 250.0), ("O_h", 765.0), ("H_h", 700.0)):
        d = tmp_path / "pot" / el
        d.mkdir(parents=True)
        (d / "POTCAR").write_text(f"  PAW_PBE {el} 08Apr2002\n   TITEL  = PAW_PBE {el} 08Apr2002\n"
                                  f"   ENMAX  =  {enmax}; ENMIN = 1.0 eV\n End of Dataset\n")
    return str(tmp_path / "pot")


def test_vasp_inputs(tmp_path):
    c, b, _ = _fake(tmp_path)
    S, _ = A.build_structures(c, b)
    root = str(tmp_path / "vasp")
    rec = A.write_vasp_inputs(S, _potcars(tmp_path), root)
    assert rec["potcars"]["O"]["ENMAX"] == 400.0 and "PAW_PBE H" in rec["potcars"]["H"]["TITEL"]
    a = open(os.path.join(root, "stage_a.list")).read().split("\n")
    assert a[0] == "bulk_gga_e400 gam -" and "bulk_hyb_normal gam bulk_gga_e550" in a
    assert "slab_f1 gam slab_f0" in open(os.path.join(root, "stage_b.list")).read()
    assert "bulk_eps std -" in open(os.path.join(root, "stage_b.list")).read()
    inc = open(os.path.join(root, "bulk_hyb_fast", "INCAR")).read()
    for t in ("GGA = RE", "LHFCALC = .TRUE.", "AEXX = 0.25", "AGGAX = 0.75", "PRECFOCK = Fast", "ISTART = 1",
              "NBANDS = 48", "ENCUT = 550"):
        assert t in inc, t
    g = open(os.path.join(root, "bulk_gga_e550", "INCAR")).read()
    assert "LHFCALC" not in g and "LWAVE = .TRUE." in g and "NBANDS = 48" in g
    assert "EFIELD = -0.0200" in open(os.path.join(root, "monomer_fm", "INCAR")).read()
    assert "IDIPOL = 4" in open(os.path.join(root, "cluster6", "INCAR")).read()
    assert "LCALCEPS = .TRUE." in open(os.path.join(root, "bulk_eps", "INCAR")).read()
    pos = open(os.path.join(root, "dimer", "POSCAR")).read().split("\n")
    assert pos[5].split() == ["O", "H"] and pos[6].split() == ["2", "4"]
    xyz = np.array([[float(x) for x in l.split()] for l in pos[8:14]])
    order = rec["calcs"]["dimer"]["order"]
    back = np.zeros_like(xyz)
    back[order] = xyz
    assert np.allclose(A.internal(back[:3]), A.internal(MONO), atol=1e-8)
    assert np.allclose(back.mean(0), 10.0, atol=3.0)                    # centred in the 20 A box
    assert open(os.path.join(root, "dimer", "POTCAR")).read().index("PAW_PBE O") < \
        open(os.path.join(root, "dimer", "POTCAR")).read().index("PAW_PBE H")
    with pytest.raises(FileNotFoundError):
        A.write_vasp_inputs(S, str(tmp_path), root)


OUTCAR = """ running   24 mpi-ranks, with    1 threads/rank, on    1 nodes
--------------------------------------- Iteration    1(   1)  ---------------------------------------
      LOOP:  cpu time     10.0: real time     10.1
      LOOP:  cpu time     10.0: real time     10.1
 dipolmoment           0.100000      0.200000      0.300000 electrons x Angstroem
 dipolmoment           0.010000     -0.020000      0.512345 electrons x Angstroem
  free  energy   TOTEN  =       -10.00000000 eV
  free  energy   TOTEN  =       -14.21000000 eV
 POSITION                                       TOTAL-FORCE (eV/Angst)
 -----------------------------------------------------------------------------------
      0.00000      0.00000      0.00000         0.100000      0.000000      0.000000
      3.00000      0.00000      0.00000         0.200000      0.000000      0.000000
      0.75000      0.00000      0.58000         0.000000      0.300000      0.000000
     -0.75000      0.00000      0.58000         0.000000      0.400000      0.000000
      3.75000      0.00000      0.58000         0.000000      0.000000      0.500000
      2.25000      0.00000      0.58000         0.000000      0.000000      0.600000
 -----------------------------------------------------------------------------------
    total drift:                                0.0 0.0 0.0
 MACROSCOPIC STATIC DIELECTRIC TENSOR (including local field effects in DFT)
 ------------------------------------------------------
           1.780000     0.010000     0.000000
           0.010000     1.790000     0.000000
           0.000000     0.000000     1.800000
 ------------------------------------------------------
                  General timing and accounting informations for this job:
                            Elapsed time (sec):     1234.567
"""


def test_parse_outcar(tmp_path):
    p = tmp_path / "OUTCAR"
    p.write_text(OUTCAR)
    r = A.parse_outcar(str(p), A.vasp_order(6))
    assert r["done"] and r["energy_eV"] == -14.21 and r["elapsed_s"] == 1234.567 and r["scf_steps"] == 2
    assert r["cores"] == 24 and np.allclose(r["dipole_eA"], [0.01, -0.02, 0.512345])
    F = r["forces_eV_A"]                                    # POSCAR order O O H H H H back to O H H O H H
    assert np.allclose(F[:, 0], [0.1, 0, 0, 0.2, 0, 0]) and np.allclose(F[1:3, 1], [0.3, 0.4])
    assert np.allclose(F[4:6, 2], [0.5, 0.6])
    assert np.isclose(np.trace(r["eps_inf"]) / 3, 1.79)
    q = tmp_path / "OUTCAR2"
    q.write_text(OUTCAR.split(" MACROSCOPIC")[0])
    r2 = A.parse_outcar(str(q))
    assert not r2["done"] and r2["eps_inf"] is None and r2["elapsed_s"] is None


def _V(dimer_e=-0.3, e750=-0.3001):
    em = -14.0
    return {"monomer": {"energy_eV": em, "dipole_eA": np.array([0, 0, 0.39]), "molecules": 1},
            "dimer": {"energy_eV": 2 * em + 2 * dimer_e / A.EV_KCAL, "dipole_eA": None, "molecules": 2},
            "cluster6": {"energy_eV": 6 * em + 6 * -7.0 / A.EV_KCAL, "dipole_eA": None, "molecules": 6},
            "monomer_e750": {"energy_eV": -14.1, "dipole_eA": None}, "dimer_e750": {"energy_eV": -28.2 + 2 * e750 /
                                                                                     A.EV_KCAL, "dipole_eA": None},
            "monomer_fp": {"dipole_eA": np.array([0, 0, 0.39 + 0.002])},
            "monomer_fm": {"dipole_eA": np.array([0, 0, 0.39 - 0.002])}}


def _Q(dimer=-0.3, six=-7.0, mu=0.39, azz=1.44):
    em = -76.4
    return {b: {"monomer": {"energy_Eh": em, "dipole_au": [0, 0, mu / A.BOHR],
                            "alpha_au": np.diag([1.0, 1.0, azz / A.BOHR ** 3]).tolist()},
                "dimer": {"energy_Eh": 2 * em + 2 * dimer / A.HARTREE_KCAL,
                          "cp_monomers_Eh": [em + 0.0001, em + 0.0001]},
                "cluster6": {"energy_Eh": 6 * em + 6 * six / A.HARTREE_KCAL}} for b in A.BASES}


def _flat(Q):
    return {f"{b}/{k}": v for b, d in Q.items() for k, v in d.items()}


def test_cross_code():
    V = _V()
    azz = A.COULOMB * 0.004 / (2 * A.FIELD_MONO)
    Q = _Q(azz=azz)
    Q[A.BASES[0]]["cluster6"]["energy_Eh"] += 6 * 0.05 / A.HARTREE_KCAL      # TZVPPD 0.05 off per molecule
    out = A.cross_code(V, _flat(Q))
    assert np.isclose(out["vasp"]["dimer_inter"], -0.3) and np.isclose(out["vasp"]["cluster6_inter"], -7.0)
    assert np.isclose(out["vasp"]["alpha_zz_A3"], azz) and np.isclose(out["vasp"]["dipole_eA"], 0.39)
    assert not out["verdict"][A.BASES[0]]["pass"] and out["verdict"][A.BASES[0]]["complete"]
    assert out["verdict"][A.BASES[1]]["pass"]
    assert out["decision"] == f"clusters in PySCF at {A.BASES[1]}"
    assert out["vasp_cutoff"]["pass"]
    Q[A.BASES[1]]["monomer"]["dipole_au"] = [0, 0, 0.40 / A.BOHR]                  # 2.6 % off
    out = A.cross_code(V, _flat(Q))
    assert out["decision"].startswith("clusters move to VASP")
    assert not A.cross_code(_V(e750=-0.31), _flat(Q))["vasp_cutoff"]["pass"]
    part = A.cross_code({}, {f"{A.BASES[0]}/monomer": Q[A.BASES[0]]["monomer"]})
    assert "decision" not in part and not part["verdict"][A.BASES[0]]["complete"]


def test_costs_and_slab():
    V = {"bulk_hyb_normal": {"elapsed_s": 3600.0, "cores": 24, "volume_A3": 12.4 ** 3, "molecules": 64},
         "bulk_gga_e550": {"elapsed_s": 360.0, "cores": 24}}
    c = A.costs(V)
    assert np.isclose(c["projection_hours"]["bulk"], 300) and np.isclose(c["projection_hours"]["eps"], 80)
    assert np.isclose(c["projection_hours"]["slab"], 30 * (1 + A.SLAB_GAP / 12.4))
    assert not c["projection_measured"]["slab"]
    V["bulk_eps"] = {"elapsed_s": 3 * 7200.0}
    assert np.isclose(A.costs(V)["projection_hours"]["field"], 20 * 2.0)
    S = {"slab64": {"positions": np.array([[0, 0, 5.0], [0, 0, 5.5], [0, 0, 5.5], [0, 0, 17.0], [0, 0, 17.5],
                                           [0, 0, 17.5]]), "cell": np.diag([12.4, 12.4, 27.4])}}
    x = 0.4
    dmu = x * 12.4 ** 2 * 12.0 * A.EPS0 * A.FIELD_SLAB
    s = A.slab_response({"slab_f0": {"dipole_eA": np.zeros(3)}, "slab_f1": {"dipole_eA": np.array([0, 0, dmu])}}, S)
    assert np.isclose(s["one_minus_inv_eps"], x) and np.isclose(s["eps_perp_eff"], 1 / 0.6)


def test_pyscf_minimal(tmp_path):
    pytest.importorskip("pyscf")
    c, b, _ = _fake(tmp_path)
    S, _ = A.build_structures(c, b)
    a = A.pyscf_args(grid=1, conv_tol=1e-8, max_memory=2000)
    out = str(tmp_path / "pyscf.json")
    rec = A.run_pyscf(S, ("sto-3g",), {"monomer", "dimer"}, out, a)
    assert set(rec) >= {"_meta", "sto-3g/monomer", "sto-3g/dimer"} and "sto-3g/cluster6" not in rec
    m, d = rec["sto-3g/monomer"], rec["sto-3g/dimer"]
    al = np.asarray(m["alpha_au"])
    assert np.all(np.diag(al) > 0) and np.allclose(al, al.T, atol=0.05 * np.abs(al).max())
    assert abs(m["dipole_au"][0]) < 1e-6 and abs(m["dipole_au"][1]) < 1e-6           # along the bisector
    raw = (d["energy_Eh"] - 2 * m["energy_Eh"]) * A.HARTREE_KCAL
    cp = (d["energy_Eh"] - sum(d["cp_monomers_Eh"])) * A.HARTREE_KCAL
    assert cp > raw                                        # the counterpoise binds less: BSSE removed
    again = A.run_pyscf(S, ("sto-3g",), {"monomer", "dimer"}, out, a)               # resumes: nothing recomputed
    assert again["sto-3g/dimer"]["seconds"] == d["seconds"]
    assert json.load(open(out))["_meta"]["xc"] == A.XC


REGISTERED = ["bulk_gga_e400", "bulk_gga_e550", "bulk_gga_e700", "bulk_gga_e850", "bulk_hyb_normal", "bulk_hyb_fast",
              "monomer", "monomer_e750", "dimer", "dimer_e750", "cluster6", "monomer_fp", "monomer_fm", "bulk_eps",
              "slab_f0", "slab_f1"]


def test_variants(tmp_path):
    """section 5's exploratory inputs: their own root, the hard sets or a bigger box; the registered set unchanged."""
    c, b, _ = _fake(tmp_path)
    S, _ = A.build_structures(c, b)
    assert [x[1] for x in A.calcs(S)] == REGISTERED
    pot = _potcars(tmp_path)
    h = A.write_vasp_inputs(S, pot, str(tmp_path / "vasp_hard"), "hard")
    assert list(h["calcs"]) == ["monomer", "monomer_e1300", "dimer", "dimer_e1300", "cluster6", "monomer_fp",
                                "monomer_fm"]
    assert h["potcars"]["O"]["ENMAX"] == 765.0 and "H_h" in h["potcars"]["H"]["TITEL"] and h["variant"] == "hard"
    assert "ENCUT = 1000" in open(tmp_path / "vasp_hard" / "cluster6" / "INCAR").read()
    assert "ENCUT = 1300" in open(tmp_path / "vasp_hard" / "dimer_e1300" / "INCAR").read()
    assert open(tmp_path / "vasp_hard" / "stage_b.list").read().strip() == ""
    bx = A.write_vasp_inputs(S, pot, str(tmp_path / "vasp_box25"), "box25")
    assert list(bx["calcs"]) == ["monomer", "dimer", "cluster6"] and bx["potcars"]["O"]["ENMAX"] == 400.0
    cell = open(tmp_path / "vasp_box25" / "dimer" / "POSCAR").read().split("\n")[2].split()
    assert float(cell[0]) == 25.0 and "ENCUT = 550" in open(tmp_path / "vasp_box25" / "dimer" / "INCAR").read()


def _outcar(E, dip=(0.0, 0.0, 0.39), n=3):
    F = "\n".join("      0.0 0.0 0.0  0.0 0.0 0.0" for _ in range(n))
    return (f" running   12 mpi-ranks\n      LOOP:  x\n dipolmoment  {dip[0]} {dip[1]} {dip[2]} electrons x Angstroem\n"
            f"  free  energy   TOTEN  =  {E} eV\n POSITION      TOTAL-FORCE (eV/Angst)\n"
            f" ------------------------------------------\n{F}\n ------------------------------------------\n"
            f" General timing and accounting\n Elapsed time (sec):  360.0\n")


def test_read_exploratory(tmp_path, capsys):
    """the variant is read beside the registered verdict, against the same PySCF numbers; its decision is only what
    would follow if its settings were adopted."""
    from types import SimpleNamespace
    c, b, _ = _fake(tmp_path)
    S, _ = A.build_structures(c, b)
    out = tmp_path / "a0"
    root = out / "vasp_hard"
    A.write_vasp_inputs(S, _potcars(tmp_path), str(root), "hard")
    azz = A.COULOMB * 0.004 / (2 * A.FIELD_MONO)
    Q = _flat(_Q(azz=azz))
    (out / "pyscf.json").write_text(json.dumps(Q))
    em = -14.0
    vals = {"monomer": (em, 3), "monomer_e1300": (em - 0.1, 3), "dimer": (2 * em - 0.6 / A.EV_KCAL, 6),
            "dimer_e1300": (2 * em - 0.2 - 0.6 / A.EV_KCAL, 6), "cluster6": (6 * em - 42.0 / A.EV_KCAL, 18)}
    for name, (E, n) in vals.items():
        (root / name / "OUTCAR").write_text(_outcar(E, n=n))
    (root / "monomer_fp" / "OUTCAR").write_text(_outcar(em, (0, 0, 0.392)))
    (root / "monomer_fm" / "OUTCAR").write_text(_outcar(em, (0, 0, 0.388)))
    rep = A.run_read(SimpleNamespace(out=str(out)))
    x = rep["exploratory"]["hard"]
    assert x["settings"]["encut"] == 1000 and "decision" not in x and "decision" not in rep["cross_code"]
    assert x["if_adopted"] == f"clusters in PySCF at {A.BASES[0]}" and x["vasp_cutoff"]["pass"]
    assert np.isclose(x["vasp"]["dimer_inter"], -0.3) and np.isclose(x["hours"]["cluster6"], 0.1)
    assert "if these settings were adopted" in capsys.readouterr().out


# ---------------------------------------------------------------------------- section 6, A0c: the hard sets on the cell
def test_cut_cluster(tmp_path):
    _, b, _ = _fake(tmp_path)
    p = A.cut_cluster(b, frame=1, n=4)
    d = np.load(b)
    pos, L = d["positions"][1], np.diag(d["cell"])
    assert len(p) == 12 and np.allclose(p[:3], pos[:3])                      # molecule 0 first, where it is
    for m in range(4):
        assert np.allclose(A.internal(p[3 * m:3 * m + 3]), A.internal(MONO), atol=1e-8)      # whole
    O = pos[0::3]
    r = np.linalg.norm((O - O[0]) - L * np.round((O - O[0]) / L), axis=1)
    got = np.sort(np.linalg.norm(p[0::3] - p[0], axis=1))
    assert np.allclose(got, np.sort(r)[:4])                                  # the nearest, at their nearest image


def test_hard_cell_inputs(tmp_path):
    c, b, _ = _fake(tmp_path)
    S, _ = A.build_structures(c, b)
    root = tmp_path / "hc"
    rec = A.write_vasp_inputs(S, _potcars(tmp_path), str(root), "hard_cell")
    names = list(rec["calcs"])
    assert names[:2] == ["cell_gga_e800", "monomer_gga_e800"] and "cluster6_e800" in names
    assert [n for n, i in rec["calcs"].items() if i["stage"] == "b_eps"] == ["cell_eps"]
    assert [n for n, i in rec["calcs"].items() if i["stage"] == "b_slab"] == ["slab_f0", "slab_f1"]
    assert open(root / "stage_c.list").read().strip() == "cell_hyb_algonormal gam cell_gga_e1000"
    assert "slab_f1 gam slab_f0" in open(root / "stage_b_slab.list").read()
    assert open(root / "stage_b.list").read().strip() == ""
    al = open(root / "cell_hyb_algonormal" / "INCAR").read()
    assert "ALGO = Normal" in al and "ALGO = All" not in al and "PRECFOCK = Normal" in al and "LHFCALC" in al
    assert rec["potcars"]["O"]["ENMAX"] == 765.0 and rec["settings"]["precfock_b"] == "Fast"
    a = open(root / "stage_a.list").read()
    assert "cell_hyb_normal gam cell_gga_e1000" in a and "cell_hyb_fast gam cell_gga_e1000" in a
    assert "LWAVE = .TRUE." in open(root / "cell_gga_e1000" / "INCAR").read()
    assert "LHFCALC" not in open(root / "monomer_gga_e1400" / "INCAR").read()
    e = open(root / "cell_eps" / "INCAR").read()
    assert "LCALCEPS = .TRUE." in e and "PRECFOCK = Fast" in e and "ENCUT = 1000" in e
    assert "PRECFOCK = Fast" in open(root / "monomer_fast" / "INCAR").read()
    rec2 = A.write_vasp_inputs(S, _potcars(tmp_path / "x"), str(tmp_path / "hc2"), "hard_cell", "Normal", "Normal")
    s1 = open(tmp_path / "hc2" / "slab_f1" / "INCAR").read()
    assert "PRECFOCK = Normal" in s1 and "ALGO = Normal" in s1 and rec2["settings"]["algo_b"] == "Normal"
    assert "ALGO = All" in open(root / "cell_eps" / "INCAR").read()


def _cell_outcar(E, F, n_atoms):
    rows = "\n".join("      0.0 0.0 0.0  " + " ".join(f"{x:.6f}" for x in f) for f in F)
    return (f" running   12 mpi-ranks\n      LOOP:  x\n  free  energy   TOTEN  =  {E} eV\n"
            f" POSITION      TOTAL-FORCE (eV/Angst)\n"
            f" ------------------------------------------\n{rows}\n ------------------------------------------\n"
            f" General timing and accounting\n Elapsed time (sec):  3600.0\n")


def test_read_a0c(tmp_path):
    from types import SimpleNamespace
    c, b, _ = _fake(tmp_path)
    S, _ = A.build_structures(c, b)
    out = tmp_path / "a0"
    pot = _potcars(tmp_path)
    A.write_vasp_inputs(S, pot, str(out / "vasp_hard"), "hard")
    A.write_vasp_inputs(S, pot, str(out / "vasp_hard_cell"), "hard_cell")
    n = len(S["bulk64"]["positions"]) // 3
    rng = np.random.default_rng(0)
    F0 = rng.normal(size=(3 * n, 3)) * 0.05
    em = -14.0
    h, hc = out / "vasp_hard", out / "vasp_hard_cell"
    for name, (E, k) in {"monomer": (em, 1), "dimer": (2 * em - 0.6 / A.EV_KCAL, 2),
                         "cluster6": (6 * em - 42.0 / A.EV_KCAL, 6)}.items():
        (h / name / "OUTCAR").write_text(_outcar(E, n=3 * k))
    dF = 0.02 / A.EV_KCAL                                   # 0.02 kcal/mol/A on every atom: 0.06 on a molecule
    for e, off in ((800, 0.002), (1000, 0.001), (1200, 0.0), (1400, 0.0)):
        (hc / f"monomer_gga_e{e}" / "OUTCAR").write_text(_outcar(em - 0.01 * e / 1000, n=3))
        Ec = n * (em - 0.01 * e / 1000) - n * 7.0 / A.EV_KCAL + n * off / A.EV_KCAL
        (hc / f"cell_gga_e{e}" / "OUTCAR").write_text(_cell_outcar(Ec, F0 + (dF if e < 1400 else 0), 3 * n))
    for name, (E, k) in {"monomer": (em - 0.02, 1), "dimer": (2 * em - 0.04 - 0.6 / A.EV_KCAL, 2),
                         "cluster6": (6 * em - 0.12 - 42.0 / A.EV_KCAL, 6)}.items():
        (hc / f"{name}_e800" / "OUTCAR").write_text(_outcar(E, n=3 * k))
    (hc / "cell_hyb_normal" / "OUTCAR").write_text(_cell_outcar(n * em - n * 7.0 / A.EV_KCAL, F0, 3 * n))
    (hc / "cell_hyb_fast" / "OUTCAR").write_text(_cell_outcar(n * (em + 0.001) - n * 7.0 / A.EV_KCAL, F0 + 0.1 /
                                                              A.EV_KCAL, 3 * n))
    (hc / "monomer_fast" / "OUTCAR").write_text(_outcar(em + 0.001, n=3))
    Q = {}
    for bas, e16 in ((A.BASES[0], -0.010), (A.BASES[1], 0.0)):
        Q[f"{bas}/monomer_df"] = {"energy_Eh": -76.4}
        Q[f"{bas}/cut16_df"] = {"energy_Eh": 16 * -76.4 + 16 * (-7.0 + e16) / A.HARTREE_KCAL, "molecules": 16}
    (out / "pyscf.json").write_text(json.dumps(Q))
    rep = A.run_read(SimpleNamespace(out=str(out)))["a0c"]
    assert np.isclose(rep["cutoff_scan"][800]["d_inter_per_mol_kcal"], 0.002, atol=1e-6)
    assert np.isclose(rep["cutoff_scan"][800]["net_force_rms_kcal_A"], 0.06, atol=1e-4)
    assert rep["low_cutoff_clusters"]["inside"] and rep["cutoff"] == 800
    f = rep["precfock_fast"]
    assert np.isclose(f["d_inter_per_mol_kcal"], 0.0, atol=1e-9) and np.isclose(f["net_force_rms_kcal_A"],
                                                                               0.3, atol=1e-4)
    assert not f["inside"] and rep["precfock"] == "Normal" and rep["costs"]["at"] == "cell_hyb_normal"
    bc = rep["basis_check"]
    assert np.isclose(bc["tz_minus_qz"], -0.010) and bc["inside"] and bc["basis"] == A.BASES[0]
    (hc / "cluster6_e800" / "OUTCAR").write_text(_outcar(6 * em - 0.12 - 42.6 / A.EV_KCAL, n=18))   # 0.1 off
    assert A.run_read(SimpleNamespace(out=str(out)))["a0c"]["cutoff"] == 1000
    txt = _cell_outcar(n * em - n * 7.0 / A.EV_KCAL + 1e-6, F0, 3 * n).replace("3600.0", "1800.0")
    (hc / "cell_hyb_algonormal" / "OUTCAR").write_text(txt)             # the same calculation, twice as fast
    r2 = A.run_read(SimpleNamespace(out=str(out)))["a0c"]
    assert r2["algo_normal"]["same"] and np.isclose(r2["algo_normal"]["speedup"], 2.0)
    assert r2["costs"]["at"] == "cell_hyb_algonormal" and np.isclose(r2["costs"]["projection_hours"]["bulk"], 150)


def test_pyscf_basis_check(tmp_path):
    pytest.importorskip("pyscf")
    c, b, _ = _fake(tmp_path)
    S, _ = A.build_structures(c, b)
    a = A.pyscf_args(grid=1, conv_tol=1e-8, max_memory=2000)
    out = str(tmp_path / "pyscf.json")
    rec = A.run_pyscf(S, ("sto-3g", "3-21g"), {"monomer_df", "cut2_df", "cut3_df"}, out, a, bulk=b)
    assert set(rec) >= {"sto-3g/monomer_df", "sto-3g/cut2_df", "3-21g/cut3_df"} and "sto-3g/monomer" not in rec
    assert rec["sto-3g/cut2_df"]["molecules"] == 2 and rec["3-21g/cut3_df"]["molecules"] == 3
    assert rec["_meta"]["cut2"]["frame"] == A.CUT_FRAME
    rep = A.read_a0c(str(tmp_path), rec)
    assert set(rep["large_cuts"]) == {"sto-3g/cut2_df", "3-21g/cut2_df", "sto-3g/cut3_df", "3-21g/cut3_df"}
    assert A.run_pyscf(S, ("sto-3g", "3-21g"), None, out, a, bulk=b).keys() >= rec.keys()     # not run unless named
