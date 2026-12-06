"""
e4_a0.py -- Phase A's dry run A0 (the Project's programme-plan.md section 4.7 and phase-a-decisions.md;
notes/e4-a0-plan.md; v0.0.51): revPBE0 in VASP for the periodic labels and in PySCF for the clusters, on the real
structures, before any label is planned.  It answers three questions:

  1. VASP's settings and cost on a CPU node: the plane-wave cutoff (revPBE, cheap), the hybrid's cost on a
     64-molecule cell and PRECFOCK's effect; then one epsilon_inf by finite field and one slab under a normal field.
  2. Whether the two codes agree: the dimer's and the 6-molecule cluster's interaction per molecule, and the monomer's
     dipole and polarisability, in VASP (a cubic box, dipole correction) and in PySCF (def2-TZVPPD, def2-QZVPPD),
     against the bands of notes/e4-a0-plan.md, fixed before the runs (BANDS below).
  3. What Phase A's periodic labels will cost, in node-hours, from the measured times.

    python scripts/e4_a0.py structures                      # login node: results/e4_a0/structures.npz
    python scripts/e4_a0.py vasp-inputs --potcars DIR       # login node: results/e4_a0/vasp/<calc>/, stage_{a,b}.list
    sbatch run_e4_a0_vasp.sbatch                            # stage a; then STAGE=b (sized from stage a)
    sbatch run_e4_a0_pyscf.sbatch                           # python scripts/e4_a0.py pyscf on a CPU node
    python scripts/e4_a0.py read                            # login node: the three answers, results/e4_a0/read.json

The structures are E4's own: the monomer, the closest pair and the first 6-molecule cluster of job 18's training
clusters (job 19's dry run's), and the first frame of E4's 64-molecule training cells (MB-pol MD, rigid monomers), cut
into a slab with a vacuum gap.  The monomer is turned so that its bisector lies along z (its plane xz), in both codes.

D3 is in neither code's run.  It depends on the geometry alone and adds to energies and forces, so the labels take one
implementation's D3 for both codes (revPBE0's parameters; the damping is fixed before the labels).
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

OUT = "results/e4_a0"
CLUSTERS = "data/e4/job18_clusters.npz"
BULK = "data/e4/train_n64.npz"
HARTREE_KCAL = 627.5094740631
EV_KCAL = 23.060547830619026
BOHR = 0.529177210903                 # A
COULOMB = 14.399645                   # e^2 / (4 pi eps0), eV A: alpha (A^3) = COULOMB * dmu (e A) / dE (V/A)
EPS0 = 1.0 / (4 * np.pi * COULOMB)    # e / (V A)

BOX = 20.0                            # A, the cubic box of the clusters in VASP
SLAB_GAP = 15.0                       # A of vacuum added to the 64-molecule cell along z
FIELD_MONO = 0.02                     # V/A, the monomer's finite field in VASP (EFIELD, along z)
FIELD_SLAB = 0.1                      # V/A, the slab's field (EFIELD, along z)
ENCUT = 550                           # eV, the hybrid runs' cutoff (checked by the scan and by ENCUT_CHECK)
ENCUT_SCAN = (400, 550, 700, 850)     # eV, the revPBE scan on the 64-molecule cell
ENCUT_CHECK = 750                     # eV, the monomer and the dimer again: the interaction at a higher cutoff
NBANDS_EXTRA = 16                     # bands above the occupied ones in the hybrid runs
XC = "0.25*HF + 0.75*GGA_X_PBE_R, GGA_C_PBE"          # revPBE0 in PySCF (libxc's revpbe0, spelled out)
BASES = ("def2-tzvppd", "def2-qzvppd")

# notes/e4-a0-plan.md section 3, fixed on 5 Dec 2026 before any A0 run: VASP (ENCUT) against PySCF (each basis, raw)
BANDS = {"inter_per_mol_kcal": 0.02,  # the dimer's and cluster6's interaction per molecule (the fit error is 0.016)
         "dipole_rel": 0.01,          # the monomer's dipole
         "alpha_zz_rel": 0.02,        # the monomer's polarisability along its bisector
         "vasp_cutoff_kcal": 0.005}   # VASP's own: the dimer's interaction per molecule at ENCUT against ENCUT_CHECK

# notes/e4-a0-plan.md section 5, exploratory, after stage a's verdict (5 Dec): VASP's side of the cross-code check,
# with the hard PAW sets (O_h, H_h: radii 1.1 and 0.8 bohr against the standard sets' 1.52 and 1.1, whose spheres
# overlap by 0.43 A inside the 0.96 A O-H bond) and with the standard sets in a 25 A box; the same bands, the same PySCF
VARIANTS = {"hard": {"suffix": "_h", "encut": 1000, "check": 1300, "box": BOX, "field": True},
            "box25": {"suffix": "", "encut": ENCUT, "check": None, "box": 25.0, "field": False}}

# notes/e4-a0-plan.md section 6, A0c (Vadic's decisions of 6 Dec: the hard sets for the periodic labels, the clusters in
# PySCF, def2-TZVPPD with a check on a 16-molecule cluster), fixed before its runs: the cell with the hard sets
CELL_SCAN = (800, 1000, 1200, 1400)    # eV, revPBE on the cell and the monomer, hard sets
CELL_ENCUT = 1000                      # eV, revPBE0 on the cell (the cross-code check's cutoff)
LOW_ENCUT = 800                        # eV, the cross-code clusters again: does the cheaper cutoff keep the agreement?
CUT_N, CUT_FRAME = 16, 1               # the basis check's cluster: 16 molecules cut from E4's training cell frame 1
# section 7: ALGO = Normal against All is the same calculation by another optimiser; adopted if it lands on the same
# energy and forces (well inside EDIFF's reach) and is faster
ALGO_SAME = {"energy_kcal": 0.001, "net_force_kcal_A": 0.01}
BANDS_A0C = {"cell_inter_kcal": 0.005,  # a setting against its reference: the cell's interaction per molecule
             "net_force_kcal_A": 0.1,   # ... and the molecules' net forces (rms); a sixth of our model's rigid-body
                                        # force error on MB-pol cells (0.605, job 1): under 2 % in quadrature
             "basis_tz_qz_kcal": 0.013}  # the cut cluster, TZVPPD against QZVPPD per molecule: 0.02 less QZVPPD's 0.007


# ---------------------------------------------------------------------------------------------------- structures
def unragged(a, off):
    return [a[off[k]:off[k + 1]] for k in range(len(off) - 1)]


def internal(p):
    """a molecule's sorted interatomic distances (A)."""
    return np.sort(np.linalg.norm(p[:, None] - p[None], axis=-1)[np.triu_indices(len(p), 1)])


def oriented_monomer(p):
    """O at the origin, the bisector along +z, the molecule in the xz plane, H1 at +x."""
    O, H1, H2 = np.asarray(p, float)
    z = (H1 + H2) / 2 - O
    z /= np.linalg.norm(z)
    x = (H1 - H2) - np.dot(H1 - H2, z) * z
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return (np.asarray(p, float) - O) @ R.T


def build_structures(clusters=CLUSTERS, bulk=BULK, gap=SLAB_GAP, frame=0):
    """{name: {"positions": (3n, 3) A, O H H per molecule, "cell": (3, 3) A or None}} and their sources."""
    d = np.load(clusters, allow_pickle=False)
    P = unragged(np.asarray(d["train_positions"], float), np.asarray(d["train_offsets"]))
    mono = next(p for p in P if len(p) == 3)
    six = next(p for p in P if len(p) == 18)
    k6 = next(k for k, p in enumerate(P) if len(p) == 18)
    O = six[0::3]
    D = np.linalg.norm(O[:, None] - O[None], axis=-1) + np.eye(len(O)) * 1e9
    i, j = np.unravel_index(np.argmin(D), D.shape)
    dimer = np.concatenate([six[3 * i:3 * i + 3], six[3 * j:3 * j + 3]])
    ref = internal(mono)
    for name, p in (("dimer", dimer), ("cluster6", six)):
        for m in range(len(p) // 3):
            if np.max(np.abs(internal(p[3 * m:3 * m + 3]) - ref)) > 1e-4:
                raise ValueError(f"{name}: molecule {m} is not the monomer's geometry; the interaction needs it")
    b = np.load(bulk, allow_pickle=False)
    pos = np.asarray(b["positions"][frame], float)
    cell = np.asarray(b["cell"], float)
    if not np.allclose(cell, np.diag(np.diag(cell))):
        raise ValueError("the bulk cell must be orthorhombic")
    slab_cell = cell.copy()
    slab_cell[2, 2] += gap
    slab = pos + np.array([0.0, 0.0, gap / 2])
    S = {"monomer": {"positions": oriented_monomer(mono), "cell": None},
         "dimer": {"positions": dimer, "cell": None},
         "cluster6": {"positions": six, "cell": None},
         "bulk64": {"positions": pos, "cell": cell},
         "slab64": {"positions": slab, "cell": slab_cell}}
    src = {"clusters": clusters, "cluster6_index": int(k6), "dimer_molecules": [int(i), int(j)],
           "dimer_OO_A": float(D[i, j]), "bulk": bulk, "bulk_frame": int(frame), "slab_gap_A": gap,
           "n_bulk": int(len(pos) // 3)}
    return S, src


def save_structures(S, src, path):
    out = {"meta": np.array(json.dumps(src))}
    for k, v in S.items():
        out[f"{k}_positions"] = v["positions"]
        out[f"{k}_cell"] = np.zeros((3, 3)) if v["cell"] is None else v["cell"]
    np.savez(path, **out)


def load_structures(path=os.path.join(OUT, "structures.npz")):
    d = np.load(path, allow_pickle=False)
    names = sorted({k[:-len("_positions")] for k in d.files if k.endswith("_positions")})
    S = {}
    for n in names:
        c = np.asarray(d[f"{n}_cell"], float)
        S[n] = {"positions": np.asarray(d[f"{n}_positions"], float), "cell": None if not c.any() else c}
    return S, json.loads(str(d["meta"]))


def boxed(p, box=BOX):
    """a cluster centred in a cubic box: (positions, cell)."""
    p = np.asarray(p, float)
    lo, hi = p.min(0), p.max(0)
    if np.any(hi - lo > box - 10.0):
        raise ValueError(f"the cluster spans {hi - lo} A: less than 10 A of vacuum in a {box} A box")
    return p - (lo + hi) / 2 + box / 2, np.eye(3) * box


# ----------------------------------------------------------------------------------------------------- VASP inputs
def symbols(n_atoms):
    return np.tile(["O", "H", "H"], n_atoms // 3)


def vasp_order(n_atoms):
    """the atoms' order in POSCAR (VASP groups by species: O, then H) as indices into ours."""
    s = symbols(n_atoms)
    return np.concatenate([np.flatnonzero(s == "O"), np.flatnonzero(s == "H")])


def poscar(name, positions, cell):
    o = vasp_order(len(positions))
    nO = len(positions) // 3
    lines = [name, "1.0"] + ["  " + " ".join(f"{x:.10f}" for x in row) for row in cell]
    lines += ["  O H", f"  {nO} {2 * nO}", "Cartesian"]
    lines += ["  " + " ".join(f"{x:.10f}" for x in positions[k]) for k in o]
    return "\n".join(lines) + "\n"


def potcar(potcars, suffix=""):
    """O then H, concatenated from potcars/{O,H}<suffix>/POTCAR; returns (text, their TITEL and ENMAX lines)."""
    parts, info = [], {}
    for el in ("O", "H"):
        path = os.path.join(potcars, el + suffix, "POTCAR")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path}: give --potcars the PBE PAW set's directory (a sub-directory per "
                                    "element)")
        text = open(path).read()
        parts.append(text)
        titel = re.search(r"TITEL\s*=\s*(.+)", text)
        enmax = re.search(r"ENMAX\s*=\s*([\d.]+)", text)
        info[el] = {"path": os.path.abspath(path), "TITEL": titel.group(1).strip() if titel else None,
                    "ENMAX": float(enmax.group(1)) if enmax else None}
    return "".join(parts), info


def incar(name, hybrid, encut=ENCUT, n_mol=None, ediff=1e-6, extra=None):
    """revPBE (GGA = RE) or revPBE0 (25 % exact exchange, 75 % revPBE exchange, PBE correlation)."""
    tags = {"SYSTEM": name, "PREC": "Accurate", "ENCUT": encut, "EDIFF": f"{ediff:.0E}", "ISMEAR": 0, "SIGMA": 0.01,
            "LREAL": ".FALSE.", "LASPH": ".TRUE.", "ISYM": 0, "NELM": 150, "LCHARG": ".FALSE.", "LWAVE": ".FALSE.",
            "GGA": "RE", "ALGO": "Normal"}
    if hybrid:
        tags.update({"LHFCALC": ".TRUE.", "AEXX": 0.25, "AGGAX": 0.75, "AGGAC": 1.0, "ALDAC": 1.0, "ALGO": "All",
                     "TIME": 0.4, "PRECFOCK": "Normal"})
    if n_mol:                          # 8 valence electrons a molecule: 4 occupied bands; the same in a run's seed
        tags["NBANDS"] = 4 * n_mol + NBANDS_EXTRA
    tags.update(extra or {})
    return "\n".join(f"{k} = {v}" for k, v in tags.items()) + "\n"


GAMMA = "Gamma only\n0\nGamma\n1 1 1\n0 0 0\n"


def calcs(S):
    """[(stage, calc, structure, positions, cell, INCAR, executable, seed calc or None)], in the order they run."""
    out = []
    bulk, cell = S["bulk64"]["positions"], S["bulk64"]["cell"]
    n = len(bulk) // 3
    for e in ENCUT_SCAN:                                             # revPBE: the cutoff, cheaply
        lw = {"LWAVE": ".TRUE."} if e == ENCUT else {}
        out.append(("a", f"bulk_gga_e{e}", "bulk64", bulk, cell, incar(f"bulk_gga_e{e}", False, e, n, extra=lw),
                    "gam", None))
    for pf in ("Normal", "Fast"):                                    # revPBE0 on the cell: the cost, and PRECFOCK
        c = f"bulk_hyb_{pf.lower()}"
        out.append(("a", c, "bulk64", bulk, cell, incar(c, True, ENCUT, n, extra={"PRECFOCK": pf, "ISTART": 1}),
                    "gam", f"bulk_gga_e{ENCUT}"))
    out += cluster_calcs(S)                                          # the cross-code check, in a box
    # stage b, sized from stage a: epsilon_inf (complex wavefunctions under the field: vasp_std at Gamma), the slab
    out.append(("b", "bulk_eps", "bulk64", bulk, cell, incar("bulk_eps", True, ENCUT, n, extra={"LCALCEPS": ".TRUE."}),
                "std", None))
    sp, sc = S["slab64"]["positions"], S["slab64"]["cell"]
    for fld, c in ((0.0, "slab_f0"), (FIELD_SLAB, "slab_f1")):
        f = {"LDIPOL": ".TRUE.", "IDIPOL": 3, "DIPOL": "0.5 0.5 0.5", "EFIELD": f"{fld:.4f}"}
        if fld == 0.0:
            f["LWAVE"] = ".TRUE."
        else:
            f["ISTART"] = 1
        out.append(("b", c, "slab64", sp, sc, incar(c, True, ENCUT, n, extra=f), "gam",
                    "slab_f0" if fld else None))
    return out


def cluster_calcs(S, encut=ENCUT, check=ENCUT_CHECK, box=BOX, field=True):
    """the cross-code calculations in a cubic box: the monomer, the dimer and cluster6 at `encut`; the monomer and the
    dimer again at `check` (if given); the monomer under +-FIELD_MONO (alpha_zz) if `field`."""
    out = []
    mid = {"LDIPOL": ".TRUE.", "IDIPOL": 4, "DIPOL": "0.5 0.5 0.5"}
    for name in ("monomer", "dimer", "cluster6"):
        p, c = boxed(S[name]["positions"], box)
        m = len(p) // 3
        out.append(("a", name, name, p, c, incar(name, True, encut, m, 1e-7, mid), "gam", None))
        if check and name in ("monomer", "dimer"):
            out.append(("a", f"{name}_e{check}", name, p, c, incar(f"{name}_e{check}", True, check, m, 1e-7, mid),
                        "gam", None))
    if field:
        p, c = boxed(S["monomer"]["positions"], box)
        for sgn, tag in ((1, "p"), (-1, "m")):
            f = {"LDIPOL": ".TRUE.", "IDIPOL": 3, "DIPOL": "0.5 0.5 0.5", "EFIELD": f"{sgn * FIELD_MONO:.4f}"}
            out.append(("a", f"monomer_f{tag}", "monomer", p, c, incar(f"monomer_f{tag}", True, encut, 1, 1e-7, f),
                        "gam", None))
    return out


def cut_cluster(bulk=BULK, frame=CUT_FRAME, n=CUT_N):
    """the n molecules nearest molecule 0 (O-O, minimum image) of a training cell, each whole at that image."""
    b = np.load(bulk, allow_pickle=False)
    pos = np.asarray(b["positions"][frame], float)
    L = np.diag(np.asarray(b["cell"], float))
    O = pos[0::3]
    shift = -L * np.round((O - O[0]) / L)
    r = np.linalg.norm(O - O[0] + shift, axis=1)
    keep = sorted(np.argsort(r, kind="stable")[:n])
    return np.concatenate([pos[3 * k:3 * k + 3] + shift[k] for k in keep])


def hard_cell_calcs(S, precfock_b="Fast", algo_b="All"):
    """A0c (section 6), hard sets: stage a, the revPBE scan of the cell and the monomer, revPBE0 on the cell (PRECFOCK
    Normal and Fast) and the monomer with Fast, the cross-code clusters at LOW_ENCUT; stage b (b_eps, b_slab: two
    jobs), epsilon_inf and the slab at two fields with PRECFOCK precfock_b; stage c (section 7), ALGO = Normal."""
    out = []
    bulk, cell = S["bulk64"]["positions"], S["bulk64"]["cell"]
    n = len(bulk) // 3
    mid = {"LDIPOL": ".TRUE.", "IDIPOL": 4, "DIPOL": "0.5 0.5 0.5"}
    pm, cm = boxed(S["monomer"]["positions"])
    for e in CELL_SCAN:
        lw = {"LWAVE": ".TRUE."} if e == CELL_ENCUT else {}
        out.append(("a", f"cell_gga_e{e}", "bulk64", bulk, cell, incar(f"cell_gga_e{e}", False, e, n, extra=lw), "gam",
                    None))
        out.append(("a", f"monomer_gga_e{e}", "monomer", pm, cm, incar(f"monomer_gga_e{e}", False, e, 1, 1e-7, mid),
                    "gam", None))
    for pf in ("Normal", "Fast"):
        c = f"cell_hyb_{pf.lower()}"
        out.append(("a", c, "bulk64", bulk, cell, incar(c, True, CELL_ENCUT, n, extra={"PRECFOCK": pf, "ISTART": 1}),
                    "gam", f"cell_gga_e{CELL_ENCUT}"))
    out.append(("a", "monomer_fast", "monomer", pm, cm,
                incar("monomer_fast", True, CELL_ENCUT, 1, 1e-7, {**mid, "PRECFOCK": "Fast"}), "gam", None))
    for name in ("monomer", "dimer", "cluster6"):
        p, c = boxed(S[name]["positions"])
        out.append(("a", f"{name}_e{LOW_ENCUT}", name, p, c,
                    incar(f"{name}_e{LOW_ENCUT}", True, LOW_ENCUT, len(p) // 3, 1e-7, mid), "gam", None))
    out.append(("b_eps", "cell_eps", "bulk64", bulk, cell,
                incar("cell_eps", True, CELL_ENCUT, n, extra={"LCALCEPS": ".TRUE.", "PRECFOCK": precfock_b,
                                                             "ALGO": algo_b}), "std", None))
    sp, sc = S["slab64"]["positions"], S["slab64"]["cell"]
    for fld, c in ((0.0, "slab_f0"), (FIELD_SLAB, "slab_f1")):
        f = {"LDIPOL": ".TRUE.", "IDIPOL": 3, "DIPOL": "0.5 0.5 0.5", "EFIELD": f"{fld:.4f}", "PRECFOCK": precfock_b,
             "ALGO": algo_b}
        f.update({"ISTART": 1} if fld else {"LWAVE": ".TRUE."})
        out.append(("b_slab", c, "slab64", sp, sc, incar(c, True, CELL_ENCUT, n, extra=f), "gam",
                    "slab_f0" if fld else None))
    # section 7, stage c: the revPBE0 cell with VASP's ALGO = Normal (the same functional and settings, another
    # optimiser): a timing, adopted if it reaches the same energy and forces
    out.append(("c", "cell_hyb_algonormal", "bulk64", bulk, cell,
                incar("cell_hyb_algonormal", True, CELL_ENCUT, n, extra={"PRECFOCK": "Normal", "ISTART": 1,
                                                                        "ALGO": "Normal"}), "gam",
                f"cell_gga_e{CELL_ENCUT}"))
    return out


def write_vasp_inputs(S, potcars, root=os.path.join(OUT, "vasp"), variant=None, precfock_b="Fast", algo_b="All"):
    """A0's inputs; with `variant` (VARIANTS) the exploratory cross-code calculations alone, in their own root."""
    if variant == "hard_cell":
        v = {"suffix": "_h", "scan": list(CELL_SCAN), "encut": CELL_ENCUT, "low": LOW_ENCUT, "precfock_b": precfock_b,
             "algo_b": algo_b}
        items = hard_cell_calcs(S, precfock_b, algo_b)
    else:
        v = VARIANTS[variant] if variant else None
        items = cluster_calcs(S, v["encut"], v["check"], v["box"], v["field"]) if v else calcs(S)
    text, info = potcar(potcars, v["suffix"] if v else "")
    lists = {"a": [], "b": []}
    record = {"potcars": info, "calcs": {}, "variant": variant, "settings": v}
    for it in items:
        lists.setdefault(it[0], [])
    for stage, c, sname, p, cell, inc, exe, seed in items:
        d = os.path.join(root, c)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "POSCAR"), "w") as fh:
            fh.write(poscar(c, p, cell))
        with open(os.path.join(d, "INCAR"), "w") as fh:
            fh.write(inc)
        with open(os.path.join(d, "KPOINTS"), "w") as fh:
            fh.write(GAMMA)
        with open(os.path.join(d, "POTCAR"), "w") as fh:
            fh.write(text)
        lists[stage].append(f"{c} {exe} {seed or '-'}")
        record["calcs"][c] = {"stage": stage, "structure": sname, "executable": f"vasp_{exe}", "seed": seed,
                              "atoms": int(len(p)), "molecules": int(len(p) // 3),
                              "volume_A3": float(abs(np.linalg.det(cell))),
                              "order": vasp_order(len(p)).tolist()}
    for s, lines in lists.items():
        with open(os.path.join(root, f"stage_{s}.list"), "w") as fh:
            fh.write("\n".join(lines) + "\n")
    with open(os.path.join(root, "inputs.json"), "w") as fh:
        json.dump(record, fh, indent=1)
    return record


# ---------------------------------------------------------------------------------------------------- VASP outputs
def _floats(s):
    return [float(x) for x in s.split()]


def parse_outcar(path, order=None):
    """{energy_eV, forces_eV_A (ours order), dipole_eA, elapsed_s, scf_steps, eps_inf (3, 3), done} from one OUTCAR."""
    text = open(path, errors="replace").read()
    out = {"done": "General timing and accounting" in text}
    e = re.findall(r"free  energy   TOTEN\s*=\s*(-?[\d.]+)\s*eV", text)
    out["energy_eV"] = float(e[-1]) if e else None
    blocks = re.findall(r"POSITION\s+TOTAL-FORCE \(eV/Angst\)\s*\n\s*-{10,}\n(.*?)\n\s*-{10,}", text, re.S)
    if blocks:
        F = np.array([_floats(l)[3:6] for l in blocks[-1].strip().splitlines()])
        if order is not None:
            G = np.zeros_like(F)
            G[np.asarray(order)] = F
            F = G
        out["forces_eV_A"] = F
    dip = re.findall(r"dipolmoment\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)", text)
    out["dipole_eA"] = np.array([float(x) for x in dip[-1]]) if dip else None
    t = re.search(r"Elapsed time \(sec\):\s*([\d.]+)", text)
    out["elapsed_s"] = float(t.group(1)) if t else None
    out["scf_steps"] = len(re.findall(r"LOOP:", text))
    m = re.findall(r"MACROSCOPIC STATIC DIELECTRIC TENSOR \(including local field effects in DFT\)\s*\n\s*-{10,}\n"
                   r"(.*?)\n\s*-{10,}", text, re.S)
    if not m:                                                  # another wording of the header: the last tensor
        m = re.findall(r"MACROSCOPIC STATIC DIELECTRIC TENSOR[^\n]*\n\s*-{10,}\n(.*?)\n\s*-{10,}", text, re.S)
    out["eps_inf"] = np.array([_floats(l)[:3] for l in m[-1].strip().splitlines()[:3]]) if m else None
    nodes = re.search(r"running\s+(?:on\s+)?(\d+)\s+(?:total cores|mpi-ranks)", text)
    out["cores"] = int(nodes.group(1)) if nodes else None
    return out


def read_vasp(root=os.path.join(OUT, "vasp")):
    rec = json.load(open(os.path.join(root, "inputs.json")))
    out = {}
    for c, info in rec["calcs"].items():
        p = os.path.join(root, c, "OUTCAR")
        if os.path.exists(p):
            out[c] = parse_outcar(p, info["order"])
            out[c]["molecules"], out[c]["volume_A3"] = info["molecules"], info["volume_A3"]
    return out


# ------------------------------------------------------------------------------------------------------- PySCF
def pyscf_args(direct=True, grid=4, conv_tol=1e-10, max_memory=None):
    from types import SimpleNamespace
    mm = max_memory or int(float(os.environ.get("PYSCF_MAX_MEMORY", 16000)))
    return SimpleNamespace(backend="cpu", xc=XC, direct=direct, auxbasis="def2-universal-jkfit", grid=grid,
                           nlc_level=None, conv_tol=conv_tol, max_memory=mm)


def ghosted(pos, keep, basis, max_memory):
    """the molecules in `keep` real, the rest ghost atoms (their basis, no charge): the counterpoise's monomer."""
    from pyscf import gto
    s = symbols(len(pos))
    atoms = []
    for k, (el, p) in enumerate(zip(s, np.asarray(pos, float))):
        atoms.append((el if k // 3 in keep else f"X-{el}", tuple(p)))
    return gto.M(atom=atoms, basis=basis, unit="Angstrom", verbose=0, max_memory=max_memory)


def run_pyscf(S, bases=BASES, only=None, out_path=os.path.join(OUT, "pyscf.json"), a=None, bulk=BULK):
    import e4_job19 as J
    import pyscf
    a = a or pyscf_args()
    rec = json.load(open(out_path)) if os.path.exists(out_path) else {}
    rec.setdefault("_meta", {})
    rec["_meta"].update({"pyscf": pyscf.__version__, "xc": XC, "grid": a.grid, "conv_tol": a.conv_tol,
                         "threads": int(os.environ.get("OMP_NUM_THREADS", 0) or 0)})

    def save():
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w") as fh:
            json.dump(rec, fh, indent=1)

    def todo(key):
        return (only is None or key.split("/")[1] in only) and key not in rec

    for basis in bases:
        for name in ("monomer", "dimer", "cluster6"):
            key = f"{basis}/{name}"
            if not todo(key):
                continue
            pos = S[name]["positions"]
            t0 = time.time()
            mol = J.molecule(pos, basis, a.max_memory)
            mf = J.scf(mol, a)
            r = {"energy_Eh": float(mf.e_tot), "basis_functions": int(mol.nao), "seconds": time.time() - t0}
            if name == "monomer":
                r["dipole_au"] = J.dipole_au(mf).tolist()
                t1 = time.time()
                r["alpha_au"] = J.polarisability(mol, a).tolist()
                r["alpha_seconds"] = time.time() - t1
            if name == "dimer":                                       # the counterpoise, beside (labels are raw)
                r["cp_monomers_Eh"] = [float(J.scf(ghosted(pos, {m}, basis, a.max_memory), a).e_tot) for m in (0, 1)]
            rec[key] = r
            save()
            print(f"  {key}: {r['energy_Eh']:.10f} Eh, {r['basis_functions']} functions, {r['seconds']:.0f} s",
                  flush=True)
    key = f"{bases[0]}/cluster6_df"                                    # the labels' setting: density fitted
    if (only is None or "cluster6_df" in only) and key not in rec:
        t0 = time.time()
        mf = J.scf(J.molecule(S["cluster6"]["positions"], bases[0], a.max_memory), pyscf_args(direct=False, grid=a.grid,
                   conv_tol=a.conv_tol, max_memory=a.max_memory))
        rec[key] = {"energy_Eh": float(mf.e_tot), "seconds": time.time() - t0}
        save()
        print(f"  {key}: {rec[key]['energy_Eh']:.10f} Eh, {rec[key]['seconds']:.0f} s", flush=True)
    dfa = pyscf_args(direct=False, grid=a.grid, conv_tol=a.conv_tol, max_memory=a.max_memory)
    cuts = sorted((x for x in (only or ()) if re.fullmatch(r"cut\d+_df", x)), key=lambda x: int(x[3:-3]))
    for basis in bases:                       # sections 6-7: the basis check and its cost, density fitted
        for name in ["monomer_df"] + cuts:
            key = f"{basis}/{name}"
            if only is None or name not in only or key in rec:
                continue
            pos = S["monomer"]["positions"] if name == "monomer_df" else cut_cluster(bulk, n=int(name[3:-3]))
            t0 = time.time()
            mol = J.molecule(pos, basis, a.max_memory)
            mf = J.scf(mol, dfa)
            rec[key] = {"energy_Eh": float(mf.e_tot), "basis_functions": int(mol.nao), "molecules": len(pos) // 3,
                        "seconds": time.time() - t0}
            if name != "monomer_df":
                rec["_meta"][name[:-3]] = {"bulk": bulk, "frame": CUT_FRAME, "molecules": len(pos) // 3}
            save()
            print(f"  {key}: {rec[key]['energy_Eh']:.10f} Eh, {mol.nao} functions, {rec[key]['seconds']:.0f} s",
                  flush=True)
    return rec


# -------------------------------------------------------------------------------------------------------- reading
def interaction_per_mol(E_cluster, E_mono, n, unit):
    return (E_cluster - n * E_mono) * unit / n


def cross_code(V, Q, bases=BASES, check=ENCUT_CHECK):
    """VASP against PySCF: the dimer's and cluster6's interaction per molecule (kcal/mol), the monomer's dipole (e A)
    and alpha_zz (A^3); each basis PASS if every number is inside BANDS.  None where a run is missing."""
    out = {"vasp": {}, "pyscf": {}, "verdict": {}}
    if "monomer" in V and V["monomer"]["energy_eV"] is not None:
        Em = V["monomer"]["energy_eV"]
        for c, n in (("dimer", 2), ("cluster6", 6)):
            if c in V and V[c]["energy_eV"] is not None:
                out["vasp"][f"{c}_inter"] = interaction_per_mol(V[c]["energy_eV"], Em, n, EV_KCAL)
        if V["monomer"]["dipole_eA"] is not None:
            out["vasp"]["dipole_eA"] = float(np.linalg.norm(V["monomer"]["dipole_eA"]))
    e2 = f"_e{check}" if check else None
    if e2 and all(k in V and V[k]["energy_eV"] is not None for k in ("monomer" + e2, "dimer" + e2)):
        out["vasp"]["dimer_inter" + e2] = interaction_per_mol(V["dimer" + e2]["energy_eV"],
                                                              V["monomer" + e2]["energy_eV"], 2, EV_KCAL)
    if all(k in V and V[k]["dipole_eA"] is not None for k in ("monomer_fp", "monomer_fm")):
        dmu = V["monomer_fp"]["dipole_eA"][2] - V["monomer_fm"]["dipole_eA"][2]
        out["vasp"]["alpha_zz_A3"] = float(abs(COULOMB * dmu / (2 * FIELD_MONO)))
        out["vasp"]["alpha_zz_sign"] = float(np.sign(dmu))
    for b in bases:
        m = Q.get(f"{b}/monomer")
        if not m:
            continue
        q = {"dipole_eA": float(np.linalg.norm(m["dipole_au"]) * BOHR)}
        if "alpha_au" in m:
            q["alpha_zz_A3"] = float(np.asarray(m["alpha_au"])[2, 2] * BOHR ** 3)
            q["alpha_iso_A3"] = float(np.trace(np.asarray(m["alpha_au"])) / 3 * BOHR ** 3)
        for c, n in (("dimer", 2), ("cluster6", 6)):
            r = Q.get(f"{b}/{c}")
            if r:
                q[f"{c}_inter"] = interaction_per_mol(r["energy_Eh"], m["energy_Eh"], n, HARTREE_KCAL)
                if c == "dimer" and "cp_monomers_Eh" in r:
                    q["dimer_inter_cp"] = (r["energy_Eh"] - sum(r["cp_monomers_Eh"])) * HARTREE_KCAL / 2
        out["pyscf"][b] = q
        checks = {}
        for c in ("dimer_inter", "cluster6_inter"):
            if c in q and c in out["vasp"]:
                checks[c] = abs(q[c] - out["vasp"][c]) <= BANDS["inter_per_mol_kcal"]
        if "dipole_eA" in out["vasp"]:
            checks["dipole"] = abs(q["dipole_eA"] / out["vasp"]["dipole_eA"] - 1) <= BANDS["dipole_rel"]
        if "alpha_zz_A3" in q and "alpha_zz_A3" in out["vasp"]:
            checks["alpha_zz"] = abs(q["alpha_zz_A3"] / out["vasp"]["alpha_zz_A3"] - 1) <= BANDS["alpha_zz_rel"]
        complete = len(checks) == 4
        out["verdict"][b] = {"checks": checks, "complete": complete,
                             "pass": bool(complete and all(checks.values()))}
    if e2 and "dimer_inter" in out["vasp"] and "dimer_inter" + e2 in out["vasp"]:
        d = abs(out["vasp"]["dimer_inter"] - out["vasp"]["dimer_inter" + e2])
        out["vasp_cutoff"] = {"diff_kcal_per_mol": d, "pass": bool(d <= BANDS["vasp_cutoff_kcal"])}
    passing = [b for b in bases if out["verdict"].get(b, {}).get("pass")]
    complete = [b for b in bases if out["verdict"].get(b, {}).get("complete")]
    if len(complete) == len(bases):
        out["decision"] = (f"clusters in PySCF at {passing[0]}" if passing else
                           "clusters move to VASP (no basis inside the bands)")
    return out


def cutoff_scan(V):
    """the revPBE cell at each cutoff against the highest: energy per molecule (kcal/mol), forces' rms (kcal/mol/A)."""
    have = [e for e in ENCUT_SCAN if f"bulk_gga_e{e}" in V and V[f"bulk_gga_e{e}"]["energy_eV"] is not None]
    if len(have) < 2:
        return {}
    top = V[f"bulk_gga_e{have[-1]}"]
    n = top["molecules"]
    out = {}
    for e in have:
        r = V[f"bulk_gga_e{e}"]
        dF = r["forces_eV_A"] - top["forces_eV_A"]
        out[e] = {"dE_per_mol_kcal": (r["energy_eV"] - top["energy_eV"]) * EV_KCAL / n,
                  "dF_rms_kcal_A": float(np.sqrt(np.mean(dF ** 2)) * EV_KCAL), "elapsed_s": r["elapsed_s"],
                  "scf_steps": r["scf_steps"]}
    return out


PHASE_A = {"bulk": 300, "slab": 30, "field": 20, "eps": 20}      # programme-plan.md section 4.7's periodic set


def costs(V, hyb_key="bulk_hyb_normal", eps_key="bulk_eps"):
    """measured hours (on the run's cores) and the projection for Phase A's periodic set; field cells are counted as
    a third of epsilon_inf's run (one field direction), or one cell energy until that is measured."""
    h = {c: r["elapsed_s"] / 3600 for c, r in V.items() if r.get("elapsed_s")}
    cores = {c: r["cores"] for c, r in V.items() if r.get("cores")}
    out = {"hours": h, "cores": cores}
    hyb = h.get(hyb_key)
    if hyb:
        slab = h.get("slab_f1") or h.get("slab_f0")
        eps = h.get(eps_key)                                 # an unfinished run has no elapsed time
        slab_est = hyb * (1 + SLAB_GAP / np.cbrt(V[hyb_key]["volume_A3"]))    # by the volume
        proj = {"bulk": PHASE_A["bulk"] * hyb, "slab": PHASE_A["slab"] * (slab or slab_est),
                "field": PHASE_A["field"] * (eps / 3 if eps else hyb), "eps": PHASE_A["eps"] * (eps or 4 * hyb)}
        out["projection_hours"] = proj
        out["projection_total_hours"] = float(sum(proj.values()))
        out["projection_measured"] = {"slab": bool(slab), "eps": bool(eps)}
    return out


def slab_response(V, S=None):
    """the slab's dipole change per area and field: 1 - 1/eps_perp = dmu / (A d eps0 E0), d the O layer's thickness."""
    if not all(k in V and V[k]["dipole_eA"] is not None for k in ("slab_f0", "slab_f1")):
        return {}
    dmu = V["slab_f1"]["dipole_eA"][2] - V["slab_f0"]["dipole_eA"][2]
    out = {"dmu_z_eA": float(dmu)}
    if S is not None:
        p, c = S["slab64"]["positions"], S["slab64"]["cell"]
        A = abs(np.linalg.det(c[:2, :2]))
        zO = p[0::3, 2]
        d = float(zO.max() - zO.min())
        x = abs(dmu) / (A * d * EPS0 * FIELD_SLAB)
        out.update({"area_A2": float(A), "thickness_A": d, "one_minus_inv_eps": float(x),
                    "eps_perp_eff": float(1 / (1 - x)) if x < 1 else None})
    return out


def net_forces(F):
    """the molecules' net forces (n, 3) from atomic forces in our order (O H H a molecule)."""
    return np.asarray(F).reshape(-1, 3, 3).sum(axis=1)


def _setting_diff(c_test, m_test, c_ref, m_ref, n):
    """a setting against its reference on the cell: the interaction per molecule (cell / n less the monomer, each at
    its setting; kcal/mol) and the molecules' net forces and atomic forces (rms, kcal/mol/A)."""
    di = ((c_test["energy_eV"] / n - m_test["energy_eV"]) - (c_ref["energy_eV"] / n - m_ref["energy_eV"])) * EV_KCAL
    dF = c_test["forces_eV_A"] - c_ref["forces_eV_A"]
    dN = net_forces(c_test["forces_eV_A"]) - net_forces(c_ref["forces_eV_A"])
    net = float(np.sqrt(np.mean(dN ** 2)) * EV_KCAL)
    ok = abs(di) <= BANDS_A0C["cell_inter_kcal"] and net <= BANDS_A0C["net_force_kcal_A"]
    return {"d_inter_per_mol_kcal": float(di), "net_force_rms_kcal_A": net,
            "atom_force_rms_kcal_A": float(np.sqrt(np.mean(dF ** 2)) * EV_KCAL), "inside": bool(ok)}


def _ok(V, *names):
    return all(k in V and V[k].get("energy_eV") is not None for k in names)


def read_a0c(out, Q, S=None):
    """section 6: the cell with the hard sets (the cutoff, PRECFOCK, the cross-code clusters at LOW_ENCUT, epsilon_inf,
    the slab, the cost) and the basis check on the cut cluster; each against BANDS_A0C, as fixed before the runs."""
    rep = {}
    root = os.path.join(out, "vasp_hard_cell")
    if os.path.exists(os.path.join(root, "inputs.json")):
        V = read_vasp(root)
        Vh = read_vasp(os.path.join(out, "vasp_hard")) if os.path.exists(os.path.join(out, "vasp_hard",
                                                                                         "inputs.json")) else {}
        top = CELL_SCAN[-1]
        scan = {}
        if _ok(V, f"cell_gga_e{top}", f"monomer_gga_e{top}"):
            n = V[f"cell_gga_e{top}"]["molecules"]
            for e in CELL_SCAN:
                if _ok(V, f"cell_gga_e{e}", f"monomer_gga_e{e}"):
                    scan[e] = _setting_diff(V[f"cell_gga_e{e}"], V[f"monomer_gga_e{e}"], V[f"cell_gga_e{top}"],
                                            V[f"monomer_gga_e{top}"], n)
                    scan[e]["hours"] = (V[f"cell_gga_e{e}"]["elapsed_s"] or 0) / 3600
        rep["cutoff_scan"] = scan
        low = {}                                                     # the cross-code clusters at LOW_ENCUT
        if _ok(V, *(f"{c}_e{LOW_ENCUT}" for c in ("monomer", "dimer", "cluster6"))) and _ok(Vh, "monomer", "dimer",
                                                                                            "cluster6"):
            for c, k in (("dimer", 2), ("cluster6", 6)):
                lo = interaction_per_mol(V[f"{c}_e{LOW_ENCUT}"]["energy_eV"], V[f"monomer_e{LOW_ENCUT}"]["energy_eV"],
                                         k, EV_KCAL)
                hi = interaction_per_mol(Vh[c]["energy_eV"], Vh["monomer"]["energy_eV"], k, EV_KCAL)
                low[c] = {"low": lo, "ref": hi, "diff": lo - hi}
            band = BANDS_A0C["cell_inter_kcal"]
            low["inside"] = bool(all(abs(low[c]["diff"]) <= band for c in ("dimer", "cluster6")))
        rep["low_cutoff_clusters"] = low
        if scan:                                                     # the cutoff, by section 6's rule
            if scan.get(LOW_ENCUT, {}).get("inside") and low.get("inside"):
                rep["cutoff"] = LOW_ENCUT
            elif scan.get(CELL_ENCUT, {}).get("inside"):
                rep["cutoff"] = CELL_ENCUT
            else:
                rep["cutoff"] = next((e for e in CELL_SCAN if scan.get(e, {}).get("inside") and e > CELL_ENCUT), None)
        if _ok(V, "cell_hyb_normal", "cell_hyb_fast", "monomer_fast") and _ok(Vh, "monomer"):
            n = V["cell_hyb_normal"]["molecules"]
            f = _setting_diff(V["cell_hyb_fast"], V["monomer_fast"], V["cell_hyb_normal"], Vh["monomer"], n)
            tn, tf = V["cell_hyb_normal"]["elapsed_s"], V["cell_hyb_fast"]["elapsed_s"]
            f["speedup"] = (tn / tf) if tn and tf else None
            rep["precfock_fast"] = f
            rep["precfock"] = "Fast" if f["inside"] else "Normal"
        if _ok(V, "cell_hyb_algonormal", "cell_hyb_normal"):           # section 7: the optimiser's timing
            n = V["cell_hyb_normal"]["molecules"]
            a_, b_ = V["cell_hyb_algonormal"], V["cell_hyb_normal"]
            dE = (a_["energy_eV"] - b_["energy_eV"]) * EV_KCAL / n
            dN = float(np.sqrt(np.mean((net_forces(a_["forces_eV_A"]) - net_forces(b_["forces_eV_A"])) ** 2)) * EV_KCAL)
            same = abs(dE) <= ALGO_SAME["energy_kcal"] and dN <= ALGO_SAME["net_force_kcal_A"]
            rep["algo_normal"] = {"d_energy_per_mol_kcal": float(dE), "net_force_rms_kcal_A": dN, "same": bool(same),
                                  "speedup": (b_["elapsed_s"] / a_["elapsed_s"]) if a_["elapsed_s"] else None,
                                  "scf_steps": a_["scf_steps"]}
        if V.get("cell_eps", {}).get("eps_inf") is not None:
            E = V["cell_eps"]["eps_inf"]
            rep["eps_inf"] = {"tensor": E.tolist(), "mean_diag": float(np.trace(E) / 3)}
        rep["slab"] = slab_response(V, S)
        key = "cell_hyb_fast" if rep.get("precfock") == "Fast" else "cell_hyb_normal"
        al = rep.get("algo_normal")
        if key == "cell_hyb_normal" and al and al["same"] and (al["speedup"] or 0) > 1:
            key = "cell_hyb_algonormal"
        rep["costs"] = costs(V, key, "cell_eps")
        rep["costs"]["at"] = key
        rep["missing"] = sorted(set(json.load(open(os.path.join(root, "inputs.json")))["calcs"]) - set(V))
        rep["unfinished"] = sorted(c for c, r in V.items() if not r["done"])
    b0, b1 = BASES
    need = [f"{b}/{c}" for b in (b0, b1) for c in ("monomer_df", "cut16_df")]
    if all(k in Q for k in need):
        inter = {}
        for b in (b0, b1):
            c16, m = Q[f"{b}/cut16_df"], Q[f"{b}/monomer_df"]
            inter[b] = (c16["energy_Eh"] - c16["molecules"] * m["energy_Eh"]) * HARTREE_KCAL / c16["molecules"]
        d = inter[b0] - inter[b1]
        rep["basis_check"] = {"inter_per_mol_kcal": inter, "tz_minus_qz": d,
                              "inside": bool(abs(d) <= BANDS_A0C["basis_tz_qz_kcal"]),
                              "basis": b0 if abs(d) <= BANDS_A0C["basis_tz_qz_kcal"] else b1}
    rep["large_cuts"] = {k: {"basis_functions": v.get("basis_functions"), "hours": v["seconds"] / 3600,
                             "molecules": v.get("molecules")}
                         for k, v in Q.items() if re.fullmatch(r"[^/]+/cut\d+_df", k) and not k.endswith("/cut16_df")}
    return rep


def run_read(a):
    V = read_vasp(os.path.join(a.out, "vasp")) if os.path.exists(os.path.join(a.out, "vasp", "inputs.json")) else {}
    qp = os.path.join(a.out, "pyscf.json")
    Q = json.load(open(qp)) if os.path.exists(qp) else {}
    S = load_structures(os.path.join(a.out, "structures.npz"))[0] if os.path.exists(
        os.path.join(a.out, "structures.npz")) else None
    rep = {"cutoff_scan": cutoff_scan(V), "cross_code": cross_code(V, Q), "costs": costs(V),
           "slab": slab_response(V, S), "bands": BANDS}
    if "bulk_hyb_normal" in V and "bulk_hyb_fast" in V and V["bulk_hyb_fast"]["energy_eV"] is not None:
        n, r0, r1 = V["bulk_hyb_normal"]["molecules"], V["bulk_hyb_normal"], V["bulk_hyb_fast"]
        rep["precfock_fast"] = {"dE_per_mol_kcal": (r1["energy_eV"] - r0["energy_eV"]) * EV_KCAL / n,
                                "dF_rms_kcal_A": float(np.sqrt(np.mean((r1["forces_eV_A"] - r0["forces_eV_A"]) ** 2))
                                                       * EV_KCAL),
                                "speedup": (r0["elapsed_s"] / r1["elapsed_s"]) if r1["elapsed_s"] else None}
    if "bulk_eps" in V and V["bulk_eps"]["eps_inf"] is not None:
        E = V["bulk_eps"]["eps_inf"]
        rep["eps_inf"] = {"tensor": E.tolist(), "mean_diag": float(np.trace(E) / 3)}
    if "bulk_gga_e%d" % ENCUT in V and "bulk_hyb_normal" in V:
        g, hh = V["bulk_gga_e%d" % ENCUT], V["bulk_hyb_normal"]
        if g["elapsed_s"] and hh["elapsed_s"]:
            rep["hybrid_over_gga_time"] = hh["elapsed_s"] / g["elapsed_s"]
    rep["exploratory"] = {}
    for name, v in VARIANTS.items():                                 # section 5: after the verdict, not registered
        root = os.path.join(a.out, f"vasp_{name}")
        if os.path.exists(os.path.join(root, "inputs.json")):
            Vv = read_vasp(root)
            cc = cross_code(Vv, Q, check=v["check"])
            if "decision" in cc:
                cc["if_adopted"] = cc.pop("decision")
            cc["hours"] = {c: r["elapsed_s"] / 3600 for c, r in Vv.items() if r.get("elapsed_s")}
            rep["exploratory"][name] = {"settings": v, **cc}
    rep["a0c"] = read_a0c(a.out, Q, S)
    missing = sorted(set(json.load(open(os.path.join(a.out, "vasp", "inputs.json")))["calcs"]) - set(V)) if V else []
    rep["vasp_missing"] = missing
    rep["vasp_unfinished"] = sorted(c for c, r in V.items() if not r["done"])
    with open(os.path.join(a.out, "read.json"), "w") as fh:
        json.dump(rep, fh, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    print_report(rep)
    return rep


def print_report(rep):
    print("A0 (notes/e4-a0-plan.md): revPBE0, VASP and PySCF")
    if rep["cutoff_scan"]:
        print("1. the revPBE cell against the highest cutoff (kcal/mol per molecule; forces' rms kcal/mol/A; time):")
        for e, r in rep["cutoff_scan"].items():
            print(f"   {e} eV: {r['dE_per_mol_kcal']:+.4f}, {r['dF_rms_kcal_A']:.4f}, {r['elapsed_s'] or 0:.0f} s, "
                  f"{r['scf_steps']} SCF steps")
    if "precfock_fast" in rep:
        r = rep["precfock_fast"]
        print(f"   revPBE0, PRECFOCK Fast against Normal: {r['dE_per_mol_kcal']:+.4f} kcal/mol per molecule, forces "
              f"{r['dF_rms_kcal_A']:.4f} kcal/mol/A, {r['speedup'] or 0:.2f}x faster")
    if "hybrid_over_gga_time" in rep:
        print(f"   revPBE0 / revPBE time on the cell: {rep['hybrid_over_gga_time']:.1f}x")
    cc = rep["cross_code"]
    print("2. the two codes (interaction per molecule kcal/mol; dipole e A; alpha_zz A^3):")
    print(f"   VASP {ENCUT} eV: " + ", ".join(f"{k} {v:+.4f}" for k, v in cc["vasp"].items()))
    for b, q in cc["pyscf"].items():
        v = cc["verdict"].get(b, {})
        print(f"   PySCF {b}: " + ", ".join(f"{k} {x:+.4f}" for k, x in q.items()) +
              f"  [{'PASS' if v.get('pass') else ('FAIL' if v.get('complete') else 'incomplete')}: "
              + ", ".join(f"{k} {'ok' if ok else 'out'}" for k, ok in v.get("checks", {}).items()) + "]")
    if "vasp_cutoff" in cc:
        print(f"   VASP's own cutoff: the dimer's interaction {ENCUT} against {ENCUT_CHECK} eV differs by "
              f"{cc['vasp_cutoff']['diff_kcal_per_mol']:.4f} kcal/mol per molecule "
              f"[{'PASS' if cc['vasp_cutoff']['pass'] else 'FAIL'}]")
    if "decision" in cc:
        print(f"   => {cc['decision']}")
    c = rep["costs"]
    if "projection_total_hours" in c:
        print("3. measured hours: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(c["hours"].items())))
        print("   Phase A's periodic set, projected at the run's cores: " + ", ".join(
            f"{k} {v:.0f} h" for k, v in c["projection_hours"].items()) + f"; total {c['projection_total_hours']:.0f} h"
            + ("" if all(c["projection_measured"].values()) else " (slab or eps estimated from the cell: stage b "
                                                                 "measures them)"))
    if rep.get("slab"):
        s = rep["slab"]
        print(f"   the slab under {FIELD_SLAB} V/A: dmu_z {s['dmu_z_eA']:+.4f} e A" +
              (f", 1 - 1/eps_perp {s['one_minus_inv_eps']:.3f} (eps_perp {s['eps_perp_eff']:.3f})"
               if s.get("eps_perp_eff") else ""))
    if "eps_inf" in rep:
        print(f"   epsilon_inf of the cell: {rep['eps_inf']['mean_diag']:.4f} (diagonal mean)")
    for name, x in rep.get("exploratory", {}).items():
        st = x["settings"]
        print(f"exploratory, after the verdict (notes/e4-a0-plan.md section 5): VASP {name}, {st['encut']} eV, "
              f"a {st['box']:g} A box, POTCARs O{st['suffix']} H{st['suffix']}")
        print("   VASP: " + ", ".join(f"{k} {v:+.4f}" for k, v in x["vasp"].items()))
        for b, v in x["verdict"].items():
            state = "inside every band" if v["pass"] else ("outside" if v["complete"] else "incomplete")
            print(f"   against PySCF {b}: {state} (" + ", ".join(
                f"{k} {'ok' if ok else 'out'}" for k, ok in v["checks"].items()) + ")")
        if "vasp_cutoff" in x:
            print(f"   VASP's own cutoff ({st['encut']} against {st['check']} eV): "
                  f"{x['vasp_cutoff']['diff_kcal_per_mol']:.4f} kcal/mol per molecule "
                  f"[{'inside' if x['vasp_cutoff']['pass'] else 'outside'}]")
        if "if_adopted" in x:
            print(f"   if these settings were adopted: {x['if_adopted']}")
        print("   hours: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(x["hours"].items())))
    print_a0c(rep.get("a0c", {}))
    if rep["vasp_missing"] or rep["vasp_unfinished"]:
        print(f"   not run yet: {', '.join(rep['vasp_missing']) or '-'}; unfinished: "
              f"{', '.join(rep['vasp_unfinished']) or '-'}")


def print_a0c(r):
    if not r:
        return
    print("A0c (notes/e4-a0-plan.md section 6; Vadic's decisions of 6 Dec): the hard sets on the cell, the basis check")
    if r.get("cutoff_scan"):
        print(f"   revPBE, cell and monomer against {CELL_SCAN[-1]} eV (interaction per molecule kcal/mol; net and "
              f"atomic forces' rms kcal/mol/A; hours):")
        for e, x in r["cutoff_scan"].items():
            print(f"   {e} eV: {x['d_inter_per_mol_kcal']:+.4f}, {x['net_force_rms_kcal_A']:.4f}, "
                  f"{x['atom_force_rms_kcal_A']:.4f}, {x['hours']:.2f} h [{'inside' if x['inside'] else 'outside'}]")
    low = r.get("low_cutoff_clusters")
    if low:
        print(f"   the clusters at {LOW_ENCUT} against {CELL_ENCUT} eV (revPBE0, interaction per molecule): dimer "
              f"{low['dimer']['diff']:+.4f}, cluster6 {low['cluster6']['diff']:+.4f} "
              f"[{'inside' if low['inside'] else 'outside'}]")
    if "cutoff" in r:
        print(f"   => the cutoff: {r['cutoff']} eV")
    if "precfock_fast" in r:
        f = r["precfock_fast"]
        print(f"   revPBE0, PRECFOCK Fast against Normal: {f['d_inter_per_mol_kcal']:+.4f} kcal/mol per molecule, net "
              f"forces {f['net_force_rms_kcal_A']:.4f}, atomic {f['atom_force_rms_kcal_A']:.4f} kcal/mol/A, "
              f"{f['speedup'] or 0:.2f}x faster [{'inside' if f['inside'] else 'outside'}] => {r['precfock']}")
    if "algo_normal" in r:
        x = r["algo_normal"]
        print(f"   revPBE0, ALGO Normal against All (section 7): {x['d_energy_per_mol_kcal']:+.5f} kcal/mol per "
              f"molecule, "
              f"net forces {x['net_force_rms_kcal_A']:.4f} kcal/mol/A, {x['scf_steps']} SCF steps, "
              f"{x['speedup'] or 0:.2f}x faster [{'the same' if x['same'] else 'not the same'}]")
    if "eps_inf" in r:
        print(f"   epsilon_inf of the cell: {r['eps_inf']['mean_diag']:.4f} (diagonal mean)")
    if r.get("slab"):
        s = r["slab"]
        print(f"   the slab under {FIELD_SLAB} V/A: dmu_z {s['dmu_z_eA']:+.4f} e A" +
              (f", eps_perp {s['eps_perp_eff']:.3f}" if s.get("eps_perp_eff") else ""))
    c = r.get("costs", {})
    if "projection_total_hours" in c:
        print(f"   Phase A's periodic set with the hard sets ({c['at']}), at the run's cores: " + ", ".join(
            f"{k} {v:.0f} h" for k, v in c["projection_hours"].items()) + f"; total {c['projection_total_hours']:.0f} h"
            + ("" if all(c["projection_measured"].values()) else " (slab or eps estimated: stage b measures them)"))
    if r.get("missing") or r.get("unfinished"):
        print(f"   not run yet: {', '.join(r.get('missing', [])) or '-'}; unfinished: "
              f"{', '.join(r.get('unfinished', [])) or '-'}")
    for k, x in r.get("large_cuts", {}).items():
        print(f"   {k} ({x['molecules']} molecules, {x['basis_functions']} functions): {x['hours']:.2f} h")
    if "basis_check" in r:
        b = r["basis_check"]
        it = b["inter_per_mol_kcal"]
        print(f"   the basis check, {CUT_N} molecules cut from a training cell: TZVPPD {it[BASES[0]]:+.4f}, QZVPPD "
              f"{it[BASES[1]]:+.4f} kcal/mol per molecule; difference {b['tz_minus_qz']:+.4f} "
              f"[{'inside' if b['inside'] else 'outside'} {BANDS_A0C['basis_tz_qz_kcal']}] => clusters at {b['basis']}")


# ---------------------------------------------------------------------------------------------------------- main
def default_potcars():
    for base in (os.environ.get("VASP_PP_PATH"), os.environ.get("VASP_PSP_DIR")):
        if base:
            for sub in ("potpaw_PBE", "potpaw_PBE.54", "PBE", ""):
                if os.path.exists(os.path.join(base, sub, "O", "POTCAR")):
                    return os.path.join(base, sub)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("structures")
    s.add_argument("--clusters", default=CLUSTERS)
    s.add_argument("--bulk", default=BULK)
    s.add_argument("--out", default=OUT)
    v = sub.add_parser("vasp-inputs")
    v.add_argument("--potcars", default=None, help="the PBE PAW set's directory (O/POTCAR, H/POTCAR inside)")
    v.add_argument("--out", default=OUT)
    v.add_argument("--variant", choices=sorted(VARIANTS) + ["hard_cell"], default=None,
                   help="section 5's exploratory cross-code calculations, or section 6's hard_cell "
                        "(results/e4_a0/vasp_<variant>/)")
    v.add_argument("--precfock_b", choices=("Fast", "Normal"), default="Fast",
                   help="hard_cell's stage b (epsilon_inf, the slab): Fast unless stage a rules it out")
    v.add_argument("--algo_b", choices=("All", "Normal"), default="All",
                   help="hard_cell's stage b optimiser: Normal if stage c finds it the same and faster")
    q = sub.add_parser("pyscf")
    q.add_argument("--only", default=None, help="comma-separated: monomer, dimer, cluster6, cluster6_df; sections "
                                                "6-7's monomer_df and cut<N>_df (N molecules) run only when named")
    q.add_argument("--bases", default=",".join(BASES))
    q.add_argument("--out", default=OUT)
    q.add_argument("--bulk", default=BULK, help="the training cells the basis check's cluster is cut from")
    r = sub.add_parser("read")
    r.add_argument("--out", default=OUT)
    a = ap.parse_args()
    os.chdir(REPO)
    if a.cmd == "structures":
        S, src = build_structures(a.clusters, a.bulk)
        os.makedirs(a.out, exist_ok=True)
        save_structures(S, src, os.path.join(a.out, "structures.npz"))
        counts = ", ".join(f"{k} ({len(v['positions']) // 3})" for k, v in S.items())
        print(f"structures: {counts}; the dimer's O-O "
              f"{src['dimer_OO_A']:.3f} A; written {os.path.join(a.out, 'structures.npz')}")
    elif a.cmd == "vasp-inputs":
        pot = a.potcars or default_potcars()
        if not pot:
            sys.exit("no POTCARs found: give --potcars <the PBE PAW set's directory>")
        S, _ = load_structures(os.path.join(a.out, "structures.npz"))
        root = os.path.join(a.out, f"vasp_{a.variant}" if a.variant else "vasp")
        rec = write_vasp_inputs(S, pot, root, a.variant, a.precfock_b, a.algo_b)
        print("POTCARs: " + "; ".join(f"{k} {v['TITEL']} (ENMAX {v['ENMAX']})" for k, v in rec["potcars"].items()))
        for st in ("a", "b"):
            names = [c for c, i in rec["calcs"].items() if i["stage"] == st]
            if names:
                print(f"stage {st} ({root}): " + ", ".join(names))
    elif a.cmd == "pyscf":
        S, _ = load_structures(os.path.join(a.out, "structures.npz"))
        only = set(a.only.split(",")) if a.only else None
        run_pyscf(S, tuple(a.bases.split(",")), only, os.path.join(a.out, "pyscf.json"), bulk=a.bulk)
    else:
        run_read(a)


if __name__ == "__main__":
    main()
