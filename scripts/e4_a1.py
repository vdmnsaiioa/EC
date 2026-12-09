"""
e4_a1.py -- Phase A, A1: the training labels (notes/e4-a1-runbook.md, 7 Dec 2026).  NumPy only; VASP runs in the
batch scripts (run_e4_a1_cells.sh), PySCF in scripts/e4_job19.py label (run_e4_a1_label.sh).

    python scripts/e4_a1.py order                 # the 210 cells' fixed order (train then valid, rng 20261207)
    python scripts/e4_a1.py cell-inputs K         # results/e4_a1/vasp/cell_K/: POSCAR, KPOINTS, POTCAR, two INCARs
    python scripts/e4_a1.py cell-parse K          # results/e4_a1/cells/cell_K.npz from its two OUTCARs (or .failed.json)
    python scripts/e4_a1.py wp6                   # cell 0's Berry phase decides the dipoles (results/e4_a1/wp6.json)
    python scripts/e4_a1.py check-cells           # WP2's checks on every cell so far (against MB-pol, with D3)
    python scripts/e4_a1.py check-labels SET      # WP1's checks on a PySCF set (match, calibration, train)
    python scripts/e4_a1.py eps-inputs K          # WP5: results/e4_a1/eps/cell_K/ (revPBE0, LCALCEPS, vasp_std)
    python scripts/e4_a1.py eps-parse K           # WP5: results/e4_a1/eps/eps_K.json (or .failed.json)
    python scripts/e4_a1.py d3 SET|all            # WP3 (env d3): D3 in four variants, results/e4_a1/d3/<set>.npz
    python scripts/e4_a1.py pins                  # WP4: D3's C6 into results/e4_a1/pins.json, and its check
    python scripts/e4_a1.py assemble              # WP7: the training files (clusters, probes, cells) and their check
    python scripts/e4_a1.py verify                # WP7's check alone, on the files written
    python scripts/e4_a1.py status                # login node: every WP, the hours against the caps

The cells (WP2) are E4's 64-molecule frames from rigid MB-pol MD, the training and validation splits (180 + 30), in
the order numpy.random.default_rng(20261207).permutation(210) over train then valid: cell K is the K-th of that
order, so any prefix is a random subset.  Never the test split (runbook section 5).  Each cell runs revPBE (writes the
wavefunctions), then revPBE0 from them, at section 2's settings (scripts/e4_a0.py's incar(), the hard PAW sets O_h,
H_h, 1000 eV, PRECFOCK Normal, ALGO Normal, Gamma only).  Its label is E_cell - 64 E_monomer, the monomer VASP's at
the same settings (results/e4_a0/vasp_hard/monomer/OUTCAR).
"""
import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import e4_a0 as A                                         # noqa: E402

OUT = "results/e4_a1"
SPLITS = (("train", "data/e4/train_n64.npz"), ("valid", "data/e4/valid_n64.npz"))
N_SPLIT = {"train": 180, "valid": 30}
SEED = 20261207
N_CELLS = 210
N_MOL = 64
POTCARS = "/home/energy/modules/software/VASP/vasp-potpaw-64/potpaw_PBE"
SUFFIX = "_h"
ENCUT = 1000
NELM = 150
MONOMER_OUTCAR = "results/e4_a0/vasp_hard/monomer/OUTCAR"
A0_CELL = ("results/e4_a0/vasp_hard_cell/cell_hyb_algonormal/OUTCAR",          # A0d's revPBE0 cell, ALGO Normal:
           os.path.expanduser("~/EC/results/e4_a0/vasp_hard_cell/cell_hyb_algonormal/OUTCAR"))   # train frame 0
A0_PYSCF = "results/e4_a0/pyscf.json"
A0_STRUCTURES = "results/e4_a0/structures.npz"
EV_KCAL, HARTREE_KCAL, BOHR = A.EV_KCAL, A.HARTREE_KCAL, A.BOHR

# runbook section 4's checks, fixed before any A1 run
WP1 = {"dipole_rel": 1e-3, "alpha_iso_rel": 1e-2, "cluster6_kcal": 0.005, "basis": "def2-qzvppd"}
WP2 = {"robust_k": 5.0, "mad_scale": 1.4826, "min_cells": 3,       # Vadic, 7 Dec: against MB-pol, all cells so far
       "force_max_kcal_A": 50.0, "hours": 2.6, "hours_factor": 1.5,
       "d3_dampings": ("zero", "bj"),       # Vadic, 8 Dec (after cell 2's flag): with two-body D3, flag under either
       "cpu_ref": "E5-2650 v4", "cpu_min_cells": 3}   # Vadic, 8 Dec (other node types): the time band per CPU model
D3_CELLS = os.path.join(OUT, "d3", "cells.npz")
WP6 = {"added_max": 0.15}
# WP5 (Vadic, 9 Dec: start on A0's ε_∞ run before the planning session's stage b read): A0's cell_eps (11419079),
# revPBE0 with LCALCEPS from scratch, vasp_std at Γ, 12 ranks: 9.82 h, peak 68.1 GiB, ε_∞ 1.717
WP5 = {"cells": 20, "a0_hours": 9.82, "time_factor": 1.3, "a0_peak_gib": 68.1, "a0_eps_iso": 1.7166,
       "a0_outcar": os.path.expanduser("~/EC/results/e4_a0/vasp_hard_cell/cell_eps/OUTCAR")}
CAPS = {"vasp_h": 1000.0, "pyscf_h": 60.0, "stop_at": 0.8, "vasp_jobs": 4, "pyscf_jobs": 1}
JOB_NAMES = {"vasp": ("e4_a1_cells", "e4_a1_cnode", "e4_a1_eps"), "pyscf": ("e4_a1_label",)}   # cnode: 4 cells a node
SETS = ("match", "calibration", "train")


# ------------------------------------------------------------------------------------------------------- the cells
def cell_order(seed=SEED, n=N_CELLS):
    """perm[K] is cell K's index into train (0-179) then valid (180-209)."""
    return np.random.default_rng(seed).permutation(n)


def frames(splits=SPLITS):
    """[(split, file, positions (F, 192, 3), cell (3, 3), time_ps (F,), source (F,))], train then valid."""
    out = []
    for name, path in splits:
        if "test" in os.path.basename(path):
            raise SystemExit(f"{path}: a test split is never labelled in A1 (runbook section 5)")
        d = np.load(path, allow_pickle=False)
        out.append((name, path, np.asarray(d["positions"], float), np.asarray(d["cell"], float),
                    np.asarray(d["time_ps"], float), np.asarray(d["source"])))
    return out


def cell_source(k, F=None, perm=None):
    """cell K: {split, file, frame, positions (192, 3) A, cell (3, 3) A, time_ps, source}."""
    F = F if F is not None else frames()
    sizes = [len(f[2]) for f in F]
    if sum(sizes) != N_CELLS or any(len(f[2]) != N_SPLIT.get(f[0], len(f[2])) for f in F):
        raise SystemExit(f"the splits hold {sizes} frames, not 180 + 30")
    if not 0 <= k < N_CELLS:
        raise SystemExit(f"no cell {k}: 0-{N_CELLS - 1}")
    j = int((perm if perm is not None else cell_order())[k])
    for name, path, P, cell, t, src in F:
        if j < len(P):
            if P.shape[1] != 3 * N_MOL:
                raise SystemExit(f"{path}: {P.shape[1] // 3} molecules, not {N_MOL}")
            return {"split": name, "file": path, "frame": j, "positions": P[j], "cell": cell, "time_ps": float(t[j]),
                    "source": src[j].item()}
        j -= len(P)
    raise AssertionError


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def wp6_decision(out=OUT):
    p = os.path.join(out, "wp6.json")
    return json.load(open(p)) if os.path.exists(p) else None


def cell_incars(k, lcalcpol):
    """section 2's two INCARs, as e4_a0.incar() writes them; LCALCPOL on the revPBE0 run if lcalcpol (WP6)."""
    g = A.incar(f"a1_cell_{k}_revpbe", False, ENCUT, N_MOL, extra={"LWAVE": ".TRUE."})
    x = {"PRECFOCK": "Normal", "ISTART": 1, "ALGO": "Normal"}
    if lcalcpol:
        x["LCALCPOL"] = ".TRUE."
    h = A.incar(f"a1_cell_{k}_revpbe0", True, ENCUT, N_MOL, extra=x)
    return g, h


def write_cell_inputs(k, out=OUT, potcars=POTCARS, F=None, replace=False):
    """results/e4_a1/vasp/cell_K/: POSCAR (O then H), KPOINTS (Gamma), POTCAR (O_h, H_h), INCAR.revpbe,
    INCAR.revpbe0, cell.json.  Cell 0 carries WP6's LCALCPOL unless wp6.json has decided against it; every other cell
    waits for wp6.json.  Inputs already there are kept if the same; if not, refused unless replace (the old ones are
    kept as *.prev)."""
    dec = wp6_decision(out)
    if k == 0:
        pol = True if dec is None else bool(dec["lcalcpol"])
    elif dec is None:
        raise SystemExit("WP6 has not been decided on cell 0: run cell 0 and `e4_a1.py wp6` first")
    else:
        pol = bool(dec["lcalcpol"])
    s = cell_source(k, F)
    g, h = cell_incars(k, pol)
    text, info = A.potcar(potcars, SUFFIX)
    files = {"POSCAR": A.poscar(f"a1_cell_{k} {s['split']} frame {s['frame']}", s["positions"], s["cell"]),
             "KPOINTS": A.GAMMA, "POTCAR": text, "INCAR.revpbe": g, "INCAR.revpbe0": h}
    d = os.path.join(out, "vasp", f"cell_{k}")
    os.makedirs(d, exist_ok=True)
    differ = [f for f, t in files.items() if os.path.exists(os.path.join(d, f)) and open(os.path.join(d, f)).read() != t]
    if differ and not replace:
        raise SystemExit(f"{d}: {', '.join(differ)} differ from what would be written now; nothing changed "
                         "(--replace keeps the old as *.prev)")
    for f in differ:
        os.replace(os.path.join(d, f), os.path.join(d, f + ".prev"))
    for f, t in files.items():
        p = os.path.join(d, f)
        if not os.path.exists(p):
            with open(p, "w") as fh:
                fh.write(t)
    rec = {"cell": k, "split": s["split"], "file": s["file"], "frame": s["frame"], "time_ps": s["time_ps"],
           "source": s["source"], "lcalcpol": pol, "order_seed": SEED, "incar_revpbe_sha": sha(g),
           "incar_revpbe0_sha": sha(h), "potcars": {e: v["TITEL"] for e, v in info.items()},
           "order": A.vasp_order(3 * N_MOL).tolist()}
    with open(os.path.join(d, "cell.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    return rec


def eps_incar(k):
    """WP5's INCAR: section 2's revPBE0 with LCALCEPS, from scratch, as A0's cell_eps (11419079): the revPBE0 cell's
    INCAR without ISTART and LCALCPOL."""
    return A.incar(f"a1_eps_{k}", True, ENCUT, N_MOL,
                   extra={"PRECFOCK": "Normal", "ALGO": "Normal", "LCALCEPS": ".TRUE."})


def write_eps_inputs(k, out=OUT, potcars=POTCARS, F=None, replace=False):
    """results/e4_a1/eps/cell_K/ (WP5, the first 20 cells of WP2's order): POSCAR as the cell's, KPOINTS Γ (one
    point, run with vasp_std), POTCAR (O_h, H_h), INCAR (eps_incar), eps.json.  Inputs already there are kept if the
    same; if not, refused unless replace (the old kept as *.prev)."""
    if not 0 <= k < WP5["cells"]:
        raise SystemExit(f"WP5 labels the first {WP5['cells']} cells of WP2's order, not cell {k}")
    s = cell_source(k, F)
    text, info = A.potcar(potcars, SUFFIX)
    inc = eps_incar(k)
    files = {"POSCAR": A.poscar(f"a1_cell_{k} {s['split']} frame {s['frame']}", s["positions"], s["cell"]),
             "KPOINTS": A.GAMMA, "POTCAR": text, "INCAR": inc}
    d = os.path.join(out, "eps", f"cell_{k}")
    os.makedirs(d, exist_ok=True)
    differ = [f for f, t in files.items() if os.path.exists(os.path.join(d, f)) and open(os.path.join(d, f)).read() != t]
    if differ and not replace:
        raise SystemExit(f"{d}: {', '.join(differ)} differ from what would be written now; nothing changed "
                         "(--replace keeps the old as *.prev)")
    for f in differ:
        os.replace(os.path.join(d, f), os.path.join(d, f + ".prev"))
    for f, t in files.items():
        p = os.path.join(d, f)
        if not os.path.exists(p):
            with open(p, "w") as fh:
                fh.write(t)
    rec = {"cell": k, "split": s["split"], "file": s["file"], "frame": s["frame"], "time_ps": s["time_ps"],
           "source": s["source"], "order_seed": SEED, "incar_sha": sha(inc),
           "potcars": {e: v["TITEL"] for e, v in info.items()}}
    with open(os.path.join(d, "eps.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    return rec


def parse_eps(k, out=OUT):
    """WP5: results/e4_a1/eps/eps_K.json from cell_K/OUTCAR: ε_∞ (3x3, with local field effects), its isotropic mean,
    the run's energy against the cell's revPBE0 label (vasp_std against vasp_gam, for the record), time, memory, node.
    A run that did not finish, did not converge or printed no tensor: eps_K.failed.json."""
    d = os.path.join(out, "eps", f"cell_{k}")
    p = os.path.join(d, "OUTCAR")
    why = []
    r = parse_run(p, A.vasp_order(3 * N_MOL)) if os.path.exists(p) else None
    if r is None:
        why.append("no OUTCAR")
    else:
        if not r["done"]:
            why.append("OUTCAR has no 'General timing' (did not finish)")
        if not r["ediff_reached"]:
            why.append("EDIFF never reached")
        if r["eps_inf"] is None:
            why.append("no dielectric tensor")
    os.makedirs(os.path.join(out, "eps"), exist_ok=True)
    if why:
        with open(os.path.join(out, "eps", f"eps_{k}.failed.json"), "w") as fh:
            json.dump({"cell": k, "why": why}, fh, indent=1)
        return False, {"cell": k, "why": why}
    e = np.asarray(r["eps_inf"], float)
    node, model = node_record(d)
    rec = {"cell": k, "eps_inf": e.tolist(), "eps_iso": float(np.trace(e) / 3), "energy_eV": r["energy_eV"],
           "elapsed_s": r["elapsed_s"], "hours": r["elapsed_s"] / 3600 if r["elapsed_s"] else None,
           "scf_steps": r["scf_steps"], "max_memory_kb": r["max_memory_kb"], "cores": r["cores"], "node": node,
           "cpu_model": model, "incar_sha": sha(open(os.path.join(d, "INCAR")).read())}
    cp = os.path.join(out, "cells", f"cell_{k}.npz")
    if os.path.exists(cp):
        rec["cell_energy_eV"] = float(np.load(cp)["energy_eV"])
        rec["energy_minus_cell_eV"] = rec["energy_eV"] - rec["cell_energy_eV"]
    with open(os.path.join(out, "eps", f"eps_{k}.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    f = os.path.join(out, "eps", f"eps_{k}.failed.json")
    if os.path.exists(f):
        os.remove(f)
    return True, rec


# ------------------------------------------------------------------------------------------------------ parsing
_V3 = r"\(\s*(-?[\d.]+(?:[Ee][-+]?\d+)?)\s+(-?[\d.]+(?:[Ee][-+]?\d+)?)\s+(-?[\d.]+(?:[Ee][-+]?\d+)?)\s*\)"


def parse_run(path, order=None, nelm=NELM):
    """e4_a0.parse_outcar plus: converged (EDIFF reached in fewer than NELM steps), the SCF loops' and the ionic
    step's wall times, the Berry phase's dipoles (LCALCPOL, e A), the largest memory VASP reports (kB)."""
    r = A.parse_outcar(path, order)
    text = open(path, errors="replace").read()
    r["ediff_reached"] = "aborting loop because EDIFF is reached" in text
    r["converged"] = bool(r["ediff_reached"] and 0 < r["scf_steps"] < nelm)
    loops = [float(x) for x in re.findall(r"LOOP:\s+cpu time\s+[\d.]+:\s+real time\s+([\d.]+)", text)]
    plus = re.findall(r"LOOP\+:\s+cpu time\s+[\d.]+:\s+real time\s+([\d.]+)", text)
    r["loop_s"] = float(sum(loops))
    r["loop_plus_s"] = float(plus[-1]) if plus else None
    ion = re.findall(r"p\[ion\]=" + _V3, text)
    elc = re.findall(r"p\[elc\]=" + _V3, text)
    r["dipole_ion_eA"] = np.array([float(x) for x in ion[-1]]) if ion else None
    r["dipole_elc_eA"] = np.array([float(x) for x in elc[-1]]) if elc else None
    r["lcalcpol"] = bool(re.search(r"^\s*LCALCPOL\s*=\s*T", text, re.M))
    m = re.search(r"Maximum memory used \(kb\):\s*([\d.]+)", text)
    r["max_memory_kb"] = float(m.group(1)) if m else None
    return r


def monomer_energy(path=MONOMER_OUTCAR):
    r = A.parse_outcar(path)
    if not r["done"] or r["energy_eV"] is None:
        raise SystemExit(f"{path}: not a finished VASP run")
    return r["energy_eV"]


def node_record(d):
    """(node, CPU model) of the run in cell directory d: its node.txt (hostname, model name; written by the batch
    script) if there, else this process's node when inside a Slurm job (cell-parse runs at the end of the job), else
    unknown."""
    p = os.path.join(d, "node.txt")
    if os.path.exists(p):
        lines = [x.strip() for x in open(p).read().splitlines() if x.strip()]
        if len(lines) >= 2:
            return lines[0], lines[1]
    if os.environ.get("SLURM_JOB_ID"):
        node = os.environ.get("SLURMD_NODENAME") or os.uname().nodename
        try:
            model = next(x.split(":", 1)[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name"))
        except (OSError, StopIteration):
            model = "unknown"
        return node, model
    return "unknown", "unknown"


def cpu_class(c):
    """A cell's timing class: its CPU model, short ("E5-2650 v4", "Gold 6348", ...), and its MPI ranks when not 12
    ("Gold 6348, 14 ranks": four cells a node, Vadic 8 Dec). Cells parsed before 8 Dec have no model: all 22 ran on
    xeon24el9_512's E5-2650 v4 nodes (sacct), as does every task of the first array (pinned to that partition)."""
    get = c.get if hasattr(c, "get") else (lambda *_: None)
    m = str(get("cpu_model") or "")
    m = WP2["cpu_ref"] if not m or m == "unknown" else \
        " ".join(re.sub(r"\(R\)|\(TM\)|CPU|Intel|Xeon|@.*$", " ", m).split()) or WP2["cpu_ref"]
    r = int(get("cores") or 0)
    return m if r in (0, 12) else f"{m}, {r} ranks"


def parse_cell(k, out=OUT):
    """cell K's two runs into results/e4_a1/cells/cell_K.npz; a run unfinished or unconverged into cell_K.failed.json
    instead (returns (ok, record))."""
    d = os.path.join(out, "vasp", f"cell_{k}")
    rec = json.load(open(os.path.join(d, "cell.json")))
    order = rec["order"]
    runs, why = {}, []
    for tag, f in (("revpbe", "OUTCAR.revpbe"), ("revpbe0", "OUTCAR")):
        p = os.path.join(d, f)
        if not os.path.exists(p):
            why.append(f"{f} missing")
            continue
        r = parse_run(p, order)
        runs[tag] = r
        if not r["done"]:
            why.append(f"{f} unfinished (no 'General timing')")
        elif not r["converged"]:
            why.append(f"{f} not converged ({r['scf_steps']} SCF steps, NELM {NELM})")
        elif r["energy_eV"] is None or r.get("forces_eV_A") is None or r["forces_eV_A"].shape != (3 * N_MOL, 3):
            why.append(f"{f}: no energy or forces")
    cdir = os.path.join(out, "cells")
    os.makedirs(cdir, exist_ok=True)
    if "revpbe0" in runs and runs["revpbe0"]["lcalcpol"] != rec["lcalcpol"]:
        why.append(f"OUTCAR's LCALCPOL ({runs['revpbe0']['lcalcpol']}) is not cell.json's ({rec['lcalcpol']})")
    if why:
        with open(os.path.join(cdir, f"cell_{k}.failed.json"), "w") as fh:
            json.dump({"cell": k, "why": why}, fh, indent=1)
        return False, {"cell": k, "why": why}
    g, h = runs["revpbe"], runs["revpbe0"]
    s = cell_source(k)
    nan3 = np.full(3, np.nan)
    arrays = {"energy_eV": np.array(h["energy_eV"]), "forces_eV_A": h["forces_eV_A"],
              "energy_revpbe_eV": np.array(g["energy_eV"]), "forces_revpbe_eV_A": g["forces_eV_A"],
              "positions": s["positions"], "cell": s["cell"], "split": np.array(s["split"]),
              "frame": np.array(s["frame"]), "frame_file": np.array(s["file"]), "time_ps": np.array(s["time_ps"]),
              "source": np.array(s["source"]), "elapsed_revpbe_s": np.array(g["elapsed_s"]),
              "elapsed_revpbe0_s": np.array(h["elapsed_s"]), "scf_revpbe": np.array(g["scf_steps"]),
              "scf_revpbe0": np.array(h["scf_steps"]), "loop_revpbe0_s": np.array(h["loop_s"]),
              "loop_plus_revpbe0_s": np.array(np.nan if h["loop_plus_s"] is None else h["loop_plus_s"]),
              "lcalcpol": np.array(rec["lcalcpol"]),
              "dipole_ion_eA": h["dipole_ion_eA"] if h["dipole_ion_eA"] is not None else nan3,
              "dipole_elc_eA": h["dipole_elc_eA"] if h["dipole_elc_eA"] is not None else nan3,
              "max_memory_kb": np.array(np.nan if h["max_memory_kb"] is None else h["max_memory_kb"]),
              "incar_revpbe_sha": np.array(rec["incar_revpbe_sha"]),
              "incar_revpbe0_sha": np.array(rec["incar_revpbe0_sha"]), "cores": np.array(h["cores"] or 0)}
    arrays["node"], arrays["cpu_model"] = (np.array(x) for x in node_record(d))
    p = os.path.join(cdir, f"cell_{k}.npz")
    np.savez(p + ".tmp.npz", **arrays)
    os.replace(p + ".tmp.npz", p)
    fp = os.path.join(cdir, f"cell_{k}.failed.json")
    if os.path.exists(fp):
        os.remove(fp)
    return True, {"cell": k, "energy_eV": h["energy_eV"], "hours": (g["elapsed_s"] + h["elapsed_s"]) / 3600}


def load_cells(out=OUT):
    """{K: the cell's npz as a dict}."""
    C = {}
    for p in glob.glob(os.path.join(out, "cells", "cell_*.npz")):
        m = re.fullmatch(r"cell_(\d+)\.npz", os.path.basename(p))
        if m:
            d = np.load(p, allow_pickle=False)
            C[int(m.group(1))] = {f: d[f] for f in d.files}
    return dict(sorted(C.items()))


def interaction_per_mol(E_cell, E_mono, n=N_MOL):
    """kcal/mol per molecule."""
    return (float(E_cell) / n - E_mono) * EV_KCAL


def a0_cell():
    """A0d's revPBE0 cell (train frame 0, ALGO Normal), parsed, or None."""
    for p in A0_CELL:
        if os.path.exists(p):
            r = parse_run(p, A.vasp_order(3 * N_MOL))
            r["path"] = p
            return r
    return None


def mbpol_frames(splits=SPLITS):
    """{split: (MB-pol's interaction energy (F,) hartree, its forces (F, 192, 3) hartree/bohr)}: E4's truth for the
    same frames (scripts/e4_data.py's frame format; the rigid monomer's energy is zero)."""
    out = {}
    for name, path in splits:
        d = np.load(path, allow_pickle=False)
        out[name] = (np.asarray(d["energy"], float), np.asarray(d["forces"], float))
    return out


def robust(values):
    """{median, robust_sd (1.4826 MAD), z per item}: z None while fewer than WP2's min_cells or the MAD is zero."""
    v = np.asarray(list(values), float)
    if len(v) == 0:
        return {"median": None, "robust_sd": None, "z": []}
    med = float(np.median(v))
    sd = float(WP2["mad_scale"] * np.median(np.abs(v - med)))
    ok = len(v) >= WP2["min_cells"] and sd > 0
    return {"median": med, "robust_sd": sd, "z": (np.abs(v - med) / sd).tolist() if ok else [None] * len(v)}


def d3_cells(path=D3_CELLS):
    """{damping: {K: {energy (hartree), gradient (192, 3) hartree/bohr, positions (192, 3) A}}}: WP3's two-body D3
    (no ATM) of the cells, for WP2's checks."""
    if not os.path.exists(path):
        raise SystemExit(f"WP2's checks need D3 for the cells (Vadic, 8 Dec): {path} is missing (scripts/e4_a1.py d3 "
                         "cells)")
    d = np.load(path, allow_pickle=False)
    var, off = [str(v) for v in d["variants"]], d["offsets"]
    out = {}
    for damp in WP2["d3_dampings"]:
        j = var.index(damp)
        out[damp] = {int(str(key).split("/")[1]): {"energy": float(d["energy"][i, j]),
                                                   "gradient": np.asarray(d["gradient"][off[i]:off[i + 1], j], float),
                                                   "positions": np.asarray(d["positions"][off[i]:off[i + 1]], float)}
                     for i, key in enumerate(d["keys"])}
    return out


def d3_monomer(path=os.path.join(OUT, "d3", "match.npz")):
    """{variant: the rigid monomer's own D3 energy (hartree)}: WP3's monomer, at the harness's geometry, which every
    cell's molecules share (A1's frames are rigid MB-pol MD). BJ damping leaves -0.544 kcal/mol inside one molecule."""
    d = np.load(path, allow_pickle=False)
    keys = [str(k) for k in d["keys"]]
    if "monomer" not in keys:
        raise SystemExit(f"{path}: no monomer")
    return {str(v): float(e) for v, e in zip(d["variants"], d["energy"][keys.index("monomer")])}


def check_cells(C, E_mono, M=None, ref=None, d3=None, d3_mono=None):
    """WP2's checks on every cell labelled so far (Vadic, 7 Dec, replacing the batch-of-30 energy rule; D3 added on
    8 Dec after cell 2's flag, because the gap without D3 tracks D3: r = -0.66 zero, -0.82 BJ over 22 cells):
      - against MB-pol on the same frame, with two-body D3 (zero and BJ damping, WP3's cells file): the revPBE0-D3
        interaction per molecule less MB-pol's (kcal/mol), and the rms difference of revPBE0-D3's forces from
        MB-pol's (kcal/mol/A); a cell is flagged if either sits more than 5 robust SD (1.4826 MAD) from the median
        over all cells so far, under either damping;
      - the same without D3, reported for information only (it no longer holds the queue);
      - absolute: converged (a parsed cell is), no atom's |F| (revPBE0's own forces) above 50 kcal/mol/A (a cell above
        it passes if MB-pol's largest |F| on the same frame is on the same atom and the cell passes the checks against
        MB-pol: Vadic, 8 Dec, after cell 174's 50.3, a compressed frame), the time
        (revPBE + revPBE0) within 1.5x of 2.6 h on the E5-2650 v4 nodes; on another CPU model (Vadic, 8 Dec) within
        1.5x of the median of that model's cells once it has 3, and before that only below 1.5 x 2.6 h.
    Also each cell's interaction per molecule (without D3), for the record against A0d's cell (train frame 0).
    The D3 energy is the interaction's: the cell's less 64 times the monomer's own (d3_mono, hartree per damping; until
    9 Dec it was left in, which shifted the means by the monomer's D3, -0.010 zero, -0.544 BJ kcal/mol per molecule,
    and left every z and flag unchanged). With d3 given and d3_mono not, the monomer's D3 is taken as zero (tests)."""
    M = M if M is not None else mbpol_frames()
    if d3_mono is None:
        d3_mono = d3_monomer() if d3 is None else {v: 0.0 for v in WP2["d3_dampings"]}
    d3 = d3 if d3 is not None else d3_cells()
    ks = list(C)
    hi = WP2["hours"] * WP2["hours_factor"]
    damps = WP2["d3_dampings"]
    inter, fmax, hours, atom, atom_mb = {}, {}, {}, {}, {}
    d_e = {v: {} for v in ("none",) + damps}
    d_f = {v: {} for v in ("none",) + damps}
    for k in ks:
        c = C[k]
        Emb, Fmb = M[str(c["split"])]
        j = int(c["frame"])
        inter[k] = interaction_per_mol(c["energy_eV"], E_mono)
        F = np.asarray(c["forces_eV_A"], float) * EV_KCAL
        Fm = Fmb[j] * HARTREE_KCAL / BOHR
        d_e["none"][k] = inter[k] - Emb[j] / N_MOL * HARTREE_KCAL
        d_f["none"][k] = float(np.sqrt(np.mean((F - Fm) ** 2)))
        for v in damps:
            t = d3[v].get(int(k))
            if t is None:
                raise SystemExit(f"WP2: no {v} D3 for cell {k} in WP3's cells file")
            if "positions" in c and "positions" in t and not np.allclose(t["positions"], c["positions"], atol=1e-6):
                raise SystemExit(f"WP2: cell {k}'s D3 was computed on other positions than its VASP run")
            d_e[v][k] = d_e["none"][k] + (t["energy"] / N_MOL - d3_mono[v]) * HARTREE_KCAL
            Ft = F - np.asarray(t["gradient"], float) * HARTREE_KCAL / BOHR          # the force is -gradient
            d_f[v][k] = float(np.sqrt(np.mean((Ft - Fm) ** 2)))
        fn = np.linalg.norm(np.asarray(c["forces_eV_A"], float), axis=1)
        fmax[k] = float(fn.max() * EV_KCAL)                                                  # an atom's |F|
        atom[k], atom_mb[k] = int(np.argmax(fn)), int(np.argmax(np.linalg.norm(Fm, axis=1)))
        hours[k] = (float(c["elapsed_revpbe_s"]) + float(c["elapsed_revpbe0_s"])) / 3600
    # the time band per CPU model (Vadic, 8 Dec): E5-2650 v4 within 1.5x of 2.6 h; another model within 1.5x of the
    # median of its own cells once it has 3, and before that only below 1.5 x 2.6 h
    cls = {k: cpu_class(C[k]) for k in ks}
    bands = {}
    for m in sorted(set(cls.values())):
        hm = [hours[k] for k in ks if cls[k] == m]
        h0 = WP2["hours"] if m == WP2["cpu_ref"] else float(np.median(hm)) if len(hm) >= WP2["cpu_min_cells"] \
            else None
        band = [h0 / WP2["hours_factor"], h0 * WP2["hours_factor"]] if h0 is not None else [0.0, hi]
        bands[m] = {"cells": len(hm), "reference_h": h0, "band_h": band}
        bands[m]["median_h"] = float(np.median(hm))
    flag = lambda r: [k for k, z in zip(ks, r["z"]) if z is not None and z > WP2["robust_k"]]
    zmax = lambda r: max((z for z in r["z"] if z is not None), default=None)
    summ = lambda r, per: {"median": r["median"], "robust_sd": r["robust_sd"], "z_max": zmax(r), "per_cell": per}
    R_e = {v: robust(d_e[v].values()) for v in d_e}
    R_f = {v: robust(d_f[v].values()) for v in d_f}
    rel = set().union(*(flag(R_e[v]) for v in damps), *(flag(R_f[v]) for v in damps))
    over = [k for k in ks if fmax[k] > WP2["force_max_kcal_A"]]
    # Vadic, 8 Dec (cell 174): above the limit passes when MB-pol's largest force is on the same atom and the
    # checks against MB-pol pass
    by_mbpol = [k for k in over if atom[k] == atom_mb[k] and k not in rel]
    bad = {"energy_vs_mbpol": sorted(set().union(*(flag(R_e[v]) for v in damps))),
           "force_vs_mbpol": sorted(set().union(*(flag(R_f[v]) for v in damps))),
           "force_max": [k for k in over if k not in by_mbpol],
           "time": [k for k in ks if not bands[cls[k]]["band_h"][0] <= hours[k] <= bands[cls[k]]["band_h"][1]]}
    return {"cells": len(ks),
            "rule": "with two-body D3, 5 robust SD (1.4826 MAD) from the median of all cells so far, under either "
                    "zero or BJ damping (Vadic, 8 Dec)",
            "robust_active": len(ks) >= WP2["min_cells"],
            "energy_vs_mbpol": {v: summ(R_e[v], d_e[v]) for v in damps},
            "force_vs_mbpol": {v: summ(R_f[v], d_f[v]) for v in damps},
            "without_d3": {"note": "for information only; it no longer holds the queue",
                           "energy_vs_mbpol": summ(R_e["none"], d_e["none"]),
                           "force_vs_mbpol": summ(R_f["none"], d_f["none"]),
                           "would_flag": {"energy_vs_mbpol": flag(R_e["none"]), "force_vs_mbpol": flag(R_f["none"])}},
            "d3_monomer_kcal": {v: d3_mono[v] * HARTREE_KCAL for v in damps},
            "inter_per_mol": inter, "a0_cell_inter": interaction_per_mol(ref["energy_eV"], E_mono) if ref else None,
            "force_max": max(fmax.values(), default=None),
            "force_max_passed": {k: {"force_max": fmax[k], "atom": atom[k], "mbpol_atom": atom_mb[k]} for k in by_mbpol},
            "hours_min": min(hours.values(), default=None),
            "hours_max": max(hours.values(), default=None), "time_bands": bands, "cpu": cls,
            "bad": bad, "pass": not any(bad.values())}


def run_wp6(out=OUT):
    """cell 0 decides the dipoles (runbook WP6): LCALCPOL on the revPBE0 run in vasp_gam.  The time it adds is what
    the run spends after its SCF loops (LOOP+ less the LOOPs: forces and the Berry phase) less the same in A0d's
    revPBE0 cell (forces alone), against the revPBE0 run's time without it.  At most 15 %: every cell gets it."""
    d = os.path.join(out, "vasp", "cell_0")
    p = os.path.join(d, "OUTCAR")
    if not os.path.exists(p):
        raise SystemExit(f"{p}: cell 0's revPBE0 run has not run")
    r = parse_run(p, A.vasp_order(3 * N_MOL))
    ref = a0_cell()
    rec = {"cell0_outcar": p, "done": r["done"], "converged": r["converged"], "lcalcpol_in_run": r["lcalcpol"],
           "dipole_ion_eA": None if r["dipole_ion_eA"] is None else r["dipole_ion_eA"].tolist(),
           "dipole_elc_eA": None if r["dipole_elc_eA"] is None else r["dipole_elc_eA"].tolist(),
           "elapsed_s": r["elapsed_s"], "scf_steps": r["scf_steps"], "loop_s": r["loop_s"],
           "loop_plus_s": r["loop_plus_s"]}
    works = bool(r["done"] and r["converged"] and r["lcalcpol"] and r["dipole_elc_eA"] is not None
                 and r["dipole_ion_eA"] is not None)
    rec["works"] = works
    if ref is not None and ref["loop_plus_s"] and r["loop_plus_s"]:
        after0 = ref["loop_plus_s"] - ref["loop_s"]
        after1 = r["loop_plus_s"] - r["loop_s"]
        added = after1 - after0
        rec.update({"a0_outcar": ref["path"], "a0_elapsed_s": ref["elapsed_s"], "a0_scf_steps": ref["scf_steps"],
                    "a0_after_loops_s": after0, "after_loops_s": after1, "added_s": added,
                    "added_fraction": added / (r["elapsed_s"] - added),
                    "per_scf_step_ratio": (r["loop_s"] / r["scf_steps"]) / (ref["loop_s"] / ref["scf_steps"]),
                    "elapsed_ratio": r["elapsed_s"] / ref["elapsed_s"]})
        cheap = rec["added_fraction"] <= WP6["added_max"]
        rec["cheap"] = bool(cheap)
        rec["lcalcpol"] = bool(works and cheap)
    else:
        rec["cheap"] = None
        rec["lcalcpol"] = False if not works else None          # works, but the cost is unknown: stop and ask
    if rec["lcalcpol"] is None:
        print(json.dumps(rec, indent=1))
        raise SystemExit("WP6: LCALCPOL ran but its cost could not be measured against A0d's cell: stop and ask")
    rec["rule"] = "runbook WP6: works in vasp_gam and adds at most 15 % to the revPBE0 run's time"
    with open(os.path.join(out, "wp6.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    return rec


# ------------------------------------------------------------------------------------------------- the clusters
def load_set(which, labels=os.path.join(OUT, "labels")):
    import e4_job19 as J
    return J.load_labels(which, labels)


def manifest(which, labels=os.path.join(OUT, "labels")):
    p = os.path.join(labels, which, "manifest.json")
    return json.load(open(p)) if os.path.exists(p) else None


def check_labels(which, labels=os.path.join(OUT, "labels"), a0=A0_PYSCF, structures=A0_STRUCTURES):
    """WP1's checks: every structure labelled and none failed; for match, the monomer's dipole within 0.1 % and its
    isotropic polarisability within 1 % of A0's PySCF def2-QZVPPD values; for train, train/1620's (A0's cluster6)
    interaction per molecule within 0.005 kcal/mol of A0's (relative to the match set's monomer, the same settings)."""
    L = load_set(which, labels)
    man = manifest(which, labels)
    n = len(man["keys"]) if man else None
    bad = sorted(k for k, v in L.items() if not np.isfinite(v["energy"]) or v["error"])
    rec = {"set": which, "structures": n, "labelled": len(L), "failed": bad[:20], "n_failed": len(bad),
           "complete": bool(n is not None and len(L) == n)}
    ok = rec["complete"] and not bad
    Q = json.load(open(a0)) if os.path.exists(a0) else {}
    b = WP1["basis"]
    if which == "match":
        mp = os.path.join(labels, "match", "monomer.npz")
        if os.path.exists(mp) and f"{b}/monomer" in Q:
            m = np.load(mp, allow_pickle=False)
            mu = float(np.linalg.norm(m["dipole"]) * BOHR)
            al = float(np.trace(m["alpha"]) / 3 * BOHR ** 3)
            q = Q[f"{b}/monomer"]
            mu0 = float(np.linalg.norm(q["dipole_au"]) * BOHR)
            al0 = float(np.trace(np.asarray(q["alpha_au"])) / 3 * BOHR ** 3)
            rec["monomer"] = {"dipole_eA": mu, "a0_dipole_eA": mu0, "dipole_rel": mu / mu0 - 1,
                              "alpha_iso_A3": al, "a0_alpha_iso_A3": al0, "alpha_rel": al / al0 - 1,
                              "vv10_c6": "vv10_c6" in m.files}
            rec["monomer"]["pass"] = bool(abs(mu / mu0 - 1) <= WP1["dipole_rel"] and
                                          abs(al / al0 - 1) <= WP1["alpha_iso_rel"])
            ok = ok and rec["monomer"]["pass"]
        else:
            rec["monomer"] = None
            ok = False
    if which == "train":
        S = json.loads(str(np.load(structures, allow_pickle=False)["meta"])) if os.path.exists(structures) else {}
        k6 = S.get("cluster6_index")
        Lm = load_set("match", labels)
        key = f"train/{k6}"
        if k6 is not None and key in L and "monomer" in Lm and f"{b}/cluster6" in Q:
            e6 = (L[key]["energy"] - 6 * Lm["monomer"]["energy"]) / 6 * HARTREE_KCAL
            ref = (Q[f"{b}/cluster6"]["energy_Eh"] - 6 * Q[f"{b}/monomer"]["energy_Eh"]) / 6 * HARTREE_KCAL
            rec["cluster6"] = {"key": key, "inter_per_mol_kcal": e6, "a0_kcal": ref, "diff": e6 - ref,
                               "pass": bool(abs(e6 - ref) <= WP1["cluster6_kcal"])}
            ok = ok and rec["cluster6"]["pass"]
        else:
            rec["cluster6"] = None
            ok = False
    rec["pass"] = bool(ok)
    return rec


# ------------------------------------------------------------------------------------------------------- D3 (WP3)
D3_VARIANTS = (("zero", False), ("zero", True), ("bj", False), ("bj", True))     # (damping, the ATM three-body term)
D3_SETS = SETS + ("cells",)


def d3_structures(which, F=None):
    """[(key, positions A, cell A or None)]: a cluster set's structures as job 19's labeller lists them (keyed as
    its labels), or the 210 cells (cell/<K>, periodic)."""
    if which == "cells":
        F = F if F is not None else frames()
        perm = cell_order()
        out = []
        for k in range(N_CELLS):
            s = cell_source(k, F, perm)
            out.append((f"cell/{k}", s["positions"], s["cell"]))
        return out
    if which not in SETS:
        raise SystemExit(f"D3: no set {which!r} (A1 labels {', '.join(D3_SETS)})")
    import e4_job19 as J
    return [(k, p, None) for k, p, _ in J.label_items(which, J.CLUSTERS, J.PROBES)]


def d3_param(damping, atm):
    """revPBE0's D3 parameters as simple-dftd3 holds them; never substituted (runbook WP3)."""
    from dftd3.interface import RationalDampingParam, ZeroDampingParam
    cls = {"zero": ZeroDampingParam, "bj": RationalDampingParam}[damping]
    return cls(method="revpbe0", atm=atm)


D3_CUTOFFS = ("simple-dftd3's default real-space cutoffs (the two-body term goes to zero between 60 and 66 bohr): "
              "no A1 cluster is wider than 20 A (38 bohr); the cells' tail beyond is about -0.001 kcal/mol per "
              "molecule, the same for every cell at one density")
D3_C_METHOD = ("simple-dftd3 1.7's Python API has no get_properties (Vadic approved this, 7 Dec): the C6 and C8 between "
               "the monomer's atoms are read from the additive pairwise energies of two copies 200 bohr apart (beyond "
               "the coordination numbers' 40 bohr cutoff, so each atom keeps the isolated monomer's), damping switched "
               "off (zero damping, rs6 = rs8 = 1e-3), s6 = 1, s8 = 0 for C6 and s6 = 0, s8 = 1 for C8: "
               "C_n = -E_ab r_ab^n, unscaled.  D3's coefficients do not depend on the damping parameters.  Checked by a "
               "least-squares fit of the three C6 and three C8 to the far pair's total interaction energy over "
               "orientations and distances (d3_monomer_lsq).")
# revPBE0's D3 parameters in simple-dftd3 1.7.0, read back from the library (d3_verify_params): zero damping is
# Grimme's published set (built into the library, not in its parameters.toml), BJ the toml's (doi 10.1039/c0cp02984j)
D3_PARAMS = {"zero": {"s6": 1.0, "s8": 0.792, "rs6": 0.949, "rs8": 1.0, "alp": 14.0, "s9": 1.0},
             "bj": {"s6": 1.0, "s8": 1.7588, "a1": 0.4679, "a2": 3.7619, "alp": 14.0, "s9": 1.0}}
PAIRS = (("O-O", 0, 0, 1), ("O-H", 0, 1, 4), ("H-H", 1, 2, 4))     # (name, i, j, how many between two molecules)
C6_MOLECULE = 44.5                                                 # au, the molecule's C6 the pairs must sum to (7 Dec)


def d3_verify_params():
    """the library's revpbe0 parameters against D3_PARAMS: every pairwise energy of a compact dimer, both dampings,
    with and without ATM, must be the same; a difference is a stop (never substitute parameters)."""
    from dftd3.interface import DispersionModel, RationalDampingParam, ZeroDampingParam
    mono = np.array([[0.0, 0.0, 0.0], [0.7572, 0.0, 0.5865], [-0.7572, 0.0, 0.5865]])
    dimer = np.concatenate([mono, mono @ np.array([[0.6, -0.8, 0], [0.8, 0.6, 0], [0, 0, 1.0]]) + [2.9, 0.3, 0.1]])
    m = DispersionModel(np.array([8, 1, 1, 8, 1, 1]), dimer / BOHR)
    out = {}
    for name, cls in (("zero", ZeroDampingParam), ("bj", RationalDampingParam)):
        for atm in (False, True):
            ex = {**D3_PARAMS[name], "s9": D3_PARAMS[name]["s9"] if atm else 0.0}
            a = m.get_pairwise_dispersion(cls(method="revpbe0", atm=atm))
            b = m.get_pairwise_dispersion(cls(**ex))
            d = max(float(np.abs(np.asarray(a[k]) - np.asarray(b[k])).max()) for k in a)
            out[f"{name}{'_atm' if atm else ''}"] = d
    if max(out.values()) > 1e-15:
        raise SystemExit(f"simple-dftd3's revpbe0 parameters are not D3_PARAMS ({out}): stop and report")
    return out


def d3_monomer_coefficients(pos, R=200.0):
    """D3's C6 and C8 between the monomer's atoms (au, (3, 3), unscaled) at its own geometry and coordination numbers,
    from simple-dftd3's pairwise energies (D3_C_METHOD)."""
    from dftd3.interface import DispersionModel, ZeroDampingParam
    P = np.asarray(pos, float) / BOHR
    two = np.concatenate([P, P + np.array([R, 0.0, 0.0])])
    model = DispersionModel(np.array([8, 1, 1, 8, 1, 1]), two)
    model.set_realspace_cutoff(disp2=4 * R, disp3=40.0, cn=40.0)
    r = np.linalg.norm(two[:3, None] - two[None, 3:], axis=-1)
    out = []
    for n, (s6, s8) in ((6, (1.0, 0.0)), (8, (0.0, 1.0))):
        par = ZeroDampingParam(s6=s6, s8=s8, s9=0.0, rs6=1e-3, rs8=1e-3, alp=14.0)
        pw = np.asarray(model.get_pairwise_dispersion(par)["additive pairwise energy"], float)
        out.append(-(pw[:3, 3:] + pw[3:, :3].T) * r ** n)
    return out[0], out[1]


def d3_monomer_lsq(pos, distances=(45.0, 50.0, 60.0, 70.0), n_orient=12, seed=7):
    """the check of the readout: the three C6 (O-O, O-H, H-H) fitted by least squares to the total D3 interaction
    energy of two monomers with s6 = 1, s8 = 0, and the three C8 likewise with s6 = 0, s8 = 1 (fitted apart: 1/r^8 is
    nearly 1/(R^2 r^6) at this range), over random orientations and distances (bohr; the nearest atoms beyond the
    coordination numbers' 40 bohr cutoff), damping 1 at that range (rs6 = rs8 = 1): the energy is linear in them once
    the distances are fixed.  Returns (C6 (3,), C8 (3,), the fits' largest relative rms residual, the fits' condition
    numbers)."""
    from dftd3.interface import DispersionModel, ZeroDampingParam
    P = np.asarray(pos, float) / BOHR
    c = P.mean(0)
    nums = np.array([8, 1, 1])
    typ = np.array([[0, 1, 1], [1, 2, 2], [1, 2, 2]])                # O-O 0, O-H 1, H-H 2
    rng = np.random.default_rng(seed)
    geoms = []
    for R in distances:
        for _ in range(n_orient):
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            w, x, y, z = q
            Rm = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                           [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                           [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            u = rng.normal(size=3)
            geoms.append((P - c) @ Rm.T + c + R * u / np.linalg.norm(u))
    out, res, cond = [], [], []
    for n, (s6, s8) in ((6, (1.0, 0.0)), (8, (0.0, 1.0))):
        par = ZeroDampingParam(s6=s6, s8=s8, s9=0.0, rs6=1.0, rs8=1.0, alp=14.0)
        e1 = DispersionModel(nums, P).get_dispersion(par, grad=False)["energy"]
        rows, rhs = [], []
        for Q in geoms:
            m2 = DispersionModel(np.concatenate([nums, nums]), np.concatenate([P, Q]))
            m2.set_realspace_cutoff(disp2=4 * max(distances), disp3=40.0, cn=40.0)
            rhs.append(m2.get_dispersion(par, grad=False)["energy"] - 2 * e1)
            r = np.linalg.norm(P[:, None] - Q[None], axis=-1)
            rows.append([-(1 / r[typ == t] ** n).sum() for t in range(3)])
        A_, b_ = np.array(rows), np.array(rhs)
        W = A_ / np.abs(b_)[:, None]
        x, *_ = np.linalg.lstsq(W, b_ / np.abs(b_), rcond=None)
        out.append(x)
        res.append(float(np.sqrt(np.mean(((A_ @ x - b_) / b_) ** 2))))
        cond.append(float(np.linalg.cond(W)))
    return out[0], out[1], max(res), cond


def d3_pins_record(pos):
    """the pins' dispersion from D3 (Vadic, 7 Dec): C6 and C8 per atom pair (O-O, O-H, H-H), unscaled, each
    damping's parameters beside them; the pairs' sum against the molecule's 44.5 au; the least-squares check."""
    c6, c8 = d3_monomer_coefficients(pos)
    l6, l8, res, cond = d3_monomer_lsq(pos)
    pair = lambda C: {n: float(C[i, j]) for n, i, j, _ in PAIRS}
    mol6 = float(sum(m * c6[i, j] for _, i, j, m in PAIRS))
    rec = {"c6_au": pair(c6), "c8_au": pair(c8), "c6_matrix_au": c6.tolist(), "c8_matrix_au": c8.tolist(),
           "h_asymmetry": float(max(abs(c6[0, 1] - c6[0, 2]) / c6[0, 1], abs(c8[0, 1] - c8[0, 2]) / c8[0, 1])),
           "c6_molecule_au": mol6, "c6_molecule_matrix_sum_au": float(c6.sum()),
           "c8_molecule_au": float(sum(m * c8[i, j] for _, i, j, m in PAIRS)),
           "lsq": {"c6_au": dict(zip([p[0] for p in PAIRS], l6.tolist())),
                   "c8_au": dict(zip([p[0] for p in PAIRS], l8.tolist())), "relative_rms_residual": res,
                   "condition_numbers_c6_c8": cond,
                   "c6_max_rel_diff": float(np.max(np.abs(l6 / np.array([c6[i, j] for _, i, j, _ in PAIRS]) - 1))),
                   "c8_max_rel_diff": float(np.max(np.abs(l8 / np.array([c8[i, j] for _, i, j, _ in PAIRS]) - 1)))},
           "damping": {k: dict(v) for k, v in D3_PARAMS.items()}, "units": "au (hartree bohr^6, hartree bohr^8)",
           "method": D3_C_METHOD}
    rec["checks"] = {"pairs_sum_to_matrix": bool(abs(mol6 - c6.sum()) <= 1e-10 * c6.sum()),
                     "pairs_sum_to_44.5": bool(abs(mol6 - C6_MOLECULE) <= 0.05),
                     "lsq_agrees": bool(rec["lsq"]["c6_max_rel_diff"] <= 1e-6 and rec["lsq"]["c8_max_rel_diff"] <= 1e-4)}
    rec["checks"]["pass"] = all(rec["checks"].values())
    return rec


def run_d3(which, out=OUT, items=None):
    """D3 energy (hartree) and gradient (hartree/bohr) of every structure of a set in the four variants; for the match
    set also the monomer's C6 between atoms (and C8 if the API gives it) at its own geometry: the pins' dispersion.
    Writes results/e4_a1/d3/<set>.npz."""
    import dftd3
    from dftd3.interface import DispersionModel
    items = items if items is not None else d3_structures(which)
    try:
        params = {v: d3_param(*v) for v in D3_VARIANTS}
    except Exception as e:                              # noqa: BLE001 -- unknown method: stop, never substitute
        raise SystemExit(f"simple-dftd3 does not give revpbe0's parameters: {type(e).__name__}: {e}")
    E = np.zeros((len(items), len(D3_VARIANTS)))
    G, off, keys, pos_all = [], [0], [], []
    for i, (key, pos, cell) in enumerate(items):
        nums = np.tile([8, 1, 1], len(pos) // 3)
        kw = {"lattice": np.asarray(cell, float) / BOHR, "periodic": np.array([True, True, True])} if cell is not None \
            else {}
        model = DispersionModel(nums, np.asarray(pos, float) / BOHR, **kw)
        g = np.zeros((len(pos), len(D3_VARIANTS), 3))
        for j, v in enumerate(D3_VARIANTS):
            r = model.get_dispersion(params[v], grad=True)
            E[i, j] = float(r["energy"])
            g[:, j] = np.asarray(r["gradient"], float)
        G.append(g)
        off.append(off[-1] + len(pos))
        keys.append(key)
        pos_all.append(np.asarray(pos, float))
    arrays = {"keys": np.array(keys), "energy": E, "gradient": np.concatenate(G), "offsets": np.array(off),
              "variants": np.array([f"{d}{'_atm' if a else ''}" for d, a in D3_VARIANTS]),
              "positions": np.concatenate(pos_all), "dftd3_version": np.array(getattr(dftd3, "__version__", "?")),
              "units": np.array("energy hartree, gradient hartree/bohr, positions A"),
              "cutoffs": np.array(D3_CUTOFFS)}
    arrays["params"] = np.array(json.dumps({"verified_max_diff": d3_verify_params(), **D3_PARAMS}))
    if which == "match":
        rec = d3_pins_record(pos_all[keys.index("monomer")])
        arrays.update(monomer_c6=np.array(rec["c6_matrix_au"]), monomer_c8=np.array(rec["c8_matrix_au"]),
                      monomer_c_method=np.array(D3_C_METHOD), monomer_d3=np.array(json.dumps(rec)))
    os.makedirs(os.path.join(out, "d3"), exist_ok=True)
    path = os.path.join(out, "d3", f"{which}.npz")
    np.savez(path + ".tmp.npz", **arrays)
    os.replace(path + ".tmp.npz", path)
    return path, arrays


# ----------------------------------------------------------------------------------------------------- pins (WP4)
WP4 = {"q_H_range": (0.50, 0.62), "job19_q_H": 0.5577}
JOB19_PINS = "results/e4_job19/pins.json"


def run_pins(out=OUT, job19=JOB19_PINS):
    """WP4: D3's C6 (and C8) of the monomer (WP3, d3/match.npz) added to results/e4_a1/pins.json, which
    `e4_job19.py assemble --tag a1 --pins_only` wrote from the match set; the check: the fit's potential rms and q_H
    against job 19's wB97M-V pins, a q_H outside 0.50-0.62 e a stop."""
    path = os.path.join(out, "pins.json")
    d3p = os.path.join(out, "d3", "match.npz")
    for f in (path, d3p):
        if not os.path.exists(f):
            raise SystemExit(f"{f} missing: run `assemble --tag a1 --pins_only` and `e4_a1.py d3 match` first")
    rec = json.load(open(path))
    d = np.load(d3p, allow_pickle=False)
    rec["d3"] = {**json.loads(str(d["monomer_d3"])), "source": d3p, "dftd3": str(d["dftd3_version"])}
    q = rec["fit"]["q_H"]
    j19 = json.load(open(job19))["fit"]["q_H"] if os.path.exists(job19) else WP4["job19_q_H"]
    lo, hi = WP4["q_H_range"]
    rec["wp4_check"] = {"q_H": q, "job19_q_H": j19, "q_H_minus_job19": q - j19, "range": [lo, hi],
                        "esp_rel_rms": rec["fit"]["esp_rel_rms"], "esp_rms_kcal_per_e": rec["fit"]["esp_rms_kcal_per_e"],
                        "d3_checks": rec["d3"]["checks"], "pass": bool(lo <= q <= hi and rec["d3"]["checks"]["pass"])}
    with open(path + ".tmp", "w") as fh:
        json.dump(rec, fh, indent=1)
    os.replace(path + ".tmp", path)
    return rec


# ----------------------------------------------------------------------------------------- the training files (WP7)
WP7 = {"tag": "a1", "data": "data/e4", "cells": os.path.join(OUT, "a1_cells_n64.npz"),
       "record": os.path.join(OUT, "wp7.json"), "xc": "0.25*HF + 0.75*GGA_X_PBE_R, GGA_C_PBE", "basis": "def2-qzvppd",
       "pos_tol": 1e-6,                 # A: a D3 file's positions against the structure's
       "dipole_frac": 0.25}             # the folded cell dipole's largest distance from its model, in lattice lengths
D3_NAME = {"zero": "d3zero", "zero_atm": "d3zero_atm", "bj": "d3bj", "bj_atm": "d3bj_atm"}
D3_NOTE = ("WP3's D3 (simple-dftd3, revPBE0's parameters), four variants d3zero, d3zero_atm, d3bj, d3bj_atm (the "
           "damping and ATM chosen at A2): <V>_energy hartree, relative to the monomer as the revPBE0 energy is (the "
           "structure's D3 less n times the rigid monomer's own, results/e4_a1/d3/match.npz 'monomer'), and "
           "<V>_forces hartree/bohr, minus WP3's gradient, in the file's atom order. The total is energy + <V>_energy "
           "and forces + <V>_forces.")


def d3_table(path):
    """{key: (energy (V,) hartree, gradient (n, V, 3) hartree/bohr, positions (n, 3) A)} and the variants of a WP3
    file."""
    d = np.load(path, allow_pickle=False)
    off, var = np.asarray(d["offsets"]), [str(v) for v in d["variants"]]
    E, G, P = np.asarray(d["energy"]), np.asarray(d["gradient"]), np.asarray(d["positions"])
    return {str(k): (E[i], G[off[i]:off[i + 1]], P[off[i]:off[i + 1]]) for i, k in enumerate(d["keys"])}, var


def d3_arrays(table, var, keys, n_mol, positions, mono, tol=WP7["pos_tol"]):
    """WP3's D3 of the structures `keys` (n_mol molecules each; their positions in A, checked against WP3's), relative
    to the monomer as the files' energies are: {D3_NAME[v]: (energy (N,) hartree, E_D3 - n E_D3(monomer), forces
    (sum 3 n, 3) hartree/bohr, minus the gradient, concatenated in the structures' atom order)}."""
    out = {D3_NAME[v]: ([], []) for v in var}
    for key, n, pos in zip(keys, n_mol, positions):
        if key not in table:
            raise SystemExit(f"WP7: no D3 for {key} (results/e4_a1/d3)")
        e, g, p = table[key]
        if p.shape != np.shape(pos) or np.abs(p - np.asarray(pos)).max() > tol:
            raise SystemExit(f"WP7: {key}'s D3 positions are not the structure's")
        for j, v in enumerate(var):
            out[D3_NAME[v]][0].append(float(e[j]) - n * mono[v])
            out[D3_NAME[v]][1].append(-np.asarray(g[:, j], float))
    return {name: (np.array(es), np.concatenate(fs)) for name, (es, fs) in out.items()}


def _put(path, new, meta_add=None):
    """add arrays to an npz (written atomically); arrays already there must be equal (then nothing is written).
    meta_add: keys added to the file's meta json. Returns whether the file was written."""
    d = dict(np.load(path, allow_pickle=False))
    there = [k for k in new if k in d]
    differ = [k for k in there if np.shape(d[k]) != np.shape(new[k]) or not np.array_equal(d[k], new[k])]
    if differ:
        raise SystemExit(f"WP7: {path} has {', '.join(differ)} already, different from now; nothing written")
    if len(there) == len(new):
        return False
    d.update(new)
    if meta_add:
        d["meta"] = np.array(json.dumps({**json.loads(str(d["meta"])), **meta_add}))
    np.savez(path + ".tmp.npz", **d)
    os.replace(path + ".tmp.npz", path)
    return True


def add_d3_clusters(data=WP7["data"], d3dir=os.path.join(OUT, "d3"), tag=WP7["tag"]):
    """WP3's D3 into the clusters' and probes' files that `e4_job19.py assemble --tag a1` wrote (the runbook's WP7):
    train_<V>_energy and train_<V>_forces for the training clusters and the probes, and the probes' cores'
    train_<V>_E_core and train_<V>_F_core (D3_NOTE); the revPBE0 energy without D3 stays in its usual field. Once:
    arrays already there are checked equal. The calibration clusters carry their polarisability only, which D3 does not
    change. Returns {file: written}."""
    import e4_job19 as J
    mono = d3_monomer(os.path.join(d3dir, "match.npz"))
    tr, var = d3_table(os.path.join(d3dir, "train.npz"))
    mt, var_m = d3_table(os.path.join(d3dir, "match.npz"))
    if var != var_m or set(var) != set(D3_NAME):
        raise SystemExit(f"WP7: D3 variants {var} / {var_m}, not {list(D3_NAME)}")
    meta = {"d3": {"note": D3_NOTE, "monomer_d3_hartree": mono,
                   "sources": [os.path.join(d3dir, f) for f in ("train.npz", "match.npz")]}}
    c_path, p_path = (os.path.join(data, f"{tag}_{f}.npz") for f in ("clusters", "probes"))
    d = np.load(c_path, allow_pickle=False)
    P = J.unragged(np.asarray(d["train_positions"]), np.asarray(d["train_offsets"]))
    A_ = d3_arrays(tr, var, [f"train/{k}" for k in range(len(P))], [len(p) // 3 for p in P], P, mono)
    if A_["d3zero"][1].shape != d["train_forces"].shape:
        raise SystemExit("WP7: the clusters' D3 forces do not match train_forces in shape")
    new_c = {}
    for name, (e, f) in A_.items():
        new_c[f"train_{name}_energy"], new_c[f"train_{name}_forces"] = e, f
    q = np.load(p_path, allow_pickle=False)
    off, ids = np.asarray(q["train_offsets"], int), np.asarray(q["train_core_id"])
    Pp = [np.asarray(q["train_positions"][off[i]:off[i + 1]], float) for i in range(len(off) - 1)]
    m = [len(p) // 3 for p in Pp]
    Ap = d3_arrays(mt, var, [f"probe/{i}" for i in range(len(Pp))], m, Pp, mono)
    Ac = d3_arrays(mt, var, [f"core/{int(ids[i])}" for i in range(len(Pp))], [x - 1 for x in m],
                   [p[:-3] for p in Pp], mono)
    if Ap["d3zero"][1].shape != q["train_forces"].shape or Ac["d3zero"][1].shape != q["train_F_core"].shape:
        raise SystemExit("WP7: the probes' D3 forces do not match train_forces / train_F_core in shape")
    new_p = {}
    for name in Ap:
        new_p[f"train_{name}_energy"], new_p[f"train_{name}_forces"] = Ap[name]
        new_p[f"train_{name}_E_core"], new_p[f"train_{name}_F_core"] = Ac[name]
    return {c_path: _put(c_path, new_c, meta), p_path: _put(p_path, new_p, meta)}


def cell_dipoles(P, cell, p_ion, p_elc, q_H, q_M, gamma):
    """the cells' dipoles (e A) from VASP's Berry phase (WP6): p[ion] + p[elc] as OUTCAR gives them, each defined only
    up to a lattice vector (one electron's charge times L along each axis), put on the branch nearest s times the
    point-charge dipole of the whole molecules (O, H, H per molecule; the reference's own charges q_H, q_M at the
    M-site gamma), s fitted by least squares (the liquid's induced enhancement). On A1's 210 cells (9 Dec) the sum
    tracks the model with correlation 0.998 and s = 1.49, the residual 0.33 e A rms, at most 0.97, against L / 2 =
    6.2: the branch is unambiguous (the other sign conventions correlate 0.58-0.69). Returns (dipoles (F, 3), s,
    the largest |dipole - s model| in lattice lengths, the model (F, 3))."""
    cell = np.asarray(cell, float)
    if np.abs(cell - np.diag(np.diag(cell))).max() > 1e-9:
        raise SystemExit("WP7: the cell dipoles' branch assumes an orthorhombic cell")
    L = np.diag(cell)
    X = np.asarray(P, float).reshape(len(P), -1, 3, 3)
    O, H1, H2 = X[:, :, 0], X[:, :, 1], X[:, :, 2]
    model = (q_H * (H1 + H2) + q_M * (O + gamma / 2 * (H1 + H2 - 2 * O))).sum(1)
    T = np.asarray(p_ion, float) + np.asarray(p_elc, float)
    s = 1.0
    for _ in range(20):
        D = T - L * np.round((T - s * model) / L)
        s_new = float((D * model).sum() / (model * model).sum())
        if abs(s_new - s) < 1e-12:
            break
        s = s_new
    D = T - L * np.round((T - s * model) / L)
    return D, s, float((np.abs(D - s * model) / L).max()), model


def _commit():
    try:
        return subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:                                   # noqa: BLE001
        return None


def assemble_cells(path=WP7["cells"], cells=None, E_mono=None, d3_path=D3_CELLS, d3_mono=None, pins=None,
                   n_cells=N_CELLS, out=OUT, incars=True):
    """results/e4_a1/a1_cells_n64.npz (the runbook's WP7), E4's frame format (scripts/e4_data.py), the 210 cells in
    WP2's order (any prefix a random subset):
      - positions (F, 192, 3) A and cell (3, 3) A, the E4 frames';
      - energy (F,) hartree, revPBE0 without D3, interaction: E_cell - 64 E_monomer (VASP's monomer, A0's hard set);
      - forces (F, 192, 3) hartree/bohr, revPBE0's;
      - source and time_ps from the E4 frame, split and frame (which E4 file and frame), cell_index (WP2's K);
      - d3zero_*, d3zero_atm_*, d3bj_*, d3bj_atm_* energy (F,) and forces (F, 192, 3) (D3_NOTE);
      - dipole (F, 3) e A (WP6, cell_dipoles) and the raw dipole_ion, dipole_elc (OUTCAR's p[ion], p[elc]);
      - site_q (4,) e (O, H, H, M) and site_gamma: the reference's own pins (results/e4_a1/pins.json's fit, revPBE0),
        not MB-pol's, which sseft.water.e4_structures needs to read the file; no site_alpha;
      - meta, a json string: the reference's settings, the INCARs, POTCARs, the monomer, D3, the dipoles, the commit.
    Never over an existing file."""
    import e4_job19 as J
    if os.path.exists(path):
        raise SystemExit(f"WP7: {path} exists; nothing is overwritten")
    C = cells if cells is not None else load_cells(out)
    ks = list(range(n_cells))
    missing = [k for k in ks if k not in C]
    if missing:
        raise SystemExit(f"WP7: {len(missing)} cells not labelled ({missing[:5]} ...)")
    E_mono = monomer_energy() if E_mono is None else E_mono
    pins = pins if pins is not None else json.load(open(os.path.join(out, "pins.json")))["fit"]
    d3_mono = d3_mono if d3_mono is not None else d3_monomer()
    P = np.stack([np.asarray(C[k]["positions"], float) for k in ks])
    n = P.shape[1] // 3
    cell = np.asarray(C[0]["cell"], float)
    if any(not np.array_equal(C[k]["cell"], cell) for k in ks):
        raise SystemExit("WP7: the cells' boxes differ (E4's frame format has one cell)")
    E = np.array([float(C[k]["energy_eV"]) - n * E_mono for k in ks]) / J.EV_PER_HARTREE
    F = np.stack([np.asarray(C[k]["forces_eV_A"], float) for k in ks]) / J.EV_ANG_PER_HARTREE_BOHR
    table, var = d3_table(d3_path)
    D3 = d3_arrays(table, var, [f"cell/{k}" for k in ks], [n] * len(ks), list(P), d3_mono)
    arrays = {"positions": P, "cell": cell, "energy": E, "forces": F,
              "source": np.array([int(C[k]["source"]) for k in ks]),
              "time_ps": np.array([float(C[k]["time_ps"]) for k in ks]),
              "split": np.array([str(C[k]["split"]) for k in ks]), "frame": np.array([int(C[k]["frame"]) for k in ks]),
              "cell_index": np.array(ks),
              "incar_revpbe_sha": np.array([str(C[k]["incar_revpbe_sha"]) for k in ks]),
              "incar_revpbe0_sha": np.array([str(C[k]["incar_revpbe0_sha"]) for k in ks]),
              "site_q": np.array([0.0, pins["q_H"], pins["q_H"], pins["q_M"]]), "site_gamma": np.array(pins["gamma"])}
    for name, (e, f) in D3.items():
        arrays[f"{name}_energy"], arrays[f"{name}_forces"] = e, f.reshape(F.shape)
    dip = None
    if all(bool(C[k]["lcalcpol"]) for k in ks):
        pi = np.stack([np.asarray(C[k]["dipole_ion_eA"], float) for k in ks])
        pe = np.stack([np.asarray(C[k]["dipole_elc_eA"], float) for k in ks])
        D, s, worst, _ = cell_dipoles(P, cell, pi, pe, pins["q_H"], pins["q_M"], pins["gamma"])
        if worst > WP7["dipole_frac"]:
            raise SystemExit(f"WP7: a cell dipole sits {worst:.2f} lattice lengths from its model (limit "
                             f"{WP7['dipole_frac']}): the branch is not clear; stop and report")
        arrays.update(dipole=D, dipole_ion=pi, dipole_elc=pe)
        dip = {"units": "e A", "method": cell_dipoles.__doc__.split(" Returns")[0], "s": s,
               "worst_lattice_lengths": worst, "charges": {k: pins[k] for k in ("q_H", "q_M", "gamma")}}
    info = A.potcar(POTCARS, SUFFIX)[1] if incars and os.path.isdir(POTCARS) else {}
    gga, hyb = cell_incars(0, True) if incars else (None, None)
    meta = {"what": "Phase A, A1: the 210 training and validation cells (E4's 64-molecule rigid MB-pol frames), "
                    "labelled with revPBE0 in VASP (notes/e4-a1-runbook.md, WP2, WP3, WP6, WP7)",
            "units": {"positions": "A", "cell": "A", "energy": "hartree", "forces": "hartree/bohr", "dipole": "e A"},
            "energy": f"interaction: E_cell - {n} E_monomer, revPBE0 without D3",
            "monomer": {"source": MONOMER_OUTCAR, "energy_eV": E_mono,
                        "note": "VASP at the cells' settings, 20 A box, dipole correction"},
            "reference": {"functional": "revPBE0 (25 % exact exchange, revPBE exchange, PBE correlation)",
                          "code": "VASP 6.5.1-intel-2025b, vasp_gam", "paw": "O_h, H_h (potpaw_PBE)",
                          "potcars": {e: v.get("TITEL") for e, v in info.items()}, "encut_eV": ENCUT,
                          "settings": "PREC Accurate, PRECFOCK Normal, ALGO Normal, EDIFF 1e-6, NELM 150, Gamma only, "
                                      "ISMEAR 0 SIGMA 0.01, LASPH, LREAL False, ISYM 0, NBANDS 272; revPBE start, "
                                      "then revPBE0 from its wavefunctions, LCALCPOL on (WP6)",
                          "incar_cell_0": {"revpbe": gga, "revpbe0": hyb}, "a0": "notes/e4-a0-plan.md"},
            "d3": {"note": D3_NOTE, "source": d3_path, "monomer_d3_hartree": d3_mono},
            "dipole": dip, "site_model": "site_q, site_gamma: results/e4_a1/pins.json's fit (revPBE0's own charges), so "
                                         "that sseft.water.e4_structures reads the file; not MB-pol's",
            "order": {"seed": SEED, "note": "WP2's order: default_rng(seed).permutation(210) over train (180) then "
                                            "valid (30); split and frame give each cell's E4 file and frame"},
            "frames": dict(SPLITS), "commit": _commit(), "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
    arrays["meta"] = np.array(json.dumps(meta))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path + ".tmp.npz", **arrays)
    os.replace(path + ".tmp.npz", path)
    return arrays


def verify_wp7(cells_path=WP7["cells"], data=WP7["data"], tag=WP7["tag"], d3dir=os.path.join(OUT, "d3"), out=OUT,
               C=None, E_mono=None):
    """the runbook's WP7 test: the files load (sseft.water.e4_structures for the cells) and their arrays agree with the
    per-item files (cell_K.npz, WP3's D3 by an independent sum). Returns a record; raises on a difference."""
    import e4_job19 as J
    sys.path.insert(0, REPO)
    from sseft.water import e4_structures
    rec = {}
    d = np.load(cells_path, allow_pickle=False)
    S = e4_structures(cells_path)
    C = C if C is not None else load_cells(out)
    E_mono = monomer_energy() if E_mono is None else E_mono
    n = d["positions"].shape[1] // 3
    assert len(S) == len(d["cell_index"])
    for i, k in enumerate(d["cell_index"]):
        c = C[int(k)]
        assert abs(S[i].energy - (float(c["energy_eV"]) - n * E_mono) / J.EV_PER_HARTREE) < 1e-12
        np.testing.assert_allclose(np.asarray(S[i].forces), c["forces_eV_A"] / J.EV_ANG_PER_HARTREE_BOHR, atol=1e-12)
        np.testing.assert_array_equal(d["positions"][i], c["positions"])
    tab, var = d3_table(os.path.join(d3dir, "cells.npz"))
    mono = d3_monomer(os.path.join(d3dir, "match.npz"))
    for j, v in enumerate(var):
        e = np.array([tab[f"cell/{int(k)}"][0][j] for k in d["cell_index"]]) - n * mono[v]
        np.testing.assert_allclose(d[f"{D3_NAME[v]}_energy"], e, rtol=0, atol=1e-14)
        g = np.stack([tab[f"cell/{int(k)}"][1][:, j] for k in d["cell_index"]])
        np.testing.assert_array_equal(d[f"{D3_NAME[v]}_forces"], -g)
    rec["cells"] = {"file": cells_path, "frames": len(S), "atoms": int(d["positions"].shape[1]),
                    "energy_per_mol_kcal": float(d["energy"].mean() / n * HARTREE_KCAL),
                    "dipole": "dipole" in d.files}
    for f in ("clusters", "probes"):
        p = os.path.join(data, f"{tag}_{f}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=False)
        xs = ("energy", "forces") + (("E_core", "F_core") if f == "probes" else ())
        missing = [f"train_{D3_NAME[v]}_{x}" for v in var for x in xs if f"train_{D3_NAME[v]}_{x}" not in z.files]
        assert not missing, f"{p}: no {missing}"
        for v in var:
            assert z[f"train_{D3_NAME[v]}_energy"].shape == z["train_energy"].shape
            assert z[f"train_{D3_NAME[v]}_forces"].shape == z["train_forces"].shape
        rec[f] = {"file": p, "structures": int(len(z["train_energy"])), "d3": True}
    if "clusters" in rec:                                # the clusters' D3 against WP3's file, summed apart
        tr, _ = d3_table(os.path.join(d3dir, "train.npz"))
        z = np.load(os.path.join(data, f"{tag}_clusters.npz"), allow_pickle=False)
        nm = np.diff(np.asarray(z["train_offsets"])) // 3
        for j, v in enumerate(var):
            e = np.array([tr[f"train/{k}"][0][j] for k in range(len(nm))]) - nm * mono[v]
            np.testing.assert_allclose(z[f"train_{D3_NAME[v]}_energy"], e, rtol=0, atol=1e-14)
        if "site_q" in z.files:                          # one site model in every A1 file: the reference's own pins
            np.testing.assert_allclose(d["site_q"], z["site_q"], rtol=0, atol=1e-12)
            assert abs(float(d["site_gamma"]) - float(z["site_gamma"])) < 1e-12
            rec["clusters"]["site_model_same_as_cells"] = True
    return rec


def run_wp7(out=OUT, data=WP7["data"], tag=WP7["tag"]):
    """WP7: the assembled training files, in order, each step only once:
      1. checks before anything is written: every cell labelled and WP2's checks passing; WP3's files there;
      2. `e4_job19.py assemble --tag a1` (the clusters, the probes, MACE's extxyz; it completes pins.json and stops if
         its fit is not identical to the pins-only record's, Vadic 7 Dec); skipped when its files and record exist;
         pins.json is first copied to pins.pins_only.json;
      3. WP3's D3 into the clusters' and probes' files (add_d3_clusters);
      4. the cells' file (assemble_cells);
      5. verify_wp7; results/e4_a1/wp7.json."""
    import e4_job19 as J
    t0 = time.time()
    C = load_cells(out)
    if len(C) != N_CELLS:
        raise SystemExit(f"WP7: {len(C)} of {N_CELLS} cells labelled")
    rep = check_cells(C, monomer_energy(), ref=a0_cell())
    if not rep["pass"]:
        raise SystemExit(f"WP7: WP2's checks do not pass: {rep['bad']}")
    for f in ("train", "match", "cells"):
        if not os.path.exists(os.path.join(out, "d3", f"{f}.npz")):
            raise SystemExit(f"WP7: {out}/d3/{f}.npz missing")
    record = os.path.join(out, "pins.json")
    pins = json.load(open(record))
    files = [os.path.join(data, f"{tag}_{f}") for f in ("clusters.npz", "probes.npz", "train.extxyz", "valid.extxyz")]
    steps = {}
    if pins.get("pins_only"):
        there = [f for f in files if os.path.exists(f)]
        if there:
            raise SystemExit(f"WP7: {there} exist but pins.json is still pins-only: a run stopped half way; look")
        backup = os.path.join(out, "pins.pins_only.json")
        if not os.path.exists(backup):
            with open(backup, "w") as fh:
                json.dump(pins, fh, indent=1)
        J.run_assemble(argparse.Namespace(labels=os.path.join(out, "labels"), clusters=J.CLUSTERS, probes=J.PROBES,
                                          data=data, record=os.path.join(J.OUT_DIR, "pins.json"), xc=WP7["xc"],
                                          basis=WP7["basis"], tag=tag, pins_only=False))
        steps["assemble"] = "written"
    elif all(os.path.exists(f) for f in files):
        steps["assemble"] = "done before"
    else:
        raise SystemExit("WP7: pins.json is complete but the a1 files are not all there; look")
    steps["d3"] = {os.path.basename(k): ("written" if v else "there") for k, v in add_d3_clusters(data, tag=tag).items()}
    if os.path.exists(WP7["cells"]):
        steps["cells"] = "done before"
    else:
        assemble_cells(WP7["cells"], cells=C, out=out)
        steps["cells"] = "written"
    v = verify_wp7(WP7["cells"], data, tag, C=C)
    pins = json.load(open(record))
    rec = {"steps": steps, "verify": v, "pins_complete": not pins.get("pins_only"),
           "pins": {k: pins["fit"][k] for k in ("q_H", "gamma")}, "train_frames": pins.get("train_frames"),
           "valid_frames": pins.get("valid_frames"), "clusters_hash": pins.get("clusters_hash"),
           "commit": _commit(), "seconds": time.time() - t0}
    with open(WP7["record"], "w") as fh:
        json.dump(rec, fh, indent=1)
    return rec


# -------------------------------------------------------------------------------------------------------- status
def sacct_hours(since="2026-12-07"):
    """{"vasp": h, "pyscf": h, "jobs": [...]}: A1's jobs' wall time, in units of 12-rank (12-thread) jobs."""
    try:
        txt = subprocess.run(["sacct", "-X", "-n", "-P", "-S", since, "--format=JobID,JobName,State,ElapsedRaw,"
                              "AllocCPUS"], capture_output=True, text=True, timeout=60).stdout
    except Exception:                                   # noqa: BLE001 -- not on the cluster
        return None
    out = {"vasp": 0.0, "pyscf": 0.0, "jobs": []}
    for line in txt.strip().splitlines():
        f = line.split("|")
        if len(f) < 5:
            continue
        jid, name, state, el, cpus = f[:5]
        kind = next((k for k, names in JOB_NAMES.items() if name in names), None)
        if kind is None or not el.isdigit():
            continue
        h = int(el) / 3600 * (int(cpus or 12) / 12)
        out[kind] += h
        out["jobs"].append({"id": jid, "name": name, "state": state, "hours": h})
    return out


def squeue_counts():
    try:
        txt = subprocess.run(["squeue", "-h", "-r", "-u", os.environ.get("USER", ""), "-o", "%i|%j|%T"],
                             capture_output=True, text=True, timeout=60).stdout
    except Exception:                                   # noqa: BLE001
        return None
    out = {"vasp": {"RUNNING": 0, "PENDING": 0}, "pyscf": {"RUNNING": 0, "PENDING": 0}}
    for line in txt.strip().splitlines():
        jid, name, state = (line.split("|") + ["", ""])[:3]
        kind = next((k for k, names in JOB_NAMES.items() if name in names), None)
        if kind:
            out[kind][state] = out[kind].get(state, 0) + 1
    return out


def status(out=OUT):
    lines = ["A1 status (scripts/e4_a1.py status)"]
    labels = os.path.join(out, "labels")
    for s in SETS:
        man = manifest(s, labels)
        if man is None:
            lines.append(f"  WP1 {s}: not started")
            continue
        L = load_set(s, labels)
        bad = sum(1 for v in L.values() if not np.isfinite(v["energy"]) or v["error"])
        n = len(man["keys"])
        lines.append(f"  WP1 {s}: {len(L)} of {n} labelled, {bad} failed")
    C = load_cells(out)
    failed = sorted(int(re.search(r"cell_(\d+)", p).group(1)) for p in glob.glob(os.path.join(out, "cells",
                                                                                              "cell_*.failed.json")))
    started = sorted(int(os.path.basename(p)[5:]) for p in glob.glob(os.path.join(out, "vasp", "cell_*")))
    running = [k for k in started if k not in C and k not in failed]
    lines.append(f"  WP2 cells: {len(C)} of {N_CELLS} done, failed {failed or '-'}, started not done {running or '-'}")
    if C and os.path.exists(MONOMER_OUTCAR):
        Em = monomer_energy()
        ref = a0_cell()
        e = [interaction_per_mol(c["energy_eV"], Em) for c in C.values()]
        h = [(float(c["elapsed_revpbe_s"]) + float(c["elapsed_revpbe0_s"])) / 3600 for c in C.values()]
        lines.append(f"    interaction per molecule {np.mean(e):+.3f} kcal/mol (min {np.min(e):+.3f}, max "
                     f"{np.max(e):+.3f})" + (f"; A0d's cell {interaction_per_mol(ref['energy_eV'], Em):+.3f}"
                                             if ref else "") + f"; {np.mean(h):.2f} h a cell")
        b = check_cells(C, Em, ref=ref)
        fz = lambda x: "-" if x is None else f"{x:.1f}"
        tb = "; ".join(f"{m} {v['cells']} cells, median {v['median_h']:.2f} h" for m, v in b["time_bands"].items())
        lines.append(f"    WP2 check ({b['cells']} cells, with D3): "
                     f"{'pass' if b['pass'] else 'FAIL ' + json.dumps(b['bad'])}; force max {b['force_max']:.1f} "
                     f"kcal/mol/A, {b['hours_min']:.2f}-{b['hours_max']:.2f} h ({tb})")
        if b["force_max_passed"]:
            lines.append("      above 50 kcal/mol/A but passed (MB-pol's largest force on the same atom, checks against "
                         "MB-pol pass): " + ", ".join(f"{k} ({v['force_max']:.1f})"
                                                      for k, v in b["force_max_passed"].items()))
        for v in WP2["d3_dampings"]:
            e_, f_ = b["energy_vs_mbpol"][v], b["force_vs_mbpol"][v]
            lines.append(f"      revPBE0-D3({v}) - MB-pol {e_['median']:+.3f} kcal/mol per molecule (robust SD "
                         f"{e_['robust_sd']:.3f}, z max {fz(e_['z_max'])}), force rms difference {f_['median']:.2f} "
                         f"kcal/mol/A (robust SD {f_['robust_sd']:.2f}, z max {fz(f_['z_max'])})")
        w = b["without_d3"]
        lines.append(f"      without D3 (information only): {w['energy_vs_mbpol']['median']:+.3f} kcal/mol per "
                     f"molecule (z max {fz(w['energy_vs_mbpol']['z_max'])}), force z max "
                     f"{fz(w['force_vs_mbpol']['z_max'])}; would flag {json.dumps(w['would_flag'])}")
    dec = wp6_decision(out)
    lines.append("  WP6: " + ("not decided" if dec is None else f"LCALCPOL {'on' if dec['lcalcpol'] else 'off'} "
                              f"(works {dec['works']}, added {dec.get('added_fraction', float('nan')):.1%})"))
    E = {}
    for p in glob.glob(os.path.join(out, "eps", "eps_*.json")):
        m = re.search(r"eps_(\d+)\.json$", p)
        if m:
            E[int(m.group(1))] = json.load(open(p))
    ef = sorted(int(re.search(r"eps_(\d+)\.failed", p).group(1))
                for p in glob.glob(os.path.join(out, "eps", "eps_*.failed.json")))
    es = sorted(int(os.path.basename(p)[5:]) for p in glob.glob(os.path.join(out, "eps", "cell_*")))
    line = (f"  WP5 eps_inf: {len(E)} of {WP5['cells']} done, failed {ef or '-'}, started not done "
            f"{[k for k in es if k not in E and k not in ef] or '-'}")
    if E:
        iso = [e["eps_iso"] for e in E.values()]
        hs = [e["hours"] for e in E.values() if e.get("hours")]
        line += (f"; eps_inf {np.mean(iso):.4f} (min {min(iso):.4f}, max {max(iso):.4f}; A0's {WP5['a0_eps_iso']})"
                 + (f", {min(hs):.2f}-{max(hs):.2f} h (limit {WP5['a0_hours'] * WP5['time_factor']:.1f} h)" if hs
                    else ""))
    lines.append(line)
    for wp, p in (("WP3", os.path.join(out, "d3")), ("WP4", os.path.join(out, "pins.json")),
                  ("WP7", os.path.join(out, "a1_cells_n64.npz"))):
        lines.append(f"  {wp}: {'present' if os.path.exists(p) else 'not yet'} ({p})")
    hrs = sacct_hours()
    if hrs:
        lines.append(f"  hours: VASP {hrs['vasp']:.1f} of {CAPS['vasp_h']:.0f} h, PySCF {hrs['pyscf']:.1f} of "
                     f"{CAPS['pyscf_h']:.0f} h (stop at {CAPS['stop_at']:.0%})")
    q = squeue_counts()
    if q:
        lines.append(f"  queue: VASP {q['vasp']}, PySCF {q['pyscf']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("order")
    ci = sub.add_parser("cell-inputs")
    ci.add_argument("k", type=int)
    ci.add_argument("--potcars", default=POTCARS)
    ci.add_argument("--replace", action="store_true", help="replace inputs that differ (the old kept as *.prev)")
    cp = sub.add_parser("cell-parse")
    cp.add_argument("k", type=int)
    ei = sub.add_parser("eps-inputs")
    ei.add_argument("k", type=int)
    ei.add_argument("--potcars", default=POTCARS)
    ei.add_argument("--replace", action="store_true")
    ep = sub.add_parser("eps-parse")
    ep.add_argument("k", type=int)
    sub.add_parser("wp6")
    sub.add_parser("check-cells")
    cl = sub.add_parser("check-labels")
    cl.add_argument("set", choices=SETS)
    sub.add_parser("pins")
    dd = sub.add_parser("d3")
    dd.add_argument("set", choices=D3_SETS + ("all",))
    sub.add_parser("assemble")
    sub.add_parser("verify")
    sub.add_parser("status")
    a = ap.parse_args()
    os.chdir(REPO)
    if a.cmd == "order":
        F = frames()
        perm = cell_order()
        for k in range(N_CELLS):
            s = cell_source(k, F, perm)
            print(f"cell {k}: {s['split']} frame {s['frame']} (seed {s['source']}, {s['time_ps']:.1f} ps)")
    elif a.cmd == "cell-inputs":
        r = write_cell_inputs(a.k, potcars=a.potcars, replace=a.replace)
        print(f"cell {a.k}: {r['split']} frame {r['frame']}; LCALCPOL {r['lcalcpol']}; POTCARs {r['potcars']}")
    elif a.cmd == "cell-parse":
        ok, r = parse_cell(a.k)
        print(f"cell {a.k}: " + (f"{r['energy_eV']:.6f} eV, {r['hours']:.2f} h" if ok else "FAILED " + "; ".join(
            r["why"])))
        sys.exit(0 if ok else 2)
    elif a.cmd == "eps-inputs":
        r = write_eps_inputs(a.k, potcars=a.potcars, replace=a.replace)
        print(f"eps cell {a.k}: {r['split']} frame {r['frame']}; INCAR {r['incar_sha']}")
    elif a.cmd == "eps-parse":
        ok, r = parse_eps(a.k)
        print(f"eps cell {a.k}: " + (f"eps_inf {r['eps_iso']:.4f}, {r['hours']:.2f} h" if ok else "FAILED " + "; ".join(
            r["why"])))
        sys.exit(0 if ok else 2)
    elif a.cmd == "wp6":
        r = run_wp6()
        print(json.dumps(r, indent=1))
    elif a.cmd == "check-cells":
        C = load_cells()
        rep = check_cells(C, monomer_energy(), ref=a0_cell())
        print(json.dumps(rep, indent=1))
        sys.exit(0 if rep["pass"] else 3)
    elif a.cmd == "check-labels":
        r = check_labels(a.set)
        print(json.dumps(r, indent=1))
        sys.exit(0 if r["pass"] else 3)
    elif a.cmd == "pins":
        r = run_pins()
        c = r["wp4_check"]
        print(f"WP4: q_H {c['q_H']:.4f} e (job 19's wB97M-V {c['job19_q_H']:.4f}, {c['q_H_minus_job19']:+.4f}), gamma "
              f"{r['fit']['gamma']:.4f}, potential rms error {100 * c['esp_rel_rms']:.2f} % "
              f"({c['esp_rms_kcal_per_e']:.3f} kcal/mol/e); D3 C6 (au) " + ", ".join(
                  f"{k} {v:.3f}" for k, v in r["d3"]["c6_au"].items()) + f", the molecule "
              f"{r['d3']['c6_molecule_au']:.2f}; D3 checks {r['d3']['checks']} "
              f"[{'pass' if c['pass'] else 'STOP'}]")
        sys.exit(0 if c["pass"] else 3)
    elif a.cmd == "d3":
        for which in (D3_SETS if a.set == "all" else (a.set,)):
            path, r = run_d3(which)
            print(f"D3 {which}: {len(r['keys'])} structures, {', '.join(r['variants'])}; energy per structure "
                  f"(hartree) {np.round(r['energy'].mean(0), 6).tolist()}; written {path}"
                  + (f"; the monomer's D3: {str(r['monomer_d3'])[:400]}" if "monomer_d3" in r else ""), flush=True)
    elif a.cmd == "assemble":
        r = run_wp7()
        print(json.dumps(r, indent=1))
    elif a.cmd == "verify":
        print(json.dumps(verify_wp7(), indent=1))
    else:
        print(status())


if __name__ == "__main__":
    main()
