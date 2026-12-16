"""
e4_a3.py -- Phase A, A3: the test labels of A2a's neutral battery (notes/e4-a2-registration.md section 5), at section
2's settings, after the registration.  NumPy only outside the D3 step (env d3); VASP runs in the run_e4_a3_*.sh batch
scripts, PySCF in scripts/e4_job19.py label (run_e4_a3_pyscf.sh on CPUs, run_e4_a3_gpu.sh on an A100).

    python scripts/e4_a3.py registration              # the guard's verdict: is the registration committed?
    python scripts/e4_a3.py plan                      # every set: its frames, runs, INCARs against A1's, WP5's, A0's
    python scripts/e4_a3.py inputs SET K [--field F]  # results/e4_a3/vasp/SET/unit_K/: POSCAR, KPOINTS, POTCAR, INCARs
    python scripts/e4_a3.py parse SET K               # results/e4_a3/SET/unit_K.npz from its OUTCARs (or .failed.json)
    python scripts/e4_a3.py pyscf-label --set S --shard I [--backend gpu]   # job 19's labeller at A1's settings
    python scripts/e4_a3.py d3 SET|all                # env d3: WP3's four D3 variants, results/e4_a3/d3/SET.npz
    python scripts/e4_a3.py assemble SET [--prefix N] # one file a set: results/e4_a3/a3_SET.npz
    python scripts/e4_a3.py status                    # login node: counts and hours, never a label's value

The guard.  The registration is the commit that turns the note's first lines from DRAFT into "Registered <date>"
(its section 10).  Every command that writes inputs for a test structure, labels it or reads its label (inputs, parse,
pyscf-label, d3 and assemble on a test set) first asks registration(): the note's first lines (up to its first section)
must say "Registered <date>" and neither DRAFT nor "Not registered", in the working copy and in the commit at HEAD
both; otherwise it refuses and writes nothing.  The batch scripts reach VASP and PySCF only through these commands, so
no test label can start early.  Exempt: --dry (a set's inputs on training frames, to check the scripts).

The sets (section 5; VASP at section 2's settings: revPBE0, O_h and H_h, 1000 eV, PRECFOCK Normal, ALGO Normal, Gamma;
the clusters in PySCF at A1's: def2-QZVPPD, def2-universal-jkfit, grid 4, conv_tol 1e-9):
  t3a     epsilon_inf by LCALCEPS (WP5's INCAR), vasp_std at Gamma: test_n64 frames 0-9 ("the first 10")
  t3b64   energy, forces: revPBE, then revPBE0 from its wavefunctions (A1's cells' INCARs): test_n64 frames 0-29;
          read beside, not banded (T3b's 64-to-128 drift was dropped by section 7's rule on 10 Dec, and with it the
          128-molecule cells and their cost probe)
  t4      slabs of 64 molecules by A0's construction (the frame, the box lengthened along z by the gap and the molecules
          moved up by half of it; LDIPOL, IDIPOL = 3, DIPOL at the box's centre), run as A0's slab chain of 8 Dec:
          revPBE, revPBE0 at EFIELD 0 from it, then revPBE0 at 0.1 V/A from the zero-field wavefunctions.  Units 0-7:
          test_n64 frames 0-7 at 15 A (T4b, and T4a's reference); units 8-11: frames 3 and 2 at 9 and 24 A, zero field
          only (T4a: the two of the 8 with the largest |M_z| from the pins' charges, section 7)
  t5      a uniform field along z by the Berry phase (EFIELD_PEAD; the dry run's INCAR), vasp_std at Gamma: test_n64
          frames 0-9, T3a's, whose LCALCEPS runs give the same cells' zero-field forces in vasp_std (T3b's in vasp_gam)
  t5p     T5′ (notes/e4-a3-t5p-registration.md, 16 Dec, behind its own registration as well): T5 on test_n64
          frames 10-19, never under a field; F(0) from a zero-field run of the same INCAR (stage zero), vasp_std
  test_small, test_medium, test_large   job 19's test sets (e4_job19.py label --set), the last on an A100 (D4)

Labels' units as A1's: energies in hartree, relative to the monomer at the same settings (VASP's, A0's hard set, for the
periodic sets; A1's match set's for the clusters); forces in hartree/bohr in our atom order (O H H a molecule);
dipoles in e A; polarisabilities in A^3; D3 as A1's assembled files carry it (d3zero_* the registered two-body zero
damping, beside A1's three other variants), relative to the monomer like the energy, flagged by d3_included.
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
import e4_a1 as A1                                        # noqa: E402
import e4_a2 as A2                                        # noqa: E402

OUT = "results/e4_a3"
REGISTRATION = "notes/e4-a2-registration.md"
FILES = {k: f"data/e4/{k}.npz" for k in ("test_n64", "train_n64")}
EXPECT = {"test_n64": (30, 64), "train_n64": (None, 64)}  # (frames, molecules); the test file's are section 5's
POTCARS, SUFFIX, ENCUT = A1.POTCARS, A1.SUFFIX, A1.ENCUT
EV_PER_HARTREE = 27.211386245988
EV_ANG_PER_HARTREE_BOHR = EV_PER_HARTREE / A.BOHR
AU_TO_A3 = A.BOHR ** 3

# section 5's structures, fixed before the registration
T3A_FRAMES = tuple(range(10))                              # "the first 10" of the 30 test_n64 cells
T3B_N64 = tuple(range(30))
T4_FRAMES = tuple(range(8))                                # 8 test_n64 frames: the first 8, as T3a takes its prefix
T4_GAP = A.SLAB_GAP                                        # 15 A, A0's slab
T4A = ((3, 9.0), (3, 24.0), (2, 9.0), (2, 24.0))           # 2 of those frames at 9 and 24 A, zero field: the largest
                                                           # |M_z| (5.6, 5.0 e A from the pins; section 7, positions only)
T4_FIELD = A.FIELD_SLAB                                    # 0.1 V/A, A0's slab
T5_FRAMES = T3A_FRAMES                                     # 10 test_n64 cells: T3a's (their zero-field vasp_std forces)
T5_FIELD_MAX = 0.05                                        # V/A, section 5 (VASP's Zener limit, section 6)
T5_DRY_READ = os.path.join(A2.OUT, A2.T5_DIR, "read.json")
# T5′ (notes/e4-a3-t5p-registration.md, 16 Dec 2026): T5 again on the test_n64 cells no run has put under a field, to
# test a read-out built after T5 was read.  Behind its own registration as well as A2a's.  These cells have no T3a run,
# so F(0) comes from a zero-field run of T5's INCAR in the same executable (stage "zero": EFIELD_PEAD and LPEAD_RELAX
# left out, nothing else changed); T3b's vasp_gam forces are carried beside.
T5P_FRAMES = tuple(range(10, 20))
REGISTRATION_T5P = "notes/e4-a3-t5p-registration.md"
DRY_FILE = {"test_n64": "train_n64"}
SLAB = {"LDIPOL": ".TRUE.", "IDIPOL": 3, "DIPOL": "0.5 0.5 0.5"}
VASP_SETS = ("t3a", "t3b64", "t4", "t5", "t5p")
TEST_VASP = VASP_SETS
D3_SETS = ("t3b64", "t4", "t5", "t5p", "test_small", "test_medium", "test_large")   # t3a: D3 leaves eps_inf alone

# the clusters: A1's settings (run_e4_a1_label.sh), job 19's sets and routes
PYSCF = {"xc": A.XC, "basis": "def2-qzvppd", "auxbasis": "def2-universal-jkfit", "grid": 4, "conv_tol": "1e-9"}
PYSCF_SETS = ("test_small", "test_medium", "test_large")
SHARDS = {"test_small": 2, "test_medium": 6, "test_large": 2}       # job 19's: 2 CPU tasks, 6 CPU tasks, 2 A100s
CHUNK = {"test_small": 40, "test_medium": 8, "test_large": 4}       # fixed per set before its first run (manifest)
BACKEND = {"test_small": "cpu", "test_medium": "cpu", "test_large": "gpu"}             # D4: 32 molecules on an A100
LABELS = os.path.join(OUT, "labels")
A1_LABELS = os.path.join(A1.OUT, "labels")

# status: A3's jobs by name (the batch scripts' --job-name)
JOBS = {"vasp": ("e4_a3_t3a", "e4_a3_t3b64", "e4_a3_t4", "e4_a3_t5", "e4_a3_t5p"),
        "pyscf": ("e4_a3_pyscf",), "gpu": ("e4_a3_gpu",), "d3": ("e4_a3_d3",)}


# --------------------------------------------------------------------------------------------- the registration
_DATE = r"(\d{1,2}\s+[A-Z][a-z]{2,8}\.?,?\s+\d{4}|\d{4}-\d{2}-\d{2})"


def note_header(text):
    """a note's first lines: everything before its first section heading ('## ')."""
    out = []
    for line in text.splitlines():
        if line.startswith("## "):
            break
        out.append(line)
    return "\n".join(out)


def registered_text(text):
    """(registered, why) from a note's text: its first lines say "Registered <date>" and neither DRAFT nor "Not
    registered".  The draft's own first lines quote "Registered <date>" without a date, so a date is required."""
    h = note_header(text)
    if re.search(r"\bDRAFT\b", h):
        return False, "its first lines say DRAFT"
    if re.search(r"(?:^|[\s*_(])Not\s+registered\b", h):
        return False, "its first lines say Not registered"
    m = re.search(r"\bRegistered\b[:,]?\s+(?:on\s+)?" + _DATE, h)
    if not m:
        return False, 'its first lines do not say "Registered <date>"'
    return True, f"Registered {m.group(1)}"


def _git(repo, *args):
    try:
        r = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, timeout=60)
    except Exception as e:                              # noqa: BLE001 -- no git: not registered
        return 1, str(e)
    return r.returncode, r.stdout


def registration(repo=REPO, note=REGISTRATION):
    """the guard's record {registered, why, commit, time}: registered only if the note's first lines say so in the
    working copy and in the commit at HEAD (the registration is a commit); commit and time are the first commit whose
    version says so: the registration's."""
    rec = {"note": note, "registered": False, "commit": None, "time": None}
    path = os.path.join(repo, note)
    if not os.path.exists(path):
        rec["why"] = f"{note} is missing"
        return rec
    ok, why = registered_text(open(path, encoding="utf-8").read())
    if not ok:
        rec["why"] = f"{note}: {why}"
        return rec
    code, head = _git(repo, "show", f"HEAD:{note}")
    if code != 0:
        rec["why"] = (f"{note} says Registered but is in no commit here (git show HEAD:{note}): the registration is "
                      "a commit")
        return rec
    ok, why_h = registered_text(head)
    if not ok:
        rec["why"] = (f"{note} says Registered in the working copy only; at HEAD {why_h}: the registration is the "
                      "commit that says it")
        return rec
    code, log = _git(repo, "log", "--reverse", "--format=%H %cI", "--", note)
    for line in log.splitlines():
        h, t = line.split()
        c, text = _git(repo, "show", f"{h}:{note}")
        if c == 0 and registered_text(text)[0]:
            rec.update(commit=h, time=t)
            break
    rec.update(registered=True, why=why)
    return rec


def require_registered(repo=REPO, what="this", note=REGISTRATION):
    """the registration's record, or SystemExit: no test structure is written, labelled or read before it."""
    rec = registration(repo, note)
    if not rec["registered"]:
        where = "notes/e4-a2-registration.md, section 10" if note == REGISTRATION else note
        raise SystemExit(f"REFUSED ({what}): {rec['why']}.  A3's test labels wait for the registration "
                         f"({where}); nothing was written.")
    return rec


def require_set(which, repo=REPO, what="this"):
    """require_registered for a set: A2a's registration, and for T5′ its own note's as well (rec["t5p"])."""
    rec = require_registered(repo, what)
    if which == "t5p":
        rec = {**rec, "t5p": require_registered(repo, what, REGISTRATION_T5P)}
    return rec


# ---------------------------------------------------------------------------------------------------- the units
def load_frames(key, files=None):
    """one of E4's frame files (scripts/e4_data.py's format): {key, file, positions (F, 3n, 3) A, cell (3, 3) A,
    time_ps (F,), source (F,)}, its counts checked against EXPECT."""
    path = (files or FILES)[key]
    d = np.load(path, allow_pickle=False)
    P = np.asarray(d["positions"], float)
    nf, nm = EXPECT[key]
    if P.shape[1] != 3 * nm or (nf is not None and len(P) != nf):
        raise SystemExit(f"{path}: {len(P)} frames of {P.shape[1] // 3} molecules, not "
                         f"{nf if nf is not None else 'any number'} of {nm}")
    return {"key": key, "file": path, "positions": P, "cell": np.asarray(d["cell"], float),
            "time_ps": np.asarray(d["time_ps"], float), "source": np.asarray(d["source"])}


def unit_defs(which):
    """a VASP set's units in their fixed order (section 5): [{key (the frame file), frame, gap?, fields?}]."""
    if which == "t3a":
        return [{"key": "test_n64", "frame": f} for f in T3A_FRAMES]
    if which == "t3b64":
        return [{"key": "test_n64", "frame": f} for f in T3B_N64]
    if which == "t4":
        return ([{"key": "test_n64", "frame": f, "gap": T4_GAP, "fields": (0.0, T4_FIELD)} for f in T4_FRAMES] +
                [{"key": "test_n64", "frame": f, "gap": g, "fields": (0.0,)} for f, g in T4A])
    if which == "t5":
        return [{"key": "test_n64", "frame": f} for f in T5_FRAMES]
    if which == "t5p":
        return [{"key": "test_n64", "frame": f} for f in T5P_FRAMES]
    raise SystemExit(f"no VASP set {which!r} ({', '.join(VASP_SETS)})")


def slab(positions, cell, gap):
    """A0's slab (e4_a0.build_structures): the cell lengthened along z by the gap and the molecules moved up by half
    of it, so the slab sits in the middle of the box (DIPOL 0.5 0.5 0.5) and the gap is vacuum across the boundary.
    E4's frames keep every O inside the cell, so O layers and their images are at least the gap apart."""
    cell = np.asarray(cell, float)
    if not np.allclose(cell, np.diag(np.diag(cell))):
        raise SystemExit("A0's slab needs an orthorhombic cell")
    c = cell.copy()
    c[2, 2] += gap
    return np.asarray(positions, float) + np.array([0.0, 0.0, gap / 2]), c


def unit_structure(which, k, files=None, dry=False):
    """unit K of a set: its definition with {set, unit, key, file, split, frame, positions (3n, 3) A, cell (3, 3) A,
    n_mol, time_ps, source}; --dry takes the training file of the same size."""
    defs = unit_defs(which)
    if not 0 <= k < len(defs):
        raise SystemExit(f"{which}: no unit {k} (0-{len(defs) - 1})")
    u = dict(defs[k], set=which, unit=int(k))
    key, j = u["key"], int(u["frame"])
    if dry:
        key = DRY_FILE[key]
        assert key.startswith("train_"), key                # never a test or validation frame without the guard
    F = load_frames(key, files)
    if j >= len(F["positions"]):
        raise SystemExit(f"{F['file']}: no frame {j}")
    P, cell = F["positions"][j], F["cell"]
    if "gap" in u:
        P, cell = slab(P, cell, u["gap"])
    u.update(key=key, file=F["file"], split=key.split("_")[0], frame=j, positions=P, cell=cell, n_mol=len(P) // 3,
             time_ps=float(F["time_ps"][j]), source=F["source"][j].item())
    return u


# ------------------------------------------------------------------------------------------------------ the INCARs
def _system(text, name):
    return re.sub(r"^SYSTEM = .*$", f"SYSTEM = {name}", text, count=1, flags=re.M)


def incar_tags(text):
    out = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def incar_diff(mine, ref):
    """{tag: (mine, the reference's)} for every tag that differs or is in one only."""
    a, b = incar_tags(mine), incar_tags(ref)
    return {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}


def cell_incars(name, n_mol):
    """A1's two cell INCARs (e4_a1.cell_incars, LCALCPOL on as WP6 decided) for n_mol molecules: revPBE writing its
    wavefunctions, then revPBE0 from them."""
    g = A.incar(f"{name}_revpbe", False, ENCUT, n_mol, extra={"LWAVE": ".TRUE."})
    h = A.incar(f"{name}_revpbe0", True, ENCUT, n_mol, extra={"PRECFOCK": "Normal", "ISTART": 1, "ALGO": "Normal",
                                                               "LCALCPOL": ".TRUE."})
    return g, h


def eps_incar(name):
    """WP5's INCAR (e4_a1.eps_incar): revPBE0 with LCALCEPS from scratch; only SYSTEM differs."""
    return _system(A1.eps_incar(0), name)


HYBRID_ALGOS = ("Normal", "All")


def slab_incar(name, n_mol, field, algo="Normal"):
    """A0's slab (e4_a0.hard_cell_calcs at A0d's PRECFOCK Normal, ALGO Normal), run as A0's chain of 8 Dec: field None
    is the revPBE start (the slab's tags without the hybrid's, writing its wavefunctions); 0 is revPBE0 at zero field
    from them (ISTART 1 written out: A0's relied on VASP's default with a WAVECAR there), writing its own; a field is
    revPBE0 from the zero-field run's wavefunctions, LWAVE on as A0's slab_f1 ran (Vadic, 9 Dec).  algo is the hybrid
    stages' ALGO: All for the polar slabs whose revPBE0 creeps under Normal (Vadic, 15 Dec; the same calculation as
    Normal, A0d, the registration's section 10)."""
    if algo not in HYBRID_ALGOS:
        raise SystemExit(f"ALGO {algo!r} for the slab's hybrid stages: one of {', '.join(HYBRID_ALGOS)}")
    tags = {**SLAB, "EFIELD": f"{(field or 0.0):.4f}", "LWAVE": ".TRUE."}
    if field is None:
        return A.incar(name, False, ENCUT, n_mol, extra=tags)
    return A.incar(name, True, ENCUT, n_mol, extra={**tags, "PRECFOCK": "Normal", "ALGO": algo, "ISTART": 1})


def t5_incar(name, field):
    """the dry run's INCAR (e4_a2.dry_incar: revPBE0 from scratch, EFIELD_PEAD along z, LCALCPOL); only SYSTEM
    differs."""
    return _system(A2.dry_incar(field), name)


def t5p_zero_incar(name):
    """T5's INCAR without the field: EFIELD_PEAD and LPEAD_RELAX left out, every other line the same (ALGO All, one
    ionic step, LCALCPOL), so that T5′'s F(E) - F(0) comes from one executable and INCARs that differ in the field
    alone."""
    keep = [ln for ln in A2.dry_incar(A2.FIELD).splitlines() if not re.match(r"\s*(EFIELD_PEAD|LPEAD_RELAX)\s*=", ln)]
    return _system("\n".join(keep) + "\n", name)


def stages(which, u, field=None, algo="Normal"):
    """[(stage, executable, seed stage or None, INCAR)] of a unit, in the order they run (algo: T4's hybrid stages)."""
    name = f"a3_{which}_{u['unit']}"
    n = u["n_mol"]
    if which == "t3a":
        return [("eps", "std", None, eps_incar(f"{name}_eps"))]
    if which == "t3b64":
        g, h = cell_incars(name, n)
        return [("revpbe", "gam", None, g), ("revpbe0", "gam", "revpbe", h)]
    if which == "t4":
        out = [("gga", "gam", None, slab_incar(f"{name}_gga", n, None)),
               ("f0", "gam", "gga", slab_incar(f"{name}_f0", n, 0.0, algo))]
        if len(u["fields"]) > 1:
            out.append(("f1", "gam", "f0", slab_incar(f"{name}_f1", n, u["fields"][1], algo)))
        return out
    if which == "t5":
        return [("field", "std", None, t5_incar(f"{name}_field", field))]
    if which == "t5p":                                     # both from scratch, as T5's field run
        return [("zero", "std", None, t5p_zero_incar(f"{name}_zero")), ("field", "std", None,
                                                                         t5_incar(f"{name}_field", field))]
    raise SystemExit(f"no VASP set {which!r}")


def a0_slab_incars():
    """A0's slab INCARs exactly as e4_a0.hard_cell_calcs writes them at A0d's settings (PRECFOCK Normal, ALGO Normal),
    the reference t4's are compared with (positions do not enter an INCAR)."""
    mono = np.array([[0.0, 0.0, 0.0], [0.7572, 0.0, 0.5865], [-0.7572, 0.0, 0.5865]])
    z = np.zeros((192, 3))
    S = {"bulk64": {"positions": z, "cell": np.eye(3) * 12.42}, "slab64": {"positions": z, "cell": np.eye(3) * 12.42},
         "monomer": {"positions": mono, "cell": None},
         "dimer": {"positions": np.concatenate([mono, mono + [3.0, 0, 0]]), "cell": None},
         "cluster6": {"positions": np.concatenate([mono + [3.0 * i, 0, 0] for i in range(2)] * 3), "cell": None}}
    return {c: inc for _, c, _, _, _, inc, _, _ in A.hard_cell_calcs(S, "Normal", "Normal") if c.startswith("slab_")}


def references(which, field=None):
    """{stage: the INCAR it is compared with}: A1's cells, WP5's, A0's slab, the T5 dry run's."""
    if which == "t3b64":
        g, h = A1.cell_incars(0, True)
        return {"revpbe": g, "revpbe0": h}
    if which == "t3a":
        return {"eps": A1.eps_incar(0)}
    if which == "t4":
        a0 = a0_slab_incars()
        return {"gga": a0["slab_f0"], "f0": a0["slab_f0"], "f1": a0["slab_f1"]}
    if which == "t5":
        return {"field": A2.dry_incar(field if field is not None else A2.FIELD)}
    if which == "t5p":
        f = A2.dry_incar(field if field is not None else A2.FIELD)
        return {"zero": f, "field": f}
    raise SystemExit(f"no VASP set {which!r}")


def t5_field(field, dry_read=None):
    """T5's field (V/A along z): given on the command line, above zero and at most 0.05 V/A (section 5).  For the test
    cells the dry run must keep T5 (D3): its read (scripts/e4_a2.py t5-dry-read) converged, chi_zz within 2 % of WP5's
    and the field-induced torques at least 3x the zero-field noise, as e4_a2 decides."""
    if field is None:
        raise SystemExit("T5 needs --field (V/A along z), set from the dry run (at most 0.05 V/A)")
    if not 0 < float(field) <= T5_FIELD_MAX:
        raise SystemExit(f"T5's field {field} V/A: above zero and at most {T5_FIELD_MAX} V/A (section 5)")
    if dry_read is not None:
        if not os.path.exists(dry_read):
            raise SystemExit(f"T5 waits for its dry run's read ({dry_read}: scripts/e4_a2.py t5-dry-read): D3 keeps "
                             "T5 only on its three checks")
        r = json.load(open(dry_read))
        keep = bool(r.get("converged") and r.get("chi_check") and (r.get("torque_signal_over_noise") or 0) >= 3)
        if not keep:
            raise SystemExit(f"T5's dry run ({dry_read}) does not keep T5 (converged {r.get('converged')}, chi check "
                             f"{r.get('chi_check')}, torques {r.get('torque_signal_over_noise')}x the noise): D3 "
                             "drops it")
    return float(field)


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _commit(repo=REPO):
    code, out = _git(repo, "rev-parse", "HEAD")
    return out.strip() if code == 0 else None


def _tag(which, dry):
    return f"dry_{which}" if dry else which


def write_inputs(which, k, out=OUT, potcars=POTCARS, files=None, repo=REPO, dry=False, field=None,
                 dry_read=T5_DRY_READ, replace=False, algo=None):
    """results/e4_a3/vasp/<set>/unit_K/ (with --dry, vasp/dry_<set>/): POSCAR (O then H), KPOINTS (Gamma), POTCAR
    (O_h, H_h), INCAR.<stage> for each stage, stages.list (stage, executable, seed) for the batch script, unit.json.
    A test set's are written only after the registration (the guard).  Inputs already there are kept if the same; if
    not, refused unless replace (the old kept as *.prev).  algo (T4 only): the hybrid stages' ALGO; None keeps the one
    unit.json recorded (Normal if none), so a later pass writes the same INCARs without being told."""
    if which not in VASP_SETS:
        raise SystemExit(f"no VASP set {which!r} ({', '.join(VASP_SETS)})")
    test = which in TEST_VASP and not dry
    reg = require_set(which, repo, f"inputs {which} {k}") if test else None
    u = unit_structure(which, k, files, dry)
    if which in ("t5", "t5p"):
        field = t5_field(field, dry_read if test else None)
    d = os.path.join(out, "vasp", _tag(which, dry), f"unit_{k}")
    if algo is not None and which != "t4":
        raise SystemExit(f"--algo is for t4's hybrid stages only, not {which}")
    if algo is None:
        old = os.path.join(d, "unit.json")
        algo = (json.load(open(old)).get("algo_hybrid") if os.path.exists(old) else None) or "Normal"
    st = stages(which, u, field, algo)
    text, info = A.potcar(potcars, SUFFIX)
    where = f"{u['key']} frame {u['frame']}" + (f", {u['gap']:g} A gap" if "gap" in u else "")
    files_ = {"POSCAR": A.poscar(f"a3_{_tag(which, dry)}_{k} {where}", u["positions"], u["cell"]), "KPOINTS": A.GAMMA,
              "POTCAR": text, "stages.list": "".join(f"{s} {exe} {seed or '-'}\n" for s, exe, seed, _ in st)}
    files_.update({f"INCAR.{s}": inc for s, _, _, inc in st})
    os.makedirs(d, exist_ok=True)
    differ = [f for f, t in files_.items()
              if os.path.exists(os.path.join(d, f)) and open(os.path.join(d, f)).read() != t]
    if differ and not replace:
        raise SystemExit(f"{d}: {', '.join(differ)} differ from what would be written now; nothing changed "
                         "(--replace keeps the old as *.prev)")
    for f in differ:
        os.replace(os.path.join(d, f), os.path.join(d, f + ".prev"))
    for f, t in files_.items():
        p = os.path.join(d, f)
        if not os.path.exists(p):
            with open(p, "w") as fh:
                fh.write(t)
    rec = {"set": which, "dry": bool(dry), "unit": int(k), "key": u["key"], "file": u["file"], "split": u["split"],
           "frame": u["frame"], "n_mol": u["n_mol"], "time_ps": u["time_ps"], "source": u["source"],
           "gap_A": u.get("gap"), "fields_V_A": list(u.get("fields", ())) or None,
           "field_pead_V_A": field if which in ("t5", "t5p") else None, "algo_hybrid": algo if which == "t4" else None,
           "stages": [[s, exe, seed] for s, exe, seed, _ in st], "incar_sha": {s: _sha(inc) for s, _, _, inc in st},
           "potcars": {e: v["TITEL"] for e, v in info.items()}, "order": A.vasp_order(3 * u["n_mol"]).tolist(),
           "registration": reg, "commit": _commit(repo), "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(os.path.join(d, "unit.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    return rec


# ------------------------------------------------------------------------------------------------------- parsing
_FORCES = r"POSITION\s+TOTAL-FORCE \(eV/Angst\)\s*\n\s*-{10,}\n(.*?)\n\s*-{10,}"
_TOTEN = r"free  energy   TOTEN\s*=\s*(-?[\d.]+)\s*eV"


def ground_state(path, order):
    """an LCALCEPS run's ground state: its first TOTEN and first force block, in our atom order (the last TOTEN is its
    last field step's: e4_a1's WP5 record), and how many of each the run printed."""
    text = open(path, errors="replace").read()
    e = re.findall(_TOTEN, text)
    blocks = re.findall(_FORCES, text, re.S)
    F = None
    if blocks:
        F0 = np.array([[float(x) for x in ln.split()[3:6]] for ln in blocks[0].strip().splitlines()])
        F = np.zeros_like(F0)
        F[np.asarray(order)] = F0
    return (float(e[0]) if e else None), F, len(e), len(blocks)


def _arr(x, shape):
    return np.full(shape, np.nan) if x is None else np.asarray(x, float)


def parse_unit(which, k, out=OUT, repo=REPO, dry=False):
    """unit K's runs into results/e4_a3/<set>/unit_K.npz (every stage's energy eV, forces eV/A in our order, dipoles
    e A, time, memory, SCF steps; T3a's tensor and ground state), or unit_K.failed.json with the reasons: a stage
    missing, unfinished, short of EDIFF or at NELM, without energy or forces, or without the set's own output (T3a's
    tensor, the Berry phase's dipole where LCALCPOL is on, the dipole correction's dipole on a slab).  T4's gga stage
    only seeds f0's wavefunctions and is never read, so it must finish but need not converge (Vadic, 15 Dec 2026: on
    the polar slabs revPBE is near metallic and units 2, 5, 6, 10 hit NELM there while f0 and f1 converged); every
    stage's <stage>_ediff_reached and <stage>_converged are kept.  Guarded for a test set.  Returns (ok, record)."""
    test = which in TEST_VASP and not dry
    if test:
        require_set(which, repo, f"parse {which} {k}")
    tag = _tag(which, dry)
    d = os.path.join(out, "vasp", tag, f"unit_{k}")
    rec = json.load(open(os.path.join(d, "unit.json")))
    order = np.asarray(rec["order"])
    n3 = 3 * int(rec["n_mol"])
    runs, why = {}, []
    for s, exe, seed in rec["stages"]:
        p = os.path.join(d, f"OUTCAR.{s}")
        if not os.path.exists(p):
            why.append(f"OUTCAR.{s} missing")
            continue
        r = A1.parse_run(p, order)
        runs[s] = r
        if not r["done"]:
            why.append(f"OUTCAR.{s} unfinished (no 'General timing')")
        elif which == "t4" and s == "gga":                     # a seed only: finished is enough
            pass
        elif not r["ediff_reached"]:
            why.append(f"OUTCAR.{s}: EDIFF never reached")
        elif which != "t3a" and not r["converged"]:            # LCALCEPS counts its response steps as LOOPs
            why.append(f"OUTCAR.{s} not converged ({r['scf_steps']} SCF steps, NELM {A1.NELM})")
        elif r["energy_eV"] is None or r.get("forces_eV_A") is None or r["forces_eV_A"].shape != (n3, 3):
            why.append(f"OUTCAR.{s}: no energy or forces")
        elif "LCALCPOL" in open(os.path.join(d, f"INCAR.{s}")).read() and (
                not r["lcalcpol"] or r["dipole_ion_eA"] is None or r["dipole_elc_eA"] is None):
            why.append(f"OUTCAR.{s}: no Berry-phase dipole (LCALCPOL)")
        elif which == "t4" and s != "gga" and r["dipole_eA"] is None:
            why.append(f"OUTCAR.{s}: no dipole (LDIPOL)")
    ground = None
    if which == "t3a" and "eps" in runs:
        if runs["eps"]["eps_inf"] is None:
            why.append("OUTCAR.eps: no dielectric tensor")
        ground = ground_state(os.path.join(d, "OUTCAR.eps"), order)
        if ground[1] is None or ground[1].shape != (n3, 3):
            why.append("OUTCAR.eps: no ground-state forces")
    sdir = os.path.join(out, tag)
    os.makedirs(sdir, exist_ok=True)
    fp = os.path.join(sdir, f"unit_{k}.failed.json")
    if why:
        with open(fp, "w") as fh:
            json.dump({"set": tag, "unit": int(k), "why": why}, fh, indent=1)
        return False, {"unit": int(k), "why": why}
    P = _poscar_positions(os.path.join(d, "POSCAR"), order)                # what VASP ran on, in our atom order
    cell = _poscar_cell(os.path.join(d, "POSCAR"))
    node, model = A1.node_record(d)
    arrays = {"set": np.array(tag), "unit": np.array(int(k)), "key": np.array(rec["key"]),
              "frame_file": np.array(rec["file"]), "split": np.array(rec["split"]),
              "frame": np.array(int(rec["frame"])),
              "n_mol": np.array(int(rec["n_mol"])), "time_ps": np.array(float(rec["time_ps"])),
              "source": np.array(rec["source"]), "positions": P, "cell": cell,
              "gap_A": np.array(np.nan if rec["gap_A"] is None else rec["gap_A"]),
              "fields_V_A": np.array(rec["fields_V_A"] or [], float),
              "field_pead_V_A": np.array(np.nan if rec["field_pead_V_A"] is None else rec["field_pead_V_A"]),
              "stages": np.array([s for s, _, _ in rec["stages"]]), "incar_sha": np.array(json.dumps(rec["incar_sha"])),
              "registration_commit": np.array((rec.get("registration") or {}).get("commit") or ""),
              "node": np.array(node), "cpu_model": np.array(model)}
    hours = 0.0
    for s, r in runs.items():
        arrays.update({f"{s}_energy_eV": np.array(np.nan if r["energy_eV"] is None else r["energy_eV"]),
                       f"{s}_forces_eV_A": (np.full((n3, 3), np.nan) if r.get("forces_eV_A") is None
                                            else r["forces_eV_A"]),
                       f"{s}_ediff_reached": np.array(bool(r["ediff_reached"])),
                       f"{s}_converged": np.array(bool(r["converged"])),
                       f"{s}_elapsed_s": np.array(r["elapsed_s"] or np.nan), f"{s}_scf": np.array(r["scf_steps"]),
                       f"{s}_max_memory_kb": np.array(r["max_memory_kb"] or np.nan),
                       f"{s}_cores": np.array(r["cores"] or 0),
                       f"{s}_dipole_eA": _arr(r["dipole_eA"], 3), f"{s}_dipole_ion_eA": _arr(r["dipole_ion_eA"], 3),
                       f"{s}_dipole_elc_eA": _arr(r["dipole_elc_eA"], 3)})
        hours += (r["elapsed_s"] or 0) / 3600
    arrays["hours"] = np.array(hours)
    if which == "t3a":
        e = np.asarray(runs["eps"]["eps_inf"], float)
        arrays.update(eps_inf=e, eps_iso=np.array(np.trace(e) / 3), ground_energy_eV=np.array(ground[0]),
                      ground_forces_eV_A=ground[1], n_toten=np.array(ground[2]), n_force_blocks=np.array(ground[3]))
    p = os.path.join(sdir, f"unit_{k}.npz")
    np.savez(p + ".tmp.npz", **arrays)
    os.replace(p + ".tmp.npz", p)
    if os.path.exists(fp):
        os.remove(fp)
    return True, {"unit": int(k), "hours": hours}


def _poscar_lines(path):
    return open(path).read().splitlines()


def _poscar_cell(path):
    ln = _poscar_lines(path)
    return np.array([[float(x) for x in ln[i].split()] for i in (2, 3, 4)])


def _poscar_positions(path, order):
    """the POSCAR's Cartesian positions (A) back in our atom order: what VASP ran on."""
    ln = _poscar_lines(path)
    n = sum(int(x) for x in ln[6].split())
    X = np.array([[float(x) for x in ln[8 + i].split()[:3]] for i in range(n)])
    P = np.zeros_like(X)
    P[np.asarray(order)] = X
    return P


def load_units(tag, out=OUT):
    """{K: unit K's parsed npz as a dict} of a set (tag: the set, or dry_<set>)."""
    U = {}
    for p in glob.glob(os.path.join(out, tag, "unit_*.npz")):
        m = re.fullmatch(r"unit_(\d+)\.npz", os.path.basename(p))
        if m:
            d = np.load(p, allow_pickle=False)
            U[int(m.group(1))] = {f: d[f] for f in d.files}
    return dict(sorted(U.items()))


# ----------------------------------------------------------------------------------------------------------- PySCF
def pyscf_argv(which, shard, backend=None, max_memory=56000, out_dir=LABELS, python=None):
    """job 19's labeller on one of its test sets at A1's settings (run_e4_a1_label.sh's command line, into
    results/e4_a3/labels), shard i of SHARDS[set] with the set's fixed chunk size."""
    if which not in PYSCF_SETS:
        raise SystemExit(f"A3 labels {', '.join(PYSCF_SETS)} in PySCF, not {which!r}")
    n = SHARDS[which]
    if not 0 <= int(shard) < n:
        raise SystemExit(f"{which}: shard {shard} of {n} (0-{n - 1})")
    backend = backend or BACKEND[which]
    return [python or sys.executable, "-u", os.path.join("scripts", "e4_job19.py"), "label", "--set", which,
            "--xc", PYSCF["xc"], "--basis", PYSCF["basis"], "--auxbasis", PYSCF["auxbasis"], "--grid",
            str(PYSCF["grid"]), "--conv_tol", PYSCF["conv_tol"], "--backend", backend, "--max_memory",
            str(int(max_memory)), "--chunk", str(CHUNK[which]), "--shard", f"{int(shard)}/{n}", "--out_dir", out_dir]


def run_pyscf_label(which, shard, backend=None, max_memory=56000, repo=REPO, out=OUT, run=True):
    """the guard, a record of the run (results/e4_a3/pyscf/<set>_shard<i>.json), then job 19's labeller in this
    process's place (os.execv): it resumes chunk by chunk, so a stopped job is sent again unchanged."""
    reg = require_registered(repo, f"pyscf-label {which}")
    argv = pyscf_argv(which, shard, backend, max_memory)
    d = os.path.join(out, "pyscf")
    os.makedirs(d, exist_ok=True)
    rec = {"set": which, "shard": int(shard), "argv": argv, "registration": reg, "commit": _commit(repo),
           "node": os.environ.get("SLURMD_NODENAME") or os.uname().nodename, "job": os.environ.get("SLURM_JOB_ID"),
           "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(os.path.join(d, f"{which}_shard{int(shard)}.json"), "w") as fh:
        json.dump(rec, fh, indent=1)
    if run:
        sys.stdout.flush()
        os.execv(argv[0], argv)
    return rec


# -------------------------------------------------------------------------------------------------------------- D3
def d3_items(which, files=None):
    """[(key, positions A, cell A or None)] of a set as its D3 file keys them: unit/<K> for the VASP sets (periodic,
    a slab in its own box: the DFT is periodic too), the labeller's keys for the clusters."""
    if which in PYSCF_SETS:
        import e4_job19 as J
        return [(k, p, None) for k, p, _ in J.label_items(which)]
    if which not in D3_SETS:
        raise SystemExit(f"no D3 for {which!r} ({', '.join(D3_SETS)})")
    return [(f"unit/{k}", u["positions"], u["cell"]) for k, u in
            ((k, unit_structure(which, k, files)) for k in range(len(unit_defs(which))))]


def run_d3(which, out=OUT, repo=REPO, files=None, replace=False):
    """WP3's D3 (e4_a1.run_d3: simple-dftd3, revPBE0's parameters, zero and BJ damping, with and without ATM) of a
    test set, into results/e4_a3/d3/<set>.npz; a file already there is kept unless replace.  Guarded."""
    require_set(which, repo, f"d3 {which}")
    path = os.path.join(out, "d3", f"{which}.npz")
    if os.path.exists(path) and not replace:
        return path, None
    return A1.run_d3(which, out=out, items=d3_items(which, files))


# -------------------------------------------------------------------------------------------------------- assembly
D3_NOTE = A1.D3_NOTE.replace("the damping and ATM chosen at A2", "A2 registered d3zero, two-body zero damping")


def _equal(a, b):
    if np.shape(a) != np.shape(b):
        return False
    try:
        return bool(np.array_equal(a, b, equal_nan=True))
    except TypeError:
        return bool(np.array_equal(a, b))


def write_assembled(path, arrays):
    """an assembled file, atomically; never over an existing one, except to add D3 to a file written without it with
    every other array the same.  Returns written, d3 added, or unchanged."""
    if os.path.exists(path):
        old = dict(np.load(path, allow_pickle=False))
        ko, kn = set(old) - {"meta", "d3_included"}, set(arrays) - {"meta", "d3_included"}
        differ = sorted(k for k in ko & kn if not _equal(old[k], arrays[k]))
        if differ:
            raise SystemExit(f"{path} exists with other {', '.join(differ[:5])}; nothing is overwritten")
        if ko == kn and bool(old["d3_included"]) == bool(arrays["d3_included"]):
            return "unchanged"
        added = kn - ko
        if not (ko <= kn and not bool(old["d3_included"]) and bool(arrays["d3_included"]) and
                all(k.startswith("d3") for k in added)):
            raise SystemExit(f"{path} exists; nothing is overwritten (only D3 may be added to a file written "
                             "without it)")
        status = "d3 added"
    else:
        status = "written"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path + ".tmp.npz", **arrays)
    os.replace(path + ".tmp.npz", path)
    return status


def _d3(which, keys, n_mol, positions, d3dir, d3_mono, with_forces=True):
    """{name_energy, name_forces?} from the set's D3 file (e4_a1.d3_arrays: relative to the monomer, forces minus the
    gradient), or {} if the file is not there yet."""
    path = os.path.join(d3dir, f"{which}.npz")
    if not os.path.exists(path):
        return {}, None
    table, var = A1.d3_table(path)
    mono = d3_mono if d3_mono is not None else A1.d3_monomer()
    out = {}
    for name, (e, f) in A1.d3_arrays(table, var, keys, n_mol, positions, mono).items():
        out[f"{name}_energy"] = e
        if with_forces:
            out[f"{name}_forces"] = f
    return out, {"source": path, "variants": var, "monomer_d3_hartree": mono, "note": D3_NOTE}


def _pins(pins):
    return pins if pins is not None else json.load(open(os.path.join(A1.OUT, "pins.json")))["fit"]


def branch_dipoles(P, cell, p_ion, p_elc, pins, s):
    """the cells' Berry-phase dipoles (e A) on the branch nearest s times the whole molecules' point-charge dipole
    (e4_a1.cell_dipoles with A1's scale s held, nothing fitted on a test cell); returns (dipoles, the largest distance
    from s times the model in lattice lengths)."""
    L = np.diag(np.asarray(cell, float))
    X = np.asarray(P, float).reshape(len(P), -1, 3, 3)
    O, H1, H2 = X[:, :, 0], X[:, :, 1], X[:, :, 2]
    q_H, q_M, g = pins["q_H"], pins["q_M"], pins["gamma"]
    model = (q_H * (H1 + H2) + q_M * (O + g / 2 * (H1 + H2 - 2 * O))).sum(1)
    T = np.asarray(p_ion, float) + np.asarray(p_elc, float)
    D = T - L * np.round((T - s * model) / L)
    return D, float((np.abs(D - s * model) / L).max())


def a1_dipole_scale(path=A1.WP7["cells"]):
    """A1's cells' s (the liquid's induced enhancement over the pins' point charges, 1.486 on 9 Dec)."""
    try:
        return float(json.loads(str(np.load(path, allow_pickle=False)["meta"]))["dipole"]["s"])
    except Exception:                                   # noqa: BLE001
        return 1.486


def assemble_vasp(which, out=OUT, repo=REPO, prefix=None, E_mono=None, d3_mono=None, pins=None, path=None):
    """one file a VASP test set, results/e4_a3/a3_<set>.npz, from its parsed units (all of them, or the first
    `prefix`); energies in hartree relative to n VASP monomers (A0's hard set, A1's
    reference), forces in hartree/bohr in our atom order, D3 from results/e4_a3/d3/<set>.npz when there.  Guarded."""
    reg = require_set(which, repo, f"assemble {which}")
    if which not in TEST_VASP:
        raise SystemExit(f"assemble: {which!r} is not a test set")
    n_units = len(unit_defs(which))
    ks = list(range(prefix if prefix else n_units))
    U = load_units(which, out)
    miss = [k for k in ks if k not in U]
    if miss:
        raise SystemExit(f"{which}: {len(miss)} of {len(ks)} units not parsed ({miss[:6]} ...)")
    E_mono = A1.monomer_energy() if E_mono is None else E_mono
    n = int(U[ks[0]]["n_mol"])
    eh = lambda e: (float(e) - n * E_mono) / EV_PER_HARTREE                             # noqa: E731
    fh = lambda f: np.asarray(f, float) / EV_ANG_PER_HARTREE_BOHR                       # noqa: E731
    P = np.stack([U[k]["positions"] for k in ks])
    C = np.stack([U[k]["cell"] for k in ks])
    arrays = {"unit": np.array(ks), "frame": np.array([int(U[k]["frame"]) for k in ks]),
              "split": np.array([str(U[k]["split"]) for k in ks]),
              "frame_file": np.array([str(U[k]["frame_file"]) for k in ks]),
              "source": np.array([U[k]["source"].item() for k in ks]),
              "time_ps": np.array([float(U[k]["time_ps"]) for k in ks]), "positions": P,
              "hours": np.array([float(U[k]["hours"]) for k in ks])}
    sha = {k: json.loads(str(U[k]["incar_sha"])) for k in ks}
    note = {}
    if which in ("t3b64", "t5", "t5p"):
        if np.abs(C - C[0]).max() > 1e-12:
            raise SystemExit(f"{which}: the cells' boxes differ (E4's frame format has one cell)")
        arrays["cell"] = C[0]
    else:
        arrays["cell"] = C
    if which == "t3b64":
        arrays["energy"] = np.array([eh(U[k]["revpbe0_energy_eV"]) for k in ks])
        arrays["forces"] = np.stack([fh(U[k]["revpbe0_forces_eV_A"]) for k in ks])
        pi = np.stack([U[k]["revpbe0_dipole_ion_eA"] for k in ks])
        pe = np.stack([U[k]["revpbe0_dipole_elc_eA"] for k in ks])
        p = _pins(pins)
        s = a1_dipole_scale()
        D, worst = branch_dipoles(P, C[0], pi, pe, p, s)
        arrays.update(dipole=D, dipole_ion=pi, dipole_elc=pe,
                      site_q=np.array([0.0, p["q_H"], p["q_H"], p["q_M"]]), site_gamma=np.array(p["gamma"]),
                      incar_revpbe_sha=np.array([sha[k]["revpbe"] for k in ks]),
                      incar_revpbe0_sha=np.array([sha[k]["revpbe0"] for k in ks]))
        note["dipole"] = {"units": "e A", "s_from_a1": s, "worst_lattice_lengths": worst,
                          "method": branch_dipoles.__doc__.split("; returns")[0]}
        note["energy"] = f"revPBE0 without D3, E_cell - {n} E_monomer (VASP's, A0's hard set)"
    elif which == "t3a":
        arrays.update(eps_inf=np.stack([U[k]["eps_inf"] for k in ks]),
                      eps_iso=np.array([float(U[k]["eps_iso"]) for k in ks]),
                      ground_energy=np.array([eh(U[k]["ground_energy_eV"]) for k in ks]),
                      ground_forces=np.stack([fh(U[k]["ground_forces_eV_A"]) for k in ks]),
                      incar_sha=np.array([sha[k]["eps"] for k in ks]))
        note["energy"] = ("ground_energy, ground_forces: the LCALCEPS run's ground state (its first TOTEN and force "
                          "block), vasp_std at Gamma, without D3; for T5's F(E) - F(0) in one executable")
    elif which == "t4":
        U4 = [U[k] for k in ks]
        nan3 = np.full((3 * n, 3), np.nan)
        get = lambda u, s, f, dflt: u[f"{s}_{f}"] if f"{s}_{f}" in u else dflt       # noqa: E731
        arrays.update(gap=np.array([float(u["gap_A"]) for u in U4]),
                      field=np.array([u["fields_V_A"][1] if len(u["fields_V_A"]) > 1 else np.nan for u in U4]),
                      energy_f0=np.array([eh(u["f0_energy_eV"]) for u in U4]),
                      forces_f0=np.stack([fh(u["f0_forces_eV_A"]) for u in U4]),
                      dipole_f0=np.stack([u["f0_dipole_eA"] for u in U4]),
                      energy_f1=np.array([eh(u["f1_energy_eV"]) if "f1_energy_eV" in u else np.nan for u in U4]),
                      forces_f1=np.stack([fh(get(u, "f1", "forces_eV_A", nan3)) for u in U4]),
                      dipole_f1=np.stack([get(u, "f1", "dipole_eA", np.full(3, np.nan)) for u in U4]),
                      incar_f0_sha=np.array([sha[k]["f0"] for k in ks]),
                      incar_f1_sha=np.array([sha[k].get("f1", "") for k in ks]))
        arrays["dmu_z"] = arrays["dipole_f1"][:, 2] - arrays["dipole_f0"][:, 2]
        note["energy"] = (f"VASP's TOTEN with the dipole correction (and at f1 the field), less {n} E_monomer, "
                          "without D3; dipoles: VASP's dipolmoment (LDIPOL), e A; dmu_z = dipole_f1_z - dipole_f0_z")
    elif which == "t5":
        arrays.update(field=np.array([float(U[k]["field_pead_V_A"]) for k in ks]),
                      energy=np.array([eh(U[k]["field_energy_eV"]) for k in ks]),
                      forces=np.stack([fh(U[k]["field_forces_eV_A"]) for k in ks]),
                      dipole_ion=np.stack([U[k]["field_dipole_ion_eA"] for k in ks]),
                      dipole_elc=np.stack([U[k]["field_dipole_elc_eA"] for k in ks]),
                      incar_sha=np.array([sha[k]["field"] for k in ks]))
        # the same cells at zero field: T3a's ground state (vasp_std) and T3b's revPBE0 (vasp_gam), where parsed
        T3, T64 = load_units("t3a", out), load_units("t3b64", out)
        fs, fg = [], []
        for k in ks:
            f = int(U[k]["frame"])
            a = next((u for u in T3.values() if int(u["frame"]) == f), None)
            b = next((u for u in T64.values() if int(u["frame"]) == f), None)
            fs.append(fh(a["ground_forces_eV_A"]) if a is not None else np.full((3 * n, 3), np.nan))
            fg.append(fh(b["revpbe0_forces_eV_A"]) if b is not None else np.full((3 * n, 3), np.nan))
        arrays.update(forces_zero_std=np.stack(fs), forces_zero_gam=np.stack(fg))
        note["energy"] = (f"VASP's TOTEN under EFIELD_PEAD (its electric enthalpy, branch-dependent), less {n} "
                          "E_monomer, without D3; forces_zero_std (T3a's ground state) and forces_zero_gam (T3b's) "
                          "NaN where not parsed when assembled; dipole_ion, dipole_elc: OUTCAR's p[ion], p[elc]")
    elif which == "t5p":
        arrays.update(field=np.array([float(U[k]["field_pead_V_A"]) for k in ks]),
                      energy=np.array([eh(U[k]["field_energy_eV"]) for k in ks]),
                      forces=np.stack([fh(U[k]["field_forces_eV_A"]) for k in ks]),
                      dipole_ion=np.stack([U[k]["field_dipole_ion_eA"] for k in ks]),
                      dipole_elc=np.stack([U[k]["field_dipole_elc_eA"] for k in ks]),
                      energy_zero=np.array([eh(U[k]["zero_energy_eV"]) for k in ks]),
                      forces_zero=np.stack([fh(U[k]["zero_forces_eV_A"]) for k in ks]),
                      dipole_zero_ion=np.stack([U[k]["zero_dipole_ion_eA"] for k in ks]),
                      dipole_zero_elc=np.stack([U[k]["zero_dipole_elc_eA"] for k in ks]),
                      incar_sha=np.array([sha[k]["field"] for k in ks]),
                      incar_zero_sha=np.array([sha[k]["zero"] for k in ks]))
        T64 = load_units("t3b64", out)                     # beside: the same cells' revPBE0 in vasp_gam, where parsed
        fg = []
        for k in ks:
            b = next((u for u in T64.values() if int(u["frame"]) == int(U[k]["frame"])), None)
            fg.append(fh(b["revpbe0_forces_eV_A"]) if b is not None else np.full((3 * n, 3), np.nan))
        arrays["forces_zero_gam"] = np.stack(fg)
        note["energy"] = (f"VASP's TOTEN under EFIELD_PEAD (its electric enthalpy, branch-dependent) and at zero field "
                          f"(energy_zero), less {n} E_monomer, without D3; forces_zero: the zero-field run of the same "
                          "INCAR less the field, vasp_std (T5′'s F(0)); forces_zero_gam: T3b's, beside, NaN where not "
                          "parsed when assembled")
    d3, d3meta = ({}, None)
    if which != "t3a":
        d3, d3meta = _d3(which, [f"unit/{k}" for k in ks], [n] * len(ks), list(P), os.path.join(out, "d3"), d3_mono)
        for key in [k for k in d3 if k.endswith("_forces")]:
            d3[key] = d3[key].reshape(len(ks), 3 * n, 3)
    arrays.update(d3)
    arrays["d3_included"] = np.array(bool(d3))
    meta = {"what": f"Phase A, A3: test set {which} (notes/e4-a2-registration.md section 5)",
            "units": {"positions": "A", "cell": "A", "energy": "hartree", "forces": "hartree/bohr", "dipole": "e A"},
            "monomer": {"source": A1.MONOMER_OUTCAR, "energy_eV": E_mono}, "n_mol": n, **note,
            "d3": d3meta if d3 else ("not included yet: scripts/e4_a3.py d3 " + which + " (env d3), then assemble "
                                     "again" if which != "t3a" else "none: D3 does not change epsilon_inf"),
            "reference": "revPBE0, VASP 6.5.1, O_h and H_h, 1000 eV, PRECFOCK Normal, ALGO Normal, Gamma (section 2)",
            "units_used": len(ks), "units_in_set": n_units, "registration": reg, "commit": _commit(repo),
            "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
    arrays["meta"] = np.array(json.dumps(meta, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
    path = path or os.path.join(out, f"a3_{which}.npz")
    return path, write_assembled(path, arrays)


def assemble_pyscf(which, out=OUT, repo=REPO, labels=LABELS, a1_labels=A1_LABELS, items=None, d3_mono=None,
                   path=None):
    """one file a cluster test set, results/e4_a3/a3_<set>.npz: keys, n_mol, offsets, positions (A) in the labeller's
    order; energy in hartree relative to n of A1's monomer (its match set, the same settings), energy_total; dipole
    e A and alpha A^3 (NaN where the set does not label them); D3's energies when its file is there.  Guarded."""
    import e4_job19 as J
    reg = require_registered(repo, f"assemble {which}")
    if which not in PYSCF_SETS:
        raise SystemExit(f"assemble: {which!r} is not a cluster test set")
    items = items if items is not None else J.label_items(which)
    L = J.load_labels(which, labels)
    miss = [k for k, _, _ in items if k not in L or L[k]["error"] or not np.isfinite(L[k]["energy"])]
    if miss:
        raise SystemExit(f"{which}: {len(miss)} of {len(items)} structures without a label ({miss[:3]} ...)")
    E1 = J.load_labels("match", a1_labels)["monomer"]["energy"]
    keys = [k for k, _, _ in items]
    n = np.array([len(p) // 3 for _, p, _ in items])
    pos = [np.asarray(p, float) for _, p, _ in items]
    E = np.array([L[k]["energy"] for k in keys])
    arrays = {"keys": np.array(keys), "n_mol": n, "offsets": np.concatenate([[0], np.cumsum([len(p) for p in pos])]),
              "positions": np.concatenate(pos), "energy": E - n * E1, "energy_total": E,
              "dipole": np.array([L[k]["dipole"] for k in keys]) * A.BOHR,
              "alpha": np.array([L[k]["alpha"] for k in keys]) * AU_TO_A3,
              "what": np.array([",".join(w) for _, _, w in items]), "monomer_energy": np.array(E1),
              "seconds": np.array([float(_seconds(labels, which).get(k, np.nan)) for k in keys])}
    d3, d3meta = _d3(which, keys, list(n), pos, os.path.join(out, "d3"), d3_mono, with_forces=False)
    arrays.update(d3)
    arrays["d3_included"] = np.array(bool(d3))
    meta = {"what": f"Phase A, A3: test set {which} (job 19's, notes/e4-a2-registration.md section 5)",
            "truth": f"{PYSCF['xc']}/{PYSCF['basis']} (density fitted, {PYSCF['auxbasis']}, grid {PYSCF['grid']}, "
                     f"conv_tol {PYSCF['conv_tol']}): A1's settings",
            "units": {"positions": "A", "energy": "hartree", "dipole": "e A", "alpha": "A^3"},
            "energy": f"E - n E_monomer, the monomer A1's ({a1_labels}/match, {E1!r} hartree)",
            "d3": d3meta if d3 else f"not included yet: scripts/e4_a3.py d3 {which} (env d3), then assemble again",
            "registration": reg, "commit": _commit(repo), "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
    arrays["meta"] = np.array(json.dumps(meta, default=str))
    path = path or os.path.join(out, f"a3_{which}.npz")
    return path, write_assembled(path, arrays)


def _seconds(labels, which):
    out = {}
    for f in sorted(glob.glob(os.path.join(labels, which, "chunk_*.npz"))):
        if f.endswith(".tmp.npz"):
            continue
        d = np.load(f, allow_pickle=False)
        if "seconds" in d.files:
            out.update({str(k): float(s) for k, s in zip(d["keys"], d["seconds"])})
    return out


# ---------------------------------------------------------------------------------------------------------- status
def _counts_vasp(tag, out=OUT):
    done = sorted(int(re.search(r"unit_(\d+)\.npz$", p).group(1))
                  for p in glob.glob(os.path.join(out, tag, "unit_*.npz")) if not p.endswith(".tmp.npz"))
    failed = sorted(int(re.search(r"unit_(\d+)\.failed", p).group(1))
                    for p in glob.glob(os.path.join(out, tag, "unit_*.failed.json")))
    started = sorted(int(os.path.basename(p)[5:]) for p in glob.glob(os.path.join(out, "vasp", tag, "unit_*")))
    return done, failed, [k for k in started if k not in done and k not in failed]


def _hours(tag, out=OUT):
    h = []
    for p in glob.glob(os.path.join(out, tag, "unit_*.npz")):
        if not p.endswith(".tmp.npz"):
            h.append(float(np.load(p, allow_pickle=False)["hours"]))
    return h


def sacct_hours(since="2026-12-10"):
    """{kind: hours}: A3's jobs' wall time, VASP and PySCF in units of 12-rank (12-thread) jobs, the GPU in hours."""
    try:
        txt = subprocess.run(["sacct", "-X", "-n", "-P", "-S", since, "--format=JobID,JobName,State,ElapsedRaw,"
                              "AllocCPUS"], capture_output=True, text=True, timeout=60).stdout
    except Exception:                                   # noqa: BLE001 -- not on the cluster
        return None
    out = {k: 0.0 for k in JOBS}
    for line in txt.strip().splitlines():
        f = line.split("|")
        if len(f) < 5 or not f[3].isdigit():
            continue
        kind = next((k for k, names in JOBS.items() if f[1] in names), None)
        if kind:
            out[kind] += int(f[3]) / 3600 * (1.0 if kind == "gpu" else int(f[4] or 12) / 12)
    return out


def squeue_counts():
    try:
        txt = subprocess.run(["squeue", "-h", "-r", "-u", os.environ.get("USER", ""), "-o", "%j|%T"],
                             capture_output=True, text=True, timeout=60).stdout
    except Exception:                                   # noqa: BLE001
        return None
    out = {}
    for line in txt.strip().splitlines():
        name, state = (line.split("|") + [""])[:2]
        if name.startswith("e4_a3_"):
            out.setdefault(name, {}).setdefault(state, 0)
            out[name][state] += 1
    return out


def _pyscf_counts(which, labels=LABELS):
    man = os.path.join(labels, which, "manifest.json")
    if not os.path.exists(man):
        return None
    n = len(json.load(open(man))["keys"])
    done = failed = 0
    for f in glob.glob(os.path.join(labels, which, "chunk_*.npz")):
        if f.endswith(".tmp.npz"):
            continue
        d = np.load(f, allow_pickle=False)
        done += len(d["keys"])
        failed += int(sum(1 for e in d["error"] if str(e)))
    return n, done, failed


def status(out=OUT, repo=REPO, labels=LABELS):
    """counts and hours: never a test label's value."""
    reg = registration(repo)
    lines = ["A3 status (scripts/e4_a3.py status): counts and hours only",
             "  registration: " + (f"REGISTERED, {reg['why']} (commit {str(reg['commit'])[:10]}, {reg['time']})"
                                   if reg["registered"] else f"not registered: {reg['why']}")]
    for which in VASP_SETS + tuple(f"dry_{w}" for w in VASP_SETS):
        base = which[4:] if which.startswith("dry_") else which
        n = len(unit_defs(base))
        d, f, s = _counts_vasp(which, out)
        if which.startswith("dry_") and not (d or f or s):
            continue
        h = _hours(which, out)
        lines.append(f"  {which}: {len(d)} of {n} done, failed {f or '-'}, started not done {s or '-'}"
                     + (f"; {sum(h):.1f} h ({min(h):.2f}-{max(h):.2f} h a unit)" if h else ""))
    for which in PYSCF_SETS:
        c = _pyscf_counts(which, labels)
        lines.append(f"  {which} (PySCF, {BACKEND[which]}): " + ("not started" if c is None else
                                                                   f"{c[1]} of {c[0]} labelled, {c[2]} failed"))
    have = [s for s in D3_SETS if os.path.exists(os.path.join(out, "d3", f"{s}.npz"))]
    lines.append(f"  D3: {', '.join(have) or 'none'} of {', '.join(D3_SETS)}")
    asm = [s for s in TEST_VASP + PYSCF_SETS if os.path.exists(os.path.join(out, f"a3_{s}.npz"))]
    lines.append(f"  assembled: {', '.join(asm) or 'none'}")
    hrs = sacct_hours((reg["time"] or "2026-12-10")[:10])
    if hrs:
        lines.append(f"  hours (sacct): VASP {hrs['vasp']:.1f} h of 12 ranks, PySCF {hrs['pyscf']:.1f} h of 12 "
                     f"threads, GPU {hrs['gpu']:.1f} h, D3 {hrs['d3']:.1f} h")
    q = squeue_counts()
    if q:
        lines.append("  queue: " + "; ".join(f"{k} {v}" for k, v in sorted(q.items())))
    return "\n".join(lines)


def plan(field=None):
    """every set: its units' frames and stages, and each stage's INCAR against the one it follows."""
    lines = [f"A3's sets (notes/e4-a2-registration.md section 5); registration: {registration()['why']}"]
    for which in VASP_SETS:
        defs = unit_defs(which)
        u = dict(defs[0], set=which, unit=0, n_mol=64)
        st = stages(which, u, field if field is not None else (A2.FIELD if which in ("t5", "t5p") else None))
        ref = references(which, field)
        fr = ", ".join(f"{d['key']}[{d['frame']}]" + (f"@{d['gap']:g}A" if "gap" in d else "") for d in defs)
        lines.append(f"  {which}: {len(defs)} units ({fr})")
        for s, exe, seed, inc in st:
            diff = {k: v for k, v in incar_diff(inc, ref[s]).items() if k != "SYSTEM"}
            lines.append(f"    {s}: vasp_{exe}, from {seed or 'scratch'}; against its reference: "
                         + (", ".join(f"{k} {a} (ref {b})" for k, (a, b) in diff.items()) or "the same"))
    for which in PYSCF_SETS:
        lines.append(f"  {which}: e4_job19.py label, {SHARDS[which]} shards of chunk {CHUNK[which]}, {BACKEND[which]}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("registration")
    pn = sub.add_parser("plan")
    pn.add_argument("--field", type=float, default=None)
    ii = sub.add_parser("inputs")
    ii.add_argument("set", choices=VASP_SETS)
    ii.add_argument("k", type=int)
    ii.add_argument("--dry", action="store_true", help="the same inputs on training frames (exempt from the guard)")
    ii.add_argument("--field", type=float, default=None, help="T5: V/A along z, at most 0.05")
    ii.add_argument("--dry_read", default=T5_DRY_READ, help="T5: the dry run's read.json")
    ii.add_argument("--potcars", default=POTCARS)
    ii.add_argument("--replace", action="store_true", help="replace inputs that differ (the old kept as *.prev)")
    ii.add_argument("--algo", choices=HYBRID_ALGOS, default=None,
                    help="t4: the hybrid stages' ALGO (default: unit.json's, else Normal); All for the polar slabs "
                         "(15 Dec)")
    pp = sub.add_parser("parse")
    pp.add_argument("set", choices=VASP_SETS)
    pp.add_argument("k", type=int)
    pp.add_argument("--dry", action="store_true")
    pl = sub.add_parser("pyscf-label")
    pl.add_argument("--set", required=True, choices=PYSCF_SETS)
    pl.add_argument("--shard", type=int, required=True)
    pl.add_argument("--backend", choices=("cpu", "gpu"), default=None, help="default: the set's (test_large: gpu)")
    pl.add_argument("--max_memory", type=int, default=56000, help="MB for PySCF")
    dd = sub.add_parser("d3")
    dd.add_argument("set", choices=D3_SETS + ("all",))
    dd.add_argument("--replace", action="store_true")
    aa = sub.add_parser("assemble")
    aa.add_argument("set", choices=TEST_VASP + PYSCF_SETS)
    aa.add_argument("--prefix", type=int, default=None, help="the first N units only")
    sub.add_parser("status")
    a = ap.parse_args()
    os.chdir(REPO)
    if a.cmd == "registration":
        r = registration()
        print(json.dumps(r, indent=1))
        sys.exit(0 if r["registered"] else 3)
    elif a.cmd == "plan":
        print(plan(a.field))
    elif a.cmd == "inputs":
        r = write_inputs(a.set, a.k, potcars=a.potcars, dry=a.dry, field=a.field, dry_read=a.dry_read,
                         replace=a.replace, algo=a.algo)
        print(f"{_tag(a.set, a.dry)} unit {a.k}: {r['key']} frame {r['frame']}"
              + (f", gap {r['gap_A']:g} A" if r["gap_A"] else "") + (f", field {r['field_pead_V_A']} V/A" if
                                                                      r["field_pead_V_A"] else "")
              + f"; stages {', '.join(s for s, _, _ in r['stages'])}; POTCARs {r['potcars']}")
    elif a.cmd == "parse":
        ok, r = parse_unit(a.set, a.k, dry=a.dry)
        print(f"{_tag(a.set, a.dry)} unit {a.k}: " + (f"parsed, {r['hours']:.2f} h" if ok else
                                                       "FAILED " + "; ".join(r["why"])))
        sys.exit(0 if ok else 2)
    elif a.cmd == "pyscf-label":
        run_pyscf_label(a.set, a.shard, a.backend, a.max_memory)
    elif a.cmd == "d3":
        for which in (D3_SETS if a.set == "all" else (a.set,)):
            path, r = run_d3(which, replace=a.replace)
            print(f"D3 {which}: " + (f"{path} there, kept" if r is None else
                                     f"{len(r['keys'])} structures, {', '.join(r['variants'])}; written {path}"),
                  flush=True)
    elif a.cmd == "assemble":
        fn = assemble_pyscf if a.set in PYSCF_SETS else assemble_vasp
        kw = {} if a.set in PYSCF_SETS else {"prefix": a.prefix}
        path, st = fn(a.set, **kw)
        print(f"{a.set}: {path} {st}")
    else:
        print(status())


if __name__ == "__main__":
    main()
