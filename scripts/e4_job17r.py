"""
e4_job17r.py -- E4 job 17R (notes/e4-job17r-preregistration.md; v0.0.49): separability across chemistry.  Do two
neutral fragments of different chemistry stop interacting as they separate, in MACE-POLAR-1, and in its reference?

    python scripts/e4_job17r.py frames                     # the structures, summarised (a check; NumPy only)
    python scripts/e4_job17r.py dft                        # wB97M-V (PySCF on the CPU): the reference's own limit
    python scripts/e4_job17r.py read                       # the registered readings, K17R.1-K17R.4

The models are run by baselines/mace/separability_chem.py (mace-polar env) on the structures built here; it writes
results/e4_job17r/<model>.npz.  Every structure is open (no cell).  Gaps are the smallest atom-atom distance (A).

  controls   two identical closed-shell molecules: H2O-H2O, C6H6-C6H6, CH4-CH4
  hetero     two different ones: H2O with NH3, CH3OH, acetone, benzene and CH3CN; NH3-HF; benzene-acetone; CH4-HF
             Both: G2 geometries (ase.build.molecule's, written out below), each turned at random about its centroid, B
             moved along a random direction u until the smallest atom-atom distance is each gap (e4_job17.placement),
             4 orientations a pair, gaps 3-1000 A.  Charge 0, multiplicity 1 for A, B and AB.
  clusters   job 17's water clusters (data/e4/job17_mbpol.npz: the first four A's of 8 and of 16 molecules) with one
             molecule (H2O, acetone) placed the same way.  Skipped if the file is not there.
  ions       NaCl and LiF along z, from their G2 bond length to 1000 A.  Each atom alone is a neutral doublet; the pair
             is neutral, a singlet (multiplicity 1) or a triplet (3).  At large R the true limit is two neutral atoms
             (the ionic state crosses the covalent one near 9.4 A for NaCl, 7.2 A for LiF): no charge, no interaction.

dft: wB97M-V/def2-TZVPPD (density fitted, job 19's settings: grid 3, VV10 grid 1), on
  - three hetero pairs (H2O-acetone, NH3-HF, H2O-benzene), orientation 0, at 5, 10, 30 and 100 A, each molecule alone at
    the same orientation: the reference's interaction, and the Mulliken net charge on A (exact once the two do not
    overlap);
  - NaCl and LiF from R_e to 50 A, unrestricted: the singlet from the two neutral atoms with opposite spins (broken
    symmetry) and, to 10 A, also from the two closed-shell ions, the lower converged one kept; the triplet from the
    atoms with parallel spins; against the two atoms alone.  The charge and spin on the metal (Mulliken).  An SCF that
    DIIS does not converge is restarted with a level shift and damping.
  Each calculation is written to results/e4_job17r/dft.json as it finishes; one already there is not redone.
"""
import argparse
import json
import os
import sys
import time
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e4_job17 as J17                                       # noqa: E402  (NumPy only: placement, load_truth)

KCAL_PER_HARTREE = 627.5094740631
OUT_DIR = "results/e4_job17r"
SEED = 1717
ORIENTATIONS = 4
GAPS = (3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0, 200.0, 1000.0)
CONTROLS = (("H2O", "H2O"), ("C6H6", "C6H6"), ("CH4", "CH4"))
HETERO = (("H2O", "NH3"), ("H2O", "CH3OH"), ("H2O", "CH3COCH3"), ("H2O", "C6H6"), ("H2O", "CH3CN"), ("NH3", "HF"),
          ("C6H6", "CH3COCH3"), ("CH4", "HF"))
CLUSTER_SIZES = (8, 16)
CLUSTER_PARTNERS = ("H2O", "CH3COCH3")
IONS = {"NaCl": 2.39097, "LiF": 1.56662}                    # G2 bond lengths, A
ION_R = (3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0, 200.0, 1000.0)   # after R_e
DFT_PAIRS = (("H2O", "CH3COCH3"), ("NH3", "HF"), ("H2O", "C6H6"))
DFT_GAPS = (5.0, 10.0, 30.0, 100.0)
DFT_ION_R = (4.0, 7.0, 10.0, 20.0, 50.0)                    # after R_e
IONIC_GUESS_UP_TO = 10.0                                    # A: beyond, the ionic state is far above the atoms
CHECK_R = (10.0, 20.0, 50.0)                                # dft --check: more singlet starts (not registered)
PART_NAMES = {"interaction_energy": "local", "electrostatic_energy": "electrostatic", "electron_energy": "electron"}
FOUNDATION_TAGS = ("polar-1-m", "polar-1-s", "polar-1-l")
BAND = 1e-3                                                 # kcal/mol: "separable" at 1000 A (job 17Q's band)
CONTROL_BAND = 1e-4

# ase.build.molecule's G2 geometries (A), written out so that the reference's environment needs no ASE
G2 = {
    "H2O": ("O H H", [(0.000000, 0.000000, 0.119262), (0.000000, 0.763239, -0.477047),
                      (0.000000, -0.763239, -0.477047)]),
    "NH3": ("N H H H", [(0.000000, 0.000000, 0.116489), (0.000000, 0.939731, -0.271808),
                        (0.813831, -0.469865, -0.271808), (-0.813831, -0.469865, -0.271808)]),
    "CH3OH": ("C O H H H H", [(-0.047131, 0.664389, 0.000000), (-0.047131, -0.758551, 0.000000),
                              (-1.092995, 0.969785, 0.000000), (0.878534, -1.048458, 0.000000),
                              (0.437145, 1.080376, 0.891772), (0.437145, 1.080376, -0.891772)]),
    "CH3COCH3": ("O C C C H H H H H H", [(0.000000, 0.000000, 1.405591), (0.000000, 0.000000, 0.179060),
                                         (0.000000, 1.285490, -0.616342), (0.000000, -1.285490, -0.616342),
                                         (0.000000, 2.134917, 0.066535), (0.000000, -2.134917, 0.066535),
                                         (-0.881086, 1.331548, -1.264013), (0.881086, 1.331548, -1.264013),
                                         (0.881086, -1.331548, -1.264013), (-0.881086, -1.331548, -1.264013)]),
    "C6H6": ("C C C C C C H H H H H H", [(0.000000, 1.395248, 0.000000), (1.208320, 0.697624, 0.000000),
                                         (1.208320, -0.697624, 0.000000), (0.000000, -1.395248, 0.000000),
                                         (-1.208320, -0.697624, 0.000000), (-1.208320, 0.697624, 0.000000),
                                         (0.000000, 2.482360, 0.000000), (2.149787, 1.241180, 0.000000),
                                         (2.149787, -1.241180, 0.000000), (0.000000, -2.482360, 0.000000),
                                         (-2.149787, -1.241180, 0.000000), (-2.149787, 1.241180, 0.000000)]),
    "CH3CN": ("C C N H H H", [(0.000000, 0.000000, -1.186930), (0.000000, 0.000000, 0.273874),
                              (0.000000, 0.000000, 1.452206), (0.000000, 1.024986, -1.562370),
                              (0.887664, -0.512493, -1.562370), (-0.887664, -0.512493, -1.562370)]),
    "HF": ("F H", [(0.000000, 0.000000, 0.093389), (0.000000, 0.000000, -0.840502)]),
    "CH4": ("C H H H H", [(0.000000, 0.000000, 0.000000), (0.629118, 0.629118, 0.629118),
                          (-0.629118, -0.629118, 0.629118), (0.629118, -0.629118, -0.629118),
                          (-0.629118, 0.629118, -0.629118)]),
}


# ----------------------------------------------------------------------------------------------------------- structures
def geometry(name):
    """(symbols [n], positions (n, 3) A, centred on their centroid)."""
    s, p = G2[name]
    p = np.asarray(p, float)
    return s.split(), p - p.mean(axis=0)


def rotation(rng):
    """a uniformly random rotation matrix (from a normalised Gaussian quaternion)."""
    w, x, y, z = (lambda q: q / np.linalg.norm(q))(rng.normal(size=4))
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def direction(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def _rng(name):
    """each system its own stream, so that adding or removing one changes no other."""
    return np.random.default_rng([SEED, zlib.crc32(name.encode())])


def _placed(A, B0, u, gaps):
    return np.stack([B0 + J17.placement(A, B0, u, d) * u for d in gaps])


def pair_system(a, b, orientations=ORIENTATIONS, gaps=GAPS):
    """two molecules, each turned at random about its centroid; B's centroid on A's, then moved along u."""
    name = f"{a}-{b}"
    rng = _rng(name)
    sa, pa = geometry(a)
    sb, pb = geometry(b)
    A, B, U = [], [], []
    for _ in range(orientations):
        RA, RB, u = rotation(rng), rotation(rng), direction(rng)
        Ao, B0 = pa @ RA.T, pb @ RB.T
        A.append(Ao), B.append(_placed(Ao, B0, u, gaps)), U.append(u)
    return name, {"kind": "control" if a == b else "hetero", "symbols_A": sa, "symbols_B": sb, "A": np.array(A),
                  "B": np.array(B), "u": np.array(U), "gaps": np.asarray(gaps, float)}


def cluster_systems(pairs_path=J17.TRUTH, orientations=ORIENTATIONS, gaps=GAPS):
    """job 17's water clusters (A, the first `orientations` of each size) with one molecule each, placed as above."""
    if not os.path.exists(pairs_path):
        return {}
    T = J17.load_truth(pairs_path)
    out = {}
    for n in CLUSTER_SIZES:
        if n not in T["clusters"]:
            continue
        for m in CLUSTER_PARTNERS:
            name = f"W{n}+{m}"
            rng = _rng(name)
            sb, pb = geometry(m)
            A, B, U = [], [], []
            for k in range(orientations):
                Ak = np.asarray(T["clusters"][n]["A"][k], float)
                RB, u = rotation(rng), direction(rng)
                B0 = pb @ RB.T + Ak.mean(axis=0)
                A.append(Ak), B.append(_placed(Ak, B0, u, gaps)), U.append(u)
            out[name] = {"kind": "cluster", "symbols_A": ["O", "H", "H"] * n, "symbols_B": sb, "A": np.array(A),
                         "B": np.array(B), "u": np.array(U), "gaps": np.asarray(gaps, float)}
    return out


def ion_system(name, R=None):
    """(metal, halogen) along z: positions (G, 2, 3) at R_e then ION_R."""
    R = np.asarray([IONS[name]] + list(ION_R) if R is None else R, float)
    pos = np.zeros((len(R), 2, 3))
    pos[:, 1, 2] = R
    s = ["Na", "Cl"] if name == "NaCl" else ["Li", "F"]
    return {"kind": "ion", "symbols": s, "R": R, "positions": pos}


def systems(pairs_path=J17.TRUTH):
    """{name: system}, in the order they are run: controls, hetero, clusters, ions."""
    out = dict(pair_system(a, b) for a, b in CONTROLS + HETERO)
    out.update(cluster_systems(pairs_path))
    out.update({n: ion_system(n) for n in IONS})
    return out


def rotated(name, n):
    """(symbols, positions (n, atoms, 3)): one molecule in n random orientations about its centroid."""
    rng = _rng(f"rotations|{name}")
    s, p = geometry(name)
    return s, np.stack([p @ rotation(rng).T for _ in range(n)])


def check_frames(S):
    """every pair frame at its gap: the smallest atom-atom distance equals the gap (1e-6 A)."""
    worst = 0.0
    for s in S.values():
        if s["kind"] == "ion":
            continue
        for k in range(len(s["A"])):
            for g, d in enumerate(s["gaps"]):
                worst = max(worst, abs(J17.min_distance(s["A"][k], s["B"][k, g]) - d))
    return worst


# ---------------------------------------------------------------------------------------------------------- reference
def _mol(symbols, pos, a, charge=0, spin=0):
    from pyscf import gto
    return gto.M(atom=[(s, tuple(p)) for s, p in zip(symbols, np.asarray(pos, float))], basis=a.basis,
                 unit="Angstrom", charge=charge, spin=spin, verbose=0, max_memory=a.max_memory)


def _scf(mol, a, dm0=None, unrestricted=False, shift_first=False):
    """the reference functional, density fitted (job 19's settings); RKS for a closed shell unless unrestricted.  If
    DIIS does not converge (the stretched ion pairs), again from where it stopped with a level shift and damping, then
    once more without them; mf.attempts says how many it took."""
    from pyscf import dft

    def new():
        mf = (dft.UKS if unrestricted or mol.spin else dft.RKS)(mol, xc=a.xc).density_fit(auxbasis=a.auxbasis)
        mf.grids.level = a.grid
        if a.nlc_level is not None and hasattr(mf, "nlcgrids"):
            mf.nlcgrids.level = a.nlc_level
        mf.conv_tol = a.conv_tol
        mf.max_cycle = 150
        return mf
    mf = new()
    if shift_first:                                          # the checks (dft --check): shifted from the start
        mf.level_shift, mf.damp, mf.diis_start_cycle, mf.max_cycle = 0.5, 0.5, 30, 100
        mf.kernel(dm0=dm0)
        dm0 = mf.make_rdm1()
        mf = new()
    mf.kernel(dm0=dm0)
    mf.attempts = 1
    if not mf.converged:
        dm = mf.make_rdm1()
        mf = new()
        mf.level_shift, mf.damp, mf.diis_start_cycle, mf.max_cycle = 0.25, 0.5, 20, 100
        mf.kernel(dm0=dm)
        dm = mf.make_rdm1()
        mf = new()
        mf.max_cycle = 100
        mf.kernel(dm0=dm)
        mf.attempts = 3
    return mf


def _dm_pair(mf):
    """(alpha, beta) density matrices of a converged RKS or UKS."""
    dm = np.asarray(mf.make_rdm1())
    return (dm / 2, dm / 2) if dm.ndim == 2 else (dm[0], dm[1])


def populations(mf, atoms):
    """(net charge, spin) on the given atoms, Mulliken: exact for a fragment that does not overlap the rest."""
    mol = mf.mol
    S = mf.get_ovlp()
    da, db = _dm_pair(mf)
    pa, pb = np.einsum("ij,ji->i", da, S), np.einsum("ij,ji->i", db, S)
    sl = mol.aoslice_by_atom()
    Z = mol.atom_charges()
    q = sum(Z[i] - pa[sl[i, 2]:sl[i, 3]].sum() - pb[sl[i, 2]:sl[i, 3]].sum() for i in atoms)
    s = sum(pa[sl[i, 2]:sl[i, 3]].sum() - pb[sl[i, 2]:sl[i, 3]].sum() for i in atoms)
    return float(q), float(s)


def _blockdiag(x, y):
    out = np.zeros((x.shape[0] + y.shape[0],) * 2)
    out[:x.shape[0], :x.shape[0]] = x
    out[x.shape[0]:, x.shape[0]:] = y
    return out


def lowest_singlet(C, ion, R):
    """(the lower converged singlet, the other start or None) at R."""
    got = [C[k] for k in (f"{ion}|{R:g}|singlet, neutral atoms (broken symmetry)", f"{ion}|{R:g}|singlet, ions")
           if k in C and "E_int_kcal" in C[k]]
    conv = sorted((e for e in got if e["converged"]), key=lambda e: e["E"])
    low = conv[0] if conv else None
    rest = [e for e in got if e is not low]
    return low, (rest[0] if rest else None)


def run_dft(a):
    os.makedirs(a.out_dir, exist_ok=True)
    dest = os.path.join(a.out_dir, "dft.json")
    rec = json.load(open(dest)) if os.path.exists(dest) else {}
    import pyscf
    rec.setdefault("info", {"xc": a.xc, "basis": a.basis, "auxbasis": a.auxbasis, "grid": a.grid,
                            "nlc_level": a.nlc_level, "conv_tol": a.conv_tol, "pyscf": pyscf.__version__})
    rec.setdefault("calcs", {})
    C = rec["calcs"]

    def save():
        json.dump(rec, open(dest + ".tmp", "w"), indent=1)
        os.replace(dest + ".tmp", dest)

    def energy(key, build):
        """build() -> (mf, extra dict); cached by key."""
        if key in C:
            return C[key]
        t0 = time.time()
        mf, extra = build()
        C[key] = {"E": float(mf.e_tot), "converged": bool(mf.converged), "seconds": round(time.time() - t0, 1),
                  "attempts": getattr(mf, "attempts", 1), **extra}
        save()
        print(f"  {key}: E {mf.e_tot:.10f} Eh, converged {mf.converged}, {C[key]['seconds']} s"
              + "".join(f", {k} {v:+.4f}" for k, v in extra.items() if isinstance(v, float)), flush=True)
        return C[key]

    only = set(a.only.split(",")) if a.only else None
    for pa_, pb_ in DFT_PAIRS:
        name, S = pair_system(pa_, pb_)
        if only and name not in only:
            continue
        print(f"{name} (orientation 0):", flush=True)
        A, nA = S["A"][0], len(S["A"][0])
        eA = energy(f"{name}|A", lambda: (_scf(_mol(S["symbols_A"], A, a), a), {}))
        eB = energy(f"{name}|B", lambda: (_scf(_mol(S["symbols_B"], S["B"][0, 0], a), a), {}))
        for d in DFT_GAPS:
            g = int(np.argmin(np.abs(S["gaps"] - d)))
            pos = np.concatenate([A, S["B"][0, g]])

            def build():
                mf = _scf(_mol(S["symbols_A"] + S["symbols_B"], pos, a), a)
                return mf, {"net_A": populations(mf, range(nA))[0]}
            e = energy(f"{name}|AB|{d:g}", build)
            e["E_int_kcal"] = (e["E"] - eA["E"] - eB["E"]) * KCAL_PER_HARTREE
            save()
            print(f"    gap {d:6.1f} A: interaction {e['E_int_kcal']:+.6f} kcal/mol, net charge on A "
                  f"{e['net_A']:+.5f} e", flush=True)
    for ion in IONS:
        if only and ion not in only:
            continue
        sM, sX = ion_system(ion)["symbols"]
        print(f"{ion}:", flush=True)
        far = np.array([[0, 0, 0], [0, 0, 1000.0]])
        mfs = {}

        def atom(sym, charge, spin):
            k = (sym, charge)
            if k not in mfs:
                mfs[k] = _scf(_mol([sym], far[:1], a, charge=charge, spin=spin), a, unrestricted=True)
            return mfs[k]
        eM = energy(f"{ion}|{sM}", lambda: (atom(sM, 0, 1), {}))
        eX = energy(f"{ion}|{sX}", lambda: (atom(sX, 0, 1), {}))
        for R in [IONS[ion]] + list(DFT_ION_R):
            pos = np.array([[0, 0, 0], [0, 0, R]])
            M, X = atom(sM, 0, 1), atom(sX, 0, 1)
            mA, mB = _dm_pair(M)
            xA, xB = _dm_pair(X)
            guesses = {"singlet, neutral atoms (broken symmetry)":
                       (0, np.array([_blockdiag(mA, xB), _blockdiag(mB, xA)]))}
            if R <= IONIC_GUESS_UP_TO:
                guesses["singlet, ions"] = (0, (lambda p, n: np.array([_blockdiag(p, n)] * 2))(
                    _dm_pair(atom(sM, 1, 0))[0], _dm_pair(atom(sX, -1, 0))[0]))
            guesses["triplet"] = (2, np.array([_blockdiag(mA, xA), _blockdiag(mB, xB)]))
            if a.check and R in CHECK_R:                     # 1 Dec, after the run: is there a lower singlet?
                ionic = (lambda p, n: np.array([_blockdiag(p, n)] * 2))(
                    _dm_pair(atom(sM, 1, 0))[0], _dm_pair(atom(sX, -1, 0))[0])
                if R > IONIC_GUESS_UP_TO:
                    guesses["check: ions"] = (0, ionic)
                guesses["check: halfway"] = (0, 0.5 * (guesses["singlet, neutral atoms (broken symmetry)"][1] + ionic))
            for label, (spin, dm0) in guesses.items():
                def build():
                    mf = _scf(_mol([sM, sX], pos, a, spin=spin), a, dm0=dm0, unrestricted=True,
                              shift_first=label.startswith("check"))
                    q, s = populations(mf, [0])
                    return mf, {"q_metal": q, "spin_metal": s}
                e = energy(f"{ion}|{R:g}|{label}", build)
                e["E_int_kcal"] = (e["E"] - eM["E"] - eX["E"]) * KCAL_PER_HARTREE
                save()
            low, other = lowest_singlet(C, ion, R)
            t = C[f"{ion}|{R:g}|triplet"]
            print(f"    R {R:7.3f} A: singlet " + ("not converged" if low is None else
                  f"{low['E_int_kcal']:+10.4f} kcal/mol (q {low['q_metal']:+.4f} e, spin {low['spin_metal']:+.3f})")
                  + ("" if other is None else
                     f" [the other start: {other['E_int_kcal']:+.4f}, q {other['q_metal']:+.4f}"
                     + ("" if other["converged"] else ", not converged") + "]")
                  + f"; triplet {t['E_int_kcal']:+10.4f} (q {t['q_metal']:+.4f})"
                  + ("" if t["converged"] else ", not converged"), flush=True)
            for k in [k for k in C if k.startswith(f"{ion}|{R:g}|check")]:
                e = C[k]
                print(f"      {k.split('|')[2]}: {e['E_int_kcal']:+.4f} kcal/mol, q {e['q_metal']:+.4f}, spin "
                      f"{e['spin_metal']:+.3f}" + ("" if e["converged"] else ", not converged"), flush=True)
    save()
    print(f"written {dest}", flush=True)


# ------------------------------------------------------------------------------------------------------------- read
def _load(path):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def _rms(v):
    v = np.asarray(v, float)
    return float(np.sqrt(np.mean(v ** 2)))


def model_readings(d):
    """from a model's npz: {system: {...}} at 1000 A (pairs: rms and mean over orientations, the net charge on A and its
    spread; ions: the singlet's and triplet's interaction, charge and spin on the metal)."""
    out = {}
    rot = sorted({k.split("|")[1] for k in d if k.startswith("rot|")})
    if rot:
        out["rotations"] = {"kind": "rotations", "multipoles_l": int(d.get("multipoles_l", -1)),
                            "field_l": int(d.get("field_l", -1)),
                            "spread": {m: float(np.ptp(d[f"rot|{m}|energy"])) for m in rot},
                            "electrostatic_spread": {m: float(np.ptp(d[f"rot|{m}|electrostatic_energy"])) for m in rot
                                                     if f"rot|{m}|electrostatic_energy" in d}}
    names = sorted({k.split("|")[0] for k in d if "|" in k and not k.startswith("rot|")})
    for n in names:
        if f"{n}|interaction" in d:
            gaps, E, q = d[f"{n}|gaps"], d[f"{n}|interaction"], d[f"{n}|net_A"]
            g = int(np.argmax(gaps))
            g30 = int(np.argmin(np.abs(gaps - 30.0)))
            qm = float(np.mean(q[:, g]))
            out[n] = {"kind": str(d[f"{n}|kind"]), "rms_1000": _rms(E[:, g]), "mean_1000": float(np.mean(E[:, g])),
                      "rms_30": _rms(E[:, g30]), "net_A_1000": qm,
                      "net_A_spread": (float(np.std(q[:, g]) / abs(qm))
                                       if abs(qm) > 1e-6 and str(d[f"{n}|kind"]) != "cluster" else None),
                      "E_1000": E[:, g].tolist(),
                      "parts_1000": {p.split("|")[1]: _rms(d[p][:, g]) for p in d
                                     if p.startswith(f"{n}|") and p.endswith("_energy")}}
        elif f"{n}|R" in d:
            R = d[f"{n}|R"]
            g = int(np.argmax(R))
            out[n] = {"kind": "ion", **{f"{k}_{m}": float(d[f"{n}|{k}_m{m}"][g]) for m in (1, 3)
                                        for k in ("interaction", "q_metal", "spin_metal")}}
    return out


def read(a):
    models, paths = {}, {}
    found = sorted(f[:-4] for f in os.listdir(a.out_dir) if f.endswith(".npz")) if os.path.isdir(a.out_dir) else []
    for m in [x for x in FOUNDATION_TAGS if x in found] + [x for x in found if x not in FOUNDATION_TAGS]:
        paths[m] = os.path.join(a.out_dir, f"{m}.npz")
        models[m] = model_readings(_load(paths[m]))
    foundation = [m for m in models if m in FOUNDATION_TAGS]
    dft_path = os.path.join(a.out_dir, "dft.json")
    dft = json.load(open(dft_path))["calcs"] if os.path.exists(dft_path) else {}
    R = {"models": models, "verdicts": {}}
    V = R["verdicts"]
    print(f"E4 job 17R: separability across chemistry. Read {time.strftime('%Y-%m-%d %H:%M')}.  kcal/mol; charges "
          "in e.")
    print(f"  models read: {', '.join(models) or 'none'};  reference calculations: {len(dft)}")

    for m, r in models.items():
        print(f"\n{m}: at 1000 A (rms over orientations; the mean; at 30 A; the net charge on A, mean, and its spread "
              "over orientations)")
        for n, x in r.items():
            if x["kind"] == "rotations":
                print(f"  rotation invariance (atomic multipoles l <= {x['multipoles_l']}, field features l <= "
                      f"{x['field_l']}): each molecule's energy over its orientations, spread (max - min) "
                      + "  ".join(f"{k} {v:.1e}" for k, v in x["spread"].items()))
            elif x["kind"] == "ion":
                print(f"  {n:18s} singlet {x['interaction_1']:+10.4f}  q {x['q_metal_1']:+.4f}  spin "
                      f"{x['spin_metal_1']:+.3f} | triplet {x['interaction_3']:+10.4f}  q {x['q_metal_3']:+.4f}  spin "
                      f"{x['spin_metal_3']:+.3f}")
            else:
                sp = "  -  " if x["net_A_spread"] is None else f"{100 * x['net_A_spread']:.2f} %"
                parts = "  ".join(f"{PART_NAMES.get(k, k)} {v:.5f}" for k, v in x["parts_1000"].items())
                print(f"  {n:18s} {x['kind']:8s} {x['rms_1000']:.6f} / {x['mean_1000']:+.6f}  (30 A: {x['rms_30']:.5f})"
                      f"  q_A {x['net_A_1000']:+.5f}  spread {sp}   {parts}")

    if "polar-1-m" in models:
        M = models["polar-1-m"]
        ctrl = {n: x["rms_1000"] for n, x in M.items() if x["kind"] == "control"}
        het = [n for n, x in M.items() if x["kind"] == "hetero"]
        het_pooled = _rms([e for n in het for e in M[n]["E_1000"]]) if het else None
        spreads = [M[n]["net_A_spread"] for n in het if M[n]["net_A_spread"] is not None]
        ions = {n: abs(x["q_metal_1"]) for n, x in M.items() if x["kind"] == "ion"}
        rot = M.get("rotations")
        if rot:
            lmax = max(rot["multipoles_l"], rot["field_l"])
            V["K17R.0"] = {"reading": "each molecule alone: its energy over 8 orientations within 1e-6",
                           "multipoles_l": rot["multipoles_l"], "field_l": rot["field_l"],
                           "max_spread": max(rot["spread"].values()),
                           "max_electrostatic_spread": max(rot["electrostatic_spread"].values(), default=None),
                           "holds": max(rot["spread"].values()) <= 1e-6,
                           "predicted": "holds" if lmax == 0 else "fails, a spread >= 1e-4, all electrostatic"}
        if ctrl:
            V["K17R.1"] = {"reading": "the identical-molecule controls separable in M: each rms at 1000 A <= 1e-4",
                           "values": ctrl, "holds": max(ctrl.values()) <= CONTROL_BAND, "predicted": "holds"}
        if het:
            V["K17R.2"] = {"reading": "the hetero pairs separable in M: their pooled rms at 1000 A <= 1e-3",
                           "pooled_rms_1000": het_pooled,
                           "pairs_above_band": [n for n in het if M[n]["rms_1000"] > BAND],
                           "beside: the largest spread of the net charge on A over orientations":
                               max(spreads, default=None),
                           "holds": het_pooled <= BAND,
                           "predicted": "fails: a plateau, the local part zero, the charge the same in every "
                                        "orientation"}
        if ions:
            V["K17R.3"] = {"reading": "the ion pairs dissociate to neutral atoms in M: |q on the metal| at 1000 A "
                                      "(singlet) < 0.1 for both", "values": ions,
                           "holds": max(ions.values()) < 0.1, "predicted": "fails: fractional charges"}
    pairs_100 = {k.split("|")[0]: v["E_int_kcal"] for k, v in dft.items()
                 if k.endswith("|AB|100") and "E_int_kcal" in v}
    ion_far = {}
    for ion in IONS:
        low, _ = lowest_singlet(dft, ion, max(DFT_ION_R))
        if low is not None:
            ion_far[ion] = {"E_int_kcal": low["E_int_kcal"], "q_metal": low["q_metal"]}
    checks = {}
    for ion in IONS:
        for R_ in CHECK_R:
            got = [v for k, v in dft.items() if k.startswith(f"{ion}|{R_:g}|check") and v.get("converged")
                   and "E_int_kcal" in v]
            if got:
                low, _ = lowest_singlet(dft, ion, R_)
                best = min(got, key=lambda e: e["E"])
                checks[f"{ion} {R_:g} A"] = {"registered": None if low is None else low["E_int_kcal"],
                                             "lowest check": best["E_int_kcal"], "its q": best["q_metal"]}
    if pairs_100 or ion_far:
        ok_p = all(abs(v) <= BAND for v in pairs_100.values())
        ok_i = all(abs(v["q_metal"]) <= 0.02 and abs(v["E_int_kcal"]) <= 0.05 for v in ion_far.values())
        V["K17R.4"] = {"reading": "the reference separable: the hetero pairs' |interaction| at 100 A <= 1e-3; NaCl and "
                                  "LiF at 50 A (the lower singlet): |q| <= 0.02, |interaction| <= 0.05",
                       "pairs_100": pairs_100, "ions_50": ion_far, "holds": ok_p and ok_i,
                       "complete": len(pairs_100) == len(DFT_PAIRS) and len(ion_far) == len(IONS),
                       "predicted": "holds"}
        if checks:
            V["K17R.4"]["beside: dft --check's lowest converged singlet against the registered"] = checks

    if dft:
        print("\nthe reference (wB97M-V/def2-TZVPPD), orientation 0, against M's (and S's, L's) at the same frame:")
        for pa_, pb_ in DFT_PAIRS:
            n = f"{pa_}-{pb_}"
            for d in DFT_GAPS:
                e = dft.get(f"{n}|AB|{d:g}")
                if not e or "E_int_kcal" not in e:
                    continue
                line = f"  {n:16s} {d:6.1f} A  {e['E_int_kcal']:+.6f}  (q_A {e['net_A']:+.5f})"
                for m in foundation:
                    dd = _load(paths[m])
                    if f"{n}|gaps" not in dd:
                        continue
                    g = int(np.argmin(np.abs(dd[f"{n}|gaps"] - d)))
                    line += f"   {m[-1].upper()} {dd[f'{n}|interaction'][0, g]:+.6f}"
                print(line)
        for ion in IONS:
            rows = sorted({float(k.split("|")[1]) for k in dft if k.startswith(f"{ion}|") and k.count("|") == 2})
            for R_ in rows:
                low, _ = lowest_singlet(dft, ion, R_)
                t = dft.get(f"{ion}|{R_:g}|triplet")
                if low is None:
                    continue
                line = (f"  {ion:5s} R {R_:7.3f} A  singlet {low['E_int_kcal']:+10.3f} (q {low['q_metal']:+.4f})"
                        + (f"  triplet {t['E_int_kcal']:+10.3f}" if t and "E_int_kcal" in t else ""))
                for m in foundation:
                    dd = _load(paths[m])
                    if f"{ion}|R" in dd:
                        g = int(np.argmin(np.abs(dd[f"{ion}|R"] - R_)))
                        if abs(dd[f"{ion}|R"][g] - R_) < 1e-6:
                            line += (f"   {m[-1].upper()} {dd[f'{ion}|interaction_m1'][g]:+10.3f} "
                                     f"(q {dd[f'{ion}|q_metal_m1'][g]:+.3f})")
                print(line)

    print("\nregistered readings (notes/e4-job17r-preregistration.md):")
    for k, v in V.items():
        verdict = ("holds" if v["holds"] else "FAILS") + ("" if v.get("complete", True) else " (incomplete)")
        print(f"  {k}: {verdict}   (predicted: {v['predicted']})")
        print(f"         {v['reading']}")
        show = {kk: vv for kk, vv in v.items() if kk not in ("reading", "predicted")}
        print("         " + json.dumps(show, default=lambda x: round(x, 6) if isinstance(x, float) else str(x)))
    if a.out:
        json.dump(R, open(a.out, "w"), indent=1)
        print(f"written {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("frames")
    f.add_argument("--pairs", default=J17.TRUTH)
    d = sub.add_parser("dft")
    d.add_argument("--xc", default="wb97m_v")
    d.add_argument("--basis", default="def2-tzvppd")
    d.add_argument("--auxbasis", default="def2-universal-jkfit")
    d.add_argument("--grid", type=int, default=3)
    d.add_argument("--nlc_level", type=int, default=1)
    d.add_argument("--conv_tol", type=float, default=1e-10)
    d.add_argument("--max_memory", type=int, default=32000, help="MB")
    d.add_argument("--only", default=None, help="comma-separated: H2O-CH3COCH3, NH3-HF, H2O-C6H6, NaCl, LiF")
    d.add_argument("--check", action="store_true",
                   help="the ion pairs at 10, 20, 50 A: more singlet starts (the ions; halfway between atoms and "
                        "ions), level-shifted from the start; not part of the registered reading")
    d.add_argument("--out_dir", default=OUT_DIR)
    r = sub.add_parser("read")
    r.add_argument("--out_dir", default=OUT_DIR)
    r.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "frames":
        S = systems(a.pairs)
        for n, s in S.items():
            if s["kind"] == "ion":
                print(f"  {n:18s} ion      {len(s['R'])} distances, {s['R'][0]:.3f}-{s['R'][-1]:g} A")
            else:
                print(f"  {n:18s} {s['kind']:8s} {len(s['symbols_A'])}+{len(s['symbols_B'])} atoms, "
                      f"{len(s['A'])} orientations x {len(s['gaps'])} gaps")
        print(f"  the largest error in a gap: {check_frames(S):.2e} A")
    elif a.cmd == "dft":
        run_dft(a)
    else:
        read(a)


if __name__ == "__main__":
    main()
