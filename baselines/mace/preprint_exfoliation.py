"""The label-free preprint: exfoliation, registered in preprint/exfoliation_prereg.md (8 Dec 2026) before any run on the
registered systems; the criteria and predictions are there, not here.

A layer pulled off a slab of a layered crystal, in one periodic cell, must stop interacting with the rest: as the gap
grows, the energy must approach the sum of the layer's and the remaining slab's energies, each computed alone in the
same cell, so the exfoliation energy from the binding curve must equal the one from separate calculations.  The same
for a coronene molecule pulled off a stack of coronenes, in vacuum.

    E_int(D) = E(stack with fragment T raised by D along z) - E(T alone, where it sits at D) - E(R alone),

R the rest of the stack.  Each fragment alone is evaluated at the coordinates it has in the stack, so that any
translation error of a model cancels (AIMNet2's geometry is partly single precision, preprint/aimnet2_tests.py).

Slabs: flat layers on the hexagonal cell a1 = (a, 0, 0), a2 = (a/2, a sqrt(3)/2, 0), with in-plane sites
s0 = 0, s1 = (a1 + a2)/3, s2 = 2 (a1 + a2)/3; n x n lateral supercells; cell height 100 A; the lowest layer at z = 10 A,
the layers d apart.
    graphite, a = 2.464 A, d = 3.35 A, Bernal (AB) stacking: layer A C at s0, s1; layer B C at s1, s2;
    h-BN, a = 2.504 A, d = 3.33 A, AA' stacking: B at s0, N at s1, then N at s0, B at s1, alternating;
    graphene/h-BN, a = 2.484 A (both strained to the mean), d = 3.35 A: graphene C at s0, s1, h-BN on top, B at s0
        (over C), N at s2 (over the hexagon's centre).
    Splits (the top fragment T first): G2 1+1, G3 1+2, G4 2+2, G4 1+3; B2 1+1, B3 1+2, B4 2+2, B4 1+3; GB 1+1.
Coronene (C24H12, D6h, C-C 1.4226 A as in graphite, C-H 1.09 A), stacked like graphite's AB layers (each molecule
shifted by one C-C bond, s1), 3.40 A apart; splits C2 1+1 (the dimer) and C3 1+2 (one molecule off the trimer).

The gaps D: 0 to 40 A for the slabs (cell height 100 A); for coronene also 100, 1000 and 1e4 A.  Main lateral cell
2 x 2; 1 x 1 and 3 x 3 at D = 0 and 40 A for the replication check (a periodic model's energy per cell does not depend
on how many copies of the cell are used).

Modes: MACE-POLAR-1 with pbc (T, T, T) (its 3-D k-space sum, "3d") and with pbc (T, T, F), for which its documented
pbc_handling "auto" adds the slab dipole correction ("slab").  The other models: (T, T, T).

    ~/anaconda3/envs/mace-polar/bin/python -s baselines/mace/preprint_exfoliation.py run --backend mace --models polar-1-s
    ~/anaconda3/envs/mace-polar/bin/python -s baselines/mace/preprint_exfoliation.py run --backend maceles
    ~/anaconda3/envs/aimnet/bin/python -s baselines/mace/preprint_exfoliation.py run --backend aimnet --models aimnet2-nse_0
    ~/anaconda3/envs/mace-field/bin/python -s baselines/mace/preprint_exfoliation.py run --backend macefield
    PYTHONPATH=~/src/SpookyNet ~/envs/spookynet/bin/python -s baselines/mace/preprint_exfoliation.py run --backend spookynet
    python baselines/mace/preprint_exfoliation.py read
    # smoke test: systems that are not registered (ABC trilayer graphene, AB-stacked h-BN, a benzene trimer), scratch out
    ... run --smoke --out /scratch/dir

The module imports only NumPy at the top, so that it runs in every env.
"""
import argparse
import json
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
OUT = os.path.join(REPO, "results/preprint/exfoliation")
KCAL_PER_EV = 23.060547830619026
KE = 14.399645351950548                                       # eV A
MEV = 1000.0

LZ, Z0 = 100.0, 10.0
DELTAS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0, 40.0)
FAR = (100.0, 1000.0, 10000.0)                                # molecules only
N_MAIN, N_REPL, D_REPL = 2, (1, 3), (0.0, 40.0)

LAYERS = {
    "gA": (("C", 0), ("C", 1)), "gB": (("C", 1), ("C", 2)), "gC": (("C", 2), ("C", 0)),
    "bn1": (("B", 0), ("N", 1)), "bn2": (("N", 0), ("B", 1)), "bnH": (("B", 0), ("N", 2)),
    "bnAB": (("B", 1), ("N", 2)),
}
CRYST = {"G": (2.464, 3.35), "B": (2.504, 3.33), "GB": (2.484, 3.35)}
SLABS = {                                                      # name: (crystal, layers bottom to top, layers in T)
    "G2_1+1": ("G", ("gA", "gB"), 1),
    "G3_1+2": ("G", ("gA", "gB", "gA"), 1),
    "G4_2+2": ("G", ("gA", "gB", "gA", "gB"), 2),
    "G4_1+3": ("G", ("gA", "gB", "gA", "gB"), 1),
    "B2_1+1": ("B", ("bn1", "bn2"), 1),
    "B3_1+2": ("B", ("bn1", "bn2", "bn1"), 1),
    "B4_2+2": ("B", ("bn1", "bn2", "bn1", "bn2"), 2),
    "B4_1+3": ("B", ("bn1", "bn2", "bn1", "bn2"), 1),
    "GB_1+1": ("GB", ("gA", "bnH"), 1),
}
SMOKE_SLABS = {"G3abc_1+2": ("G", ("gA", "gB", "gC"), 1), "B3ab_1+2": ("B", ("bn1", "bnAB", "bn1"), 1)}
D_COR = 3.40
MOLS = {"C2_1+1": ("coronene", 2, 1), "C3_1+2": ("coronene", 3, 1)}
SMOKE_MOLS = {"Bz3_1+2": ("benzene", 3, 1)}
SMOKE_DELTAS = (0.0, 5.0, 20.0, 40.0)

MACE_MODELS = "polar-1-s,polar-1-m,polar-1-l"
AIMNET_MODELS = ",".join([f"aimnet2-wb97m-d3_{i}" for i in range(4)] + [f"aimnet2-nse_{i}" for i in range(4)])
MACEFIELD_RUNS = (("MACEField-MH-1.model", "Pheasy-MP-Phonon-v1.1"), ("MACEField-MH-1.model", "MP-Dielectric"),
                  ("MACEField-MH-0-omat-dielectric.model", "mp-dielectric"))
MACELES = os.path.expanduser("~/models/maceles-off/MACELES-OFF_small_converted.model")
NO_BORON = ("maceles",)                                      # MACELES-OFF's elements: H C N O F P S Cl Br I
SLAB_BACKENDS = ("mace", "aimnet", "macefield", "maceles")
MOL_BACKENDS = ("mace", "aimnet", "spookynet", "maceles")


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


# ---------------------------------------------------------------------------------------------------------- structures
def hexcell(a):
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([a / 2.0, a * np.sqrt(3.0) / 2.0, 0.0])
    return a1, a2


def slab(name, n, delta, table=SLABS):
    """(symbols, positions, cell, number of atoms in T, area A^2).  Atom order: T's layers first, then R's."""
    cr, layers, ntop = table[name]
    a, d = CRYST[cr]
    a1, a2 = hexcell(a)
    sites = [k * (a1 + a2) / 3.0 for k in range(3)]
    per = []
    for k, lay in enumerate(layers):
        z = Z0 + k * d + (delta if k >= len(layers) - ntop else 0.0)
        sym, pos = [], []
        for i in range(n):
            for j in range(n):
                for s, site in LAYERS[lay]:
                    sym.append(s)
                    pos.append(sites[site] + i * a1 + j * a2 + np.array([0.0, 0.0, z]))
        per.append((sym, np.array(pos)))
    top, rest = per[len(layers) - ntop:], per[:len(layers) - ntop]
    sym = sum([p[0] for p in top], []) + sum([p[0] for p in rest], [])
    pos = np.concatenate([p[1] for p in top] + [p[1] for p in rest])
    cell = np.array([n * a1, n * a2, [0.0, 0.0, LZ]])
    nT = sum(len(p[0]) for p in top)
    return sym, pos, cell, nT, float(n * n * a * a * np.sqrt(3.0) / 2.0)


def flake(kind):
    """coronene (7 hexagons) or benzene (1), C-C a/sqrt(3) with graphite's a, H at 1.09 A on the outward bisector"""
    a = CRYST["G"][0]
    r = a / np.sqrt(3.0)
    centres = [np.zeros(2)]
    if kind == "coronene":
        centres += [a * np.array([np.cos(np.pi / 3 * k), np.sin(np.pi / 3 * k)]) for k in range(6)]
    cs = []
    for c in centres:
        for k in range(6):
            v = c + r * np.array([np.cos(np.pi / 6 + np.pi / 3 * k), np.sin(np.pi / 6 + np.pi / 3 * k)])
            if not any(np.linalg.norm(v - w) < 1e-6 for w in cs):
                cs.append(v)
    cs = np.array(cs)
    hs = []
    for v in cs:
        nb = [w for w in cs if 1e-6 < np.linalg.norm(v - w) < r * 1.1]
        if len(nb) == 2:
            u = v - np.mean(nb, axis=0)
            hs.append(v + 1.09 * u / np.linalg.norm(u))
    pos = np.concatenate([cs, np.array(hs)])
    sym = ["C"] * len(cs) + ["H"] * len(hs)
    return sym, np.column_stack([pos, np.zeros(len(pos))])


def stack(name, delta, table=MOLS):
    """(symbols, positions, number of atoms in T): molecules AB-stacked D_COR apart, T (the top ones) raised by delta"""
    kind, nmol, ntop = table[name]
    s0, p0 = flake(kind)
    a1, a2 = hexcell(CRYST["G"][0])
    shift = (a1 + a2) / 3.0
    per = []
    for k in range(nmol):
        z = k * D_COR + (delta if k >= nmol - ntop else 0.0)
        per.append((list(s0), p0 + (k % 2) * shift + np.array([0.0, 0.0, z])))
    top, rest = per[nmol - ntop:], per[:nmol - ntop]
    sym = sum([p[0] for p in top], []) + sum([p[0] for p in rest], [])
    pos = np.concatenate([p[1] for p in top] + [p[1] for p in rest])
    return sym, pos, sum(len(p[0]) for p in top)


# --------------------------------------------------------------------------------------------------------- backends
class Backend:
    """energy (eV) and per-atom charges (or None) of a neutral closed-shell structure, open (cell None) or periodic"""

    def __init__(self, kind, model, device="cpu"):
        self.kind, self.model = kind, model
        self.prop1 = None
        if kind == "mace":
            import preprint_common as P
            self.P = P
            self.calc = P.load(model, device)
            self.id = {"checkpoint_sha256": P.sha256(P.checkpoint_path(model)), "environment": P.environment(),
                       "pbc_handling": "auto"}
        elif kind == "maceles":
            import hashlib
            from mace.calculators import MACECalculator
            self.calc = MACECalculator(model_paths=MACELES, device=device, default_dtype="float64",
                                       compute_stress=False)
            self.id = {"checkpoint_sha256": hashlib.sha256(open(MACELES, "rb").read()).hexdigest()}
        elif kind == "aimnet":
            sys.path.insert(0, os.path.join(REPO, "preprint"))
            import aimnet2_tests as A2
            import aimnet
            self.A2 = A2
            self.calc = A2.load(model)
            self.method = "simple"
            self.nse = "nse" in model
            self.id = {"aimnet": getattr(aimnet, "__version__", "?"),
                       "periodic_coulomb": "dsf (cutoff 15 A, alpha 0.2: the calculator default)"}
        elif kind == "macefield":
            sys.path.insert(0, os.path.join(REPO, "preprint"))
            import macefield_tests as MF
            self.MF = MF
            path, head = model.split(":")
            self.calc = MF.calc(path, head)
            self.id = {"model": path, "head": head}
        elif kind == "spookynet":
            sys.path.insert(0, os.path.join(REPO, "preprint"))
            import spookynet_tests as SN
            self.SN = SN
            self.m = SN.load()
            self.id = {"checkpoint": SN.CKPT}
        else:
            raise ValueError(kind)

    def __call__(self, symbols, pos, cell=None, pbc=(True, True, True)):
        pos = np.asarray(pos, float)
        if self.kind in ("mace", "maceles"):
            import torch
            from ase import Atoms
            from mace.tools import torch_tools
            at = Atoms(list(symbols), positions=pos, cell=cell, pbc=tuple(pbc) if cell is not None else False)
            at.info["charge"], at.info["spin"] = 0, 1
            batch = self.calc._atoms_to_batch(at)
            with torch_tools.default_dtype("float64"):
                out = self.calc.models[0](batch.to_dict(), compute_force=False, compute_stress=False)
            q = out.get("charges") if self.kind == "mace" else out.get("latent_charges")
            if isinstance(q, torch.Tensor):
                q = q.detach().cpu().numpy()[:len(symbols)]
                q = q.reshape(q.shape[0], -1).sum(axis=1)
            else:
                q = None
            return float(out["energy"].detach().cpu().sum()), q
        if self.kind == "aimnet":
            import torch
            want = "dsf" if cell is not None else "simple"
            if want != self.method:
                self.calc.set_lrcoulomb_method(want)
                self.method = want
            d = {"coord": pos, "numbers": np.asarray(self.A2.Z(list(symbols))), "charge": 0.0}
            if self.nse:
                d["mult"] = 1.0
            if cell is not None:
                d["cell"] = np.asarray(cell, float)
            o = self.calc(d)
            e = float(np.ravel(o["energy"].detach().to(torch.float64).numpy())[0])
            return e, np.ravel(o["charges"].detach().to(torch.float64).numpy())
        if self.kind == "macefield":
            from ase import Atoms
            at = Atoms(list(symbols), positions=pos, cell=cell, pbc=tuple(pbc) if cell is not None else False)
            at.calc = self.calc
            return float(at.get_potential_energy()), None
        if self.kind == "spookynet":
            assert cell is None
            from ase.data import atomic_numbers
            e, _, q = self.SN.call(self.m, [atomic_numbers[s] for s in symbols], pos)
            return e / KCAL_PER_EV, np.asarray(q)
        raise ValueError(self.kind)


def model_list(a):
    if a.backend == "mace":
        return (a.models or MACE_MODELS).split(",")
    if a.backend == "aimnet":
        return (a.models or AIMNET_MODELS).split(",")
    if a.backend == "macefield":
        return a.models.split(",") if a.models else [f"{m}:{h}" for m, h in MACEFIELD_RUNS]
    if a.backend == "maceles":
        return ["MACELES-OFF_small"]
    return ["spookynet"]


def tag_of(backend, model):
    if backend == "macefield":
        m, h = model.split(":")
        return f"macefield_{m.replace('.model', '')}_{h}"
    return model


# ------------------------------------------------------------------------------------------------------------- tests
def qsum(q, sl):
    return float(np.sum(q[sl])) if q is not None else None


def point(be, sym, pos, nT, cell, pbc):
    e, q = be(sym, pos, cell, pbc)
    eT, qT = be(sym[:nT], pos[:nT], cell, pbc)
    return {"E": e, "E_T": eT, "Q_T": qsum(q, slice(0, nT)), "Q_T_alone": qsum(qT, slice(None))}


def run_slabs(be, out, systems, deltas, modes, save, smoke=False):
    table = SMOKE_SLABS if smoke else SLABS
    for name in systems:
        cr = table[name][0]
        if be.kind in NO_BORON and cr != "G":
            continue
        for mode in modes:
            pbc = (True, True, mode == "3d")
            key = f"{name}|{mode}"
            if key in out:
                continue
            t0 = time.time()
            row = {"lateral": {}}
            for n in ((N_MAIN,) if smoke else (N_MAIN,) + N_REPL):
                ds = deltas if n == N_MAIN else D_REPL
                sym, pos, cell, nT, area = slab(name, n, 0.0, table)
                eR, qR = be(sym[nT:], pos[nT:], cell, pbc)
                r = {"area": area, "n_atoms": len(sym), "n_T": nT, "E_R": eR, "Q_R_alone": qsum(qR, slice(None)),
                     "points": {}}
                for D in ds:
                    sym, pos, cell, nT, area = slab(name, n, D, table)
                    r["points"][f"{D:g}"] = point(be, sym, pos, nT, cell, pbc)
                row["lateral"][str(n)] = r
            row["seconds"], row["peak_rss_gb"] = time.time() - t0, peak_gb()
            out[key] = row
            print(f"  {key}: {row['seconds']:.1f} s, peak {row['peak_rss_gb']:.2f} GB", flush=True)
            save()


def run_mols(be, out, systems, deltas, save, smoke=False, prop1=None):
    table = SMOKE_MOLS if smoke else MOLS
    for name in systems:
        key = f"{name}|open"
        if key in out:
            continue
        t0 = time.time()
        sym, pos, nT = stack(name, 0.0, table)
        eR, qR = be(sym[nT:], pos[nT:])
        row = {"n_atoms": len(sym), "n_T": nT, "E_R": eR, "Q_R_alone": qsum(qR, slice(None)), "points": {}}
        for D in deltas:
            sym, pos, nT = stack(name, D, table)
            row["points"][f"{D:g}"] = point(be, sym, pos, nT, None, None)
        if prop1 is not None:
            D = deltas[-1]
            sym, pos, nT = stack(name, D, table)
            fr = prop1.PP.frame(prop1.calc, sym[:nT], sym[nT:], pos[:nT], pos[nT:], 1, 1)
            row["prop1"] = {"delta": D, "measured_kcal": fr["measured"], "predicted_kcal": fr["predicted"],
                            "share_mismatch": fr["share_mismatch"]}
        row["seconds"], row["peak_rss_gb"] = time.time() - t0, peak_gb()
        out[key] = row
        print(f"  {key}: {row['seconds']:.1f} s, peak {row['peak_rss_gb']:.2f} GB", flush=True)
        save()


def run(a):
    out_dir = a.out or OUT
    os.makedirs(out_dir, exist_ok=True)
    for model in model_list(a):
        tag = tag_of(a.backend, model)
        path = os.path.join(out_dir, f"{tag}.json")
        res = json.load(open(path)) if os.path.exists(path) else {}
        print(f"{tag}", flush=True)
        t0 = time.time()
        be = Backend(a.backend, model, a.device)
        res["id"] = be.id
        res["device"] = a.device
        res.setdefault("slabs", {})
        res.setdefault("molecules", {})
        res["load_seconds"] = time.time() - t0

        def save():
            json.dump(res, open(path + ".tmp", "w"), indent=1)
            os.replace(path + ".tmp", path)

        if a.backend in SLAB_BACKENDS and not a.only_mols:
            modes = ("3d", "slab") if a.backend == "mace" else ("3d",)
            systems = list(SMOKE_SLABS if a.smoke else SLABS)
            run_slabs(be, res["slabs"], systems, SMOKE_DELTAS if a.smoke else DELTAS, modes, save, a.smoke)
        if a.backend in MOL_BACKENDS and not a.only_slabs:
            prop1 = None
            if a.backend == "mace":
                import preprint_spectator as S
                prop1 = S.Backend("mace", model, a.device)
            systems = list(SMOKE_MOLS if a.smoke else MOLS)
            ds = (SMOKE_DELTAS + (10000.0,)) if a.smoke else (DELTAS + FAR)
            run_mols(be, res["molecules"], systems, ds, save, a.smoke, prop1)
        save()
        print(f"{tag}: done in {time.time() - t0:.0f} s, peak {peak_gb():.2f} GB", flush=True)


# -------------------------------------------------------------------------------------------------------------- read
def slab_reading(row):
    """per area, meV/A^2: E_int at each D (main lateral cell), the exfoliation energy both ways, Q_T, replication"""
    m = row["lateral"][str(N_MAIN)]
    A = m["area"]
    pts = m["points"]
    eint = {D: (p["E"] - p["E_T"] - m["E_R"]) / A * MEV for D, p in pts.items()}
    D0, Dm = "0", max(pts, key=float)
    out = {"E_int": eint, "E_int_max": eint[Dm], "level": eint[Dm] - eint.get("30", np.nan),
           "exf_curve": (pts[Dm]["E"] - pts[D0]["E"]) / A * MEV,
           "exf_separate": (pts[D0]["E_T"] + m["E_R"] - pts[D0]["E"]) / A * MEV,
           "translation_T": (pts[Dm]["E_T"] - pts[D0]["E_T"]) / A * MEV,
           "Q_T": {D: p["Q_T"] for D, p in pts.items()}, "Q_T_alone": pts[Dm]["Q_T_alone"], "Q_R_alone": m["Q_R_alone"]}
    q = pts[Dm]["Q_T"]
    if q is not None:
        out["capacitor_slope"] = 2 * np.pi * KE * q * q / A ** 2 * MEV      # meV/A^2 per A of gap (slab mode)
        out["slope_30_40"] = (eint[Dm] - eint.get("30", np.nan)) / (float(Dm) - 30.0)
    rep = {}
    for n, r in row["lateral"].items():
        for D, p in r["points"].items():
            rep.setdefault(D, {})[n] = {"E_per_area": p["E"] / r["area"] * MEV,
                                        "E_int": (p["E"] - p["E_T"] - r["E_R"]) / r["area"] * MEV}
    out["replication"] = {D: {"E_per_area_spread": float(np.ptp([v["E_per_area"] for v in d.values()])),
                              "E_int_spread": float(np.ptp([v["E_int"] for v in d.values()]))} for D, d in rep.items()}
    return out


def mol_reading(row):
    pts = row["points"]
    eint = {D: (p["E"] - p["E_T"] - row["E_R"]) * KCAL_PER_EV for D, p in pts.items()}
    Dm = max(pts, key=float)
    out = {"E_int_kcal": eint, "E_int_far": eint[Dm], "Q_T": {D: p["Q_T"] for D, p in pts.items()}}
    if "prop1" in row:
        out["prop1"] = row["prop1"]
    return out


def read(a):
    rd = a.out or OUT
    rep = {}
    for f in sorted(os.listdir(rd)):
        if not f.endswith(".json") or f == "read.json":
            continue
        r = json.load(open(os.path.join(rd, f)))
        tag = f[:-5]
        rep[tag] = {"slabs": {k: slab_reading(v) for k, v in r.get("slabs", {}).items()},
                    "molecules": {k: mol_reading(v) for k, v in r.get("molecules", {}).items()}}
        print(tag)
        for k, s in rep[tag]["slabs"].items():
            qt = s["Q_T"].get(max(s["Q_T"], key=float))
            print(f"  {k:16s} E_int(40) {s['E_int_max']:+.4f}  E_int(40)-E_int(30) {s['level']:+.4f} meV/A^2;"
                  f"  exfoliation curve {s['exf_curve']:.3f} separate {s['exf_separate']:.3f};"
                  f"  Q_T {qt if qt is None else f'{qt:+.5f}'}")
        for k, s in rep[tag]["molecules"].items():
            qt = s["Q_T"].get(max(s["Q_T"], key=float))
            p1 = s.get("prop1")
            print(f"  {k:16s} E_int(far) {s['E_int_far']:+.4f} kcal/mol  Q_T {qt if qt is None else f'{qt:+.5f}'}"
                  + (f"  Prop. 1: measured {p1['measured_kcal']:+.4f} predicted {p1['predicted_kcal']:+.4f}" if p1 else ""))
    json.dump(rep, open(os.path.join(rd, "read.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "read", "structures"))
    ap.add_argument("--backend", choices=("mace", "aimnet", "macefield", "maceles", "spookynet"))
    ap.add_argument("--models", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only_slabs", action="store_true")
    ap.add_argument("--only_mols", action="store_true")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a)
    elif a.cmd == "read":
        read(a)
    else:
        for name in SLABS:
            sym, pos, cell, nT, area = slab(name, 1, 0.0)
            print(name, "".join(sym), "T atoms", nT, f"area {area:.3f}", pos[:, 2].round(3).tolist())
        for name in MOLS:
            sym, pos, nT = stack(name, 0.0)
            d = np.linalg.norm(pos[:, None] - pos[None], axis=-1) + 9 * np.eye(len(pos))
            print(name, len(sym), "atoms, T", nT, f"shortest distance {d.min():.3f}")


if __name__ == "__main__":
    main()
