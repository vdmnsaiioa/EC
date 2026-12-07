"""The label-free preprint: does the spin misallocation change something that matters?  Registered before any run in
preprint/spectator_prereg.md (7 Dec 2026); the criteria and predictions are there, not here.

    # 1. the reaction paths: MACE-POLAR-1 M in the doublet (mace-polar env)
    ~/anaconda3/envs/mace-polar/bin/python baselines/mace/preprint_spectator.py path
    # 2. the tests, one backend per env
    ~/anaconda3/envs/mace-polar/bin/python baselines/mace/preprint_spectator.py run --backend mace
    ~/anaconda3/envs/aimnet/bin/python -s baselines/mace/preprint_spectator.py run --backend aimnet
    # 3. the read (NumPy only)
    python baselines/mace/preprint_spectator.py read

A. Spectator radical: the energy profile of R1 (CH4 + OH -> CH3 + H2O) and R2 (CH4 + Cl -> CH3 + HCl) along a fixed
   9-image path, alone (doublet) and with a spectator X (H, F, Cl, OH, CH3: triplet; H2O: doublet) at 25, 1e3 and 1e4 A
   from the carbon along (1, 1, 1)/sqrt(3).  delta_rxn = [E(8+X) - E(0+X)] - [E(8) - E(0)], delta_TS likewise for the
   highest image of the model's own profile without X.  For MACE-POLAR-1, Proposition 1's prediction at 1e3 and 1e4 A:
   each fragment alone given its pair share at every sharing step (preprint_prop1.py's patched forward).
B1. One radical (OH, CH3, H) among N = 1..64 waters on a 100 A grid, doublet: the spin and charge on the radical, the
   spin on the waters, delta_E = E(R + N W) - E(R) - sum E(W_k).
B2. N = 2..16 radicals (H and OH alternating) on the same grid, all spins aligned: each radical's spin, delta_E / N.

Every fragment alone is evaluated at the coordinates it has in the combined structure (AIMNet's geometry is partly
single precision: preprint/aimnet2_tests.py, FLOOR).  This module imports only NumPy at the top, so that it runs in
both envs; the backends import their own packages.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import preprint_radicals as RAD                               # noqa: E402  (NumPy only at import)

OUT = os.path.join(REPO, "results/preprint/spectator")
KCAL_PER_EV = 23.060547830619026
K_B_KCAL = 0.0019872043                                       # kcal/mol/K
N_IMAGES = 9
DIST_A = (25.0, 1000.0, 10000.0)                              # A: spectator's first atom from the carbon
PRED_DIST = (1000.0, 10000.0)                                 # Proposition 1's prediction at these
U = np.ones(3) / np.sqrt(3.0)
SPECTATORS = ("H", "F", "Cl", "OH", "CH3", "H2O")
WATER = (["O", "H", "H"], [[0.0, 0.0, 0.119262], [0.0, 0.763239, -0.477047], [0.0, -0.763239, -0.477047]])  # G2 (ASE)
B1_RADICALS = ("OH", "CH3", "H")
B1_N = (1, 2, 4, 8, 16, 32, 64)
B2_N = (2, 4, 8, 16)
GRID_A = 100.0
MACE_MODELS = "polar-1-s,polar-1-m,polar-1-l"
AIMNET_MODELS = ",".join(f"aimnet2-nse_{i}" for i in range(4))


def mult_of(x):
    return 1 if x == "H2O" else 2


def species(x):
    return WATER if x == "H2O" else RAD.RADICALS[x]


# ------------------------------------------------------------------------------------------------ starting geometries
def _ch4():
    """CH4 with the transferring H1 along +z (C at the origin; atom order C, H1, H2, H3, H4)."""
    r, z, rho = 1.089, -1.089 / 3.0, 1.089 * np.sqrt(8.0) / 3.0
    hs = [[rho * np.cos(t), rho * np.sin(t), z] for t in np.radians([0.0, 120.0, 240.0])]
    return [[0.0, 0.0, 0.0], [0.0, 0.0, r]] + hs


def _ch3_planar_with(h1_z):
    hs = [[1.079 * np.cos(t), 1.079 * np.sin(t), 0.0] for t in np.radians([0.0, 120.0, 240.0])]
    return [[0.0, 0.0, 0.0], [0.0, 0.0, h1_z]] + hs


def starting_geometries():
    """reactant and product complexes, hand-built, same atom order: C, H1 (transferred), H2, H3, H4, then Y (O, Ho or
    Cl).  They are only starting points for MACE-POLAR-1 M's optimisation."""
    w = np.radians(104.5)
    ho = lambda o_z, oh: [oh * np.sin(w), 0.0, o_z - oh * np.cos(w)]   # noqa: E731  (the other H of OH or H2O)
    rc1 = _ch4() + [[0.0, 0.0, 1.089 + 2.4], ho(1.089 + 2.4, 0.97)]
    pc1 = _ch3_planar_with(2.3) + [[0.0, 0.0, 2.3 + 0.957], ho(2.3 + 0.957, 0.957)]
    rc2 = _ch4() + [[0.0, 0.0, 1.089 + 2.8]]
    pc2 = _ch3_planar_with(2.4) + [[0.0, 0.0, 2.4 + 1.275]]
    return {"R1": (["C", "H", "H", "H", "H", "O", "H"], rc1, pc1),
            "R2": (["C", "H", "H", "H", "H", "Cl"], rc2, pc2)}


def path_stage(a):
    """optimise the two complexes and run a climbing-image NEB, MACE-POLAR-1 M, doublet; save the 9 images."""
    import preprint_common as P
    from ase.mep import NEB
    from ase.optimize import BFGS, FIRE
    calc = P.load("polar-1-m", a.device)
    os.makedirs(OUT, exist_ok=True)
    meta, arrays = {"model": "polar-1-m", "multiplicity": 2, "environment": P.environment()}, {}
    for name, (sym, rc, pc) in starting_geometries().items():
        t0 = time.time()
        ends = []
        for pos in (rc, pc):
            at = P.atoms_of(sym, pos, 0, 2)
            at.calc = calc
            opt = BFGS(at, logfile=None)
            ok = bool(opt.run(fmax=0.01, steps=500))
            ends.append((at, ok, opt.get_number_of_steps()))
        images = [ends[0][0]] + [ends[0][0].copy() for _ in range(N_IMAGES - 2)] + [ends[1][0]]
        for im in images:
            im.info["charge"], im.info["spin"] = 0, 2
            im.calc = calc
        neb = NEB(images, climb=True, allow_shared_calculator=True)
        neb.interpolate(method="idpp")
        opt = FIRE(neb, logfile=None)
        conv = bool(opt.run(fmax=0.05, steps=600))
        pos = np.array([im.get_positions() for im in images])
        e = [float(im.get_potential_energy()) * KCAL_PER_EV for im in images]
        y = len(sym) - (2 if name == "R1" else 1)                    # index of O or Cl
        d_ch = [float(np.linalg.norm(p[1] - p[0])) for p in pos]
        d_hy = [float(np.linalg.norm(p[1] - p[y])) for p in pos]
        sane = d_ch[0] < d_hy[0] and d_hy[-1] < d_ch[-1]
        arrays[f"{name}_positions"] = pos
        meta[name] = {"symbols": sym, "endpoints_converged": [ends[0][1], ends[1][1]],
                      "endpoint_steps": [ends[0][2], ends[1][2]], "neb_converged": conv,
                      "neb_steps": opt.get_number_of_steps(), "neb_fmax": float(np.sqrt((neb.get_forces() ** 2).sum(axis=1).max())),
                      "energy_M_kcal_rel": [x - e[0] for x in e], "d_C_H1": d_ch, "d_H1_Y": d_hy,
                      "H1_moves_from_C_to_Y": bool(sane), "seconds": time.time() - t0}
        print(f"{name}: endpoints converged {[ends[0][1], ends[1][1]]}, NEB converged {conv} in "
              f"{opt.get_number_of_steps()} steps; C-H1 {d_ch[0]:.2f} -> {d_ch[-1]:.2f} A, H1-Y {d_hy[0]:.2f} -> "
              f"{d_hy[-1]:.2f} A; H1 moves from C to Y: {sane}  [{time.time() - t0:.0f} s]", flush=True)
    np.savez(os.path.join(OUT, "paths.npz"), **arrays)
    with open(os.path.join(OUT, "paths.json"), "w") as fh:
        json.dump(meta, fh, indent=1, default=float)
    print(f"written {OUT}/paths.npz, paths.json", flush=True)


def load_paths():
    meta = json.load(open(os.path.join(OUT, "paths.json")))
    z = np.load(os.path.join(OUT, "paths.npz"))
    return {r: (meta[r]["symbols"], z[f"{r}_positions"]) for r in ("R1", "R2")}, meta


# ------------------------------------------------------------------------------------------------------------ grids
def grid_points():
    """lattice points of spacing GRID_A nearest the origin, origin excluded, ties in lexicographic order."""
    r = range(-3, 4)
    pts = [(i, j, k) for i in r for j in r for k in r if (i, j, k) != (0, 0, 0)]
    pts.sort(key=lambda p: (p[0] ** 2 + p[1] ** 2 + p[2] ** 2, p))
    return GRID_A * np.array(pts, float)


def random_rotations(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        q = q @ np.diag(np.sign(np.diag(r)))
        if np.linalg.det(q) < 0:
            q[:, 0] = -q[:, 0]
        out.append(q)
    return out


def waters():
    s, p = WATER
    p = np.array(p) - np.mean(p, axis=0)
    return [(s, p @ R.T + c) for R, c in zip(random_rotations(max(B1_N)), grid_points()[:max(B1_N)])]


# --------------------------------------------------------------------------------------------------------- backends
class Backend:
    """energy (kcal/mol), per-atom charges and spins of one open structure of total charge 0"""

    def __init__(self, kind, model, device):
        self.kind, self.model = kind, model
        if kind == "mace":
            import preprint_common as P
            import preprint_prop1 as PP
            self.P, self.PP = P, PP
            self.calc = P.load(model, device)
            self.calc.models[0].forward = PP.patched_forward(self.calc.models[0])
            self.id = {"checkpoint_sha256": P.sha256(P.checkpoint_path(model)), "environment": P.environment()}
        else:
            sys.path.insert(0, os.path.join(REPO, "preprint"))
            import aimnet2_tests as A2
            self.A2 = A2
            self.calc = A2.load(model)
            import aimnet
            self.id = {"aimnet": getattr(aimnet, "__version__", "?")}

    def __call__(self, symbols, pos, mult):
        pos = np.asarray(pos, float)
        if self.kind == "mace":
            e, _, q, s = self.P.raw_energy(self.calc, list(symbols), pos, 0, mult)
            return e * KCAL_PER_EV, np.asarray(q), (np.asarray(s) if s is not None else None)
        e, q, s = self.A2.call(self.calc, self.A2.Z(list(symbols)), pos, True, 0.0, float(mult))
        return e, np.asarray(q), (np.asarray(s) if s is not None else None)

    def prop1(self, sA, A, mA, sB, B, mB, m_pair):
        """Proposition 1 for two fragments (MACE-POLAR-1): measured residual and the sum of each fragment's energy
        change when it alone is given its pair share at every sharing step (preprint_prop1.frame, with a multiplicity
        per fragment)."""
        PP, P, calc = self.PP, self.P, self.calc
        nA = len(sA)
        eAB, _, rAB = PP.call(calc, list(sA) + list(sB), np.concatenate([A, B]), 0, m_pair)
        pred, e_alone, mism = 0.0, 0.0, 0.0
        for sym, X, m, sl in ((sA, A, mA, slice(0, nA)), (sB, B, mB, slice(nA, None))):
            e0, _, _ = PP.call(calc, list(sym), X, 0, m)
            tgt = [d[sl, :, 0].sum(axis=0) for d in rAB]
            e1, _, r1 = PP.call(calc, list(sym), X, 0, m, override=tgt)
            mism = max(mism, max(float(np.abs(a[:, :, 0] - b[sl, :, 0]).max()) for a, b in zip(r1, rAB)))
            pred += e1 - e0
            e_alone += e0
        return {"measured": (eAB - e_alone) * KCAL_PER_EV, "predicted": pred * KCAL_PER_EV, "share_mismatch": mism}

    def patch_check(self, symbols, pos, mult):
        m = self.calc.models[0]
        f = m.__dict__.pop("forward")
        try:
            e0 = self.P.raw_energy(self.calc, list(symbols), np.asarray(pos, float), 0, mult)[0]
        finally:
            m.forward = f
        e1 = self.P.raw_energy(self.calc, list(symbols), np.asarray(pos, float), 0, mult)[0]
        return abs(e1 - e0)                                         # eV


def frag_sum(x, sl):
    return float(np.sum(x[sl])) if x is not None else None


# ------------------------------------------------------------------------------------------------------------ tests
def test_A(be, paths):
    out = {}
    for name, (sym, P_) in paths.items():
        n = len(sym)
        E0 = [be(sym, P_[k], 2)[0] for k in range(N_IMAGES)]
        rel = [e - E0[0] for e in E0]
        kts = int(np.argmax(rel))
        res = {"profile_alone": rel, "k_ts": kts, "barrier": rel[kts], "reaction_energy": rel[-1], "spectators": {}}
        for x in SPECTATORS:
            sx, px = species(x)
            m_tot = 3 if mult_of(x) == 2 else 2
            byd = {}
            for d in DIST_A:
                pos_x = np.array(px, float) - np.array(px[0], float) + d * U
                EX, sx_spin, sx_q = [], {}, {}
                for k in range(N_IMAGES):
                    e, q, s = be(list(sym) + list(sx), np.concatenate([P_[k], pos_x]), m_tot)
                    EX.append(e)
                    if k in (0, kts, N_IMAGES - 1):
                        sx_q[k], sx_spin[k] = frag_sum(q, slice(n, None)), frag_sum(s, slice(n, None))
                shift = [(EX[k] - EX[0]) - rel[k] for k in range(N_IMAGES)]
                r = {"shift_profile": shift, "delta_rxn": shift[-1], "delta_ts": shift[kts],
                     "spectator_charge": sx_q, "spectator_spin": sx_spin}
                if be.kind == "mace" and d in PRED_DIST:
                    pr = {k: be.prop1(sym, P_[k], 2, sx, pos_x, mult_of(x), m_tot) for k in (0, kts, N_IMAGES - 1)}
                    r["prop1"] = {
                        "delta_rxn_measured": pr[N_IMAGES - 1]["measured"] - pr[0]["measured"],
                        "delta_rxn_predicted": pr[N_IMAGES - 1]["predicted"] - pr[0]["predicted"],
                        "delta_ts_measured": pr[kts]["measured"] - pr[0]["measured"],
                        "delta_ts_predicted": pr[kts]["predicted"] - pr[0]["predicted"],
                        "worst_share_mismatch": max(v["share_mismatch"] for v in pr.values()), "frames": pr}
                byd[str(d)] = r
            res["spectators"][x] = byd
            print(f"  A {name} + {x:3s}: " + "  ".join(
                f"{d:>7g} A: d_rxn {byd[str(d)]['delta_rxn']:+.4f} d_TS {byd[str(d)]['delta_ts']:+.4f}" for d in DIST_A),
                flush=True)
        out[name] = res
    return out


def test_B1(be):
    W = waters()
    EW = [be(s, p, 1)[0] for s, p in W]
    out = {}
    for x in B1_RADICALS:
        sr, pr = RAD.RADICALS[x]
        pr = np.array(pr, float)
        nr = len(sr)
        ER = be(sr, pr, 2)[0]
        rows = {}
        for N in B1_N:
            sym = list(sr) + [a for s, _ in W[:N] for a in s]
            pos = np.concatenate([pr] + [p for _, p in W[:N]])
            e, q, s = be(sym, pos, 2)
            rows[str(N)] = {"delta_E": e - ER - float(np.sum(EW[:N])), "spin_radical": frag_sum(s, slice(0, nr)),
                            "charge_radical": frag_sum(q, slice(0, nr)), "spin_waters": frag_sum(s, slice(nr, None))}
        out[x] = rows
        print(f"  B1 {x:3s}: " + "  ".join(f"N={N}: s_R {r['spin_radical']:+.3f} dE {r['delta_E']:+.3f}"
                                          for N, r in rows.items()), flush=True)
    return out


def test_B2(be):
    pts = np.concatenate([np.zeros((1, 3)), grid_points()])
    out = {}
    for N in B2_N:
        frags = []
        for i in range(N):
            s, p = RAD.RADICALS["H" if i % 2 == 0 else "OH"]
            frags.append((list(s), np.array(p, float) + pts[i]))
        e_alone = sum(be(s, p, 2)[0] for s, p in frags)
        e, q, sp = be([a for s, _ in frags for a in s], np.concatenate([p for _, p in frags]), N + 1)
        spins, qs, i0 = [], [], 0
        for s, _ in frags:
            spins.append(frag_sum(sp, slice(i0, i0 + len(s))))
            qs.append(frag_sum(q, slice(i0, i0 + len(s))))
            i0 += len(s)
        out[str(N)] = {"delta_E_per_radical": (e - e_alone) / N, "spins": spins, "charges": qs}
        print(f"  B2 N={N}: dE/N {(e - e_alone) / N:+.4f}, spins {min(spins):+.3f} to {max(spins):+.3f}", flush=True)
    return out


def run_stage(a):
    paths, meta = load_paths()
    models = a.models or (MACE_MODELS if a.backend == "mace" else AIMNET_MODELS)
    os.makedirs(OUT, exist_ok=True)
    for model in models.split(","):
        t0 = time.time()
        be = Backend(a.backend, model, a.device)
        rep = {"model": model, "backend": a.backend, **be.id, "paths": {r: meta[r]["neb_converged"] for r in paths}}
        if a.backend == "mace":
            sym, P_ = paths["R1"]
            rep["patch_check_eV"] = be.patch_check(list(sym) + ["H"], np.concatenate([P_[0], [1000.0 * U]]), 3)
            if rep["patch_check_eV"] > 1e-10:
                sys.exit(f"{model}: the patched forward misses the model by {rep['patch_check_eV']:.2e} eV")
        print(f"\n{model} ({a.backend})", flush=True)
        rep["A"] = test_A(be, paths)
        rep["B1"] = test_B1(be)
        rep["B2"] = test_B2(be)
        rep["seconds"] = time.time() - t0
        with open(os.path.join(OUT, f"{model}.json"), "w") as fh:
            json.dump(rep, fh, indent=1, default=float)
        print(f"written {OUT}/{model}.json  [{rep['seconds']:.0f} s]", flush=True)


# ------------------------------------------------------------------------------------------------------------- read
SEP, MATTERS, SPIN_SEP, SPIN_MATTERS = 0.05, 1.0, 0.01, 0.1


def read_stage(a):
    files = sorted(glob.glob(os.path.join(OUT, "*.json")))
    reps = [json.load(open(f)) for f in files if not f.endswith(("paths.json", "summary.json"))]
    meta = json.load(open(os.path.join(OUT, "paths.json")))
    print("Paths (MACE-POLAR-1 M):", {r: {k: meta[r][k] for k in ("neb_converged", "H1_moves_from_C_to_Y")}
                                      for r in ("R1", "R2")})
    summary = {}
    for rep in reps:
        m = rep["model"]
        s = summary[m] = {}
        print(f"\n=== {m}")
        a1, a2, plateau, p_meas, p_pred = True, None, True, [], []
        for rx, r in rep["A"].items():
            print(f"  {rx}: barrier {r['barrier']:+.2f} (image {r['k_ts']}), reaction energy {r['reaction_energy']:+.2f} "
                  f"kcal/mol alone")
            for x, byd in r["spectators"].items():
                cells = []
                for d in DIST_A:
                    v = byd[str(d)]
                    f300, f1500 = (np.exp(abs(v["delta_ts"]) / (K_B_KCAL * t)) for t in (300.0, 1500.0))
                    cells.append(f"{d:>6g}: {v['delta_rxn']:+8.3f} {v['delta_ts']:+8.3f} "
                                 f"(rate x{f300:.1e} at 300 K, x{f1500:.1e} at 1500 K)")
                    if x != "H2O" and d in PRED_DIST and abs(v["delta_rxn"]) <= SEP:
                        a1 = False
                big = max(abs(byd[str(d)]["delta_rxn"]) for d in PRED_DIST)
                if abs(byd["1000.0"]["delta_rxn"] - byd["10000.0"]["delta_rxn"]) > SEP:
                    plateau = False
                if rx == "R1" and x == "H":
                    a2 = bool(min(abs(byd[str(d)]["delta_rxn"]) for d in PRED_DIST) >= MATTERS)
                p = byd["10000.0"].get("prop1")
                ptxt = ""
                if p:
                    for q in ("rxn", "ts"):
                        p_meas.append(p[f"delta_{q}_measured"])
                        p_pred.append(p[f"delta_{q}_predicted"])
                    ptxt = (f"  Prop. 1 at 1e4: rxn {p['delta_rxn_predicted']:+.3f} vs {p['delta_rxn_measured']:+.3f}, "
                            f"TS {p['delta_ts_predicted']:+.3f} vs {p['delta_ts_measured']:+.3f}")
                tag = "matters" if big >= MATTERS else ("FAILS" if big > SEP else "separates")
                print(f"    + {x:3s} [d_rxn d_TS]  " + " | ".join(cells) + f"   {tag}{ptxt}")
        s["A1_every_radical_spectator_shifts"] = a1
        s["A2_R1_H_at_least_1"] = a2
        if p_meas:
            pm, pp = np.array(p_meas), np.array(p_pred)
            d_rms, m_rms = float(np.sqrt(np.mean((pp - pm) ** 2))), float(np.sqrt(np.mean(pm ** 2)))
            s["A3_prop1_reproduces"] = bool(d_rms <= max(0.01 * m_rms, 0.01))
            s["A3_rms_difference_vs_rms"] = [d_rms, m_rms]
            print(f"  Proposition 1 at 1e4 A: rms difference {d_rms:.2e} against rms {m_rms:.3g} kcal/mol")
        s["plateau_1e3_1e4"] = plateau
        print(f"  B1 (one radical among N waters): spin on the radical, delta_E (kcal/mol)")
        b1_fail = False
        for x, rows in rep["B1"].items():
            print(f"    {x:3s} " + "  ".join(f"N={N}: {r['spin_radical'] if r['spin_radical'] is None else round(r['spin_radical'], 3)} "
                                          f"{r['delta_E']:+.3f}" for N, r in rows.items()))
            for r in rows.values():
                spin_off = r["spin_radical"] is not None and abs(r["spin_radical"] - 1.0) > SPIN_SEP
                if spin_off or abs(r["delta_E"]) > SEP:
                    b1_fail = True
        s["B1_failure_supported"] = b1_fail
        print("  B2 (N radicals, all spins aligned): delta_E per radical, spin range")
        for N, r in rep["B2"].items():
            print(f"    N={N:>2}: {r['delta_E_per_radical']:+.4f}  spins {min(r['spins']):+.3f} to {max(r['spins']):+.3f}")
        s["B2_nonzero_every_N"] = all(abs(r["delta_E_per_radical"]) > SEP for r in rep["B2"].values())
        print("  predictions: " + ", ".join(f"{k} {v}" for k, v in s.items()))
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"\nwritten {OUT}/summary.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("path")
    p.add_argument("--device", default="cpu")
    r = sub.add_parser("run")
    r.add_argument("--backend", choices=("mace", "aimnet"), required=True)
    r.add_argument("--models", default="")
    r.add_argument("--device", default="cpu")
    sub.add_parser("read")
    a = ap.parse_args()
    {"path": path_stage, "run": run_stage, "read": read_stage}[a.stage](a)


if __name__ == "__main__":
    main()
