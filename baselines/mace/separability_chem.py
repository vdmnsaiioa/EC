"""Separability across chemistry: neutral fragments of different molecules, and ion pairs, as they move apart, for any
MACE model (E4 job 17R, v0.0.49).

    python baselines/mace/separability_chem.py <model or polar-1-s|polar-1-m|polar-1-l> [--head <name>] \
        [--out_dir results/e4_job17r] [--only <system,...>]

Runs in the mace-polar env, on the structures of scripts/e4_job17r.py (its docstring lists them): pairs of identical
molecules (the controls), pairs of different ones, job 17's water clusters with one molecule, and NaCl and LiF pulled
apart.  A separable model's interaction E(AB) - E(A) - E(B) vanishes as the fragments separate, whatever the reference.

  pairs, clusters  charge 0, multiplicity 1 for A, B and AB.  By gap: the interaction, PolarMACE's parts (local,
                   electrostatic, electron) and the net charge on A, for each orientation.
  ions             each atom alone a neutral doublet (multiplicity 2); the pair neutral, a singlet (1) or a triplet (3).
                   By R: the interaction against the two atoms alone, the parts, the charge and spin on the metal.

  rotations        first, each molecule alone in 8 random orientations: an invariant model gives one energy.
                   (PolarMACE's open-boundary electrostatics with atomic dipoles, graph_longrange's real-space path,
                   builds each dipole from charges displaced along the fixed x, y and z axes, 0.02 A for the energy and
                   0.1 A for the field features: not exactly invariant.)

A system with an element the model does not know is skipped (with a message).  Writes <out_dir>/<model tag>.npz, keys
"<system>|<quantity>".
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, HERE)
import e4_job17r as R17                                      # noqa: E402  (NumPy only: the structures)
from separability import FOUNDATION, KCAL_PER_EV             # noqa: E402

PARTS = ("interaction_energy", "electrostatic_energy", "electron_energy")


def model_call(calc, symbols, pos, charge=0, spin=1):
    """(energy eV, {part: eV}, charges (n,) or None, spins (n,) or None) from one call of the model."""
    import torch
    from ase import Atoms
    from mace.tools import torch_tools
    atoms = Atoms(symbols, positions=np.asarray(pos, float), pbc=False)
    atoms.info["charge"], atoms.info["spin"] = charge, spin
    batch = calc._atoms_to_batch(atoms)
    with torch_tools.default_dtype("float64"):
        out = calc.models[0](batch.to_dict(), compute_force=False, compute_stress=False)
    e = float(out["energy"].detach().cpu().sum())
    parts = {k: float(out[k].detach().cpu().sum()) for k in PARTS
             if out.get(k) is not None and isinstance(out[k], torch.Tensor)}
    polar = type(calc.models[0]).__name__ == "PolarMACE"

    def per_atom(key):
        v = out.get(key)
        if v is None or not isinstance(v, torch.Tensor):
            return None
        v = v.detach().cpu().numpy()
        return v.reshape(v.shape[0], -1).sum(axis=1)
    return e, parts, per_atom("charges" if polar else "latent_charges"), per_atom("spins") if polar else None


def run_pair(calc, s):
    """a pair or cluster system: {quantity: array (O, G)} in kcal/mol and e."""
    O, G = s["B"].shape[:2]
    nA = len(s["symbols_A"])
    E = np.zeros((O, G))
    net = np.full((O, G), np.nan)
    parts = {}
    for k in range(O):
        eA, pA, _, _ = model_call(calc, s["symbols_A"], s["A"][k])
        eB, pB, _, _ = model_call(calc, s["symbols_B"], s["B"][k, 0])
        for g in range(G):
            eAB, pAB, q, _ = model_call(calc, s["symbols_A"] + s["symbols_B"],
                                        np.concatenate([s["A"][k], s["B"][k, g]]))
            E[k, g] = (eAB - eA - eB) * KCAL_PER_EV
            for p in pAB:
                parts.setdefault(p, np.zeros((O, G)))[k, g] = (pAB[p] - pA[p] - pB[p]) * KCAL_PER_EV
            if q is not None:
                net[k, g] = float(q[:nA].sum())
    return {"interaction": E, "net_A": net, **parts}


def run_ion(calc, s):
    """an ion pair: {quantity_m<multiplicity>: array (G,)} against the two neutral doublet atoms alone."""
    sM, sX = s["symbols"]
    eM, pM, _, _ = model_call(calc, [sM], np.zeros((1, 3)), 0, 2)
    eX, pX, _, _ = model_call(calc, [sX], np.zeros((1, 3)), 0, 2)
    G = len(s["R"])
    out = {}
    for mult in (1, 3):
        E, q, sp = np.zeros(G), np.full(G, np.nan), np.full(G, np.nan)
        parts = {}
        for g in range(G):
            e, p, qq, ss = model_call(calc, [sM, sX], s["positions"][g], 0, mult)
            E[g] = (e - eM - eX) * KCAL_PER_EV
            for k in p:
                parts.setdefault(k, np.zeros(G))[g] = (p[k] - pM[k] - pX[k]) * KCAL_PER_EV
            if qq is not None:
                q[g] = qq[0]
            if ss is not None:
                sp[g] = ss[0]
        out.update({f"interaction_m{mult}": E, f"q_metal_m{mult}": q, f"spin_metal_m{mult}": sp,
                    **{f"{k}_m{mult}": v for k, v in parts.items()}})
    return out


def describe(calc):
    m = calc.models[0]
    specs = getattr(m, "embedding_specs", None)
    return (f"{type(m).__name__}, r_max {float(getattr(m, 'r_max', np.nan)):.2f} A, elements "
            f"{len(calc.z_table.zs) if getattr(calc, 'z_table', None) is not None else '?'}, joint embedding "
            f"{sorted(specs) if specs else None}, recursion steps {getattr(m, 'num_recursion_steps', None)}, atomic "
            f"multipoles l <= {getattr(m, 'atomic_multipoles_max_l', None)}, field features l <= "
            f"{getattr(m, 'field_feature_max_l', None)}, electrostatics {getattr(m, 'pbc_handling', None)}")


def run_rotations(calc, mol, n):
    """one molecule alone in n random orientations: {quantity: (n,)} in kcal/mol (an invariant model: all equal)."""
    sym, P = R17.rotated(mol, n)
    E = np.zeros(n)
    parts = {}
    for k in range(n):
        e, p, _, _ = model_call(calc, sym, P[k])
        E[k] = e * KCAL_PER_EV
        for j in p:
            parts.setdefault(j, np.zeros(n))[k] = p[j] * KCAL_PER_EV
    return {"energy": E, **parts}


def run(a):
    import torch
    from mace.calculators import MACECalculator
    if a.model in FOUNDATION:
        from mace.calculators.foundations_models import download_mace_polar_checkpoint
        path, tag = download_mace_polar_checkpoint(a.model), a.model
    else:
        path = a.model
        tag = os.path.basename(path)[:-len(".model")] if path.endswith(".model") else os.path.basename(path)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    kw = {"head": a.head} if a.head else {}
    calc = MACECalculator(model_paths=path, device=device, default_dtype="float64", compute_stress=False, **kw)
    known = {int(z) for z in getattr(calc, "z_table", None).zs} if getattr(calc, "z_table", None) is not None else None
    print(f"{tag}: {path} on {device}\n  {describe(calc)}", flush=True)
    S = R17.systems(a.pairs)
    only = set(a.only.split(",")) if a.only else None
    t0 = time.time()
    m0 = calc.models[0]
    lval = lambda x: np.array(-1 if x is None else int(x))
    save = {"model": np.array(path), "describe": np.array(describe(calc)),
            "multipoles_l": lval(getattr(m0, "atomic_multipoles_max_l", None)),
            "field_l": lval(getattr(m0, "field_feature_max_l", None))}
    rms = lambda v: float(np.sqrt(np.nanmean(np.asarray(v) ** 2)))
    from ase.data import atomic_numbers
    if not only or "rotations" in only:
        print(f"  rotation invariance: each molecule alone in {a.rotations} orientations, the spread (max - min) of "
              "its energy and parts (kcal/mol)", flush=True)
        for mol in R17.G2:
            if known is not None and not {atomic_numbers[x] for x in R17.geometry(mol)[0]} <= known:
                continue
            r = run_rotations(calc, mol, a.rotations)
            save.update({f"rot|{mol}|{k}": v for k, v in r.items()})
            print(f"    {mol:9s} energy {np.ptp(r['energy']):.2e}" + "".join(
                f"  {R17.PART_NAMES.get(k, k)} {np.ptp(v):.2e}" for k, v in r.items() if k != "energy"), flush=True)
    for name, s in S.items():
        if only and name not in only:
            continue
        sym = s["symbols"] if s["kind"] == "ion" else s["symbols_A"] + s["symbols_B"]
        if known is not None and not {atomic_numbers[x] for x in sym} <= known:
            print(f"  {name}: an element the model does not know, skipped", flush=True)
            continue
        if s["kind"] == "ion":
            r = run_ion(calc, s)
            save.update({f"{name}|kind": np.array("ion"), f"{name}|R": s["R"],
                         **{f"{name}|{k}": v for k, v in r.items()}})
            print(f"  {name}: R (A), interaction (kcal/mol), charge, spin on {s['symbols'][0]}; singlet | triplet"
                  f"   [{time.time() - t0:.0f} s]", flush=True)
            for g, R in enumerate(s["R"]):
                print(f"    {R:8.3f}  " + "  |  ".join(
                    f"{r[f'interaction_m{m}'][g]:+11.4f}  {r[f'q_metal_m{m}'][g]:+.4f}  {r[f'spin_metal_m{m}'][g]:+.4f}"
                    for m in (1, 3)), flush=True)
            continue
        r = run_pair(calc, s)
        save.update({f"{name}|kind": np.array(s["kind"]), f"{name}|gaps": s["gaps"],
                     **{f"{name}|{k}": v for k, v in r.items()}})
        parts = [k for k in PARTS if k in r]
        print(f"  {name} ({s['kind']}, {len(s['symbols_A'])}+{len(s['symbols_B'])} atoms): gap (A), interaction rms / "
              "mean (kcal/mol)" + "".join(f", {R17.PART_NAMES[k]} rms" for k in parts)
              + f", net charge on A mean / std (e)   [{time.time() - t0:.0f} s]", flush=True)
        for g, d in enumerate(s["gaps"]):
            q = r["net_A"][:, g]
            print(f"    {d:7.1f}  {rms(r['interaction'][:, g]):.6f} / {np.mean(r['interaction'][:, g]):+.6f}"
                  + "".join(f"  {rms(r[k][:, g]):.6f}" for k in parts)
                  + (f"  {np.mean(q):+.5f} / {np.std(q):.1e}" if np.all(np.isfinite(q)) else "   -"), flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    dest = os.path.join(a.out_dir, f"{tag}.npz")
    np.savez(dest, **save)
    print(f"written {dest}  [{time.time() - t0:.0f} s]", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--pairs", default=R17.J17.TRUTH, help="job 17's clusters (skipped if not there)")
    ap.add_argument("--only", default=None, help="comma-separated system names (and/or 'rotations')")
    ap.add_argument("--rotations", type=int, default=8, help="orientations of each molecule alone")
    ap.add_argument("--head", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out_dir", default=R17.OUT_DIR)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
