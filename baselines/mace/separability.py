"""Separability: two neutral clusters' interaction as they move apart, for any MACE model (E4 job 17Q, v0.0.49).

    python baselines/mace/separability.py <model or polar-1-s|polar-1-m|polar-1-l> [--extra_gaps 50,100,200,1000] \
        [--head <name>] [--out_dir results/e4_job17q]

Runs in the mace-polar env. A correct model's interaction E(AB) - E(A) - E(B) of two neutral clusters vanishes as they
separate, whatever the reference: no labels are needed.  The structures are job 17's pairs (data/e4/job17_mbpol.npz: 8
and 16 molecules, 12 pairs of each), at job 17's gaps (7-30 A, the smallest atom-atom distance) and, further along the
same direction, at --extra_gaps.  Every frame is open and neutral (charge 0, spin 1: mace-torch's defaults, set
explicitly for the MACE-POLAR-1 foundation models).  A name polar-1-s/m/l is a MACE-POLAR-1 checkpoint, downloaded once
by mace-torch (mace.calculators.foundations_models).

For each frame: the energy (eV) and, from the same call of the model,
  PolarMACE: its charges (the density's l = 0 part), its local energy ("interaction_energy"), its electrostatic energy
    and its electron energy -- so that the interaction splits into the local part, which vanishes beyond the receptive
    field, and the long-range part;
  MACE-LES: its latent charges;
  MACE: nothing more.
Prints, by gap: the interaction's rms and mean over the pairs (kcal/mol), MB-pol's rms where job 17 has it (to 30 A),
the parts, and the rms net charge on A in AB.  Writes <out_dir>/<model tag>.npz.
"""
import argparse
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import e4_job17 as J17                                       # noqa: E402  (NumPy only: placement)

KCAL_PER_EV = 23.060547830619026
KCAL_PER_HARTREE = 627.5094740631
FOUNDATION = ("polar-1-s", "polar-1-m", "polar-1-l")


def frames(pairs_path, extra_gaps, sizes=None):
    """{size: (A (P, 3n, 3), B (P, G, 3n, 3), gaps (G,), MB-pol's interaction (P, G0) kcal/mol)}: B moved along its pair's
    direction u until the smallest atom-atom distance is each gap (e4_job17.placement), job 17's gaps then extra_gaps."""
    T = J17.load_truth(pairs_path)
    gaps = np.concatenate([np.asarray(T["gaps"], float), np.asarray(extra_gaps, float)])
    out = {}
    for n in T["sizes"]:
        if sizes and n not in sizes:
            continue
        c = T["clusters"][n]
        A, B, R, U = c["A"], c["B"], c["R"], c["u"]
        Bs = np.zeros((len(A), len(gaps)) + A.shape[1:])
        for p in range(len(A)):
            B0 = B[p, 0] - R[p, 0] * U[p]                     # B at its own centre, before it was moved
            for g, d in enumerate(gaps):
                Bs[p, g] = B0 + J17.placement(A[p], B0, U[p], d) * U[p]
        ref = (c["E_AB"] - c["E_A"][:, None] - c["E_B"][:, None]) * KCAL_PER_HARTREE
        out[n] = (A, Bs, gaps, ref)
    return out


def model_call(calc, atoms):
    """(energy eV, {part: eV}, charges (n,) or None) from one call of the model on the calculator's batch."""
    import torch
    from mace.tools import torch_tools
    batch = calc._atoms_to_batch(atoms)
    with torch_tools.default_dtype("float64"):
        out = calc.models[0](batch.to_dict(), compute_force=False, compute_stress=False)
    e = float(out["energy"].detach().cpu().sum())
    parts = {k: float(out[k].detach().cpu().sum()) for k in ("interaction_energy", "electrostatic_energy",
                                                            "electron_energy")
             if out.get(k) is not None and isinstance(out[k], torch.Tensor)}
    q = out.get("charges") if type(calc.models[0]).__name__ == "PolarMACE" else out.get("latent_charges")
    if q is not None:
        q = q.detach().cpu().numpy()
        q = q.reshape(q.shape[0], -1).sum(axis=1)
    return e, parts, q


def atoms_of(pos):
    from ase import Atoms
    a = Atoms("OHH" * (len(pos) // 3), positions=pos, pbc=False)
    a.info["charge"], a.info["spin"] = 0, 1
    return a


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
    kind = type(calc.models[0]).__name__
    heads = getattr(calc, "available_heads", None)
    print(f"{tag}: {path} ({kind}, heads {heads}, head {getattr(calc, 'head', None)}) on {device}", flush=True)
    F = frames(a.pairs, [float(x) for x in a.extra_gaps.split(",") if x], [int(x) for x in a.sizes.split(",")])
    t0 = time.time()
    save = {"kind": np.array(kind), "model": np.array(path)}
    rows = {}
    for n, (A, Bs, gaps, ref) in F.items():
        P, G = Bs.shape[:2]
        E = np.zeros((P, G)); net = np.full((P, G), np.nan)
        parts = {}
        for p in range(P):
            eA, pA, _ = model_call(calc, atoms_of(A[p]))
            eB, pB, _ = model_call(calc, atoms_of(Bs[p, 0]))
            for g in range(G):
                eAB, pAB, q = model_call(calc, atoms_of(np.concatenate([A[p], Bs[p, g]])))
                E[p, g] = (eAB - eA - eB) * KCAL_PER_EV
                for k in pAB:
                    parts.setdefault(k, np.zeros((P, G)))[p, g] = (pAB[k] - pA[k] - pB[k]) * KCAL_PER_EV
                if q is not None:
                    net[p, g] = float(q[:len(A[p])].sum())
        save.update({f"n{n}_gaps": gaps, f"n{n}_interaction": E, f"n{n}_net_A": net, f"n{n}_mbpol": ref,
                     **{f"n{n}_{k}": v for k, v in parts.items()}})
        rows[n] = (gaps, E, net, parts, ref)
        print(f"  {n}-molecule pairs done  [{time.time() - t0:.0f} s]", flush=True)
    rms = lambda v: float(np.sqrt(np.mean(np.asarray(v) ** 2)))
    for n, (gaps, E, net, parts, ref) in rows.items():
        names = {"interaction_energy": "local part", "electrostatic_energy": "electrostatic part",
                 "electron_energy": "electron part"}
        print(f"  {n} + {n} molecules: gap (A), interaction rms / mean (kcal/mol), MB-pol's rms"
              + "".join(f", {names.get(k, k)} rms" for k in parts) + ", net charge on A rms (e)")
        for g, d in enumerate(gaps):
            line = f"    {d:7.1f}  {rms(E[:, g]):.5f} / {np.mean(E[:, g]):+.5f}  " + (
                f"{rms(ref[:, g]):.5f}" if g < ref.shape[1] else "   -   ")
            line += "".join(f"  {rms(v[:, g]):.5f}" for v in parts.values())
            line += f"  {rms(net[:, g]):.4f}" if np.all(np.isfinite(net[:, g])) else "   -"
            print(line, flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    dest = os.path.join(a.out_dir, f"{tag}.npz")
    np.savez(dest, **save)
    print(f"written {dest}  [{time.time() - t0:.0f} s]", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--pairs", default=J17.TRUTH)
    ap.add_argument("--extra_gaps", default="50,100,200,1000", help="A, beyond job 17's 7-30")
    ap.add_argument("--sizes", default="8,16")
    ap.add_argument("--head", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out_dir", default="results/e4_job17q")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
