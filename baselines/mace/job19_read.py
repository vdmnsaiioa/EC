"""A MACE-family model on E4 job 19's test structures (v0.0.50; notes/e4-job19-preregistration.md).

    python baselines/mace/job19_read.py <model file, or polar-1-s|polar-1-m|polar-1-l> [--out_dir <dir>]

Runs in the mace-polar env, on a GPU if there is one.  Model-only: no label is read here (scripts/e4_job19.py read
compares).  For each model:
  - job 17's cluster pairs (data/e4/job17_wb97mv.npz's positions, job 17's): E(A), E(B) and E(AB) at every gap (eV);
  - job 18's test clusters of 6, 16 and 32 molecules: each cluster's energy and the sum of its molecules' energies
    alone, so that its interaction is taken against the model's own molecules, orientation by orientation (eV);
  - the response set (data/e4/job19_response.npz: the monomer and the test clusters with a polarisability): the dipole
    (e A) and the polarisability (A^3) as baselines/mace/response.py takes them: PolarMACE's from its dipole (and from
    its energy, beside), MACE-LES's latent charges' dipole and no response, MACE's neither.
Every frame is open and neutral (charge 0, spin 1).  Writes <out_dir>/<tag>.npz, the tag the model's file name without
.model (or the foundation's name).  ~10-30 min a model on 24 CPU cores, minutes on a GPU.

--t0 (K19.0, label-free) instead: job 17's pairs with B moved to 1000 A along its direction (job 17Q's construction),
their interaction (n<n>_inter, kcal/mol), and the monomer in 8 orientations (rot_E, kcal/mol); <t0_dir>/<tag>.npz.
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from separability import FOUNDATION, KCAL_PER_EV, atoms_of, model_call     # noqa: E402
from response import frame_response                           # noqa: E402
import e4_job17 as J17                                         # noqa: E402  (NumPy only)
import e4_job17p as J17P                                       # noqa: E402  (NumPy only)
import e4_job19 as J19                                         # noqa: E402  (NumPy only at import)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--pairs", default=J19.PAIRS19, help="job 17's pairs (positions; job17_mbpol.npz has the same)")
    ap.add_argument("--clusters", default=J19.CLUSTERS)
    ap.add_argument("--resp", default=J19.RESP19)
    ap.add_argument("--out_dir", default=os.path.dirname(J19.MACE_READ))
    ap.add_argument("--device", default=None)
    ap.add_argument("--max_pairs", type=int, default=None, help="only the first pairs of each size (a smoke test)")
    ap.add_argument("--t0", action="store_true", help="K19.0 only (separability at 1000 A, rotation)")
    ap.add_argument("--t0_dir", default=os.path.dirname(J19.MACE_T0))
    ap.add_argument("--truth", default=J19.TEST_TRUTH, help="the monomer's positions (--t0)")
    a = ap.parse_args()
    import torch
    from mace.calculators import MACECalculator
    if a.model in FOUNDATION:
        from mace.calculators.foundations_models import download_mace_polar_checkpoint
        path, tag = download_mace_polar_checkpoint(a.model), a.model
    else:
        path = a.model
        tag = os.path.basename(path)[:-len(".model")] if path.endswith(".model") else os.path.basename(path)
    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    calc = MACECalculator(model_paths=path, device=device, default_dtype="float64", compute_stress=False)
    model = calc.models[0]
    kind = type(model).__name__
    print(f"{tag}: {path} ({kind}) on {device}", flush=True)
    E = lambda pos: model_call(calc, atoms_of(np.asarray(pos)))[0]
    t0 = time.time()
    out = {"tag": np.array(tag), "model": np.array(os.path.abspath(path)), "kind": np.array(kind)}
    if a.t0:
        for n, (A, B) in J19.t0_frames(a.pairs).items():
            P = len(A) if a.max_pairs is None else min(a.max_pairs, len(A))
            out[f"n{n}_inter"] = np.array([(E(np.concatenate([A[p], B[p]])) - E(A[p]) - E(B[p])) * KCAL_PER_EV
                                           for p in range(P)])
        mono = np.load(a.truth)["monomer_positions"]
        out["rot_E"] = np.array([E(m) * KCAL_PER_EV for m in J19.rotated_monomers(mono)])
        allv = np.concatenate([v for k, v in out.items() if k.endswith("_inter")])
        os.makedirs(a.t0_dir, exist_ok=True)
        dest = os.path.join(a.t0_dir, f"{tag}.npz")
        np.savez(dest, seconds=np.array(time.time() - t0), **out)
        print(f"  at {J19.T0_GAP:g} A the pairs' interaction rms {np.sqrt(np.mean(allv ** 2)):.2e} kcal/mol; the lone "
              f"molecule over 8 orientations spreads {np.ptp(out['rot_E']):.2e}  [{time.time() - t0:.0f} s; {dest}]",
              flush=True)
        return
    T = J17.load_truth(a.pairs)
    for n, c in T["clusters"].items():
        A, B = c["A"], c["B"]
        P = len(A) if a.max_pairs is None else min(a.max_pairs, len(A))
        G = B.shape[1]
        EA = np.array([E(A[p]) for p in range(P)])
        EB = np.array([E(B[p, 0]) for p in range(P)])
        EAB = np.array([[E(np.concatenate([A[p], B[p, g]])) for g in range(G)] for p in range(P)])
        out.update({f"n{n}_E_A": EA, f"n{n}_E_B": EB, f"n{n}_E_AB": EAB})
        print(f"  {n} + {n}: {P} pairs at {G} gaps  [{time.time() - t0:.0f} s]", flush=True)
    d = np.load(a.clusters, allow_pickle=False)
    Tc = J19.unragged(np.asarray(d["test_positions"]), np.asarray(d["test_offsets"]))
    size = np.asarray(d["test_size"], int)
    idx = np.flatnonzero(np.isin(size, J19.TEST19_SIZES))
    tE = np.array([E(Tc[k]) for k in idx])
    tA = np.array([sum(E(Tc[k][3 * i:3 * i + 3]) for i in range(len(Tc[k]) // 3)) for k in idx])
    out.update(test_index=idx, test_E=tE, test_E_alone=tA)
    print(f"  {len(idx)} test clusters  [{time.time() - t0:.0f} s]", flush=True)
    if os.path.exists(a.resp):
        R = J17P.load_response(a.resp)
        mu, al, ale = [], [], []
        for pos in R["positions"]:
            _, m_, a_, ae_, _ = frame_response(model, calc, atoms_of(np.asarray(pos)), kind)
            mu.append(m_); al.append(a_); ale.append(ae_)
        out.update(resp_dipole=np.array(mu), resp_alpha=np.array(al), resp_alpha_energy=np.array(ale))
        print(f"  {len(R['positions'])} response structures  [{time.time() - t0:.0f} s]", flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    dest = os.path.join(a.out_dir, f"{tag}.npz")
    np.savez(dest, seconds=np.array(time.time() - t0), **out)
    print(f"written {dest}  [{time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
