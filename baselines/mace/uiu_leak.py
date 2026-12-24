"""How much of a MACE-LES model's far-field error is leaked charge: B2a's test pairs read again with the leak taken off
(notes/phaseb-uiu-registration.md section 9; 24 Dec 2026).

    python baselines/mace/uiu_leak.py <model file> [<model file> ...] [--out results/phaseb_read/uiu_leak.json]

Env mace-polar, CPU, minutes. No training and no new label. Each test pair's E_AB - E_A - E_B at 12, 20 and 30 A is
computed four ways, by changing the latent charges the trained model hands LES and nothing else:
  - trained: as they are (must reproduce the reading's T1);
  - clusters: each cluster's net charge taken off, the same shift on every atom of the cluster;
  - molecules: each water's net charge taken off instead, which also removes the charge moved between molecules inside a
    cluster, and so changes the clusters' dipoles;
  - clusters_1000: "clusters" at 1000 A, which must vanish.
The short-range energy does not depend on the charges, and it cancels: at these gaps no atom of one cluster is within
reach of the other's (short_range: the largest interaction of everything but LES, kcal/mol). So the difference between
"trained" and "clusters" is the leaked charge's whole effect on T1, induced dipoles included.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(REPO, "scripts"), HERE]            # both hold a phaseb_read.py: this wants scripts/'s
import phaseb_read as PR                                        # noqa: E402  (NumPy at import)

MODES = ("trained", "clusters", "molecules")


class Shifted:
    """within it, model.les gets its latent charges less their group's mean; group (n,) long, None: as they are."""

    def __init__(self, model):
        self.les, self.group, self.net = model.les, None, None

    def __enter__(self):
        from les_patch import zero_net_charge
        forward = type(self.les).forward

        def shifted(*args, **kw):
            q = kw["latent_charges"]
            self.net = float(q.detach().sum())
            if self.group is not None:
                kw["latent_charges"] = zero_net_charge(q, self.group)
            return forward(self.les, *args, **kw)
        self.les.forward = shifted
        return self

    def __exit__(self, *exc):
        del self.les.forward


def interactions(model, calc, items, t0_gap=None):
    """{mode: (P, G) E_AB - E_A - E_B, kcal/mol}, the net charges (P, 2) e, the short range's largest (kcal/mol).
    t0_gap: the frames of T0a's instead of the pairs' places."""
    import torch
    from mace.tools import torch_tools
    from separability import atoms_of
    P = PR.pair_table(items)

    def energies(sh, pos, group):
        batch = calc._atoms_to_batch(atoms_of(pos))
        sh.group = None if group is None else torch.as_tensor(group)
        with torch_tools.default_dtype("float64"):
            out = model(batch.to_dict(), compute_force=False)
        e, les = float(out["energy"].detach().sum()), float(out["les_energy"].detach().sum())
        return e * PR.KCAL_PER_EV, (e - les) * PR.KCAL_PER_EV, sh.net

    if t0_gap:
        frames = [[(A, B)] for A, B in PR.t0_frames(items)]
    else:
        frames = [[(items[a]["positions"], items[ab]["positions"][len(items[a]["positions"]):]) for ab in row]
                  for a, row in zip(P["A"], P["AB"])]
    out = {m: np.zeros((len(frames), len(frames[0]))) for m in MODES}
    net, short = np.zeros((len(frames), 2)), 0.0
    with Shifted(model) as sh:
        for p, row in enumerate(frames):
            for g, (A, B) in enumerate(row):
                na, nb = len(A), len(B)
                for m in MODES:
                    gA = {"trained": None, "clusters": np.zeros(na, int), "molecules": np.arange(na) // 3}[m]
                    gB = {"trained": None, "clusters": np.zeros(nb, int), "molecules": np.arange(nb) // 3}[m]
                    gAB = None if gA is None else np.concatenate([gA, gB + gA.max() + 1])
                    ea, eb = energies(sh, A, gA), energies(sh, B, gB)
                    eab = energies(sh, np.concatenate([A, B]), gAB)
                    out[m][p, g] = eab[0] - ea[0] - eb[0]
                    short = max(short, abs(eab[1] - ea[1] - eb[1]))
                    if m == "trained":
                        net[p] = ea[2], eb[2]
    return out, net, short


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+")
    ap.add_argument("--out", default=os.path.join(PR.OUT, "uiu_leak.json"))
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    from mace.calculators import MACECalculator
    items, T = PR.test_items(), PR.load_truth()
    t, gaps = PR.truth_pairs(T, items)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for f in a.models:
        t0 = time.time()
        tag = os.path.basename(f)[:-len(".model")]
        calc = MACECalculator(model_paths=f, device=a.device, default_dtype="float64", compute_stress=False)
        model = calc.models[0]
        if type(model).__name__ != "MACELES":
            raise SystemExit(f"{f}: a {type(model).__name__}, not a MACE-LES model")
        m, net, short = interactions(model, calc, items)
        far, _, _ = interactions(model, calc, items, t0_gap=True)
        r = {"net_charge_e": net.tolist(), "net_charge_rms_e": float(np.sqrt(np.mean(net ** 2))),
             "short_range_kcal": short, "clusters_1000_rms_kcal": float(np.sqrt(np.mean(far["clusters"] ** 2)))}
        for k in MODES:
            r[k] = PR.read_t1(m[k], t, gaps)
            r[k]["verdict"], r[k]["interactions"] = PR.judge_t1(r[k]), m[k].tolist()
        old = os.path.join(PR.OUT, "mace", f"{tag}.npz")
        if os.path.exists(old):                                      # the reading's own file: the same numbers
            q = PR.mace_quantities(np.load(old, allow_pickle=False), "mace", T)
            r["against_reading_kcal"] = float(np.abs(PR.model_pairs(q, items) - m["trained"]).max())
        res[tag] = r
        print(f"{tag}: a cluster carries {r['net_charge_rms_e']:.4f} e (rms); short range {short:.1e} kcal/mol; "
              f"against the reading's file {r.get('against_reading_kcal', float('nan')):.1e}; clusters neutral at 1000 A "
              f"{r['clusters_1000_rms_kcal']:.1e}  [{time.time() - t0:.0f} s]", flush=True)
        for k in MODES:
            print(f"    {k:10s} T1 " + " / ".join(f"{x:.3f}" for x in r[k]["rel"]) + "; slope "
                  + " / ".join(f"{x:.3f}" for x in r[k]["slope"]) + f"; exponent {r[k]['exponent_model']:.2f} (DFT "
                  f"{r[k]['exponent_truth']:.2f}): {r[k]['verdict']}", flush=True)
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
    print(f"written {a.out}")


if __name__ == "__main__":
    main()
