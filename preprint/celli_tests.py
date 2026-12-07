"""The label-free tests on CELLI (exploratory; predictions in preprint/celli_predictions.md, written before the run).

CELLI (Fuchs, Sanocki, Zavadlav, npj Comput. Mater. 11, 287 (2025); github.com/tummfm/celli at 75b8652) is charge
equilibration on learned electronegativities, hardnesses and radii, with one Lagrange multiplier for the total charge
of the whole structure, so by Proposition 1 (Eq. 3 of the paper) different fragments far apart should keep charge and a
residual interaction. Models: examples/spice/models/SPICE_Allegro_Qeq (CELLI) and SPICE_Allegro_Local (the same
Allegro without the charge layer), loaded as the authors' scripts load them (examples/spice/train_utils.define_model,
best_params.pkl; the model is built with the same call to allegroQeq.allegro_neighborlist_pp that define_model makes,
since the repository's copy of chemtrain lacks learn/schedules.py, which train_utils imports for training only),
non-periodic space as in their training (space.free), float64. Units of the model: nm, kJ/mol.
coulomb_cutoff = "max" as in their config: the onset is 1.1 times the extent of the evaluated set, so every pair is
in the Coulomb sum, unswitched.

    ~/envs/celli/bin/python preprint/celli_tests.py [--smoke]
"""
import argparse
import json
import os
import pickle
import sys
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp                                      # noqa: E402
import numpy as np                                           # noqa: E402
import tomli                                                 # noqa: E402

EC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(EC, "scripts"))
sys.path.insert(0, os.path.join(EC, "baselines/mace"))
import e4_job17 as J17                                       # noqa: E402  (NumPy only)
import e4_job17r as R17                                      # noqa: E402  (NumPy only)
import separability as SEP                                   # noqa: E402  (frames: NumPy only)
import preprint_radicals as RAD                              # noqa: E402  (limit)

CELLI = os.path.expanduser("~/src/celli")
MODELS = {"CELLI": "SPICE_Allegro_Qeq", "local": "SPICE_Allegro_Local"}
KJ_PER_KCAL = 4.184
GAPS = (30.0, 100.0, 1000.0, 10000.0)
ROT_MOLS = ("H2O", "NH3", "HF", "CH4", "CH3OH", "CH3CN", "CH3COCH3", "C6H6")
RADIUS_PM = {"H": 32, "Li": 133, "C": 75, "N": 71, "O": 63, "F": 64, "Na": 155, "Cl": 99}   # their symbol_to_radius
Z = {"H": 1, "Li": 3, "C": 6, "N": 7, "O": 8, "F": 9, "Na": 11, "Cl": 17}
EXTENT_NM = 1.1 * 1000.0 + 5.0                               # every structure here fits; onset = 1.1 x extent

import jax_md_mod                                            # noqa: E402,F401  (patches jax_md first, as their scripts do)
from jax_md import partition, space                          # noqa: E402
from chemutils.models import allegroQeq                      # noqa: E402


def define_model(config, max_edges, displacement_fn):
    """examples/spice/train_utils.define_model for AllegroQeq with dataset=None, as their spice_simulate.py calls it
    (per_particle=False, positive_species=True, exclude_correction=False, fractional_coordinates=False, box=None)."""
    m = config["model"]
    assert m.get("type") == "AllegroQeq"
    _, gnn_energy_fn = allegroQeq.allegro_neighborlist_pp(
        displacement_fn, m["r_cutoff"], m["coulomb_cutoff"], 100, max_edges=max_edges, output_irreps="3x0e",
        per_particle=False, avg_num_neighbors=1.0, mode="energy_and_charge", positive_species=True,
        exclude_correction=False, exclude_electrostatics=m["exclude_electrostatics"],
        coulomb_onset=m.get("coulomb_onset"), fractional_coordinates=False, box=None, **m["model_kwargs"])

    def energy_fn_template(energy_params):
        def energy_fn(pos, neighbor, **kw):
            return gnn_energy_fn(energy_params, pos, neighbor, **kw)        # (pot, charges)
        return energy_fn
    return energy_fn_template


class Model:
    def __init__(self, name):
        d = os.path.join(CELLI, "examples/spice/models", MODELS[name])
        with open(os.path.join(d, "config.toml"), "rb") as f:
            self.config = {"model": tomli.load(f)["model"]}
        m = self.config["model"]
        m["coulomb_onset"] = 1.1 * EXTENT_NM
        m["coulomb_cutoff"] = 1.1 * m["coulomb_onset"]
        with open(os.path.join(d, "best_params.pkl"), "rb") as f:
            self.params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float64), pickle.load(f))
        self.displacement, _ = space.free()
        self._fns = {}

    def _fn(self, max_edges):
        if max_edges not in self._fns:
            self._fns[max_edges] = jax.jit(define_model(self.config, max_edges, self.displacement)(self.params))
        return self._fns[max_edges]

    def __call__(self, symbols, pos_A, Q=0.0, exact_edges=False):
        """(E kcal/mol, atomic charges e) for one open structure.

        The neighbour list holds every ordered pair (jax_md's Sparse format), as theirs does with coulomb_cutoff
        "max"; the model keeps the max_edges shortest of them for its graph and gives edges beyond r_cutoff zero
        weight (its envelope), as in their training, where max_edges is the largest count in the set. Here
        max_edges is the structure's own count of pairs within r_cutoff, rounded up to a multiple of 64 so that few
        executables are compiled (exact_edges=True: not rounded; the smoke test checks that the two agree).
        Built in NumPy: graphs.allocate_neighborlist compiles a new function at every call."""
        P = np.asarray(pos_A, float) / 10.0                                    # nm
        n = len(symbols)
        D = np.linalg.norm(P[:, None] - P[None], axis=-1)
        off = ~np.eye(n, dtype=bool)
        n_in = int(np.sum((D <= self.config["model"]["r_cutoff"]) & off))
        max_edges = n_in if exact_edges else 64 * int(np.ceil(max(n_in, 1) / 64))
        i, j = np.nonzero(off)
        R = jnp.asarray(P)
        nbrs = partition.NeighborList(
            idx=jnp.asarray(np.stack([i, j]), dtype=jnp.int32), reference_position=R,
            error=partition.PartitionError(jnp.zeros((), jnp.uint8)), cell_list_capacity=None,
            max_occupancy=int(i.size), format=partition.Sparse, cell_size=None, cell_list_fn=None, update_fn=None)
        species = jnp.asarray([Z[x] for x in symbols], dtype=jnp.int32)
        mask = jnp.ones(n, dtype=bool)
        radius = jnp.asarray([RADIUS_PM[x] / 1000.0 for x in symbols])          # pm -> nm, as in their scripts
        e, q = self._fn(max_edges)(R, nbrs, species=species, mask=mask, total_charge=jnp.asarray(float(Q)),
                                   radius=radius)
        return float(e) / KJ_PER_KCAL, np.asarray(q)


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def interaction(m, sA, A, sB, B):
    eA, _ = m(sA, A)
    eB, _ = m(sB, B)
    e, q = m(list(sA) + list(sB), np.concatenate([A, B]))
    return {"E": e - eA - eB, "q_A": float(q[:len(sA)].sum())}


def molecules(m, pairs, gaps=GAPS, frames=None):
    out = {}
    for a, b in pairs:
        _, s = R17.pair_system(a, b, gaps=gaps)
        rows = []
        for k in range(len(s["A"]) if frames is None else frames):
            r = {str(d): interaction(m, s["symbols_A"], s["A"][k], s["symbols_B"], s["B"][k, g])
                 for g, d in enumerate(gaps)}
            r["limit_kcal"], r["inverse_R_kcal_A"] = RAD.limit([r[str(d)]["E"] for d in gaps], R=tuple(gaps))
            rows.append(r)
        out[f"{a}-{b}"] = {"kind": "control" if a == b else "hetero", "frames": rows}
    return out


def clusters(m, sizes=(8, 16), gaps=GAPS, pairs=None):
    F = SEP.frames(J17.TRUTH, list(gaps), list(sizes))
    out = {}
    for n, (A, Bs, g_all, _) in F.items():
        rows = []
        for p in range(len(A) if pairs is None else pairs):
            sym = list("OHH" * (len(A[p]) // 3))
            r = {str(d): interaction(m, sym, A[p], sym, Bs[p, int(np.argmin(np.abs(g_all - d)))]) for d in gaps}
            r["limit_kcal"], r["inverse_R_kcal_A"] = RAD.limit([r[str(d)]["E"] for d in gaps], R=tuple(gaps))
            rows.append(r)
        out[str(n)] = rows
    return out


def rotation(m, mols=ROT_MOLS):
    out = {}
    for name in mols:
        sym, Pos = R17.rotated(name, 8)
        out[name] = float(np.ptp([m(sym, p)[0] for p in Pos]))
    return out


def summary(r):
    mol, cl = r["molecules"], r["clusters"]
    het = [f for v in mol.values() if v["kind"] == "hetero" for f in v["frames"]]
    return {"hetero_rms_1000": rms([f["1000.0"]["E"] for f in het]),
            "hetero_rms_1000_by_pair": {k: rms([f["1000.0"]["E"] for f in v["frames"]])
                                        for k, v in mol.items() if v["kind"] == "hetero"},
            "hetero_rms_limit": rms([f["limit_kcal"] for f in het]),
            "hetero_max_abs_q_A_1000": max(abs(f["1000.0"]["q_A"]) for f in het),
            "hetero_max_abs_q_A_10000": max(abs(f["10000.0"]["q_A"]) for f in het),
            "controls_rms_1000": {k: rms([f["1000.0"]["E"] for f in v["frames"]])
                                  for k, v in mol.items() if v["kind"] == "control"},
            "clusters_rms_1000": rms([x["1000.0"]["E"] for n in cl for x in cl[n]]),
            "clusters_rms_1000_by_size": {n: rms([x["1000.0"]["E"] for x in cl[n]]) for n in cl},
            "clusters_max_abs_q_A_1000": max(abs(x["1000.0"]["q_A"]) for n in cl for x in cl[n]),
            "rotation_H2O": r["rotation"]["H2O"], "rotation_max": max(r["rotation"].values())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(EC, "results/preprint/celli.json"))
    ap.add_argument("--smoke", action="store_true", help="unregistered systems only (CH4-NH3, CH4): checks the code")
    a = ap.parse_args()
    t0 = time.time()
    if a.smoke:
        res = {}
        for name in MODELS:
            m = Model(name)
            res[name] = {"molecules": molecules(m, [("CH4", "NH3")], frames=1), "rotation": rotation(m, ("CH4",))}
            F = SEP.frames(J17.TRUTH, [1000.0], [8])[8]
            sym = list("OHH" * (len(F[0][0]) // 3))
            pos = np.concatenate([F[0][0], F[1][0, 0]])
            e1, q1 = m(sym + sym, pos, exact_edges=True)
            e2, q2 = m(sym + sym, pos)
            res[name]["edges_rounding_check"] = {"dE_kcal": e2 - e1, "dq_max": float(np.abs(q2 - q1).max())}
        print(json.dumps(res, indent=1), f"[{time.time() - t0:.1f} s]")
        return
    rep = {"environment": {"jax": jax.__version__, "celli_commit": "75b8652"}, "gaps": list(GAPS), "runs": {}}
    for name in MODELS:
        jax.clear_caches()
        m = Model(name)
        r = {"molecules": molecules(m, list(R17.HETERO) + list(R17.CONTROLS))}
        print(name, f"pairs [{time.time() - t0:.0f} s]", flush=True)
        r["clusters"] = clusters(m)
        r["rotation"] = rotation(m)
        r["summary"] = summary(r)
        rep["runs"][name] = r
        print(name, json.dumps(r["summary"]), f"[{time.time() - t0:.0f} s]", flush=True)
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(rep, open(a.out, "w"), indent=1)
    rep["seconds"] = time.time() - t0
    json.dump(rep, open(a.out, "w"), indent=1)
    print("written", a.out)


if __name__ == "__main__":
    main()
