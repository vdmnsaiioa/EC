#!/usr/bin/env python
"""phaseb_read.py -- Phase B, B2a: every arm's predictions on the flexible test sets, the assembled truth, and the
registered readings (notes/phaseb-registration.md section 5). Written 19 Dec 2026, after the registration (9b80984)
and before any test label was assembled (the registration's order: this code first, then assemble --test).

    python scripts/phaseb_read.py predict --arm ours --seed 0 [--parts t0,clusters,response,cells,field]
        env ec, GPU (CPU works): one of our arms -- ours (results/flex_train/ours_seed<S>.params.pkl, the flexible
        recipe) or rigid (A3's ours_born seed 0 as it stands, its fixed charges) -- each part into
        results/phaseb_read/ours/<arm>_seed<S>/<part>.npz; a part already written is skipped
    python baselines/mace/phaseb_read.py <model file>        env mace-polar: a MACE arm, results/phaseb_read/mace/
    python scripts/phaseb_read.py truth                      env ec, login node: the assembled test labels (after
        flex_data.py assemble --test, d3 --test, cell-parse --test, and the LCALCEPS runs) into
        results/phaseb_read/truth.npz
    python scripts/phaseb_read.py eps-train                  login node: VASP's mean eps_inf over the LCALCEPS training
        cells into results/phaseb_read/eps_train.json, the input MACE-LES's Born-charge route takes (24 Dec)
    python scripts/phaseb_read.py read                       login node: results/phaseb_read/readings.json and
        report.txt, every arm and seed found, against section 5's bands and section 6's predictions

The predictions are model-only: positions from data/e4/flex/test_clusters.npz and test_cells.npz (flex_data.py
cut-test), never a label. Units in our arms' files: energies hartree (the interaction, the structure less its molecules
alone), forces hartree/bohr, polarisabilities A^3, eps_inf dimensionless, the field's forces hartree/bohr at FIELD_V_A.
The MACE files are in eV and eV/A, totals relative to the monomer at the fit's minimum; the reading takes each
structure's sum of E1 off (truth.npz carries it), so every arm is compared on the same interaction labels (totals
compare the same: sum E1 cancels).

The field (registration section 2): VASP's Born charges in the order it prints them, the field's index first, so a
field E along axis j puts dF_a = E Z*_a[j, :] on atom a (T5's dry run: slope 1.014, correlation 0.99985). The models'
field forces are (F(+E) - F(-E)) / 2 at 0.03 V/A along each axis, the field on the permanent sources too
(Rung.field_on_permanent: our flexible charges feel it, so their flux is in the forces).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

import flex_data as FD                                  # noqa: E402  (NumPy at import)

OUT = "results/phaseb_read"
DATA = FD.DATA
LABELS_TEST = "results/flex_data/labels_test_a1.npz"
D3_TEST = "results/flex_data/d3_test.npz"
CELLS_TEST = "results/flex_data/test_cells"
EPS_TEST = "results/flex_data/eps_test"
EPS_TRAIN = "results/flex_data/eps_train"               # FLEX_TRAIN=1 run_flex_eps.sh, flex_data.eps_train_cells()
D3_VARIANT = "zero"
PARTS = ("t0", "clusters", "response", "cells", "field")
FIELD_V_A = 0.03
T0_GAP = 1000.0                                         # A between the closest atoms (A2a's T0a)
N_ROT = 8

BOHR = 0.529177210903                                   # A
HARTREE_KCAL = 627.5094740631
EV_PER_HARTREE = 27.211386245988
EV_A_PER_HARTREE_BOHR = EV_PER_HARTREE / BOHR
KCAL_PER_EV = HARTREE_KCAL / EV_PER_HARTREE
V_A_PER_AU = 51.42206747632595
MASS = np.array([15.999, 1.008, 1.008])
EPS0_E_V_A = 1 / (4 * np.pi * 14.3996454784255)         # vacuum permittivity, e/(V A)

# the registered bands and qualitative lines (section 5)
BANDS = {"T0a": 1e-3, "T0b": 1e-6, "T1": 0.10, "T2": 0.05, "T3a": 0.05, "T5a": 0.10, "T5b": 0.10}
QUAL_REL = 0.25                                         # T2, T3a
QUAL_RATIO = (0.5, 2.0)                                 # T1, T5a, T5b
QUAL_EXPONENT = 1.0                                     # T1's decay exponent
TESTS = ("T0", "T1", "T2", "T3a", "T5a", "T5b")

# our arms and the MACE family, with their seeds (section 3); an addendum's arm is added here before the first reading
OUR_ARMS = {"ours": (0, 1, 2), "rigid": (0,), "ours_alpha": (0, 1, 2),       # ours_alpha: addendum 2 (19 Dec)
            "ours_v2": (0, 1, 2), "ours_v3": (0, 1, 2),                        # validation (addendum 3)
            # exploratory, seed 0 (20 Dec): v2 without the flux; v3's read-out on v2's E_0; v3 at energy weight 10
            "ours_v2_noflux": (0,), "ours_v3_pre": (0,), "ours_v3_ew10": (0,)}
ARM_CONFIGS = {"ours": "configs/flex_train.yaml",        # our trained arms' configs (flex_train.py)
               "ours_alpha": "configs/flex_train_alpha.yaml", "ours_v2": "configs/flex_train_v2.yaml",
               "ours_v3": "configs/flex_train_v3.yaml", "ours_v2_noflux": "configs/flex_train_v2_noflux.yaml",
               "ours_v3_pre": "configs/flex_train_v3_pre.yaml", "ours_v3_ew10": "configs/flex_train_v3_ew10.yaml"}
VALIDATION_ARMS = ("ours_v2", "ours_v3", "ours_v2_noflux", "ours_v3_pre", "ours_v3_ew10")   # no registered
#                                                                 prediction: read after the first reading (addendum 3)
MACE_ARMS = {"mace": (0, 1, 2), "maceles": (0, 1, 2), "polarmace": (0, 1, 2),
             # after the first reading (24 Dec, notes/phaseb-uiu-registration.md): MACELES-uiu at the published backbone
             # and at the family's; and the trained MACE-LES models again, read through their Born charges
             "maceles_uiu_r45": (0,), "maceles_uiu_r6": (0,), "maceles_z": (0, 1, 2),
             "maceles_uiun_r6": (0, 1, 2)}                 # section 9: r6 with neutral molecules (seeds 1, 2 if close)
NO_FIELD = ("mace", "maceles")                          # no field input, no response: qualitative by construction
UIU_ARMS = ("maceles_uiu_r45", "maceles_uiu_r6", "maceles_uiun_r6")
BORN_ROUTE = UIU_ARMS + ("maceles_z",)                  # the field's forces from the model's Born charges (les_born)
POST_ARMS = BORN_ROUTE                                  # predictions written after the labels were read for other arms
EPS_INPUT = "eps_inf is an input of the arm's Born-charge route"
NOT_READ = {("polarmace", "T3a"): "no route for a periodic cell's polarisation (as in A3)",
            **{(x, "T3a"): EPS_INPUT for x in BORN_ROUTE}}

# section 6's predictions (verdicts only; the probabilities and ranges are in the note)
PREDICTED = {
    "ours": {"T0": "pass", "T1": "pass", "T2": "pass", "T3a": "pass", "T5a": "pass", "T5b": "fail"},
    "rigid": {"T0": "pass", "T1": "pass", "T2": "pass", "T3a": "pass", "T5a": "pass", "T5b": "fail"},
    "ours_alpha": {"T0": "pass", "T1": "pass", "T2": "pass", "T3a": "pass", "T5a": "pass", "T5b": "fail"},
    "mace": {"T0": "pass", "T1": "qual.", "T2": "qual.", "T3a": "qual.", "T5a": "qual.", "T5b": "qual."},
    "maceles": {"T0": "pass", "T1": "qual.", "T2": "qual.", "T3a": "qual.", "T5a": "qual.", "T5b": "qual."},
    "polarmace": {"T0": "fail", "T1": "qual.", "T2": "fail", "T3a": "not read", "T5a": "fail", "T5b": "fail"},
    # notes/phaseb-uiu-registration.md section 5
    **{x: {"T0": "pass", "T1": "fail", "T2": "qual.", "T3a": "not read", "T5a": "fail", "T5b": "fail"}
       for x in ("maceles_uiu_r45", "maceles_uiu_r6", "maceles_z")},
    "maceles_uiun_r6": {"T0": "pass", "T1": "pass", "T2": "qual.", "T3a": "not read", "T5a": "pass", "T5b": "pass"},
}


# ------------------------------------------------------------------------------------------- the test structures
def test_items(path=None):
    """every structure of test_clusters.npz: [{positions A, n, set, role, pair, gap, alpha}] in the file's order."""
    d = np.load(path or os.path.join(DATA, FD.TEST_CLUSTERS), allow_pickle=False)
    off = np.asarray(d["offsets"])
    return [{"positions": np.asarray(d["positions"][off[i]:off[i + 1]], float), "n": int(d["n"][i]),
             "set": str(d["set"][i]), "role": str(d["role"][i]), "pair": int(d["pair"][i]),
             "gap": float(d["gap"][i]), "alpha": bool(d["alpha"][i])} for i in range(len(off) - 1)]


def test_cells(path=None):
    """{positions (X, 3n, 3) A, cell A, eps (X,) bool}."""
    d = np.load(path or os.path.join(DATA, FD.TEST_CELLS), allow_pickle=False)
    return {"positions": np.asarray(d["positions"], float), "cell": np.asarray(d["cell"], float),
            "eps": np.asarray(d["eps"], bool)}


def pair_table(items):
    """{pairs: [p], gaps: [g], A: (P,) item index, B: (P,), AB: (P, G)} of the test pairs and their singles."""
    pairs = sorted({it["pair"] for it in items if it["set"] == "test_pairs"})
    gaps = sorted({it["gap"] for it in items if it["set"] == "test_pairs"})
    look = {(it["set"], it["role"], it["pair"], it["gap"] if it["set"] == "test_pairs" else None): i
            for i, it in enumerate(items)}
    A = [look[("test_singles", "A", p, None)] for p in pairs]
    B = [look[("test_singles", "B", p, None)] for p in pairs]
    AB = [[look[("test_pairs", "pair", p, g)] for g in gaps] for p in pairs]
    return {"pairs": pairs, "gaps": np.array(gaps), "A": np.array(A), "B": np.array(B), "AB": np.array(AB)}


def t0_frames(items):
    """T0a's structures (model only): each test pair's B moved along the line through its places at the smallest and
    the largest gap to T0_GAP between the closest atoms: [(A, B)] (A)."""
    T = pair_table(items)
    out = []
    for p in range(len(T["pairs"])):
        A = items[T["A"][p]]["positions"]
        nA = len(A)
        B0 = items[T["AB"][p, 0]]["positions"][nA:]
        B1 = items[T["AB"][p, -1]]["positions"][nA:]
        u = B1.mean(0) - B0.mean(0)
        u /= np.linalg.norm(u)
        out.append((A, FD.place_at_gap(A, items[T["B"][p]]["positions"], u, T0_GAP)))
    return out


def rotation_frames(items):
    """T0b's structures: the first molecule of every test single in N_ROT orientations (e4_job19.rotated_monomers),
    (singles x N_ROT, 3, 3) A."""
    import e4_job19 as J19
    mols = [it["positions"][:3] for it in items if it["set"] == "test_singles"]
    return np.array([r for m in mols for r in J19.rotated_monomers(m, N_ROT)])


def whole(P, cell):
    """(n, 3, 3) A: each molecule of a cell's positions (3n, 3) with its H atoms at the image nearest its O."""
    X = np.asarray(P, float).reshape(-1, 3, 3).copy()
    if cell is not None:
        cell = np.asarray(cell, float)
        d = X[:, 1:] - X[:, :1]
        d -= np.round(d @ np.linalg.inv(cell)) @ cell
        X[:, 1:] = X[:, :1] + d
    return X


# ------------------------------------------------------------------------------------------------- our arms
def load_arm(arm, seed, config=None):
    """{params, rung_open, rung_cell, pin, flexible, S, K}: a trained flexible arm (ARM_CONFIGS: ours, the flexible
    recipe, configs/flex_train.yaml) or rigid (the base run, A3's ours_born, with its fixed charges:
    results/e4_a1/pins.json's fit, as A3's)."""
    import pickle
    import jax
    import e4_job17 as J17
    import flex_train as FT
    from sseft import water as W
    from sseft.flexible import pin_flexible_site_model
    J17.no_gpu_autotune()
    cfg = FT.load_config(config or ARM_CONFIGS.get(arm, FT.CONFIG))
    S = FT.surfaces(cfg)
    bcfg, j18, a3, setup, base_params, rec = FT.base_run(cfg)
    K, om = int(bcfg["model"]["K"]), float(bcfg["model"]["omega0"])
    pins = json.load(open(a3["pins"]))
    d3 = pins["d3"]
    if arm == "rigid":
        if int(seed) != int(cfg["base"]["seed"]):
            raise SystemExit(f"the rigid recipe is the base run's seed {cfg['base']['seed']} (section 3)")
        params, flexible = base_params, False
        fit = pins["fit"]
        site_q, gamma = [float(fit["q_O"]), float(fit["q_H"]), float(fit["q_H"]), float(fit["q_M"])], float(fit["gamma"])
    elif arm in ARM_CONFIGS:
        path = os.path.join(cfg["out"], f"ours_seed{seed}.params.pkl")
        if not os.path.exists(path):
            raise SystemExit(f"{path}: not trained")
        with open(path, "rb") as fh:
            params = jax.tree_util.tree_map(jax.numpy.asarray, pickle.load(fh))
        flexible = True
    else:
        raise SystemExit(f"unknown arm {arm} ({', '.join(OUR_ARMS)})")

    def pin(P_list, cell=None):
        sts = []
        for p in P_list:
            st = W.water_structure(np.asarray(p, float), pinned_q=False)
            if cell is not None:
                st.cell, st.pbc = W.ang_to_bohr(np.asarray(cell, float)), True
            sts.append(st)
        if flexible:
            pin_flexible_site_model(sts, S, K, om)
        else:
            W.pin_rigid_site_model(sts, site_q, gamma, K, om)
        W.pin_d3_dispersion(sts, d3, K, om)
        return sts

    import e4_water as E4
    return {"arm": arm, "seed": int(seed), "params": params, "rung_open": setup["rung_open"], "S": S, "K": K,
            "pin": pin, "flexible": flexible, "in_cell": lambda cell_bohr: E4.in_cell(setup["rung_cell"], cell_bohr)}


def _one(st, K):
    from sseft import structure as ST
    return {k: v[0] for k, v in ST.pad_batch([st], n_freq=K).items()}


def model_batch(m, b, rung):
    """the batch element the core model sees: the flexible charges at its positions for a flexible arm."""
    if not m["flexible"]:
        return b
    from sseft import flexible as FX
    return FX.flexible_batch(b, m["S"], params=m["params"], rung=rung)


def ef_fn(m, rung):
    """jit(b -> (interaction energy hartree, forces hartree/bohr)) of an arm on one batch element."""
    import jax
    from sseft import flexible as FX, model as M
    if m["flexible"]:
        return jax.jit(lambda b: FX.flexible_energy_forces(m["params"], rung, b, m["S"]))
    return jax.jit(lambda b: M.energy_forces_single(m["params"], rung, b))


def predict_ef(m, rung, sts):
    """energies and forces (unpadded) of structures, one compilation an atom count."""
    f = ef_fn(m, rung)
    E, F = [], []
    for st in sts:
        e, fr = f(_one(st, m["K"]))
        E.append(float(e)); F.append(np.asarray(fr)[:st.n_atoms])
    return np.array(E), F


def part_t0(m, items):
    """T0a: E_AB - E_A - E_B (hartree) with B at T0_GAP; T0b: the lone molecules' energies (hartree) in N_ROT
    orientations, the model's interaction (zero by construction) plus the surfaces' E1."""
    fr = t0_frames(items)
    ea, _ = predict_ef(m, m["rung_open"], m["pin"]([A for A, _ in fr]))
    eb, _ = predict_ef(m, m["rung_open"], m["pin"]([B for _, B in fr]))
    eab, _ = predict_ef(m, m["rung_open"], m["pin"]([np.concatenate([A, B]) for A, B in fr]))
    R = rotation_frames(items)
    er, _ = predict_ef(m, m["rung_open"], m["pin"](list(R)))
    e1 = np.asarray(m["S"].energy(R / BOHR))
    return {"t0_inter": eab - ea - eb, "rot_E": er + e1, "gap": np.array(T0_GAP)}


def part_clusters(m, items):
    """every test structure (clusters, pairs, singles): energy (hartree) and forces (hartree/bohr, concatenated)."""
    E, F = predict_ef(m, m["rung_open"], m["pin"]([it["positions"] for it in items]))
    return {"E": E, "F": np.concatenate(F), "offsets": np.cumsum([0] + [len(f) for f in F])}


def part_response(m, items):
    """T2: the polarisability (A^3) of every test cluster with alpha, by central differences of its whole induced dipole
    (A3's part_response: e4_job17p's step), clamped nuclei."""
    import jax
    import jax.numpy as jnp
    import e4_job17p as J17P
    from sseft import model as M
    rung = m["rung_open"]
    idx = [i for i, it in enumerate(items) if it["alpha"]]
    h = J17P.DELTA / J17P.BOHR_PER_ANGSTROM ** 2
    dip = jax.jit(lambda b, ext: M.whole_induced_dipole(m["params"], rung, {**b, "E_ext": ext}))
    out = []
    for st in m["pin"]([items[i]["positions"] for i in idx]):
        b = model_batch(m, _one(st, m["K"]), rung)
        z = jnp.zeros(3, b["positions"].dtype)
        R = np.zeros((3, 3))
        for j in range(3):
            e = np.zeros(3)
            e[j] = h
            R[:, j] = (np.asarray(dip(b, z + e)) - np.asarray(dip(b, z - e))) / (2 * h)
        out.append(R / J17P.BOHR_PER_ANGSTROM ** 3)
    return {"index": np.array(idx, int), "alpha": np.array(out).reshape(-1, 3, 3)}


def part_cells(m, cells):
    """T3b: every test cell's energy (hartree) and forces (hartree/bohr); T3a: the LCALCEPS cells' eps_inf
    (sseft.model.dielectric_inf, clamped nuclei, tin-foil)."""
    import jax
    from sseft import model as M
    rung = m["in_cell"](cells["cell"] / BOHR)
    sts = m["pin"](list(cells["positions"]), cells["cell"])
    E, F = predict_ef(m, rung, sts)
    eps = jax.jit(lambda b: M.dielectric_inf(m["params"], rung, b))
    idx = np.flatnonzero(cells["eps"])
    ep = [np.asarray(eps(model_batch(m, _one(sts[k], m["K"]), rung))) for k in idx]
    return {"E": E, "F": np.stack(F), "eps_index": idx, "eps_inf": np.array(ep).reshape(-1, 3, 3)}


def part_field(m, cells, field=FIELD_V_A):
    """T5a, T5b: the LCALCEPS cells' field forces (hartree/bohr), (F(+E) - F(-E)) / 2 at `field` V/A along x, y, z
    (cells, 3, atoms, 3), the field on the permanent sources too."""
    from dataclasses import replace
    rung = replace(m["in_cell"](cells["cell"] / BOHR), field_on_permanent=True)
    f = ef_fn(m, rung)
    idx = np.flatnonzero(cells["eps"])
    out = []
    for st in m["pin"]([cells["positions"][k] for k in idx], cells["cell"]):
        b = _one(st, m["K"])
        dF = []
        for j in range(3):
            e = np.zeros(3)
            e[j] = field / V_A_PER_AU
            Fp = np.asarray(f({**b, "E_ext": e})[1])[:st.n_atoms]
            Fm = np.asarray(f({**b, "E_ext": -e})[1])[:st.n_atoms]
            dF.append((Fp - Fm) / 2)
        out.append(dF)
    return {"eps_index": idx, "field_V_A": np.array(field), "dF": np.array(out)}


def run_predict(a):
    parts = a.parts.split(",") if a.parts else list(PARTS)
    bad = set(parts) - set(PARTS)
    if bad:
        raise SystemExit(f"unknown parts {sorted(bad)} ({', '.join(PARTS)})")
    m = load_arm(a.arm, a.seed, a.config)
    items, cells = test_items(), test_cells()
    d = os.path.join(a.out, "ours", f"{a.arm}_seed{a.seed}")
    predict_parts(m, items, cells, parts, d)


def predict_parts(m, items, cells, parts, d):
    os.makedirs(d, exist_ok=True)
    fns = {"t0": lambda: part_t0(m, items), "clusters": lambda: part_clusters(m, items),
           "response": lambda: part_response(m, items), "cells": lambda: part_cells(m, cells),
           "field": lambda: part_field(m, cells)}
    for p in parts:
        dest = os.path.join(d, f"{p}.npz")
        if os.path.exists(dest):
            print(f"{dest}: written before, skipped")
            continue
        t0 = time.time()
        out = fns[p]()
        np.savez(dest + ".tmp.npz", seconds=np.array(time.time() - t0), arm=np.array(m["arm"]),
                 seed=np.array(m["seed"]), **out)
        os.replace(dest + ".tmp.npz", dest)
        print(f"{dest}  [{time.time() - t0:.0f} s]", flush=True)


# ---------------------------------------------------------------------------------------------------- the truth
def e1_terms(S, mols):
    """(sum E1 hartree, grad sum E1 (3n, 3) hartree/bohr) of whole molecules (n, 3, 3) A."""
    import jax
    import jax.numpy as jnp
    x = jnp.asarray(np.asarray(mols, float) / BOHR)
    e, g = jax.value_and_grad(lambda y: jnp.sum(S.energy(y)))(x)
    return float(e), np.asarray(g).reshape(-1, 3)


def parse_eps_cell(k, eps_dir=EPS_TEST, n_atoms=192):
    """(eps_inf (3, 3), Born charges (n, 3, 3) in our atom order, VASP's rows as printed: the field's index first) of
    LCALCEPS cell k; None, why if it did not finish, did not converge or printed neither."""
    import e4_a0 as A
    import e4_a1 as A1
    import e4_a2 as A2
    p = os.path.join(eps_dir, f"cell_{k}", "OUTCAR")
    if not os.path.exists(p):
        return None, "no OUTCAR"
    order = A.vasp_order(n_atoms)
    r = A1.parse_run(p, order)
    if not r["done"] or not r["ediff_reached"]:
        return None, "unfinished or EDIFF not reached"
    Z = A2.born_charges(p, order)
    if r["eps_inf"] is None or Z is None:
        return None, "no dielectric tensor or Born charges"
    return (np.asarray(r["eps_inf"], float), Z), None


def run_truth(a):
    """truth.npz: the test clusters' interaction labels with D3 (labels_test_a1.npz + d3_test.npz), their alpha
    (A^3); the test cells' (flex_train.cell_labels on test_cells/ and d3_test.npz); the LCALCEPS cells' eps_inf and
    Born charges; and every structure's sum of E1 and its gradient, which the MACE arms' totals are read less."""
    import copy
    import flex_train as FT
    FD.require_registration()
    items, cells = test_items(), test_cells()
    cfg = FT.load_config(a.config or FT.CONFIG)
    S = FT.surfaces(cfg)
    L = np.load(a.labels, allow_pickle=False)
    D = np.load(a.d3, allow_pickle=False)
    off, doff = np.asarray(L["offsets"]), np.asarray(D["cluster_offsets"])
    if len(doff) - 1 != len(items):
        raise SystemExit(f"{a.d3}: {len(doff) - 1} clusters, test_clusters.npz {len(items)}")
    n = len(items)
    E, al = np.full(n, np.nan), np.full((n, 3, 3), np.nan)
    F = [np.full((3 * it["n"], 3), np.nan) for it in items]
    for j, i in enumerate(np.asarray(L["index"], int)):
        p = np.asarray(L["positions_bohr"][off[j]:off[j + 1]]) * BOHR
        if p.shape != items[i]["positions"].shape or np.abs(p - items[i]["positions"]).max() > 1e-6:
            raise SystemExit(f"label {j} (cluster {i}): its positions are not test_clusters.npz's")
        E[i] = float(L["energy_int"][j]) + float(D[f"cluster_{D3_VARIANT}_energy"][i])
        F[i] = np.asarray(L["forces_int"][off[j]:off[j + 1]]) + np.asarray(D[f"cluster_{D3_VARIANT}_forces"][doff[i]:doff[i + 1]])
        al[i] = np.asarray(L["alpha"][j]) * BOHR ** 3
    e1 = [e1_terms(S, whole(it["positions"], None)) for it in items]
    cfg_t = copy.deepcopy(cfg)
    cfg_t["data"].update(cells_dir=a.cells_dir, d3=a.d3)
    X = FT.cell_labels(cfg_t, S)
    for j, k in enumerate(X["index"]):
        if np.abs(X["positions"][j] - cells["positions"][k]).max() > 1e-6:
            raise SystemExit(f"test cell {k}: its parsed positions are not test_cells.npz's")
    Sc = FT.cell_surfaces(cfg, S)                       # VASP's E1 shape where the config gives it (B2a's does not)
    ce1 = [e1_terms(Sc, whole(p, cells["cell"])) for p in cells["positions"]]
    idx = np.flatnonzero(cells["eps"])
    eps, Z, ok, why = [], [], [], {}
    for k in idx:
        r, w = parse_eps_cell(int(k), a.eps_dir, cells["positions"].shape[1])
        ok.append(r is not None)
        eps.append(r[0] if r else np.full((3, 3), np.nan))
        Z.append(r[1] if r else np.full((cells["positions"].shape[1], 3, 3), np.nan))
        if w:
            why[int(k)] = w
    cE, cF = np.full(len(cells["positions"]), np.nan), np.full(cells["positions"].shape, np.nan)
    cE[X["index"]], cF[X["index"]] = X["energy"], X["forces"]
    os.makedirs(a.out, exist_ok=True)
    dest = os.path.join(a.out, "truth.npz")
    np.savez(dest, item_E=E, item_F=np.concatenate(F), item_offsets=np.cumsum([0] + [len(f) for f in F]),
             item_alpha=al, item_E1=np.array([x[0] for x in e1]), item_gE1=np.concatenate([x[1] for x in e1]),
             cell_E=cE, cell_F=cF, cell_E1=np.array([x[0] for x in ce1]), cell_gE1=np.stack([x[1] for x in ce1]),
             eps_index=idx, eps_inf=np.array(eps), born=np.array(Z), eps_ok=np.array(ok),
             meta=np.array(json.dumps({"labels": a.labels, "d3": a.d3, "d3_variant": D3_VARIANT,
                                       "cells_dir": a.cells_dir, "eps_dir": a.eps_dir, "eps_failed": why,
                                       "clusters_labelled": int(np.isfinite(E).sum()), "of": n,
                                       "cells_labelled": int(len(X["index"])),
                                       "E_monomer_vasp_hartree": X["E_monomer_vasp_hartree"],
                                       "written": time.strftime("%Y-%m-%d %H:%M")})))
    print(f"{dest}: {int(np.isfinite(E).sum())} of {n} clusters, {len(X['index'])} of {len(cells['positions'])} cells, "
          f"{sum(ok)} of {len(idx)} LCALCEPS cells" + (f" (failed: {why})" if why else ""))


def load_truth(out=OUT):
    z = np.load(os.path.join(out, "truth.npz"), allow_pickle=False)
    t = {k: z[k] for k in z.files}
    t["meta"] = json.loads(str(z["meta"]))
    p = os.path.join(out, "eps_train.json")
    t["eps_train"] = json.load(open(p))["eps_inf"] if os.path.exists(p) else None
    return t


def run_eps_train(a):
    """eps_train.json: VASP's isotropic eps_inf averaged over the finished LCALCEPS training cells."""
    e, why = {}, {}
    for k in FD.eps_train_cells():
        r, w = parse_eps_cell(k, a.eps_dir)
        if r is None:
            why[str(k)] = w
        else:
            e[str(k)] = float(np.trace(r[0]) / 3)
    if not e:
        raise SystemExit(f"no finished LCALCEPS training cell under {a.eps_dir}: {why}")
    v = np.array(list(e.values()))
    os.makedirs(a.out, exist_ok=True)
    dest = os.path.join(a.out, "eps_train.json")
    json.dump({"eps_inf": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "cells": e,
               "failed": why, "eps_dir": a.eps_dir}, open(dest, "w"), indent=1)
    print(f"{dest}: eps_inf {v.mean():.4f} over {len(v)} training cells" + (f" (failed: {why})" if why else ""))


def unrag(flat, off):
    return [np.asarray(flat[off[i]:off[i + 1]]) for i in range(len(off) - 1)]


# ------------------------------------------------------------------------------------------- an arm's quantities
def ours_quantities(d):
    """an arm's parts (results/phaseb_read/ours/<arm>_seed<S>/) in the readings' units: item_E hartree, item_F list
    hartree/bohr, t0_inter kcal/mol, rot_E kcal/mol, alpha_index, alpha A^3, cell_E, cell_F, eps, dF eV/A."""
    q = {}
    z = _part(d, "t0")
    if z is not None:
        q.update(t0_inter=np.asarray(z["t0_inter"]) * HARTREE_KCAL, rot_E=np.asarray(z["rot_E"]) * HARTREE_KCAL)
    z = _part(d, "clusters")
    if z is not None:
        q.update(item_E=np.asarray(z["E"]), item_F=unrag(z["F"], z["offsets"]))
    z = _part(d, "response")
    if z is not None:
        q.update(alpha_index=np.asarray(z["index"]), alpha=np.asarray(z["alpha"]))
    z = _part(d, "cells")
    if z is not None:
        q.update(cell_E=np.asarray(z["E"]), cell_F=np.asarray(z["F"]), eps=np.asarray(z["eps_inf"]))
    z = _part(d, "field")
    if z is not None:
        q.update(dF=np.asarray(z["dF"]) * EV_A_PER_HARTREE_BOHR, dF_field=float(z["field_V_A"]))
    return q


def _part(d, p):
    f = os.path.join(d, f"{p}.npz")
    return np.load(f, allow_pickle=False) if os.path.exists(f) else None


def les_born(z, eps_inf):
    """(Z (C, n, 3, 3) e, eps_e (C,)) of a MACE-LES model's file: its latent Born charges made physical as its authors
    do (Kim et al. 2026, arXiv:2605.05746): sqrt(eps_e) times the latent ones, eps_e = eps_inf / (1 + chi_les), chi_les
    the latent polarisabilities' susceptibility in the cell (zero without induced dipoles) and eps_inf given, not
    predicted. Each cell's mean is taken off, as MACECalculator does for the field's forces (keep_neutral). The latent
    charges' overall sign is arbitrary (their energy is even in it): oxygen's is taken negative."""
    Z = np.asarray(z["les_Z"], float)
    chi = (np.trace(np.asarray(z["les_alpha_cell"], float), axis1=-2, axis2=-1) / 3
           / float(z["cell_volume"]) / EPS0_E_V_A)
    if not np.all(chi > -1):
        raise SystemExit(f"a latent susceptibility at or below -1: {chi}")
    eps_e = eps_inf / (1 + chi)
    Z = (Z - Z.mean(1, keepdims=True)) * np.sqrt(eps_e)[:, None, None, None]
    return (-Z if np.trace(Z[:, 0::3], axis1=-2, axis2=-1).mean() > 0 else Z), eps_e


def mace_quantities(z, arm, T):
    """a MACE arm's file (baselines/mace/phaseb_read.py) in the readings' units, its totals made interactions with
    truth.npz's sum of E1 (eV -> hartree), its forces likewise (eV/A -> hartree/bohr, plus grad sum E1)."""
    q = {}
    if "t0_E_AB" in z.files:
        q["t0_inter"] = (np.asarray(z["t0_E_AB"]) - np.asarray(z["t0_E_A"]) - np.asarray(z["t0_E_B"])) * KCAL_PER_EV
        q["rot_E"] = np.asarray(z["rot_E"]) * KCAL_PER_EV
    q["item_E"] = np.asarray(z["item_E"]) / EV_PER_HARTREE - T["item_E1"]
    Fm = unrag(z["item_F"], z["item_offsets"])
    gE1 = unrag(T["item_gE1"], T["item_offsets"])
    q["item_F"] = [f / EV_A_PER_HARTREE_BOHR + g for f, g in zip(Fm, gE1)]
    q["alpha_index"] = np.asarray(z["alpha_index"])
    q["alpha"] = (np.asarray(z["alpha"]) if arm == "polarmace" or arm in UIU_ARMS
                  else np.zeros((len(q["alpha_index"]), 3, 3)))
    q["cell_E"] = np.asarray(z["cell_E"]) / EV_PER_HARTREE - T["cell_E1"]
    q["cell_F"] = np.asarray(z["cell_F"]) / EV_A_PER_HARTREE_BOHR + T["cell_gE1"]
    n_eps = len(T["eps_index"])
    if arm in NO_FIELD:
        q["eps"] = np.broadcast_to(np.eye(3), (n_eps, 3, 3)).copy()                 # no response: chi = 0
        q["dF"] = np.zeros(T["born"].shape[:1] + (3,) + T["born"].shape[1:2] + (3,))
    elif arm in BORN_ROUTE:
        if "les_Z" not in z.files:
            raise SystemExit(f"{arm}: no latent Born charges in its file (baselines/mace/phaseb_read.py, 24 Dec on)")
        if bool(z["les_induced"]) != (arm in UIU_ARMS):
            raise SystemExit(f"{arm}: its model has{'' if bool(z['les_induced']) else ' no'} induced dipoles")
        neutral = str(z["les_neutral"]) if "les_neutral" in z.files else "none"            # not in the first files
        if neutral != ("molecule" if arm == "maceles_uiun_r6" else "none"):
            raise SystemExit(f"{arm}: its model's latent charges are neutral per {neutral}")
        if T.get("eps_train") is None:
            raise SystemExit(f"{arm} takes VASP's eps_inf of the training cells: phaseb_read.py eps-train first")
        Z, q["eps_e"] = les_born(z, float(T["eps_train"]))
        q["dF"], q["dF_field"] = FIELD_V_A * np.transpose(Z, (0, 2, 1, 3)), FIELD_V_A
    elif "field_dF" in z.files:
        if int(z["external_field_sign"]) != -1:
            raise SystemExit(f"{arm}: a field output without external_field_sign = -1 is not read (A3's fix)")
        q["dF"], q["dF_field"] = np.asarray(z["field_dF"]), float(z["field_V_A"])
    return q


# ------------------------------------------------------------------------------------------------- the readings
def _rms(x):
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(x ** 2))) if x.size else float("nan")


def _verdict(ok, qual):
    return "qual." if qual else ("pass" if ok else "fail")


def truth_pairs(T, items):
    """(P, G) the pairs' E_AB - E_A - E_B (kcal/mol) from the truth, NaN where a label is missing."""
    P = pair_table(items)
    E = T["item_E"]
    return (E[P["AB"]] - E[P["A"]][:, None] - E[P["B"]][:, None]) * HARTREE_KCAL, P["gaps"]


def model_pairs(q, items):
    P = pair_table(items)
    E = q["item_E"]
    return (E[P["AB"]] - E[P["A"]][:, None] - E[P["B"]][:, None]) * HARTREE_KCAL


def read_t1(m, t, gaps):
    """section 5's T1 at each gap: rms(model - DFT) / rms(DFT) over the labelled pairs; beside the rms ratio, the slope
    through the origin, A2a's relative error of the mean; and the decay exponents of the rms with the gap."""
    out = {"gaps": [float(g) for g in gaps], "rel": [], "ratio": [], "slope": [], "mean_rel": [], "rms_model": [],
           "rms_truth": []}
    for g in range(len(gaps)):
        ok = np.isfinite(t[:, g]) & np.isfinite(m[:, g])
        mm, tt = m[ok, g], t[ok, g]
        out["rel"].append(_rms(mm - tt) / _rms(tt))
        out["ratio"].append(_rms(mm) / _rms(tt))
        out["slope"].append(float(mm @ tt / (tt @ tt)))
        out["mean_rel"].append(float(abs(np.mean(mm) / np.mean(tt) - 1)))
        out["rms_model"].append(_rms(mm)); out["rms_truth"].append(_rms(tt))
    lg = np.log(np.asarray(gaps, float))
    out["exponent_model"] = (float(np.polyfit(lg, np.log(out["rms_model"]), 1)[0]) if min(out["rms_model"]) > 0
                             else float("nan"))
    out["exponent_truth"] = float(np.polyfit(lg, np.log(out["rms_truth"]), 1)[0])
    return out


def judge_t1(r):
    qual = (any(x == 0 for x in r["rms_model"]) or any(s <= 0 for s in r["slope"])
            or any(not QUAL_RATIO[0] <= x <= QUAL_RATIO[1] for x in r["ratio"])
            or not np.isfinite(r["exponent_model"])
            or abs(r["exponent_model"] - r["exponent_truth"]) >= QUAL_EXPONENT)
    return _verdict(all(x <= BANDS["T1"] for x in r["rel"]), qual)


def read_t2(q, T, items):
    """alpha_iso's mean relative error per size over the labelled clusters with alpha; signed beside."""
    iso = lambda a: np.trace(np.asarray(a), axis1=-2, axis2=-1) / 3            # noqa: E731
    am = iso(q["alpha"])
    at = iso(T["item_alpha"][q["alpha_index"]])
    size = np.array([items[i]["n"] for i in q["alpha_index"]])
    out = {"by_size": {}, "no_response": bool(np.all(am == 0))}
    for n in sorted(set(size)):
        ok = (size == n) & np.isfinite(at)
        r = am[ok] / at[ok] - 1
        out["by_size"][str(n)] = {"mean_abs": float(np.mean(np.abs(r))), "mean_signed": float(np.mean(r)),
                                  "n": int(ok.sum())}
    return out


def judge_t2(r):
    v = [x["mean_abs"] for x in r["by_size"].values()]
    return _verdict(all(x <= BANDS["T2"] for x in v), r["no_response"] or any(x > QUAL_REL for x in v))


def read_t3a(q, T):
    chi = lambda e: np.trace(np.asarray(e), axis1=-2, axis2=-1) / 3 - 1        # noqa: E731
    ok = np.asarray(T["eps_ok"], bool)
    cm, ct = chi(q["eps"])[ok], chi(T["eps_inf"])[ok]
    r = cm / ct - 1
    return {"mean_abs": float(np.mean(np.abs(r))), "mean_signed": float(np.mean(r)),
            "ratio_of_means": float(np.mean(cm) / np.mean(ct)), "chi_model": float(np.mean(cm)),
            "chi_truth": float(np.mean(ct)), "cells": int(ok.sum()), "chi_zero": bool(np.all(cm == 0))}


def judge_t3a(r):
    return _verdict(r["mean_abs"] <= BANDS["T3a"], r["chi_zero"] or r["mean_abs"] > QUAL_REL)


def truth_field(T, field=FIELD_V_A):
    """(cells, 3, atoms, 3) eV/A: the field's forces dF_a = E Z*_a[j, :] for a field E (V/A) along each axis j."""
    return field * np.transpose(np.asarray(T["born"], float), (0, 2, 1, 3))


def rigid_projection(F, X):
    """the rigid-body part of forces F (..., n, 3, 3) on molecules X (n, 3, 3) A: the mass-weighted projection that
    keeps each molecule's net force and torque about its centre of mass."""
    M = MASS.sum()
    r = X - (MASS[None, :, None] * X).sum(1, keepdims=True) / M                 # (n, 3, 3)
    I = (np.einsum("a,nak,nak->n", MASS, r, r)[:, None, None] * np.eye(3)
         - np.einsum("a,nai,naj->nij", MASS, r, r))                              # (n, 3, 3)
    Fn = F.sum(-2)                                                               # (..., n, 3)
    tau = np.cross(r, F).sum(-2)
    w = np.einsum("nij,...nj->...ni", np.linalg.inv(I), tau)
    return MASS[:, None] * Fn[..., None, :] / M + MASS[:, None] * np.cross(w[..., None, :], r)


def read_t5(dFm, dFt, P, cell, field=FIELD_V_A):
    """T5a (each molecule's torque about its centre of mass from the field's forces) and T5b (every atom's force),
    rms(model - DFT) / rms(DFT) and the rms ratio; beside the net force, the intramolecular part, the Born charges by
    element and the slope. dF (cells, 3, atoms, 3) eV/A; P (cells, atoms, 3) A."""
    C = dFt.shape[0]
    X = np.stack([whole(P[c], cell) for c in range(C)])                         # (C, n, 3, 3)
    n = X.shape[1]
    Fm, Ft = dFm.reshape(C, 3, n, 3, 3), dFt.reshape(C, 3, n, 3, 3)
    com = (MASS[None, None, :, None] * X).sum(2, keepdims=True) / MASS.sum()
    tq = lambda F: np.cross((X - com)[:, None], F).sum(-2)                    # noqa: E731  (C, 3, n, 3)
    rel = lambda m, t: (_rms(m - t) / _rms(t), _rms(m) / _rms(t))              # noqa: E731
    out = {}
    out["T5a"] = dict(zip(("rel", "ratio"), rel(tq(Fm), tq(Ft))))
    out["T5b"] = dict(zip(("rel", "ratio"), rel(Fm, Ft)))
    out["net"] = dict(zip(("rel", "ratio"), rel(Fm.sum(-2), Ft.sum(-2))))
    intra = lambda F: F - np.stack([rigid_projection(F[c], X[c]) for c in range(C)])   # noqa: E731
    out["intra"] = dict(zip(("rel", "ratio"), rel(intra(Fm), intra(Ft))))
    out["slope"] = float(np.sum(Fm * Ft) / np.sum(Ft * Ft))
    Zm = np.transpose(dFm, (0, 2, 1, 3)) / field                                  # (C, atoms, field, force)
    Zt = np.transpose(dFt, (0, 2, 1, 3)) / field
    for el, sl in (("O", slice(0, None, 3)), ("H", np.r_[1:Zm.shape[1]:3, 2:Zm.shape[1]:3])):
        zm, zt = Zm[:, sl], Zt[:, sl]
        out[f"Z_{el}"] = {"iso_model": float(np.mean(np.trace(zm, axis1=-2, axis2=-1)) / 3),
                          "iso_truth": float(np.mean(np.trace(zt, axis1=-2, axis2=-1)) / 3),
                          "rel_rms": _rms(zm - zt) / _rms(zt)}
    out["no_field_dependence"] = bool(np.all(dFm == 0))
    return out


def judge_t5(r, key):
    x = r[key]
    return _verdict(x["rel"] <= BANDS[key], r["no_field_dependence"] or not QUAL_RATIO[0] <= x["ratio"] <= QUAL_RATIO[1])


def read_bulk(E_m, F_m, E_t, F_t, P, n_mol, cell):
    """e4_a3_bulk.metrics' measures (kcal/mol per molecule, kcal/mol/A) and the forces' intramolecular part."""
    import e4_a3_bulk as B
    ok = [i for i in range(len(E_t)) if np.isfinite(E_t[i])]
    r = B.metrics([E_m[i] for i in ok], [F_m[i] for i in ok], [E_t[i] for i in ok], [F_t[i] for i in ok],
                  [P[i] for i in ok], [n_mol[i] for i in ok], cell)
    d = []
    for i in ok:
        X = whole(P[i], cell)
        diff = (np.asarray(F_m[i]) - np.asarray(F_t[i])).reshape(-1, 3, 3) * HARTREE_KCAL / BOHR
        d.append(diff - rigid_projection(diff, X))
    r["intra_force_rmse"] = _rms(np.concatenate(d)) if d else float("nan")
    return r


SCALES = np.geomspace(0.2, 5.0, 3220)                    # 0.1 % steps


def one_scale(q, T, items, r5):
    """the same readings with one number fitted to the test labels themselves for each: the pairs' interactions, the
    polarisabilities and the field's forces each times the scale (0.2-5) that serves it best. An upper bound on what
    recalibrating a single constant could buy an arm; no verdict rests on it alone (24 Dec)."""
    out = {}
    if "item_E" in q:
        t, gaps = truth_pairs(T, items)
        m = model_pairs(q, items)
        if np.isfinite(t).all() and np.any(m != 0):
            tt = np.sum(t ** 2, 0)
            c = np.sqrt(np.maximum(1 + (SCALES[:, None] ** 2 * np.sum(m ** 2, 0) - 2 * SCALES[:, None]
                                        * np.sum(m * t, 0)) / tt, 0)).max(1)
            out["T1"] = {"rel": float(c.min()), "scale": float(SCALES[c.argmin()])}
    if "alpha" in q and np.any(q["alpha"] != 0):
        iso = lambda a: np.trace(np.asarray(a), axis1=-2, axis2=-1) / 3        # noqa: E731
        am, at = iso(q["alpha"]), iso(T["item_alpha"][q["alpha_index"]])
        size = np.array([items[i]["n"] for i in q["alpha_index"]])
        ok = np.isfinite(at)
        c = np.stack([np.abs(SCALES[:, None] * (am / at)[ok & (size == n)] - 1).mean(1)
                      for n in sorted(set(size[ok]))]).max(0)
        out["T2"] = {"rel": float(c.min()), "scale": float(SCALES[c.argmin()])}
    if r5 is not None and not r5["no_field_dependence"]:
        x, s = r5["T5b"], r5["slope"]                                          # rms ratio b, slope s: sum(mt)/sum(tt)
        k = float(np.clip(s / x["ratio"] ** 2, SCALES[0], SCALES[-1]))
        out["T5b"] = {"rel": float(np.sqrt(max(1 - 2 * k * s + (k * x["ratio"]) ** 2, 0))), "scale": k}
    return out


def read_arm(q, T, items, cells):
    """every reading of one arm and seed that its quantities allow."""
    r = {}
    if "t0_inter" in q:
        r["T0"] = {"T0a": _rms(q["t0_inter"]), "T0b": float(np.max(np.ptp(q["rot_E"].reshape(-1, N_ROT), axis=1)))}
    if "item_E" in q:
        t, gaps = truth_pairs(T, items)
        if np.isfinite(t).any():
            r["T1"] = read_t1(model_pairs(q, items), t, gaps)
        n_mol = [it["n"] for it in items]
        F_t = unrag(T["item_F"], T["item_offsets"])
        r["T8"] = {}
        for s in ("test_6", "test_16", "test_32"):
            ix = [i for i, it in enumerate(items) if it["set"] == s and np.isfinite(T["item_E"][i])]
            if ix:
                r["T8"][s] = read_bulk([q["item_E"][i] for i in ix], [q["item_F"][i] for i in ix],
                                       [T["item_E"][i] for i in ix], [F_t[i] for i in ix],
                                       [items[i]["positions"] for i in ix], [n_mol[i] for i in ix], None)
    if "alpha" in q and np.isfinite(T["item_alpha"][q["alpha_index"]]).any():
        r["T2"] = read_t2(q, T, items)
    if "eps" in q and np.any(T["eps_ok"]):
        r["T3a"] = read_t3a(q, T)
    if "cell_E" in q and np.isfinite(T["cell_E"]).any():
        r["T3b"] = read_bulk(q["cell_E"], list(q["cell_F"]), T["cell_E"], list(T["cell_F"]), list(cells["positions"]),
                             [cells["positions"].shape[1] // 3] * len(cells["positions"]), cells["cell"])
    if "dF" in q and np.any(T["eps_ok"]):
        ok = np.asarray(T["eps_ok"], bool)
        if q.get("dF_field", FIELD_V_A) != FIELD_V_A:
            raise SystemExit(f"an arm's field forces at {q['dF_field']} V/A, not {FIELD_V_A}")
        P = cells["positions"][T["eps_index"]][ok]
        r["T5"] = read_t5(np.asarray(q["dF"])[ok], truth_field(T)[ok], P, cells["cell"])
    if "eps_e" in q:
        r["eps_e"] = {"eps_inf_input": float(T["eps_train"]), "eps_e": float(np.mean(q["eps_e"]))}
    r["one_scale"] = one_scale(q, T, items, r.get("T5"))
    return r


def uiu_outcome(arms):
    """the decision rule of notes/phaseb-uiu-registration.md section 6, on the uiu arms read so far: "finished" (an arm
    passes T1, T2 and T5b as trained), "contested" (an arm passes T1 and T5b as trained, or passes all three with one
    scale each), "stands" (neither). "outcome" is section 6's, over its two arms; section 9's arm has its own."""
    out = {}
    for x in UIU_ARMS:
        if x not in arms:
            continue
        v, s = arms[x]["verdicts"], arms[x]["mean"].get("one_scale", {})
        scaled = {t: bool(t in s and s[t]["rel"] <= BANDS[t]) for t in ("T1", "T2", "T5b")}
        out[x] = ("finished" if all(v.get(t) == "pass" for t in ("T1", "T2", "T5b")) else
                  "contested" if all(v.get(t) == "pass" for t in ("T1", "T5b")) or all(scaled.values()) else "stands")
    first = [out[x] for x in UIU_ARMS[:2] if x in out]
    if first:
        out["outcome"] = next(o for o in ("finished", "contested", "stands") if o in first)
    return out


def judge(r, arm):
    """{test: verdict} from one reading set (a seed mean)."""
    v = {}
    if "T0" in r:
        v["T0"] = "pass" if r["T0"]["T0a"] <= BANDS["T0a"] and r["T0"]["T0b"] <= BANDS["T0b"] else "fail"
    if "T1" in r:
        v["T1"] = judge_t1(r["T1"])
    if "T2" in r:
        v["T2"] = judge_t2(r["T2"])
    if "T3a" in r:
        v["T3a"] = judge_t3a(r["T3a"])
    if "T5" in r:
        v["T5a"], v["T5b"] = judge_t5(r["T5"], "T5a"), judge_t5(r["T5"], "T5b")
    for (a_, t_), why in NOT_READ.items():
        if a_ == arm:
            v[t_] = "not read"
    return v


def mean_tree(rs):
    """the element-wise mean of reading dicts of the same shape (numbers averaged, booleans all-true, lists by
    element); the seeds' values beside under 'seeds' at the leaves the verdicts use."""
    if not rs:
        return {}
    x = rs[0]
    if isinstance(x, dict):
        return {k: mean_tree([r[k] for r in rs if k in r]) for k in x}
    if isinstance(x, bool):
        return all(rs)
    if isinstance(x, (int, float)):
        return float(np.mean(rs))
    if isinstance(x, list):
        return [mean_tree([r[i] for r in rs]) for i in range(len(x))]
    return x


SCALARS = {"T0a": ("T0", "T0a"), "T0b": ("T0", "T0b"), "T2": ("T2",), "T3a": ("T3a", "mean_abs"),
           "T5a": ("T5", "T5a", "rel"), "T5b": ("T5", "T5b", "rel")}


def scalar(r, key):
    """the banded number of one reading (T1 and T2: the worst gap or size), None if absent."""
    if key == "T1":
        return max(r["T1"]["rel"]) if "T1" in r else None
    if key == "T2":
        return max(x["mean_abs"] for x in r["T2"]["by_size"].values()) if "T2" in r else None
    path = SCALARS[key]
    for k in path:
        if not isinstance(r, dict) or k not in r:
            return None
        r = r[k]
    return float(r)


def run_read(a):
    """the readings of every arm and seed found.  The first reading (readings.json, report.txt, 80d2b6b) is the
    registered record and is never written over: a later reading needs --tag (readings_<tag>.json, report_<tag>.txt);
    VALIDATION_ARMS are read on these sets as validation, after the first reading (the registration's addendum 3)."""
    import glob
    if not a.tag and os.path.exists(os.path.join(a.out, "readings.json")):
        raise SystemExit(f"{a.out}/readings.json is the first reading's record: give a later reading a --tag")
    T = load_truth(a.out)
    items, cells = test_items(), test_cells()
    per = {}
    for arm, seeds in OUR_ARMS.items():
        for s in seeds:
            d = os.path.join(a.out, "ours", f"{arm}_seed{s}")
            if os.path.isdir(d):
                per.setdefault(arm, {})[s] = read_arm(ours_quantities(d), T, items, cells)
    for arm, seeds in MACE_ARMS.items():
        for s in seeds:
            f = sorted(glob.glob(os.path.join(a.out, "mace", f"{arm}_s{s}*.npz")))
            if f:
                z = np.load(f[0], allow_pickle=False)
                per.setdefault(arm, {})[s] = read_arm(mace_quantities(z, arm, T), T, items, cells)
    res = {"truth": T["meta"], "bands": BANDS, "arms": {}}
    for arm, by_seed in per.items():
        seeds = sorted(by_seed)
        mean = mean_tree([by_seed[s] for s in seeds])
        v = judge(mean, arm)
        spread = {}
        for key in ("T0a", "T0b", "T1", "T2", "T3a", "T5a", "T5b"):
            vals = [scalar(by_seed[s], key) for s in seeds]
            if all(x is not None for x in vals):
                sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                band = BANDS[key]
                se = sd / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
                spread[key] = {"seeds": vals, "sd": sd, "top_up": bool(len(vals) > 1 and abs(np.mean(vals) - band)
                                                                       < 2 * se)}
        res["arms"][arm] = {"seeds": seeds, "mean": mean, "verdicts": v, "T7": spread,
                            "predicted": PREDICTED.get(arm, {}),
                            "as_predicted": {t: v.get(t) == PREDICTED.get(arm, {}).get(t) for t in v},
                            "by_seed": {str(s): by_seed[s] for s in seeds}}
        if arm in ("ours", "ours_alpha") and len(seeds) > 1:
            dev = {key: float(np.ptp([scalar(by_seed[s], key) for s in seeds]))
                   for key in ("T1", "T2", "T3a", "T5a", "T5b") if all(scalar(by_seed[s], key) is not None
                                                                         for s in seeds)}
            res["arms"][arm]["seed_check"] = {"max_spread": dev, "agree_1e-6": all(x <= 1e-6 for x in dev.values())}
    os.makedirs(a.out, exist_ok=True)
    res["validation_arms"] = [x for x in res["arms"] if x in VALIDATION_ARMS]
    res["post_arms"] = [x for x in res["arms"] if x in POST_ARMS]
    res["uiu"] = uiu_outcome(res["arms"])
    res["tag"] = a.tag
    suffix = f"_{a.tag}" if a.tag else ""
    json.dump(res, open(os.path.join(a.out, f"readings{suffix}.json"), "w"), indent=1, default=float)
    txt = report(res)
    open(os.path.join(a.out, f"report{suffix}.txt"), "w").write(txt)
    print(txt)


def report(res):
    L = ["Phase B, B2a: the readings (notes/phaseb-registration.md section 5); seed means; "
         "verdict (predicted) -- * where they differ"
         + (f"; reading '{res['tag']}', after the first" if res.get("tag") else ""),
         (f"validation arms (after the first reading, no registered prediction): {', '.join(res['validation_arms'])}"
          if res.get("validation_arms") else "")]
    if res.get("post_arms"):
        L.append("arms added after the first reading, predicted before their own (notes/phaseb-uiu-registration.md): "
                 + ", ".join(res["post_arms"]))
    L.append("")
    arms = list(res["arms"])
    L.append(f"{'':6s}" + "".join(f"{a:>22s}" for a in arms))
    for t in TESTS:
        row = f"{t:6s}"
        for a in arms:
            r = res["arms"][a]
            v, p = r["verdicts"].get(t, "-"), r["predicted"].get(t, "-")
            row += f"{v + ' (' + p + ')' + ('' if v == p or '-' in (v, p) else ' *'):>22s}"
        L.append(row)
    L.append("")
    for a in arms:
        m = res["arms"][a]["mean"]
        L.append(f"== {a} (seeds {res['arms'][a]['seeds']})")
        if "T0" in m:
            L.append(f"  T0a {m['T0']['T0a']:.2e} kcal/mol (band {BANDS['T0a']:g}); T0b {m['T0']['T0b']:.2e} "
                     f"(band {BANDS['T0b']:g})")
        if "T1" in m:
            r = m["T1"]
            L.append("  T1  rel " + " / ".join(f"{x:.3f}" for x in r["rel"]) + f" at {r['gaps']} A (band 0.10); "
                     "ratio " + " / ".join(f"{x:.2f}" for x in r["ratio"]) + "; slope "
                     + " / ".join(f"{x:.3f}" for x in r["slope"]) + "; A2a's mean " + " / ".join(
                         f"{x:.3f}" for x in r["mean_rel"]) + f"; exponent {r['exponent_model']:.2f} "
                     f"(DFT {r['exponent_truth']:.2f})")
        if "T2" in m:
            L.append("  T2  " + "; ".join(f"{n}: {x['mean_abs']:.3f} (signed {x['mean_signed']:+.3f})"
                                          for n, x in m["T2"]["by_size"].items()) + " (band 0.05)")
        if "T3a" in m:
            r = m["T3a"]
            L.append(f"  T3a {r['mean_abs']:.3f} (signed {r['mean_signed']:+.3f}); chi {r['chi_model']:.4f} against "
                     f"{r['chi_truth']:.4f} (band 0.05)")
        if "T5" in m:
            r = m["T5"]
            L.append(f"  T5a torques {r['T5a']['rel']:.3f} (ratio {r['T5a']['ratio']:.3f}); T5b atomic "
                     f"{r['T5b']['rel']:.3f} (ratio {r['T5b']['ratio']:.3f}) (bands 0.10); beside: net "
                     f"{r['net']['rel']:.3f}, intramolecular {r['intra']['rel']:.3f} (ratio {r['intra']['ratio']:.3f}),"
                     f" slope {r['slope']:.3f}; Z* iso O {r['Z_O']['iso_model']:+.3f} ({r['Z_O']['iso_truth']:+.3f}),"
                     f" H {r['Z_H']['iso_model']:+.3f} ({r['Z_H']['iso_truth']:+.3f})")
        if "eps_e" in m:
            L.append(f"  Born charges: latent times sqrt(eps_e), eps_e {m['eps_e']['eps_e']:.3f} at the given eps_inf "
                     f"{m['eps_e']['eps_inf_input']:.3f}")
        if m.get("one_scale"):
            L.append("  with the one scale that serves each best: " + "; ".join(
                f"{k} {x['rel']:.3f} (x{x['scale']:.3f})" for k, x in m["one_scale"].items()))
        for key, name in (("T3b", "T3b cells"), ("T8", None)):
            if key not in m:
                continue
            sets = {name: m[key]} if name else {f"T8 {s}": v for s, v in m[key].items()}
            for nm, x in sets.items():
                L.append(f"  {nm}: E {x['energy_rmse_per_mol']:.3f} kcal/mol/molecule (mean "
                         f"{x.get('energy_mean_per_mol', float('nan')):+.3f}), F {x['atomic_force_rmse']:.3f}"
                         f" (intramolecular {x['intra_force_rmse']:.3f}), net {x['net_force_rmse']:.3f} "
                         f"({x['net_force_rel']:.1%}), torque {x['torque_rmse']:.3f} ({x['torque_rel']:.1%})")
        sc = res["arms"][a].get("seed_check")
        if sc:
            L.append(f"  seeds agree on the field readings to 1e-6: {sc['agree_1e-6']} ({sc['max_spread']})")
        up = [k for k, x in res["arms"][a]["T7"].items() if x["top_up"]]
        if up:
            L.append(f"  within 2 SE of a band (top-up seeds 3 and 4): {', '.join(up)}")
    if res.get("uiu"):
        L.append("the rule on MACELES-uiu (sections 6 and 9): " + ", ".join(f"{k}: {v}" for k, v in res["uiu"].items()))
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--arm", required=True, choices=sorted(OUR_ARMS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--parts", default=None)
    p.add_argument("--config", default=None)
    t = sub.add_parser("truth")
    t.add_argument("--config", default=None)
    t.add_argument("--labels", default=LABELS_TEST)
    t.add_argument("--d3", default=D3_TEST)
    t.add_argument("--cells_dir", default=CELLS_TEST)
    t.add_argument("--eps_dir", default=EPS_TEST)
    e = sub.add_parser("eps-train")
    e.add_argument("--eps_dir", default=EPS_TRAIN)
    r = sub.add_parser("read")
    r.add_argument("--tag", default=None, help="a reading after the first: readings_<tag>.json, report_<tag>.txt")
    a = ap.parse_args()
    {"predict": run_predict, "truth": run_truth, "eps-train": run_eps_train, "read": run_read}[a.cmd](a)


if __name__ == "__main__":
    main()
