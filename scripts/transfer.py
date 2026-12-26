#!/usr/bin/env python
"""transfer.py -- what carries over from bulk to vacuum and from clusters to the liquid: one short-range network (MACE)
on four electrostatics (notes/transfer-registration.md; 24 Dec 2026).

    python scripts/transfer.py gamma                 # env ec: each side's one fitted number, on its own response labels
    python scripts/transfer.py lr [--side bulk]      # our electrostatics alone on B2a's test structures
    python scripts/transfer.py truth                 # B2a's truth on one monomer surface
    python scripts/transfer.py gate                  # our electrostatics' own readings: no training enters them
    python scripts/transfer.py data                  # the training files of both sides, for every arm
    python scripts/transfer.py read [--tag T]        # after the trainings (run_transfer.sh) and their predictions
    run_transfer_prep.sh does the first five.

SIDES.  "bulk": the 189 training cells of 64 molecules.  "clusters": the 2,592 training clusters of 2 to 16.  Each has
200 isolated molecules more, drawn from its own structures, and its own validation tenth.  A model trained on one side
is read on the other.

ARMS.  mace: no electrostatics.  uiu: latent charges, dipoles and induced dipoles (baselines/mace/les_uiu.yaml).  uiun:
the same with neutral molecules (les_uiu_neutral.yaml).  ours: MACE trained on the labels less our electrostatics, which
are added back when it is read.  The backbone, the schedule and the structures are the same in all four.

OUR ELECTROSTATICS (electrostatics()) is the harness's Coulomb and induction energy, E_0, its field term and the
dispersion off: those are for MACE to learn, as in every arm.  Its labels come from one molecule's DFT (its dipole and
polarisability surfaces) and from the training side only:
  - bulk: the read-out is zero, every molecule's polarisability is its DFT surface's (with_alpha_geometry whole), and
    the hydrogen-bond charge flux's one number is fitted to VASP's Born charges on 15 training cells (gamma);
  - clusters: Phase A's calibrated read-out (ours_calibrated: matched on probes and calibrated on small clusters, PySCF
    in vacuum), alpha(geometry), and the charge flux's number fitted to the training clusters' dipoles (gamma).

ONE MONOMER SURFACE.  The cells are VASP's and the clusters PySCF's, and the two codes' monomers differ by 0.7
kcal/mol/A in the forces (flex_monomer.py vasp-fit).  A model carried from one to the other would be charged with
that.  So every total here is the interaction, with its own code's monomer taken off, plus the PySCF fit's E1, for
training and truth.
"""
import argparse
import glob
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

import phaseb_read as PR                                 # noqa: E402  (NumPy at import)

CONFIG = "configs/flex_train_v3.yaml"                    # the data's paths, VASP's E1 shape, the base run
CALIBRATED = "results/e4_a3_train/ours_calibrated_seed0"
OUT = "results/transfer"
DATA = "data/e4/transfer"
SIDES = ("bulk", "clusters")
ARMS = ("mace", "uiu", "uiun", "ours")
READ_AS = {"mace": "mace", "uiu": "maceles_uiu_r6", "uiun": "maceles_uiun_r6", "ours": "mace"}    # phaseb_read's arm
N_MONOMERS = {"train": 200, "valid": 20}
SEED = 20261224
BOHR = PR.BOHR
EV, EV_A = PR.EV_PER_HARTREE, PR.EV_A_PER_HARTREE_BOHR

# the decision rule (the note's section 5)
FAR_SETS = {"bulk": ("test_6", "test_16", "test_32"), "clusters": ("cells",)}      # read on the other side
FIELD_TESTS = {"bulk": ("T1", "T2"), "clusters": ("T5a", "T5b")}
WIN, LOSE = 0.9, 1.1


# ------------------------------------------------------------------------------------------ our electrostatics
def lr_rung(rung):
    """a rung's Coulomb and induction energy alone: E_0's site energies, its field term and the dispersion off."""
    from dataclasses import replace
    return replace(rung, site_energies=False, e0_field=False, dispersion=False, disp_l=0.0)


def zero_readout(rung):
    """the species read-out at its start: every coefficient zero."""
    from sseft import bandfields as BF
    return BF.init_readout_species(rung.e0, rung.band_fields)


def model(side, S0, params, setup, K, om, in_cell, readout=None, gamma=None):
    """the dict phaseb_read's parts take ({params, rung_open, S, K, pin, flexible, in_cell}) of a side's electrostatics:
    S0 the plain monomer surfaces, params and setup the base run's, readout the clusters side's; gamma the charge
    flux's (gamma_<side>.json), None without it."""
    from sseft import flexible as FX, water as W
    rung = lr_rung(setup["rung_open"])
    if side == "bulk":
        S, readout = FX.with_alpha_geometry(S0, whole=True), zero_readout(rung)
    else:
        S = FX.with_alpha_geometry(S0)
    if gamma is not None:
        S = FX.with_charge_flux(S, gamma["gamma"], gamma["on_A"], gamma["off_A"])

    def pin(P_list, cell=None):
        sts = []
        for p in P_list:
            st = W.water_structure(np.asarray(p, float), pinned_q=False)
            if cell is not None:
                st.cell, st.pbc = W.ang_to_bohr(np.asarray(cell, float)), True
            sts.append(st)
        return FX.pin_flexible_site_model(sts, S0, K, om)
    return {"arm": f"electrostatics_{side}", "seed": 0, "params": {**params, "readout": readout}, "rung_open": rung,
            "S": S, "K": K, "pin": pin, "flexible": True, "in_cell": lambda cb: lr_rung(in_cell(cb))}


def base():
    """(the config, the plain surfaces, the base run's parameters and setup, K, omega0, its rung in a cell)."""
    import e4_water as E4
    import flex_train as FT
    from sseft.monomer import MonomerSurfaces
    cfg = FT.load_config(CONFIG)
    bcfg, _, _, setup, params, _ = FT.base_run(cfg)
    return (cfg, MonomerSurfaces.load(cfg["data"]["fit"]), params, setup, int(bcfg["model"]["K"]),
            float(bcfg["model"]["omega0"]), lambda cb: E4.in_cell(setup["rung_cell"], cb))


RESPONSE = ("band_fields", "bf_rs", "bf_E_ref", "bf_l", "bf_l_mutual", "bf_near_on", "bf_near_off", "readout",
            "bf_mutual", "bf_species", "msites", "l1")


def rung_mismatch(rung, text):
    """the response's settings of a rung that a run's recorded repr does not show (a repr written before a later
    release's new fields still matches)."""
    return [k for k in RESPONSE if f" {k}={getattr(rung, k)!r}," not in text]


def electrostatics(side, b=None, flux=True):
    """model() with the side's parameters from their files; flux=False: before gamma is fitted."""
    import jax
    cfg, S0, params, setup, K, om, in_cell = b or base()
    readout = gamma = None
    if side == "clusters":
        off = rung_mismatch(setup["rung_open"], json.load(open(CALIBRATED + ".json"))["rung_open"])
        if off:
            raise SystemExit(f"{CALIBRATED}: its response is not set up as the base run's: {off}")
        with open(CALIBRATED + ".params.pkl", "rb") as fh:
            readout = jax.tree_util.tree_map(jax.numpy.asarray, pickle.load(fh))["readout"]
        shapes = lambda t: jax.tree_util.tree_map(lambda x: x.shape, t)              # noqa: E731
        if shapes(readout) != shapes(params["readout"]):
            raise SystemExit(f"{CALIBRATED}: not a read-out of the base run's model")
    if flux:
        path = os.path.join(OUT, f"gamma_{side}.json")
        if not os.path.exists(path):
            raise SystemExit(f"no {path}: transfer.py gamma first")
        gamma = json.load(open(path))
    return model(side, S0, params, setup, K, om, in_cell, readout, gamma)


def flux_dipole(S, x):
    """(3,) e bohr: the charge flux's own dipole, sum dq r over its sites, of an open structure x (3n, 3) bohr."""
    import jax.numpy as jnp
    from sseft import flexible as FX
    p = x.reshape(-1, 3, 3)
    q = FX.hbond_charge_flux(S, p, jnp.ones(p.shape[0], bool), 1e6 * jnp.eye(3, dtype=x.dtype))
    return jnp.einsum("ms,msk->k", q, S.sites(p))


def interaction_dipoles(m, P_list, chunk=16):
    """(n, 3) e bohr: each open structure's dipole less its molecules' own (their surfaces', alone): the induced dipoles
    and the charge flux's own.  The first is -dE/dE_ext of the interaction at zero field.  The second has to be added:
    the interaction takes off every molecule alone with the charges it has in the structure, the flux's included, so the
    field's work on them cancels there.  Until 26 Dec 2026 it was left out: the fit of gamma saw the flux through the
    dipoles it induces alone, 18 % of its size, and gave 17.2 (notes/transfer-registration.md section 10)."""
    from dataclasses import replace
    import jax
    import jax.numpy as jnp
    from sseft import flexible as FX
    from sseft.structure import pad_batch
    rung = replace(m["rung_open"], field_on_permanent=True)

    def mu(b):
        return -jax.grad(lambda e: FX.interaction_energy(m["params"], rung, {**b, "E_ext": e}, m["S"])[0])(
            jnp.zeros(3, b["positions"].dtype))
    f, sts, out = jax.jit(jax.vmap(mu)), m["pin"](P_list), np.zeros((len(P_list), 3))
    if FX.charge_flux(m["S"]) is not None:
        own = jax.jit(lambda x: flux_dipole(m["S"], x))
        out += np.stack([np.asarray(own(jnp.asarray(np.asarray(p, float) / BOHR))) for p in P_list])
    groups = {}
    for i, s in enumerate(sts):
        groups.setdefault(s.n_atoms, []).append(i)
    for ix in groups.values():
        size = min(chunk, len(ix))
        for k in range(0, len(ix), size):
            sel = ix[k:k + size]
            b = pad_batch([sts[i] for i in sel + [sel[0]] * (size - len(sel))], n_freq=rung.K)
            out[sel] += np.asarray(f(b))[:len(sel)]
    return out


def molecules_dipole(S0, p):
    """(3,) e bohr: the sum of the molecules' own dipoles (the surfaces') of an open structure p (A)."""
    import jax.numpy as jnp
    mol = jnp.asarray(np.asarray(p, float).reshape(-1, 3, 3) / BOHR)
    return np.asarray(jnp.einsum("ms,msk->k", S0.charges(mol), S0.sites(mol)))


def gamma_clusters(b):
    """the clusters side's charge flux: least squares on the training clusters' dipoles less their molecules' own
    (PySCF's labels), read on the validation tenth."""
    import flex_train as FT
    from sseft.flexible import with_charge_flux
    m = electrostatics("clusters", b, flux=False)
    Cl = FT.cluster_labels(b[0])
    own = np.stack([molecules_dipole(b[1], p) for p in Cl["positions"]])
    whole = np.stack([np.asarray(d) / BOHR for d in Cl["dipole"]])                    # e A -> e bohr
    slope = float(np.sum(whole * own) / np.sum(own * own))
    if not 0.9 < slope < 1.6:                                                          # units or sign, before any fit
        raise SystemExit(f"the clusters' dipoles are {slope:.2f} of their molecules' own summed")
    t = whole - own
    d0, d1 = (interaction_dipoles({**m, "S": S}, Cl["positions"]) for S in (m["S"], with_charge_flux(m["S"], [1.0])))
    fit, k = ~Cl["valid"], d1 - d0
    g = float(np.sum(k[fit] * (t - d0)[fit]) / np.sum(k[fit] ** 2))
    v = Cl["valid"]
    rel = lambda d: float(PR._rms((d - t)[v]) / PR._rms(t[v]))                       # noqa: E731
    rec = {"gamma": [g], "on_A": 5.0, "off_A": 6.0, "units": "e / (bohr au)", "clusters": int(fit.sum()),
           "dipole_over_molecules": slope,
           "held_without": {"induced_dipole_rel": rel(d0)}, "held_with": {"induced_dipole_rel": rel(d0 + g * k)}}
    print(f"clusters: gamma {g:.3f}; held-out clusters' dipoles less their molecules' "
          f"{rec['held_without']['induced_dipole_rel']:.3f} -> {rec['held_with']['induced_dipole_rel']:.3f}")
    return rec


def run_gamma(a):
    """gamma_<side>.json: the charge flux's one number for each side's electrostatics."""
    b = base()
    os.makedirs(OUT, exist_ok=True)
    for side, f in (("bulk", lambda: gamma_bulk(b, a.eps_dir)), ("clusters", lambda: gamma_clusters(b))):
        path = os.path.join(OUT, f"gamma_{side}.json")
        if os.path.exists(path):
            print(f"{path}: written before, skipped")
            continue
        rec = f()
        json.dump(rec, open(path, "w"), indent=1)


def gamma_bulk(b, eps_dir):
    """the bulk side's charge flux: least squares on every atom's field forces of flex_born.py's 15 fitted training
    cells (its split; VASP's Born charges), read on its 5 held-out ones."""
    import flex_born as FB
    from sseft.flexible import with_charge_flux
    m = electrostatics("bulk", b, flux=False)
    d = np.load(os.path.join(PR.DATA, "cells.npz"), allow_pickle=False)
    idx, Z, why = [], [], {}
    for k in PR.FD.eps_train_cells():
        r, w = PR.parse_eps_cell(k, eps_dir, np.asarray(d["positions"]).shape[1])
        if r is None:
            why[str(k)] = w
        else:
            idx.append(k); Z.append(r[1])
    if len(idx) < FB.N_HOLD + 3:
        raise SystemExit(f"{len(idx)} training cells with Born charges: {why}")
    cells = {"positions": np.asarray(d["positions"], float)[idx], "cell": np.asarray(d["cell"], float),
             "eps": np.ones(len(idx), bool)}
    truth = PR.truth_field({"born": np.array(Z)})
    dF = [PR.part_field({**m, "S": S}, cells)["dF"] * EV_A for S in (m["S"], with_charge_flux(m["S"], [1.0]))]
    hold = np.sort(np.random.default_rng(FB.HOLD_SEED).choice(len(idx), FB.N_HOLD, replace=False))
    fit = np.setdiff1d(np.arange(len(idx)), hold)
    g = float(FB.fit_gamma(dF[0], [dF[1] - dF[0]], truth, fit)[0])
    F = dF[0] + g * (dF[1] - dF[0])
    rec = {"gamma": [g], "on_A": 5.0, "off_A": 6.0, "units": "e / (bohr au)", "cells": idx, "failed": why,
           "held_out": [idx[i] for i in hold]}
    for name, x in (("without", dF[0]), ("with", F)):
        r = PR.read_t5(x[hold], truth[hold], cells["positions"][hold], cells["cell"])
        rec["held_" + name] = {k: r[k] for k in ("T5a", "T5b", "Z_O", "Z_H")}
    print(f"bulk: gamma {g:.3f}; held-out cells T5a {rec['held_without']['T5a']['rel']:.3f} -> "
          f"{rec['held_with']['T5a']['rel']:.3f}, T5b {rec['held_without']['T5b']['rel']:.3f} -> "
          f"{rec['held_with']['T5b']['rel']:.3f}")
    return rec


def run_gate(a):
    """gate.json: T1, T2, T3a, T5a and T5b of our electrostatics alone, by side.  MACE cannot change them: it is zero
    across 12 A and never sees a field.  "headline" is out of reach on a side whose two tests (FIELD_TESTS) fail."""
    T, items, cells = PR.load_truth(), PR.test_items(), PR.test_cells()
    rec = {}
    for side in SIDES:
        r = PR.read_arm(PR.ours_quantities(os.path.join(OUT, "lr", side)), T, items, cells)
        v = PR.judge(r, "ours")
        rec[side] = {"verdicts": {t: v[t] for t in ("T1", "T2", "T3a", "T5a", "T5b")}, "T1": r["T1"]["rel"],
                     "T1_slope": r["T1"]["slope"], "T3a": r["T3a"]["mean_signed"], "T5a": r["T5"]["T5a"]["rel"],
                     "T5b": r["T5"]["T5b"]["rel"], "T2": {k: x["mean_signed"] for k, x in r["T2"]["by_size"].items()},
                     "open": all(v[t] == "pass" for t in FIELD_TESTS[side])}
        x = rec[side]
        print(f"{side}: T1 " + " / ".join(f"{y:.3f}" for y in x["T1"]) + f" {v['T1']}; T2 "
              + " / ".join(f"{y:+.3f}" for y in x["T2"].values()) + f" {v['T2']}; T3a {x['T3a']:+.3f} {v['T3a']}; T5a "
              f"{x['T5a']:.3f} {v['T5a']}; T5b {x['T5b']:.3f} {v['T5b']}")
    rec["headline_possible"] = any(rec[s]["open"] for s in SIDES)
    json.dump(rec, open(os.path.join(OUT, "gate.json"), "w"), indent=1)
    print("the headline outcome is " + ("open" if rec["headline_possible"] else "out of reach: stop and ask Vadic"))


def run_lr(a):
    for side in (a.side,) if a.side else SIDES:
        PR.predict_parts(electrostatics(side), PR.test_items(), PR.test_cells(), list(PR.PARTS),
                         os.path.join(OUT, "lr", side))


# ------------------------------------------------------------------------------------------------- the data
def e1_and_forces(S, mol):
    """(sum E1 hartree, its forces (3n, 3) hartree/bohr) of whole molecules (n, 3, 3) bohr."""
    e, g = PR.e1_terms(S, np.asarray(mol) * BOHR)
    return e, -g


def common_totals(Cl, X, S0):
    """{side: [(positions A, E hartree, F hartree/bohr, cell A or None, valid)]}: the interaction labels (each with its
    own code's monomer off: flex_train.cluster_labels, cell_labels on VASP's E1 shape) plus S0's E1."""
    from sseft.flexible import whole_molecules
    out = {"bulk": [], "clusters": []}
    for p, e, f, v in zip(Cl["positions"], Cl["energy"], Cl["forces"], Cl["valid"]):
        e1, f1 = e1_and_forces(S0, whole_molecules(np.asarray(p) / BOHR))
        out["clusters"].append((np.asarray(p, float), float(e) + e1, np.asarray(f) + f1, None, bool(v)))
    for p, e, f, v in zip(X["positions"], X["energy"], X["forces"], X["valid"]):
        e1, f1 = e1_and_forces(S0, whole_molecules(np.asarray(p) / BOHR, np.asarray(X["cell"]) / BOHR))
        out["bulk"].append((np.asarray(p, float), float(e) + e1, np.asarray(f) + f1, np.asarray(X["cell"], float),
                            bool(v)))
    return out


def monomers(structs, S0, n, seed):
    """n isolated molecules drawn from structs [(positions A, .., cell, ..)], labelled by S0: the same tuples."""
    rng = np.random.default_rng(seed)
    where = [(i, k) for i, s in enumerate(structs) for k in range(len(s[0]) // 3)]
    out = []
    for j in rng.permutation(len(where)):
        i, k = where[j]
        x = PR.whole(structs[i][0], structs[i][3])[k]
        x = x - x.mean(0)
        if not bool(np.all(S0.in_range(x[None] / BOHR))):
            continue
        e, f = e1_and_forces(S0, x[None] / BOHR)
        out.append((x, e, f, None, structs[i][4]))
        if len(out) == n:
            return out
    raise SystemExit(f"{len(out)} molecules of {n}")


def lr_labels(m, structs, chunk=16):
    """(E (n,), F [(3k, 3)]) hartree, hartree/bohr: the electrostatics m on structures [(positions A, .., cell, ..)];
    zero for an isolated molecule (the model's energy is the interaction)."""
    import flex_train as FT
    E, F = np.zeros(len(structs)), [np.zeros_like(s[0]) for s in structs]
    for periodic in (False, True):
        ix = [i for i, s in enumerate(structs) if (s[3] is not None) == periodic and len(s[0]) > 3]
        if not ix:
            continue
        cell = structs[ix[0]][3]
        rung = m["in_cell"](cell / BOHR) if periodic else m["rung_open"]
        e, f = FT.predict_flexible(m["params"], rung, m["pin"]([structs[i][0] for i in ix], cell), m["S"],
                                   1 if periodic else chunk)
        for i, x, y in zip(ix, e, f):
            E[i], F[i] = x, np.asarray(y)
    if not (np.isfinite(E).all() and all(np.isfinite(f).all() for f in F)):
        raise SystemExit("the electrostatics is not finite on a training structure")
    return E, F


def frames(structs, lr=None):
    """e4_a3_train.write_xyz's frames (eV, eV/A), less the electrostatics lr = (E, F) where given."""
    out = []
    for i, (p, e, f, cell, _) in enumerate(structs):
        if lr is not None:
            e, f = e - lr[0][i], f - lr[1][i]
        kind = "cell" if cell is not None else "monomer" if len(p) == 3 else "cluster"
        out.append((p, e * EV, f * EV_A, np.zeros(3), cell, {"n_mol": len(p) // 3, "kind": kind}))
    return out


def run_data(a):
    """data/e4/transfer/<side>_{train,valid}.extxyz (the totals: mace, uiu, uiun) and <side>_ours_{train,valid}.extxyz
    (less the side's electrostatics), and data.json."""
    import e4_a3_train as TR
    import flex_train as FT
    b = base()
    cfg, S0 = b[0], b[1]
    sets = common_totals(FT.cluster_labels(cfg), FT.cell_labels(cfg, S0), S0)
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    rec = {"written": time.strftime("%Y-%m-%d %H:%M"), "config": CONFIG, "sides": {}}
    for i, side in enumerate(SIDES):
        m = electrostatics(side, b)
        for j, which in enumerate(("train", "valid")):
            t0 = time.time()
            st = [s for s in sets[side] if s[4] == (which == "valid")]
            st += monomers(st, S0, N_MONOMERS[which], [SEED, i, j])
            lr = lr_labels(m, st)
            TR.write_xyz(os.path.join(DATA, f"{side}_{which}.extxyz"), frames(st))
            TR.write_xyz(os.path.join(DATA, f"{side}_ours_{which}.extxyz"), frames(st, lr))
            big = [k for k, s in enumerate(st) if len(s[0]) > 3]
            e1 = np.array([e1_and_forces(S0, PR.whole(st[k][0], st[k][3]) / BOHR)[0] for k in big])
            n = np.array([len(st[k][0]) // 3 for k in big])
            ei = np.array([st[k][1] for k in big]) - e1
            r = {"structures": len(big), "monomers": len(st) - len(big),
                 "interaction_rms_kcal_per_mol": float(PR._rms(ei / n) * PR.HARTREE_KCAL),
                 "less_electrostatics": float(PR._rms((ei - lr[0][big]) / n) * PR.HARTREE_KCAL)}
            rec["sides"].setdefault(side, {})[which] = r
            print(f"{side} {which}: {r['structures']} structures and {r['monomers']} molecules; the interaction's rms "
                  f"{r['interaction_rms_kcal_per_mol']:.2f} kcal/mol per molecule, {r['less_electrostatics']:.2f} less "
                  f"our electrostatics  [{time.time() - t0:.0f} s]", flush=True)
    json.dump(rec, open(os.path.join(OUT, "data.json"), "w"), indent=1)


def common_truth(T, cells, S0, Sc):
    """B2a's truth with the cells' own code's monomer (Sc: S0 plus VASP's difference) taken off instead of S0's."""
    E, F = np.array(T["cell_E"], float), np.array(T["cell_F"], float)
    for k, p in enumerate(cells["positions"]):
        mol = PR.whole(p, cells["cell"]) / BOHR
        (ec, fc), (e0, f0) = e1_and_forces(Sc, mol), e1_and_forces(S0, mol)
        E[k] -= ec - e0
        F[k] -= fc - f0
    return {**T, "cell_E": E, "cell_F": F}


def run_truth(a):
    import flex_train as FT
    from sseft.monomer import MonomerSurfaces
    cfg = FT.load_config(CONFIG)
    S0 = MonomerSurfaces.load(cfg["data"]["fit"])
    T, cells = PR.load_truth(), PR.test_cells()
    N = common_truth(T, cells, S0, FT.cell_surfaces(cfg, S0))
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, "truth_cells.npz"), cell_E=N["cell_E"], cell_F=N["cell_F"])
    dE = PR._rms((N["cell_E"] - T["cell_E"]) / (cells["positions"].shape[1] / 3)) * PR.HARTREE_KCAL
    dF = PR._rms(N["cell_F"] - T["cell_F"]) * PR.HARTREE_KCAL / BOHR
    print(f"{OUT}/truth_cells.npz: the cells' interaction moves by {dE:.4f} kcal/mol per molecule and {dF:.3f} "
          "kcal/mol/A (rms)")


# ------------------------------------------------------------------------------------------------ the reading
def quantities(z, arm, T, lr=None):
    """phaseb_read's quantities of an arm's file; ours: MACE's plus the electrostatics' (lr: ours_quantities of its
    directory), whose response, far field and field forces they are."""
    q = PR.mace_quantities(z, READ_AS[arm], T)
    if arm != "ours":
        return q
    q["t0_inter"] = q["t0_inter"] + lr["t0_inter"]                          # rot_E: MACE's own (E1 is in its labels)
    q["item_E"] = q["item_E"] + lr["item_E"]
    q["item_F"] = [f + g for f, g in zip(q["item_F"], lr["item_F"])]
    q["cell_E"], q["cell_F"] = q["cell_E"] + lr["cell_E"], q["cell_F"] + lr["cell_F"]
    for k in ("alpha_index", "alpha", "eps", "dF", "dF_field"):
        q[k] = lr[k]
    return q


def latent_field(z):
    """the uiu arms' field forces with no eps_inf given: eps_e = 1 (les_born's scale divided out)."""
    Z, ee = PR.les_born(z, 1.0)
    return PR.FIELD_V_A * np.transpose(Z / np.sqrt(ee)[:, None, None, None], (0, 2, 1, 3))


def set_errors(r):
    """{set: (energy rmse per molecule, its mean, atomic force rmse)} of a reading, kcal/mol and kcal/mol/A."""
    s = {**r.get("T8", {}), **({"cells": r["T3b"]} if "T3b" in r else {})}
    return {k: (x["energy_rmse_per_mol"], x["energy_mean_per_mol"], x["atomic_force_rmse"]) for k, x in s.items()}


def far_error(r, side):
    """(energy, force): the geometric means of the errors over the other side's sets."""
    e = set_errors(r)
    x = np.array([[e[k][0], e[k][2]] for k in FAR_SETS[side]])
    return tuple(float(v) for v in np.exp(np.log(x).mean(0)))


def outcome(res):
    """the rule of the note's section 5 on {side: {arm: {"far": (E, F), "verdicts": {..}}}}: by side "energies" (win:
    ours at most 0.9 of the better uiu arm in both; lose: at least 1.1 in either; tie) and "electrostatics" (ours
    passes the side's two tests and neither uiu arm passes both); then "headline", "electrostatics only" or "none"."""
    out = {}
    for side, arms in res.items():
        if any(a not in arms for a in ARMS):
            continue
        E, F = arms["ours"]["far"]
        rE, rF = (x / min(arms[a]["far"][i] for a in ("uiu", "uiun")) for i, x in enumerate((E, F)))
        p = {a: all(arms[a]["verdicts"].get(t) == "pass" for t in FIELD_TESTS[side]) for a in ("uiu", "uiun", "ours")}
        out[side] = {"ratio_energy": rE, "ratio_force": rF,
                     "energies": "win" if max(rE, rF) <= WIN else "lose" if max(rE, rF) >= LOSE else "tie",
                     "electrostatics": bool(p["ours"] and not (p["uiu"] or p["uiun"])),
                     "against_mace": [E / arms["mace"]["far"][0], F / arms["mace"]["far"][1]]}
    if len(out) == len(SIDES):
        s = list(out.values())
        won = any(x["energies"] == "win" and x["electrostatics"] for x in s)
        if won and not any(x["energies"] == "lose" for x in s):
            out["outcome"] = "headline"
        else:
            out["outcome"] = "electrostatics only" if any(x["electrostatics"] for x in s) else "none"
    return out


def run_read(a):
    T, items, cells = PR.load_truth(), PR.test_items(), PR.test_cells()
    c = np.load(os.path.join(OUT, "truth_cells.npz"))
    T = {**T, "cell_E": c["cell_E"], "cell_F": c["cell_F"]}
    res, L = {}, ["Transfer: one MACE on four electrostatics, trained on one side and read on both "
                  "(notes/transfer-registration.md)", ""]
    for side in SIDES:
        lr = PR.ours_quantities(os.path.join(OUT, "lr", side))
        for arm in ARMS:
            by = {}
            for f in sorted(glob.glob(os.path.join(OUT, "mace", f"{side}_{arm}_s*_stagetwo.npz"))):
                z = np.load(f, allow_pickle=False)
                r = PR.read_arm(quantities(z, arm, T, lr), T, items, cells)
                if arm in ("uiu", "uiun"):
                    ok = np.asarray(T["eps_ok"], bool)
                    r["T5_no_eps_inf"] = PR.read_t5(latent_field(z)[ok], PR.truth_field(T)[ok],
                                                    cells["positions"][T["eps_index"]][ok], cells["cell"])
                by[os.path.basename(f).split("_s")[1].split("_")[0]] = r
            if not by:
                continue
            r = PR.mean_tree(list(by.values()))
            v = PR.judge(r, READ_AS[arm])
            if arm == "ours" and "T3a" in r:
                v["T3a"] = PR.judge_t3a(r["T3a"])
            res.setdefault(side, {})[arm] = {"seeds": sorted(by), "far": far_error(r, side), "verdicts": v,
                                             "errors": set_errors(r), "mean": r, "by_seed": by}
    out = outcome(res)
    for side in res:
        L.append(f"== trained on {side}")
        L.append(f"{'':6s}" + "".join(f"{k:>24s}" for k in ("test_6", "test_16", "test_32", "cells"))
                 + "   (energy rmse, mean, kcal/mol per molecule; force rmse, kcal/mol/A)")
        for arm, x in res[side].items():
            L.append(f"{arm:6s}" + "".join(f"{e:9.3f} {m:+7.3f} {f:6.3f}" for e, m, f in
                                           (x["errors"][k] for k in ("test_6", "test_16", "test_32", "cells")))
                     + f"   seeds {x['seeds']}")
        for arm, x in res[side].items():
            r, v = x["mean"], x["verdicts"]
            t = (f"{arm:6s} T0 {v.get('T0')}; T1 " + " / ".join(f"{y:.3f}" for y in r["T1"]["rel"]) + f" {v['T1']}; "
                 "T2 " + " / ".join(f"{y['mean_signed']:+.3f}" for y in r["T2"]["by_size"].values()) + f" {v['T2']}")
            if "T3a" in r and arm == "ours":
                t += f"; T3a {r['T3a']['mean_signed']:+.3f} {v['T3a']}"
            if "T5" in r and arm != "mace":
                t += f"; T5a {r['T5']['T5a']['rel']:.3f} {v['T5a']}, T5b {r['T5']['T5b']['rel']:.3f} {v['T5b']}"
            if "T5_no_eps_inf" in r:
                t += (f" (no eps_inf given: {r['T5_no_eps_inf']['T5a']['rel']:.3f}, "
                      f"{r['T5_no_eps_inf']['T5b']['rel']:.3f})")
            L.append(t)
        if side in out:
            o = out[side]
            L.append(f"ours over the better uiu arm on the other side: energy {o['ratio_energy']:.2f}, force "
                     f"{o['ratio_force']:.2f}: {o['energies']}; electrostatics ours alone: {o['electrostatics']}; ours "
                     f"over mace {o['against_mace'][0]:.2f}, {o['against_mace'][1]:.2f}")
        L.append("")
    L.append(f"outcome (section 5): {out.get('outcome', 'open: an arm is missing')}")
    s = f"_{a.tag}" if a.tag else ""
    if os.path.exists(os.path.join(OUT, f"readings{s}.json")):
        raise SystemExit(f"{OUT}/readings{s}.json is written already: --tag a later reading")
    json.dump({"arms": res, "outcome": out}, open(os.path.join(OUT, f"readings{s}.json"), "w"), indent=1, default=float)
    open(os.path.join(OUT, f"report{s}.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gamma")
    g.add_argument("--eps_dir", default=PR.EPS_TRAIN)
    p = sub.add_parser("lr")
    p.add_argument("--side", choices=SIDES, default=None)
    sub.add_parser("truth")
    sub.add_parser("gate")
    sub.add_parser("data")
    r = sub.add_parser("read")
    r.add_argument("--tag", default=None)
    a = ap.parse_args()
    if a.cmd in ("gamma", "lr", "data"):
        import e4_job17 as J17
        J17.no_gpu_autotune()
    {"gamma": run_gamma, "lr": run_lr, "gate": run_gate, "truth": run_truth, "data": run_data,
     "read": run_read}[a.cmd](a)


if __name__ == "__main__":
    main()
