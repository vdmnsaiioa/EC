#!/usr/bin/env python
"""grid.py -- every experiment on one page (Vadic's grid, 1 Jan 2027; notes/hfo2-films.md section 15).  Login node, env
ec, a minute; five the first time:

    python scripts/grid.py          # results/grid.txt, grid.json, from whatever is there

THE GRID.  Two materials, water and HfO2.  Rows: the induced dipoles answer in one step, or are solved together.
Columns: trained on the bulk alone, or with an edge too (clusters; films of two layers).  UIU learns its charges from
energies and forces (neutral uiu; water's one step without an edge has LES's coarse sum, which the response does not
feel); EFT is our electrostatics, with its physics fixed, calibrated on response labels.  Compare within a row: EFT and
UIU learn from different things.
A BOX is read on surfaces that no training has seen: water's eight fresh slabs and twelve films, HfO2's eight blind
films.  Polarisability, mean error in %, along and across; force on every atom in a field, error over DFT's rms, along
and across; the seeds' means.  Nobody is told the field inside ("told": the one-step arms' force across when they are).
One step is read by its authors' recipe, eps_inf given; solved together as it comes, and so is whatever was trained on
our response labels.  HfO2's "told eps_inf": both given that one number after the training (hfo2_blind.py's given();
exploratory).
RIGHT in every box: polarisability within 10 %, forces at most 0.15, both ways (hfo2_blind.py's numbers; HfO2 also has
to beat a sheet by hand).
WHAT THE TRAININGS HAVE LEARNED, in the bulk.  Energies and forces see how charges pull on each other through the
material: Z^2 / eps_inf.  So the model's own Z / sqrt(eps) should be DFT's, in one step its Z sqrt(1 - chi), and its Z
and its eps_inf need not be.  Scales are DFT's best multiple, 1 when right.  HfO2: 10 held-out cells (eps_inf: 40);
water: 10 test cells."""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (REPO, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import b3_read as B                                                                    # noqa: E402
import hfo2_blind as BL                                                                # noqa: E402
import hfo2_film as HF                                                                 # noqa: E402
import interface_read as IR                                                            # noqa: E402
import ours_c as OC                                                                    # noqa: E402
import phaseb_read as PR                                                               # noqa: E402

OUT = "results/grid"
WATER = (("UIU, one step", {"bulk": "uiun", "both": "uiunf"}), ("UIU, solved together", {s: "uiunscf" for s in (
    "bulk", "both")}), ("UIU, solved together, eps_inf given", {s: "uiunscfe" for s in ("bulk", "both")}),
    ("UIU, one step, our response labels", {"both": "uiunr100"}), ("EFT, solved together", {s: "ours" for s in (
        "bulk", "both")}))
HFO2 = (("UIU, one step", "one step"), ("UIU, solved together", "self-consistent"),
        ("UIU, solved together, eps_inf given", "one number given"), ("UIU, one step, our response labels",
                                                                       "one step, our labels"),
        ("UIU, solved together, our response labels", "self-consistent, our labels"), ("EFT, solved together", "ours"))
COLUMNS = ("alpha along", "alpha across", "field along", "field across", "field across, told")


def rel(get, true):
    return float(np.sqrt(sum(((a - b) ** 2).sum() for a, b in zip(get, true)) / sum((b ** 2).sum() for b in true)))


def read(x, sets, factor=1.0, along="applied", told=None):
    """the readings of one run's answers x by set, its polarisabilities times factor."""
    S, F = list(sets), [s for s in sets if sets[s]["along"] is not None]
    a = [factor * x[s]["alpha_xy"][sets[s]["inplane"]].mean(1) / sets[s]["alpha_xy"].mean(1) - 1 for s in F]
    c = [factor * x[s]["alpha"][t["ok"]] / t["alpha"][t["ok"]] - 1 for s, t in sets.items()]
    true = [sets[s]["across"][sets[s]["ok"]] for s in S]
    r = {"alpha along": 100 * float(np.concatenate(a).mean()), "alpha across": 100 * float(np.concatenate(c).mean()),
         "field along": rel([x[s]["along"][along][sets[s]["inplane"]] for s in F], [sets[s]["along"] for s in F]),
         "field across": rel([x[s]["across"]["vacuum"][sets[s]["ok"]] for s in S], true)}
    if told:
        r["field across, told"] = rel([x[s]["across"][told][sets[s]["ok"]] for s in S], true)
    return r


def learned(side, arm, sets, eps):
    """[readings by seed] of a learned water model, one step by its authors' recipe (the control: as physical)."""
    out = []
    for f in sorted(glob.glob(os.path.join(OC.OUT, "mace", f"fs_{side}_{arm}_s?_stagetwo.npz"))):
        f, name = os.path.basename(f), B.name_of(f)
        files = {s: os.path.join(OC.OUT, B.FILES[s][0], f) for s in sets}
        if not all(os.path.exists(p) for p in files.values()):
            continue
        mace, kind = np.load(os.path.join(OC.OUT, "mace", f)), B.kind_of(name)
        x = B.file_run(name, {s: np.load(p) for s, p in files.items()}, dict.fromkeys(sets), None, sets, mace, eps)
        way = {"": ("recipe", "recipe"), "control": ("inside", "inside"), "together": ("applied", None)}[kind]
        out.append(read(x, sets, eps / (1 + B.liquid(mace)[1]) if kind == "" else 1.0, *way))
    return out


def ours(side, sets):
    """[the readings] of our electrostatics with a side's calibration, positions only; its answers are kept."""
    path = os.path.join(OC.OUT, "lr", side, "surfaces.npz")
    if not os.path.exists(path):
        import jax
        import flex_train as FT
        import transfer as TR
        from sseft.monomer import MonomerSurfaces
        f, S0 = OC.load_fit(side), MonomerSurfaces.load(FT.load_config(TR.CONFIG)["data"]["fit"])
        phi, st, out = np.asarray(f["phi"], float), f["settings"], {}
        for s, t in sets.items():
            d = np.load(B.B3.slabs_file(None if s == "slab" else int(s[4:])))
            cell = np.asarray(d["cell"], float)
            across, along = (jax.jit(g(S0, st, cell / OC.BOHR)) for g in (OC.slab_fn, OC.along_fn))
            x = [PR.whole(p, cell).reshape(-1, 3) / OC.BOHR for p in d["positions"]]
            r = [across(phi, y) for y in x]
            out.update({f"{s}_Z": np.array([z for z, _ in r]), f"{s}_a": np.array([a for _, a in r]) * OC.BOHR ** 3})
            if t["along"] is not None:
                r = [along(phi, x[k]) for k in t["inplane"]]
                out.update({f"{s}_Zxy": np.array([z[:2] for z, _ in r]),
                            f"{s}_axy": np.array([np.diagonal(a)[:2] for _, a in r]) * OC.BOHR ** 3})
            print(f"ours, {side}: {s}", flush=True)
        np.savez_compressed(path, **out)
    z, x = np.load(path), {}
    for s, t in sets.items():
        x[s] = {"across": {"vacuum": z[f"{s}_Z"]}, "alpha": z[f"{s}_a"], "along": {}}
        if t["along"] is not None:                                      # read() picks these by the unit's number
            full = np.zeros((len(t["P"]), *z[f"{s}_Zxy"].shape[1:])), np.zeros((len(t["P"]), 2))
            full[0][t["inplane"]], full[1][t["inplane"]] = z[f"{s}_Zxy"], z[f"{s}_axy"]
            x[s]["along"], x[s]["alpha_xy"] = {"applied": full[0]}, full[1]
    return [read(x, sets)]


def right(r):
    return bool(max(abs(r["alpha along"]), abs(r["alpha across"])) <= BL.ALPHA
                and max(r["field along"], r["field across"]) <= BL.FIELD)


def water():
    """{(row, without or with an edge): (the seeds' mean, how many, right)}"""
    sets, eps, out = B.truths(), PR.load_truth()["eps_train"], {}
    for row, arms in WATER:
        for side, arm in arms.items():
            v = ours(side, sets) if arm == "ours" else learned(side, arm, sets, eps)
            if v:
                m = BL.mean_of(v)
                out[row, side == "both"] = m, len(v), right(m)
    return out


def hfo2():
    (T, B0), A, out = BL.truth(), BL.arms(), {}
    T = {u: T[u] for u in BL.SETS["new"] if u in T}
    sheet = BL.mean_of([BL.score(T, B0, x) for x in A["by hand", "-"]])
    after = [(f"{row}, told eps_inf", arm) for row, arm in HFO2[:2]]
    A.update({(f"{arm}, told", side): x for (arm, side), x in BL.arms(True).items()})
    for row, arm in (*HFO2, *after):
        for side in ("bulk", "thin"):
            x = A.get((arm + ", told" * ((row, arm) in after), side))
            if x:
                m = BL.mean_of([BL.score(T, B0, y) for y in x])
                out[row, side == "thin"] = m, len(x), BL.right(m, sheet)
    return out


def table(title, R):
    L = ["", title, f"{'':42s}{'edge':>5s}{'seeds':>6s}{'alpha along':>12s}{'across':>8s}{'field along':>12s}"
                    f"{'across':>8s}{'told':>7s}{'right':>7s}"]
    for (row, edge), (r, n, ok) in R.items():
        v = [format(r[c], f) if c in r else "-" for c, f in zip(COLUMNS, ("+.0f", "+.0f", ".3f", ".3f", ".3f"))]
        L.append(f"{row:42s}{'yes' if edge else 'no':>5s}{n:6d}{v[0]:>12s}{v[1]:>8s}{v[2]:>12s}{v[3]:>8s}{v[4]:>7s}"
                 f"{'yes' if ok else 'no':>7s}")
    return L


def scales(Z, true, eps, eps_true, one_step):
    """{what a model has learned in the bulk}: Z and true (cells, 3, n, 3), eps (cells,) of the model and DFT."""
    s = float((Z * true).sum() / (true ** 2).sum())                                  # the model's Z over DFT's
    left = float(np.sqrt((((Z * true).sum() / (Z ** 2).sum() * Z - true) ** 2).sum() / (true ** 2).sum()))
    m = len(Z)
    w = np.sqrt(2 - eps[:m]) if one_step else 1 / np.sqrt(eps[:m])                    # one step: sqrt(1 - chi)
    a, b = Z * w[:, None, None, None], true / np.sqrt(eps_true[:m])[:, None, None, None]
    return {"eps_inf": float(eps.mean()), "DFT": float(eps_true.mean()), "Z": s, "pattern left": left,
            "screened": float((a * b).sum() / (b ** 2).sum())}


def bulk_hfo2():
    C, out = np.load(HF.CELLS), {}
    for p in sorted(glob.glob(os.path.join(HF.PRED, "hf_*_s?.npz"))):
        z = np.load(p)
        i, k = z["cell_index"], len(z["cell_Z"])
        true, hf = C["Z"][i[:k]], C["hf"][i[0]]
        Z = z["cell_Z"] - z["cell_Z"].mean(2, keepdims=True)
        Z = Z * (-1 if np.mean([Z[:, c][:, ~hf, c].mean() for c in range(3)]) > 0 else 1)
        out[os.path.basename(p)[:-4]] = scales(Z, true, 1 + z["cell_chi"], np.trace(C["eps"][i], axis1=1, axis2=2) / 3,
                                               not bool(z["together"]))
    return out


def bulk_water():
    T, out = IR.truths(), {}
    true = PR.truth_field(T["both"]) / PR.FIELD_V_A
    eps = np.trace(np.asarray(T["both"]["eps_inf"], float), axis1=1, axis2=2) / 3
    for p in sorted(glob.glob(os.path.join(OC.OUT, "mace", "fs_*_stagetwo.npz"))):
        name, z = B.name_of(p), np.load(p)
        if name.split("_")[2] not in ("uiun", "uiunf", "uiunsc", "uiunscf", "uiunscfe"):
            continue
        one, (_, chi) = B.kind_of(name) == "", B.liquid(z)
        Z = np.asarray(IR.quantities(name, z, T)["dF"], float) / PR.FIELD_V_A
        if one:                                                         # the recipe's factor off again
            Z = Z / np.sqrt(PR.load_truth()["eps_train"] / (1 + chi))
        out[name] = scales(Z, true, np.full(len(true), 1 + chi), eps, one)
    return out


def main():
    os.chdir(REPO)
    G = {"water": water(), "HfO2": hfo2()}
    L = ["Every experiment on surfaces that no training has seen (scripts/grid.py says what is what)",
         *table("water, eight slabs and twelve films", G["water"]), *table("HfO2, eight blind films", G["HfO2"])]
    S = {"water": bulk_water(), "HfO2": bulk_hfo2()}
    L += ["", "what the trainings have learned, in the bulk (1 = DFT)",
          f"{'':26s}{'eps_inf':>8s}{'DFT':>7s}{'Z':>8s}{'screened Z':>12s}{'Z, one factor off: left':>25s}"]
    for m, x in S.items():
        L += [f"{n:26s}{r['eps_inf']:8.2f}{r['DFT']:7.2f}{r['Z']:8.3f}{r['screened']:12.3f}{r['pattern left']:25.3f}"
              for n, r in x.items()]
    open(OUT + ".txt", "w").write("\n".join(L) + "\n")
    json.dump({"grid": {m: {f"{row}, {'with' if e else 'without'} an edge": {**r, "seeds": n, "right": ok}
                            for (row, e), (r, n, ok) in x.items()} for m, x in G.items()}, "bulk": S},
              open(OUT + ".json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
