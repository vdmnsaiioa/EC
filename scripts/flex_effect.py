#!/usr/bin/env python
"""flex_effect.py -- Phase B's effect sizes before the registration (notes/phaseb-registration.md section 7), from
training data and committed results only, never a test label (19 Dec 2026).

    python scripts/flex_effect.py [--md data/e4/flex/md_n64_s0.npz] [--out results/flex_data/effect_sizes.json]
    python scripts/flex_effect.py --readout --out results/flex_data/effect_readout.json     # Niflheim: the base run

1. alpha's dependence on the geometry: over every molecule of every bead of every frame of a training run of the
   sampler (q-TIP4P/F, 32 beads, 300 K), the revPBE0 surfaces' alpha_iso and |mu| against the rigid E4 geometry's.
   The flexible read-out's alpha is the species' (geometry-blind), so this is its expected shortfall on T2 and T3a.
2. The monomer's Born charges from the surfaces at the rigid geometry: the fixed charges' (no flux) against the
   dipole surface's (with the charge flux), per element and along the O-H bond; the field's atomic forces at 0.03 V/A
   in random orientations, split into rigid-body and intramolecular parts (mass-weighted projection).
3. The liquid's (T5's dry run, results/e4_a2/t5_dry_all/read.json: A1's training cell 0 at 0.03 V/A along z): its
   atomic, net and torque rms; the rigid-body share estimated from its net force and torque rms (isotropic, at the
   rigid geometry) and the intramolecular rest.
4. d alpha / d r_OH along the bond, and what it adds to H's Born charge along O-H in a local field along the bond:
   the mechanism alpha(geometry) would bring.
5. T1's construction on the training run (t1_pairs): how far the rigid geometry's charges miss the far field of
   flexible clusters, and how well a mean of 8 pairs is conditioned.
NumPy and JAX on CPU, a few minutes.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

FIT = "results/flex/fit_revpbe0.json"
DRY = "results/e4_a2/t5_dry_all/read.json"
BOHR = 0.529177210903                                   # A
EV = 27.211386245988                                    # eV per hartree
V_A_PER_AU = 51.42206747632595
MASS = np.array([15.999, 1.008, 1.008])
FIELD_V_A = 0.03


def rigid_projection(F, X):
    """the rigid-body part of atomic forces F (3, 3) on a molecule at X (3, 3) A: the mass-weighted projection that
    keeps its net force and its torque about the centre of mass."""
    M = MASS.sum()
    r = X - (MASS[:, None] * X).sum(0) / M
    I = sum(m * (r_ @ r_ * np.eye(3) - np.outer(r_, r_)) for m, r_ in zip(MASS, r))
    w = np.linalg.solve(I, np.cross(r, F).sum(0))
    return MASS[:, None] * F.sum(0) / M + MASS[:, None] * np.cross(w, r)


def _rms(x):
    return float(np.sqrt(np.mean(np.square(np.asarray(x, float)))))


def geometry_alpha(S, md, cap=None):
    import jax.numpy as jnp
    from sseft import monomer as MO
    d = np.load(md, allow_pickle=False)
    B = np.asarray(d["beads"], float)                                   # (frames, beads, n, 3, 3) A
    p = B.reshape(-1, 3, 3) / BOHR
    if cap:
        p = p[:cap]
    x0 = jnp.asarray(MO.place(MO.R0, MO.R0, MO.THETA0)[0])
    a0 = float(jnp.trace(S.alpha(x0)) / 3)
    m0 = float(jnp.linalg.norm(S.dipole(x0)))
    a, m = [], []
    for k in range(0, len(p), 4096):
        q = jnp.asarray(p[k:k + 4096])
        a.append(np.asarray(jnp.trace(S.alpha(q), axis1=-2, axis2=-1) / 3))
        m.append(np.asarray(jnp.linalg.norm(S.dipole(q), axis=-1)))
    ra, rm = np.concatenate(a) / a0, np.concatenate(m) / m0
    st = lambda v: {"mean": float(v.mean()), "sd": float(v.std()), "min": float(v.min()), "max": float(v.max())}  # noqa
    return {"md": md, "molecules": int(len(ra)), "alpha_iso_rigid_A3": a0 * BOHR ** 3,
            "alpha_iso_ratio": st(ra), "dipole_ratio": st(rm)}


def monomer_born(S, n=20000, seed=0):
    import jax
    import jax.numpy as jnp
    from sseft import monomer as MO
    x0 = MO.place(MO.R0, MO.R0, MO.THETA0)[0]
    Z = np.transpose(np.asarray(jax.jacfwd(S.dipole)(jnp.asarray(x0))), (1, 2, 0))   # (atom, force, field), e
    q = np.asarray(S.charges(jnp.asarray(x0)))
    g = S.gamma
    zfix = np.array([q[3] * (1 - g), q[1] + q[3] * g / 2, q[2] + q[3] * g / 2])        # M's charge on its atoms
    X = x0 * BOHR
    b = (X[1] - X[0]) / np.linalg.norm(X[1] - X[0])
    rng = np.random.default_rng(seed)
    E = FIELD_V_A / V_A_PER_AU
    out = {k: [] for k in ("flux", "flux_rigid", "flux_intra", "fixed_intra")}
    for _ in range(n):
        R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        Xr = X @ R.T
        e = np.zeros(3)
        e[rng.integers(3)] = E
        Zr = np.einsum("ij,ajk,lk->ail", R, Z, R)
        F = np.einsum("ajk,k->aj", Zr, e) * EV / BOHR                           # eV/A
        Fr = rigid_projection(F, Xr)
        F2 = zfix[:, None] * e[None, :] * EV / BOHR
        out["flux"].append(F); out["flux_rigid"].append(Fr); out["flux_intra"].append(F - Fr)
        out["fixed_intra"].append(F2 - rigid_projection(F2, Xr))
    dA = np.asarray(jax.jacfwd(S.alpha)(jnp.asarray(x0)))                      # (3, 3, atom, xyz) bohr^2
    da = float(b @ np.einsum("ijk,k->ij", dA[:, :, 1, :], b) @ b)
    return {"field_V_A": FIELD_V_A, "charges_O_H1_H2_M": q.tolist(), "gamma": g,
            "dipole_D": float(np.linalg.norm(np.asarray(S.dipole(jnp.asarray(x0)))) * BOHR / 0.20819434),
            "Z_iso_flux": {"O": float(np.trace(Z[0]) / 3), "H": float(np.trace(Z[1]) / 3)},
            "Z_iso_fixed": {"O": float(zfix[0]), "H": float(zfix[1])},
            "Z_H_along_OH": {"flux": float(b @ Z[1] @ b), "fixed": float(zfix[1])},
            "field_forces_eV_A": {"atomic_rms": _rms(out["flux"]), "rigid_rms": _rms(out["flux_rigid"]),
                                  "intra_rms": _rms(out["flux_intra"]), "fixed_charges_intra_rms": _rms(out["fixed_intra"])},
            "dalpha_OH_dr_OH_bohr2": da,
            "Z_H_along_OH_from_alpha_geometry": {f"E_loc_{E:.2f}_au": da * E for E in (0.02, 0.03, 0.04)}}


def liquid_share(n=20000, seed=1):
    from sseft import monomer as MO
    d = json.load(open(os.path.join(REPO, DRY)))
    fn, tq, at = d["net_rms_eV_A"], d["torque_rms_eV"], d["dF_rms_eV_A"]
    X = MO.place(MO.R0, MO.R0, MO.THETA0)[0] * BOHR
    rng = np.random.default_rng(seed)
    rr = []
    for _ in range(n):
        R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        Xr = X @ R.T
        r = Xr - (MASS[:, None] * Xr).sum(0) / MASS.sum()
        I = sum(m * (r_ @ r_ * np.eye(3) - np.outer(r_, r_)) for m, r_ in zip(MASS, r))
        w = np.linalg.solve(I, rng.normal(size=3) * tq)
        rr.append(MASS[:, None] * rng.normal(size=3) * fn / MASS.sum() + MASS[:, None] * np.cross(w, r))
    rig = _rms(rr)
    return {"source": DRY, "atomic_rms_eV_A": at, "net_rms_eV_A": fn, "torque_rms_eV": tq,
            "atomic_signal_over_noise": at / d["noise_dF_rms_eV_A"],
            "born_vs_field_run": d["forces_vs_born"]["Z_field_first"],
            "rigid_rms_estimate": rig, "intra_rms_estimate": float(np.sqrt(max(at ** 2 - rig ** 2, 0.0)))}


def t1_pairs(S, md, reps=60, seed=7):
    """T1's construction (flex_data.py cut-test's: 8 pairs of compact 8-molecule clusters, B turned at random, at 12,
    20 and 30 A between the closest atoms) on a training run, `reps` sets of 8 pairs: the permanent charges' E_AB
    (kcal/mol) with every molecule's surface charges at its own geometry, against the rigid geometry's charges on the
    same positions (the rigid recipe's site model). Per gap, over the sets: the rigid charges' rms relative error, A2a's
    relative error of the mean and the slope; and |mean| / rms of the reference, the conditioning of a mean of 8."""
    import jax.numpy as jnp
    import flex_data as FD
    from sseft import monomer as MO
    d = np.load(md, allow_pickle=False)
    W, L = np.asarray(d["beads"], float), float(d["box"])
    q0 = np.asarray(S.charges(jnp.asarray(MO.place(MO.R0, MO.R0, MO.THETA0)[0])))
    rng = np.random.default_rng(seed)
    kc = 332.0637                                                          # kcal/mol A / e^2

    def sites(M, flex):
        p = jnp.asarray(M.reshape(-1, 3, 3) / BOHR)
        q = np.asarray(S.charges(p)) if flex else np.broadcast_to(q0, (len(p), 4))
        return np.asarray(S.sites(p)).reshape(-1, 3) * BOHR, np.asarray(q).reshape(-1)

    def eab(A, B, flex):
        (sa, qa), (sb, qb) = sites(A, flex), sites(B, flex)
        return kc * np.sum(qa[:, None] * qb[None] / np.linalg.norm(sa[:, None] - sb[None], axis=-1))

    def draw():
        f, b = rng.integers(W.shape[0]), rng.integers(W.shape[1])
        return FD.make_cluster(W[f, b], L, int(rng.integers(W.shape[2])), FD.TEST_PAIRS["n"], True, rng).reshape(-1, 3)

    gaps = FD.TEST_PAIRS["gaps_A"]
    res = {g: {k: [] for k in ("rms_rel", "mean_rel", "slope", "mean_over_rms", "rms_kcal")} for g in gaps}
    for _ in range(reps):
        T, R = {g: [] for g in gaps}, {g: [] for g in gaps}
        for _ in range(FD.TEST_PAIRS["pairs"]):
            A, B = draw(), draw()
            B = (B - B.mean(0)) @ FD.random_rotation(rng).T
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            for g in gaps:
                Bg = FD.place_at_gap(A, B, u, g)
                T[g].append(eab(A, Bg, True)); R[g].append(eab(A, Bg, False))
        for g in gaps:
            t, m = np.array(T[g]), np.array(R[g])
            res[g]["rms_rel"].append(_rms(m - t) / _rms(t)); res[g]["mean_rel"].append(abs(m.mean() / t.mean() - 1))
            res[g]["slope"].append(float(m @ t / (t @ t))); res[g]["mean_over_rms"].append(abs(t.mean()) / _rms(t))
            res[g]["rms_kcal"].append(_rms(t))
    pct = lambda v: dict(zip(("p10", "p50", "p90"), np.percentile(v, [10, 50, 90]).tolist()))      # noqa: E731
    out = {"reps": reps, "by_gap": {}}
    for g in gaps:
        r = {k: np.array(v) for k, v in res[g].items()}
        out["by_gap"][f"{g:g}"] = {**{k: pct(v) for k, v in r.items()},
                                   "P_rms_rel_over_0.10": float(np.mean(r["rms_rel"] > 0.1)),
                                   "P_mean_rel_over_0.10": float(np.mean(r["mean_rel"] > 0.1))}
    return out


def readout_alpha(params, rung, S, md, cap=4096):
    """(Niflheim, --readout) what the trained read-out does with a molecule's own polarisability when its geometry
    moves, against the surface: over up to `cap` bead molecules of a training run, each molecule's polarisability alone
    from the read-out (sseft.flexible.readout_lone_alpha: ours, without alpha(geometry)) and from the surface, both
    relative to the same molecule at the rigid geometry in its frame; and each one's d alpha / d r_OH along the bond at
    the rigid geometry. The registered predictions for ours' T2 and T3a assumed the read-out's alpha does not follow
    the geometry; this measures it, on training data."""
    import jax
    import jax.numpy as jnp
    from sseft import flexible as FX
    from sseft import monomer as MO
    d = np.load(md, allow_pickle=False)
    p = jnp.asarray(np.asarray(d["beads"], float).reshape(-1, 3, 3)[:cap] / BOHR)
    p0 = FX.rigid_in_frame(p)
    iso = lambda a: jnp.trace(a, axis1=-2, axis2=-1) / 3                         # noqa: E731
    ro = np.asarray(iso(FX.readout_lone_alpha(params, rung, p)) / iso(FX.readout_lone_alpha(params, rung, p0)))
    su = np.asarray(iso(S.alpha(p)) / iso(S.alpha(p0)))
    x0 = jnp.asarray(MO.place(MO.R0, MO.R0, MO.THETA0))
    b = np.asarray(x0[0, 1] - x0[0, 0]) / float(jnp.linalg.norm(x0[0, 1] - x0[0, 0]))

    def along(f):
        dA = np.asarray(jax.jacfwd(lambda x: f(x)[0])(x0))[:, :, 0, 1, :]          # (3, 3, xyz) d alpha / d r_H1
        return float(b @ np.einsum("ijk,k->ij", dA, b) @ b)
    st = lambda v: {"mean": float(v.mean()), "sd": float(v.std())}               # noqa: E731
    return {"molecules": int(len(ro)), "readout_alpha_iso_ratio": st(ro), "surface_alpha_iso_ratio": st(su),
            "correlation": float(np.corrcoef(ro, su)[0, 1]),
            "readout_lone_alpha_iso_rigid_A3": float(iso(FX.readout_lone_alpha(params, rung, x0))[0]) * BOHR ** 3,
            "dalpha_OH_dr_OH_bohr2": {"readout": along(lambda x: FX.readout_lone_alpha(params, rung, x)),
                                      "surface": along(S.alpha)}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--md", default="data/e4/flex/md_n64_s0.npz", help="a training run of the sampler (seed < 100)")
    ap.add_argument("--fit", default=FIT)
    ap.add_argument("--cap", type=int, default=0, help="at most this many molecules (0: all)")
    ap.add_argument("--t1_reps", type=int, default=60, help="sets of 8 pairs for T1's conditioning (0: skip)")
    ap.add_argument("--readout", action="store_true", help="Niflheim: the trained read-out's own alpha against the "
                    "surface's (the base run of configs/flex_train.yaml); written to --out alone")
    ap.add_argument("--out", default="results/flex_data/effect_sizes.json")
    a = ap.parse_args()
    import jax
    jax.config.update("jax_enable_x64", True)
    from sseft import monomer as MO
    if "_s" in os.path.basename(a.md):
        s = int(os.path.basename(a.md).split("_s")[-1].split(".")[0])
        if s >= 100:
            raise SystemExit(f"{a.md}: a test seed; the effect sizes read training runs only")
    S = MO.MonomerSurfaces.load(a.fit)
    if a.readout:
        sys.path.insert(0, HERE)
        import flex_train as FT
        cfg = FT.load_config()
        bcfg, j18, a3, setup, params, _ = FT.base_run(cfg)
        rec = {"base": cfg["base"], "readout": readout_alpha(params, setup["rung_open"], S, a.md, a.cap or 4096)}
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(rec, open(a.out, "w"), indent=1)
        print(json.dumps(rec, indent=1))
        return
    rec = {"alpha_geometry": geometry_alpha(S, a.md, a.cap or None), "monomer": monomer_born(S),
           "liquid": liquid_share(), "t1_pairs": t1_pairs(S, a.md, a.t1_reps) if a.t1_reps else None}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(rec, open(a.out, "w"), indent=1)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
