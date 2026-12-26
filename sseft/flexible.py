"""
Flexible water in the harness (Phase B, step 3; notes/phase-b-flex.md section 6), on top of model.py unchanged.

The rigid model's site model enters the energy through a padded batch element's pins (water.pin_rigid_site_model):
charges on the atoms b["pin_q_site"] (O, H, H), one virtual site per molecule at b["vs_w"] @ positions, TTM's M-site at
r_O + gamma/2 (r_H1 + r_H2 - 2 r_O), with charge b["vs_q"].  Here those charges become functions of the positions,
from the monomer's frozen surfaces (sseft.monomer.MonomerSurfaces): every water molecule's H1, H2 and M charges are the
surfaces' at its own geometry (r1, r2, theta), none on O, and the M-site at the surfaces' gamma.  They are computed
inside the JAX function of the positions that model.energy_single is called with,

    E(x) = model.energy_single(params, rung, {**b, "positions": x, "pin_q_site": q(x), "vs_q": q_M(x)}),

so that the forces carry the charge-flux terms -dE/dq . dq/dx by autodiff.  The charges are read on whole molecules
(periodic.make_whole on pad_batch's grouping in a cell), as the model's own virtual sites are.

The energies.  model.energy_single is the interaction E(all) - sum_f E(fragment f alone), each molecule alone at its
own geometry and with its own charges (open, in a cell: _periodic_interaction).  Whatever the model does inside one
molecule -- E_0's site energies of its own atoms, its own sites' band energy, its own response -- cancels, at every
geometry: E_0 is strictly intermolecular as it stands (the design's "E_0 made intermolecular").  The monomer's own
energy E1 therefore comes from outside, the surface's:

    total = interaction + sum_molecules E1(r1, r2, theta)          (total_energy; E1 relative to the fit's e_ref)

and a reference's total energies are split the same way into the interaction labels the harness trains on
(flexible_labels): E_total - sum_molecules [E1(geometry) + e0], e0 the reference's monomer zero (the fit's e_ref when
the totals and the fit are the same reference; another code's own monomer at one geometry otherwise).

Water molecules are the fragments of three atoms O, H, H in that order (water.water_structure's layout); any other
fragment (an ion) keeps its pinned charges.  Units: atomic (bohr, hartree, e), the harness's.

alpha(geometry) (v0.0.55, 19 Dec; notes/phaseb-registration.md's addendum arm).  The read-out's local polarisabilities
were learned on rigid water, so how a molecule's own polarisability moves with its geometry is whatever the read-out's
intramolecular pairs extrapolate to.  With surfaces made by with_alpha_geometry, every water molecule's local
polarisabilities get a correction (model.py's b["C_add"], shared equally by its three atoms) that replaces that
extrapolation by the surface's alpha:

    delta(p) = [alpha_surf(p) - alpha_lone(p)] - [alpha_surf(p0) - alpha_lone(p0)],

alpha_lone the read-out's own polarisability of the molecule alone (the sum of its atoms' order-0 tensors from its
intramolecular pairs: within a fragment the induced dipoles do not couple), p0 the rigid geometry in the molecule's own
frame.  So the molecule's polarisability is the read-out's at the rigid geometry, its environment terms included, plus
the surface's change with the geometry; at the rigid geometry delta is zero and the model is the one without it.  Both
terms turn with the molecule, so delta does; it depends on the parameters (the read-out), so the batch needs them
(flexible_batch's params, rung).  The forces carry d delta / dx, the response's share of the flux: in a field, the
term -E_ext . delta(x) . E_loc moves the atoms, the liquid's Born-charge enhancement along O-H.

The monomer's polarisability alone (v0.0.58, 24 Dec; notes/transfer-registration.md).  with_alpha_geometry(surfaces,
whole=True) gives delta(p) = alpha_surf(p) - alpha_lone(p): every molecule's own polarisability is the surface's, and
what is left of the read-out is its environment terms.  With a read-out that is zero (bandfields.init_readout_species's
start) nothing is: the response is one molecule's DFT polarisability, coupled, with no fitted number in it.
"""
import numpy as np
import jax
import jax.numpy as jnp

from . import model as M, periodic as PB, monomer as MO, water as W

_SAFE = MO.place(MO.R0, MO.R0, MO.THETA0)[0]        # a finite geometry where a fragment is not a water molecule


# ---------------------------------------------------------------- the molecules ----------------------------------
def molecules(b):
    """(idx (F, 3) int, on (F,) bool): every fragment's first three atoms (O, H1, H2) and whether it is a water molecule
    present here -- from pad_batch's grouping where it exists (a batch with a cell), from frag_mask otherwise."""
    if "frag_atoms" in b:
        if b["frag_atoms"].shape[-1] < 3:
            return None, None
        idx = b["frag_atoms"][:, :3]
        n = jnp.sum(b["frag_atoms_mask"], axis=1)
    else:
        fm = b["frag_mask"]
        if fm.shape[-1] < 3:
            return None, None
        idx = jnp.argsort(jnp.where(fm, 0, 1), axis=1, stable=True)[:, :3]     # each fragment's atoms, in order
        n = jnp.sum(fm, axis=1)
    Z = b["numbers"][idx]
    on = (n == 3) & (Z[:, 0] == 8) & (Z[:, 1] == 1) & (Z[:, 2] == 1) & jnp.all(b["mask"][idx], axis=1)
    return idx, on


def whole(b, x):
    """the positions with every fragment whole (a no-op for an open structure)."""
    if "frag_atoms" in b:
        return PB.make_whole(x, b["atom_frag"], b["frag_atoms"], b["cell"])
    return x


def _geometries(b, x):
    """(F, 3, 3) every water molecule's atoms, whole; a finite stand-in where a fragment is not one (so that nothing
    there, the gradient included, is NaN)."""
    idx, on = molecules(b)
    if idx is None:                                       # no fragment of three atoms anywhere in the batch
        return None, None, None
    p = whole(b, x)[idx]
    return jnp.where(on[:, None, None], p, jnp.asarray(_SAFE, x.dtype)), idx, on


# ---------------------------------------------------------------- the charges and E1 -------------------------------
def site_charges(surfaces, b, x):
    """(q_site (N,), vs_q (V,)): the batch element's site-model charges at positions x -- every water molecule's
    surfaces' charges on its O (none), H1 and H2 and on its virtual site, the other fragments' pins unchanged."""
    q0, v0 = b["pin_q_site"], b["vs_q"]
    p, idx, on = _geometries(b, x)
    if idx is None:
        return q0, v0
    q = surfaces.charges(p)
    if charge_flux(surfaces) is not None:                                  # v0.0.56: the H-bond charge flux
        q = q + hbond_charge_flux(surfaces, p, on, b["cell"])
    q = q * on[:, None].astype(x.dtype)                                    # (F, 4): O, H1, H2, M
    flat = idx.reshape(-1)
    hit = jnp.zeros_like(q0).at[flat].add(jnp.repeat(on, 3).astype(x.dtype))
    upd = jnp.zeros_like(q0).at[flat].add(q[:, :3].reshape(-1))             # padding fragments add zeros
    q_site = jnp.where(hit > 0.5, upd, q0)
    vfm = b["vs_frag_mask"].astype(x.dtype)                                # (F, V)
    v_on = (on.astype(x.dtype) @ vfm) > 0.5
    vs_q = jnp.where(v_on, q[:, 3] @ vfm, v0)
    return q_site, vs_q


def monomer_energies(surfaces, b, x=None):
    """(F,) every water molecule's E1 (hartree, relative to the fit's e_ref), zero for any other fragment."""
    x = b["positions"] if x is None else x
    p, idx, on = _geometries(b, x)
    if idx is None:
        return jnp.zeros(b["frag_mask"].shape[0], x.dtype)
    return jnp.where(on, surfaces.energy(p), 0.0)


def n_water(b):
    _, on = molecules(b)
    return jnp.zeros((), jnp.int32) if on is None else jnp.sum(on)


def flexible_batch(b, surfaces, x=None, params=None, rung=None):
    """the batch element at positions x (default its own) with the site-model charges the surfaces give there; with
    alpha(geometry) on (with_alpha_geometry), also every water's polarisability correction (C_add), which needs the
    parameters and the rung."""
    x = b["positions"] if x is None else x
    q_site, vs_q = site_charges(surfaces, b, x)
    out = {**b, "positions": x, "pin_q_site": q_site, "vs_q": vs_q}
    if alpha_geometry(surfaces):
        if params is None or rung is None:
            raise ValueError("alpha(geometry) needs the parameters and the rung (flexible_batch's params, rung)")
        out["C_add"] = alpha_correction(params, rung, surfaces, b, x)
    return out


# ---------------------------------------------------------------- alpha(geometry) (v0.0.55) -----------------------
def with_alpha_geometry(surfaces, whole=False):
    """a copy of the surfaces with alpha(geometry) on: every energy and force function here then adds each water's
    polarisability correction (alpha_correction).  whole (v0.0.58): the molecule's own polarisability is the surface's
    at every geometry, the rigid one included, whatever the read-out gives a lone molecule."""
    import copy
    s = copy.copy(surfaces)
    s.alpha_geometry = True
    s.alpha_whole = bool(whole)
    if "alpha" not in surfaces.fit:
        raise ValueError("alpha(geometry) needs the surfaces' alpha")
    return s


def alpha_geometry(surfaces):
    return bool(getattr(surfaces, "alpha_geometry", False))


def rigid_in_frame(p):
    """(F, 3, 3): the rigid monomer (MO.R0, MO.THETA0) in each molecule's own frame, its O at the molecule's O."""
    eb, ep, _ = MO.frame(p)
    c, s = np.cos(0.5 * MO.THETA0), np.sin(0.5 * MO.THETA0)
    O = p[..., 0, :]
    return jnp.stack([O, O + MO.R0 * (c * eb + s * ep), O + MO.R0 * (c * eb - s * ep)], axis=-2)


_WATER_Z = np.array([8, 1, 1])


def readout_lone_alpha(params, rung, p):
    """(F, 3, 3) bohr^3: the read-out's polarisability of each molecule (F, 3, 3) bohr alone -- the sum of its atoms'
    order-0 local polarisabilities from its own pairs (bandfields.response_energy_pair's C; within a fragment the
    induced dipoles do not couple, so a lone molecule's response is that sum).  The pair read-out with species
    embeddings (Rung.bf_species), the form the recipe's is."""
    from . import bandfields as BF
    from .structure import pair_geometry
    if not (rung.band_fields >= 0 and rung.readout == "pair" and rung.bf_species):
        raise ValueError("alpha(geometry) is set up for the pair read-out on species embeddings")
    cfg = rung.e0
    l_bf = rung.bf_l if rung.bf_l > 0 else rung.l1
    Z = jnp.asarray(_WATER_Z)
    s_ro = params["readout"]["embed"][Z]
    mask = jnp.ones(3, bool)
    dt = p.dtype
    E0, G0, H0 = jnp.zeros((3, 3), dt), jnp.zeros((3, 3, 3), dt), jnp.zeros((3, 3, 3, 3), dt)

    def one(x):
        D, r, pm = pair_geometry(x, mask)
        _, C = BF.response_energy_pair(params["readout"], cfg, rung.band_fields, s_ro, r, D, pm, mask, E0, G0, H0, l_bf,
                                       E_ref=rung.bf_E_ref, e_scale=BF.SPECIES_UNIT, tensor=True)
        return jnp.sum(C, axis=0)
    return jax.vmap(one)(p)


def alpha_correction(params, rung, surfaces, b, x):
    """(N, 3, 3) bohr^3: every water molecule's delta (module docstring) shared equally by its three atoms; zero on
    any other atom."""
    p, idx, on = _geometries(b, x)
    N = x.shape[0]
    if idx is None:
        return jnp.zeros((N, 3, 3), x.dtype)
    d = surfaces.alpha(p) - readout_lone_alpha(params, rung, p)
    if not getattr(surfaces, "alpha_whole", False):                          # the read-out's at the rigid geometry kept
        p0 = rigid_in_frame(p)
        d = d - (surfaces.alpha(p0) - readout_lone_alpha(params, rung, p0))
    d = jnp.where(on[:, None, None], d, 0.0) / 3.0
    return jnp.zeros((N, 3, 3), x.dtype).at[idx.reshape(-1)].add(jnp.repeat(d, 3, axis=0))


# ---------------------------------------------------------------- the H-bond charge flux (v0.0.56) -----------------
def with_charge_flux(surfaces, gamma, on_A=5.0, off_A=6.0, c0=0.0):
    """a copy of the surfaces with the hydrogen-bond charge flux on (after B2a's reading: the liquid's Born charge
    along O-H, VASP's +0.78 e against the gas-phase surface's +0.16, tracks each H's hydrogen bond).  Each H gets

        dq_H = (r_OH - R0) * sum_k gamma[k] * E_par^(k+1),       the M site -(dq_H1 + dq_H2),

    E_par the field along its O-H at the H from the other molecules' surface charges (hbond_field), so every molecule
    stays neutral and nothing is self-consistent.  It is a permanent charge: the external field acts on it through
    Rung.field_on_permanent, so d dq / dx enters the Born charges, and the clamped-nuclei polarisability is unchanged.
    gamma in e / (bohr au^k); on_A, off_A the taper of each source molecule's weight on its O's distance to the H (A).

    c0 (v0.0.59, 26 Dec 2026; notes/interface-comparison.md section 2), e / au: dq_H gets c0 E_par as well, the flux at the
    bond's own length r_OH = R0, of which gamma's linear term is the change with the length."""
    import copy
    s = copy.copy(surfaces)
    s.charge_flux = {"gamma": [float(g) for g in np.atleast_1d(gamma)], "on": float(on_A) / 0.529177210903,
                     "off": float(off_A) / 0.529177210903, "c0": float(c0)}
    return s


def charge_flux(surfaces):
    return getattr(surfaces, "charge_flux", None)


def _taper(r, on, off):
    x = jnp.clip((r - on) / (off - on), 0.0, 1.0)
    return 0.5 * (1.0 + jnp.cos(jnp.pi * x))


def hbond_field(surfaces, p, on, cell):
    """(F, 2) the field (au) along each water's two O-H bonds at their H atoms from every other water's surface charges
    (O, H1, H2, M), each other molecule taken whole at the image of its O nearest the H and weighted by
    _taper(r(H...O)); p (F, 3, 3) whole molecules (bohr), on (F,) which are water, cell (3, 3) bohr (1e6 when open)."""
    cf = charge_flux(surfaces)
    q = surfaces.charges(p) * on[:, None].astype(p.dtype)                    # (G, 4)
    X = surfaces.sites(p)                                                    # (G, 4, 3)
    O, H = p[:, 0], p[:, 1:3]                                                # (F, 3), (F, 2, 3)
    u = H - O[:, None]
    u = u / jnp.linalg.norm(u, axis=-1, keepdims=True)
    d0 = H[:, :, None, :] - O[None, None, :, :]                              # (F, 2, G, 3): H - O_g
    dmi = d0 - jnp.round(d0 @ jnp.linalg.inv(cell)) @ cell                   # to O_g's nearest image
    F_, G = p.shape[0], p.shape[0]
    other = (~jnp.eye(F_, dtype=bool))[:, None, :] & on[None, None, :] & on[:, None, None]      # (F, 1|2, G)
    other = jnp.broadcast_to(other, (F_, 2, G))
    w = _taper(jnp.sqrt(jnp.sum(dmi * dmi, -1) + 1e-30), cf["on"], cf["off"]) * other           # (F, 2, G)
    dv = (H[:, :, None, None, :] - X[None, None, :, :, :]) - (d0 - dmi)[:, :, :, None, :]      # (F, 2, G, 4, 3)
    safe = other[..., None, None]
    dv = jnp.where(safe, dv, 1.0)                                            # no 0/0 on a molecule's own sites
    r3 = jnp.sum(dv * dv, -1) ** 1.5
    E = jnp.sum((w[..., None] * q[None, None, :, :] / r3)[..., None] * dv, axis=(2, 3))         # (F, 2, 3)
    return jnp.sum(E * u, -1)


def hbond_charge_flux(surfaces, p, on, cell):
    """(F, 4) the charge flux's charges on O, H1, H2, M (zero on O; neutral by molecule)."""
    g = charge_flux(surfaces)["gamma"]
    Ep = hbond_field(surfaces, p, on, cell)                                  # (F, 2)
    r = jnp.linalg.norm(p[:, 1:3] - p[:, :1], axis=-1)                       # (F, 2)
    dq = (r - MO.R0) * sum(gk * Ep ** (k + 1) for k, gk in enumerate(g))
    c0 = charge_flux(surfaces).get("c0", 0.0)
    if not (isinstance(c0, float) and c0 == 0.0):                            # v0.0.59 (traced in a fit)
        dq = dq + c0 * Ep
    return jnp.stack([jnp.zeros_like(dq[:, 0]), dq[:, 0], dq[:, 1], -(dq[:, 0] + dq[:, 1])], axis=-1)


# ---------------------------------------------------------------- the energies ------------------------------------
def interaction_energy(params, rung, b, surfaces):
    """model.energy_single on the flexible charges: (the interaction energy (hartree), aux)."""
    _check_concrete(b, surfaces, rung)
    return M.energy_single(params, rung, flexible_batch(b, surfaces, params=params, rung=rung))


def flexible_energy_forces(params, rung, b, surfaces):
    """the interaction energy (hartree) and its forces (N, 3) (hartree/bohr), the charge flux included."""
    _check_concrete(b, surfaces, rung)

    def e(x):
        return M.energy_single(params, rung, flexible_batch(b, surfaces, x, params, rung))[0]
    E, g = jax.value_and_grad(e)(b["positions"])
    return E, -g * b["mask"][:, None]


def total_energy(params, rung, b, surfaces, absolute=False):
    """interaction + sum_molecules E1 (hartree): the structure's energy relative to its molecules each at the fit's
    e_ref; absolute=True adds n_water e_ref, the reference's own zero (what flexible_labels takes off)."""
    E = interaction_energy(params, rung, b, surfaces)[0] + jnp.sum(monomer_energies(surfaces, b))
    return E + n_water(b) * surfaces.e_ref if absolute else E


def total_energy_forces(params, rung, b, surfaces, absolute=False):
    """total_energy and its forces (N, 3): the interaction's and -grad sum E1."""
    E, F = flexible_energy_forces(params, rung, b, surfaces)
    E1, g1 = jax.value_and_grad(lambda x: jnp.sum(monomer_energies(surfaces, b, x)))(b["positions"])
    E = E + E1
    if absolute:
        E = E + n_water(b) * surfaces.e_ref
    return E, F - g1 * b["mask"][:, None]


def energy_forces(params, rung, batch, surfaces, total=False):
    """batched: energies (B,), forces (B, N, 3); the interaction's, or total=True the totals (relative)."""
    f = total_energy_forces if total else flexible_energy_forces
    return jax.vmap(lambda bb: f(params, rung, bb, surfaces))(batch)


# ---------------------------------------------------------------- structures and labels (NumPy) -----------------
def whole_molecules(pos, cell=None):
    """(n, 3, 3) the molecules (O, H, H) of a water structure (3n, 3), each H at its image nearest its O."""
    p = np.asarray(pos, float).reshape(-1, 3, 3).copy()
    if cell is not None:
        cell = np.asarray(cell, float)
        d = p[:, 1:] - p[:, :1]
        p[:, 1:] = p[:, :1] + d - np.round(d @ np.linalg.inv(cell)) @ cell
    return p


def pin_flexible_site_model(structs, surfaces, K=8, omega0=0.3, alpha=True, dispersion=None):
    """pin the flexible site model's frame on water structures (O, H, H per molecule; open or periodic): the rigid
    model's layout (water.pin_rigid_site_model: one virtual site per molecule at the surfaces' gamma, the dispersion
    pins), with each molecule's charges the surfaces' at its geometry -- so that the rigid path (model.energy_single
    on the pins) gives the flexible energy at these positions, the flux aside -- and the atoms' "q" their O/H
    equivalents."""
    had_q = ["q" in s.pinned for s in structs]
    W.pin_rigid_site_model(structs, [0.0, 0.5, 0.5, -1.0], surfaces.gamma, K, omega0, alpha=alpha,
                           dispersion=dispersion)
    g = surfaces.gamma
    for s, keep_q in zip(structs, had_q):
        mol = whole_molecules(s.positions, s.cell if s.pbc else None)
        q = np.asarray(surfaces.charges(mol))                               # (n, 4)
        s.pinned["q_site"] = q[:, :3].reshape(-1)
        s.pinned["vsite_q"] = q[:, 3].copy()
        if not keep_q:
            s.pinned["q"] = np.concatenate([W.oh_equivalent_charges(qi, g) for qi in q])
    return structs


def check_batch(b, surfaces, rung=None):
    """raise unless a (single, unbatched) batch element carries the flexible site model's frame: every water fragment's
    one virtual site at the surfaces' gamma on its own O, H1, H2 (TTM's construction); and the rung reads a site
    model."""
    if rung is not None and not rung.msites:
        raise ValueError("the flexible charges enter through the site model: the rung needs msites")
    if "vs_w" not in b:
        raise ValueError("no site model in the batch: pin_flexible_site_model first")
    bb = {k: np.asarray(v) for k, v in b.items()}
    idx, on = (np.asarray(a) for a in molecules({k: jnp.asarray(v) for k, v in bb.items()}))
    g = surfaces.gamma
    for f in np.flatnonzero(on):
        sites = np.flatnonzero(bb["vs_frag_mask"][f] & bb["vs_mask"])
        if len(sites) != 1:
            raise ValueError(f"fragment {f}: {len(sites)} virtual sites, not one (the M-site)")
        w = bb["vs_w"][sites[0]]
        want = np.zeros_like(w)
        want[idx[f]] = [1.0 - g, 0.5 * g, 0.5 * g]
        if np.max(np.abs(w - want)) > 1e-12:
            raise ValueError(f"fragment {f}: its virtual site is not the M-site at the surfaces' gamma {g}")


def _check_concrete(b, surfaces, rung):
    """check_batch on a concrete element (skipped under jit or vmap, where it was built by the same code)."""
    try:
        np.asarray(b["positions"])
    except jax.errors.TracerArrayConversionError:
        return
    if np.ndim(b["positions"]) != 2:
        return
    check_batch(b, surfaces, rung)


def flexible_labels(E_total_reference, positions, surfaces, cells=None, monomer=None, outside="raise"):
    """a reference's total energies of flexible water structures (hartree) as the interaction labels the harness trains
    on: E_total - sum_molecules [E1(geometry) + e0].  positions: (S, 3n, 3) or a list of (3n_s, 3), bohr, O H H per
    molecule; cells: None or one (3, 3) bohr per structure (None for an open one), to make the molecules whole.

    e0 is the reference's energy of a monomer at E1's zero, so the monomer must be the totals' own reference (the same
    functional, basis or code and D3 variant as the fit).  monomer=None: the fit's e_ref (the totals from the fit's
    reference, e.g. PySCF's clusters at A1's settings).  monomer=(E_m, pos_m): the totals' code's own monomer energy at
    one geometry (3, 3) bohr, e0 = E_m - E1(pos_m) -- E1's shape the fit's, its zero the code's (A1's cells: VASP,
    against a PySCF fit; flex_monomer.py vasp-read checks the shape).  outside: "raise" if a molecule lies outside the
    fit's range, "nan" to give such a structure NaN, "keep" to extrapolate."""
    E = np.atleast_1d(np.asarray(E_total_reference, float))
    P = list(positions) if not isinstance(positions, np.ndarray) or positions.ndim == 3 else [positions]
    if len(P) != len(E):
        raise ValueError(f"{len(E)} energies and {len(P)} structures")
    C = [None] * len(P) if cells is None else list(cells)
    if monomer is None:
        e0 = surfaces.e_ref
    else:
        E_m, pos_m = monomer
        e0 = float(E_m) - float(surfaces.energy(jnp.asarray(np.asarray(pos_m, float).reshape(3, 3))))
    out = np.zeros(len(E))
    for k, (e, p, c) in enumerate(zip(E, P, C)):
        mol = whole_molecules(p, c)
        inside = bool(np.all(surfaces.in_range(mol)))
        if not inside and outside == "raise":
            raise ValueError(f"structure {k}: a molecule outside the fit's range (outside='nan' or 'keep')")
        out[k] = e - float(np.sum(np.asarray(surfaces.energy(mol)))) - len(mol) * e0
        if not inside and outside == "nan":
            out[k] = np.nan
    return out
