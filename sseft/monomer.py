"""
Flexible water's monomer surfaces (Phase B; notes/phase-b-flex.md, 9 Dec 2026).

The flexible model keeps every long-range quantity a function of one molecule alone: a molecule flexes only through
its own internal coordinates, the two O-H lengths r1, r2 and the angle theta.  This module holds the isolated
molecule's three surfaces, fitted to a reference and then frozen:

  E1(r1, r2, theta)     the monomer's energy (hartree, relative to the fit's e_ref), the reference's own, so that an
                        isolated molecule vibrates as the reference's does
  q(r1, r2, theta)      charges on H1, H2 and an M-site at r_O + gamma/2 (r_H1 + r_H2 - 2 r_O), gamma fixed (TTM's
                        construction), none on O, and q_M = -(q_H1 + q_H2): neutral by construction.  Two charges and
                        two in-plane dipole components, so the reference's dipole fixes the charges at each geometry
                        exactly; the fit is a fit of the dipole surface (as TTM2-F's charges come from the
                        Partridge-Schwenke dipole surface)
  alpha(r1, r2, theta)  the molecular polarisability tensor (bohr^3) in the molecule's frame: the bisector b, the
                        in-plane perpendicular p and the normal n; by the plane's symmetry only bb, pp, nn and bp are
                        non-zero

Symmetry.  Swapping the two H atoms (r1 <-> r2) leaves E1 and alpha's diagonal in the frame unchanged, swaps q_H1 and
q_H2, and flips the sign of alpha_bp (the axis p flips).  Every surface is therefore built from polynomials that are
invariant under the swap -- all polynomials in s = y1 + y2, d2 = (y1 - y2)^2 and c = cos(theta) - cos(theta0) --
times 1 (the symmetric parts: E1, q_H1 + q_H2, alpha_bb, alpha_pp, alpha_nn) or times (y1 - y2) (the antisymmetric
parts: q_H1 - q_H2, alpha_bp).  y_i = 1 - exp(-beta (r_i - r0)) are Morse variables.  A part of degree D takes every
monomial s^a d2^b c^k with a + 2b + k <= D, i.e. every swap-invariant polynomial of degree D in (y1, y2, c); an
antisymmetric part of degree D takes (y1 - y2) times those of degree D - 1.  Each fit is linear least squares.

Units: atomic (bohr, hartree, e, e bohr, bohr^3), the harness's.  Positions (..., 3, 3), atoms O, H1, H2.  The
surfaces evaluate in JAX (float64), so forces, the charge-flux terms and the derivatives of the dipole and of alpha
(IR and Raman intensities) come by autodiff; the fits run in NumPy.
"""
import json
import math

import numpy as np
import jax
import jax.numpy as jnp

from .units import BOHR_PER_ANGSTROM

R0 = 0.9572 * BOHR_PER_ANGSTROM          # bohr: the expansion's centre (the rigid E4 monomer's), not a fitted minimum
THETA0 = math.radians(104.52)
BETA = 1.1                               # bohr^-1: the Morse variables' range (O-H's Morse exponent is about 1.2)
GAMMA_TTM = 0.426706882                  # TTM4-F's and MB-pol's M-site fraction; a fit records its own gamma
ALPHA_PARTS = ("bb", "pp", "nn", "bp")   # bp is the antisymmetric one


# ---- coordinates ----
def internal(pos, xp=jnp):
    """r1, r2 (bohr), cos(theta), and the O-H vectors d1, d2, of positions (..., 3, 3)."""
    pos = xp.asarray(pos)
    d1 = pos[..., 1, :] - pos[..., 0, :]
    d2 = pos[..., 2, :] - pos[..., 0, :]
    r1 = xp.sqrt(xp.sum(d1 * d1, axis=-1))
    r2 = xp.sqrt(xp.sum(d2 * d2, axis=-1))
    c = xp.sum(d1 * d2, axis=-1) / (r1 * r2)
    return r1, r2, c, d1, d2


def m_site(pos, gamma, xp=jnp):
    """the M-site r_O + gamma/2 (r_H1 + r_H2 - 2 r_O), (..., 3)."""
    pos = xp.asarray(pos)
    return pos[..., 0, :] + 0.5 * gamma * (pos[..., 1, :] + pos[..., 2, :] - 2.0 * pos[..., 0, :])


def frame(pos, xp=jnp):
    """the molecule's frame: e_b along the bisector of the two O-H directions, e_p in the plane perpendicular to it
    (from H2's side to H1's: it flips when the H atoms are swapped), e_n = e_b x e_p.  Each (..., 3)."""
    _, _, _, d1, d2 = internal(pos, xp)
    u1 = d1 / xp.sqrt(xp.sum(d1 * d1, axis=-1, keepdims=True))
    u2 = d2 / xp.sqrt(xp.sum(d2 * d2, axis=-1, keepdims=True))
    b = u1 + u2
    p = u1 - u2
    eb = b / xp.sqrt(xp.sum(b * b, axis=-1, keepdims=True))
    ep = p / xp.sqrt(xp.sum(p * p, axis=-1, keepdims=True))
    return eb, ep, xp.cross(eb, ep)


def variables(pos, consts, xp=jnp):
    """(s, d2, c, y1 - y2) of positions (..., 3, 3): the swap-invariant variables and the antisymmetric factor."""
    r1, r2, c, _, _ = internal(pos, xp)
    y1 = 1.0 - xp.exp(-consts["beta"] * (r1 - consts["r0"]))
    y2 = 1.0 - xp.exp(-consts["beta"] * (r2 - consts["r0"]))
    return y1 + y2, (y1 - y2) ** 2, c - math.cos(consts["theta0"]), y1 - y2


def powers(degree):
    """the exponents (a, b, k) of s^a d2^b c^k with a + 2b + k <= degree, in a fixed order."""
    return [(a, b, k) for a in range(degree + 1) for b in range(degree // 2 + 1) for k in range(degree + 1)
            if a + 2 * b + k <= degree]


def design(s, d2, c, pw, xp=jnp):
    """the monomials s^a d2^b c^k, (..., len(pw)).  Integer powers, so the gradients are finite at d2 = 0."""
    return xp.stack([s ** a * d2 ** b * c ** k for a, b, k in pw], axis=-1)


# ---- the frozen surfaces ----
class MonomerSurfaces:
    """the three surfaces of a fit (fit_surfaces' dict, or load()), evaluated in JAX on positions (..., 3, 3) in bohr."""

    def __init__(self, fit):
        self.fit = fit
        self.consts = {k: float(fit[k]) for k in ("r0", "theta0", "beta")}
        self.gamma = float(fit["gamma"])
        self.e_ref = float(fit["energy"]["e_ref"]) if "energy" in fit else 0.0
        self.pw = {}
        self.coef = {}
        for name, part in self._parts():
            self.pw[name] = [tuple(int(x) for x in t) for t in part["powers"]]
            self.coef[name] = jnp.asarray(np.asarray(part["coef"], float))

    def _parts(self):
        """the parts the fit holds (a fit of one surface alone evaluates that surface alone)."""
        f = self.fit
        if "energy" in f:
            yield "energy", f["energy"]
        if "energy_delta" in f:                             # v0.0.56: another code's E1 shape less this fit's
            yield "energy_delta", f["energy_delta"]
        if "dipole" in f:
            yield "q_sym", f["dipole"]["sym"]
            yield "q_anti", f["dipole"]["anti"]
        if "alpha" in f:
            for k in ALPHA_PARTS:
                yield "alpha_" + k, f["alpha"][k]

    def _poly(self, name, s, d2, c):
        return design(s, d2, c, self.pw[name]) @ self.coef[name]

    def energy(self, pos):
        """E1 (hartree) relative to e_ref, (...); with an energy_delta part (with_energy_delta), plus it."""
        s, d2, c, _ = variables(pos, self.consts)
        e = self._poly("energy", s, d2, c)
        if "energy_delta" in self.coef:
            e = e + self._poly("energy_delta", s, d2, c)
        return e

    def with_energy_delta(self, delta):
        """a copy whose E1 is this fit's plus `delta` ({powers, coef}: flex_monomer.py vasp-fit's, VASP's E1 shape less
        this fit's), the other surfaces unchanged.  v0.0.56."""
        fit = {**self.fit, "energy_delta": {"powers": delta["powers"], "coef": delta["coef"]}}
        out = type(self)(fit)
        for k, v in self.__dict__.items():                   # flags set on this copy (flexible.with_alpha_geometry ...)
            if k not in out.__dict__:
                setattr(out, k, v)
        return out

    def charges(self, pos):
        """(..., 4): the charges on O, H1, H2, M (e).  O carries none; their sum is zero at every geometry."""
        s, d2, c, a = variables(pos, self.consts)
        qs = self._poly("q_sym", s, d2, c)
        qa = a * self._poly("q_anti", s, d2, c)
        q1, q2 = 0.5 * qs + qa, 0.5 * qs - qa
        return jnp.stack([jnp.zeros_like(q1), q1, q2, -(q1 + q2)], axis=-1)

    def sites(self, pos):
        """(..., 4, 3): the charge sites O, H1, H2, M."""
        pos = jnp.asarray(pos)
        return jnp.concatenate([pos, m_site(pos, self.gamma)[..., None, :]], axis=-2)

    def dipole(self, pos):
        """(..., 3) e bohr: the charges' dipole (origin-independent: the molecule is neutral)."""
        return jnp.sum(self.charges(pos)[..., None] * self.sites(pos), axis=-2)

    def alpha(self, pos):
        """(..., 3, 3) bohr^3: the molecular polarisability tensor."""
        s, d2, c, a = variables(pos, self.consts)
        eb, ep, en = frame(pos)
        bb, pp, nn = (self._poly("alpha_" + k, s, d2, c) for k in ("bb", "pp", "nn"))
        bp = a * self._poly("alpha_bp", s, d2, c)
        o = lambda u, v: u[..., :, None] * v[..., None, :]          # noqa: E731
        return (bb[..., None, None] * o(eb, eb) + pp[..., None, None] * o(ep, ep) + nn[..., None, None] * o(en, en)
                + bp[..., None, None] * (o(eb, ep) + o(ep, eb)))

    def in_range(self, pos):
        """(...) bool: every coordinate inside the fit's data range (a structure outside it is flagged, not
        extrapolated)."""
        r1, r2, c, _, _ = internal(pos, np)
        th = np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
        (rl, rh), (tl, th_) = self.fit["range"]["r_bohr"], self.fit["range"]["theta_deg"]
        return (r1 >= rl) & (r1 <= rh) & (r2 >= rl) & (r2 <= rh) & (th >= tl) & (th <= th_)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.fit, f, indent=1)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f))


# ---- the fits (NumPy) ----
def _lstsq(A, y, w=None):
    """weighted linear least squares with the columns scaled to unit norm."""
    if w is not None:
        sw = np.sqrt(np.asarray(w, float))
        A, y = A * sw[:, None], y * sw
    scale = np.linalg.norm(A, axis=0)
    scale[scale == 0] = 1.0
    x, *_ = np.linalg.lstsq(A / scale, y, rcond=None)
    return x / scale


def consts_dict(r0=R0, theta0=THETA0, beta=BETA):
    return {"r0": float(r0), "theta0": float(theta0), "beta": float(beta)}


def fit_energy(pos, energy, degree, consts, weights=None, e_ref=None):
    """the energy part: e_ref (the data's lowest energy unless given) and the coefficients of E - e_ref."""
    e = np.asarray(energy, float)
    e_ref = float(e.min()) if e_ref is None else float(e_ref)
    s, d2, c, _ = variables(pos, consts, np)
    pw = powers(degree)
    coef = _lstsq(design(s, d2, c, pw, np), e - e_ref, weights)
    return {"degree": degree, "powers": pw, "coef": coef.tolist(), "e_ref": e_ref}


def charges_from_dipole(pos, dipole, gamma):
    """(n, 2): the H1 and H2 charges whose dipole, with q_M = -(q_H1 + q_H2) at the M-site and none on O, is closest to
    `dipole` (exact for a planar molecule's in-plane dipole), and (n,) the out-of-plane residual's norm."""
    pos = np.asarray(pos, float)
    M = m_site(pos, gamma, np)
    D = np.stack([pos[:, 1] - M, pos[:, 2] - M], axis=-1)                   # (n, 3, 2)
    q = np.stack([np.linalg.lstsq(Di, mi, rcond=None)[0] for Di, mi in zip(D, np.asarray(dipole, float))])
    res = np.linalg.norm(np.einsum("nij,nj->ni", D, q) - dipole, axis=-1)
    return q, res


def fit_dipole(pos, dipole, degree, consts, gamma, weights=None):
    """the charge parts, fitted to the dipoles directly: q_H1 = qs/2 + a qa, q_H2 = qs/2 - a qa (a = y1 - y2), so the
    dipole qs (D1 + D2)/2 + a qa (D1 - D2), D_i = r_Hi - r_M, is linear in both parts' coefficients."""
    pos = np.asarray(pos, float)
    s, d2, c, a = variables(pos, consts, np)
    M = m_site(pos, gamma, np)
    D1, D2 = pos[:, 1] - M, pos[:, 2] - M
    pw_s, pw_a = powers(degree), powers(max(degree - 1, 0))
    Bs, Ba = design(s, d2, c, pw_s, np), design(s, d2, c, pw_a, np) * a[:, None]
    A = np.concatenate([np.einsum("nk,ni->nik", Bs, 0.5 * (D1 + D2)),
                        np.einsum("nk,ni->nik", Ba, D1 - D2)], axis=-1).reshape(-1, len(pw_s) + len(pw_a))
    w = None if weights is None else np.repeat(np.asarray(weights, float), 3)
    x = _lstsq(A, np.asarray(dipole, float).reshape(-1), w)
    return {"degree": degree, "gamma": float(gamma),
            "sym": {"powers": pw_s, "coef": x[:len(pw_s)].tolist()},
            "anti": {"powers": pw_a, "coef": x[len(pw_s):].tolist()}}


def alpha_in_frame(pos, alpha):
    """(n, 4): a tensor's bb, pp, nn, bp in the molecule's frame, and (n,) the norm of what the frame form leaves out
    (the out-of-plane couplings and bp's asymmetry; zero for a planar molecule's exact tensor)."""
    eb, ep, en = frame(np.asarray(pos, float), np)
    al = np.asarray(alpha, float)
    q = lambda u, v: np.einsum("ni,nij,nj->n", u, al, v)              # noqa: E731
    parts = np.stack([q(eb, eb), q(ep, ep), q(en, en), 0.5 * (q(eb, ep) + q(ep, eb))], axis=-1)
    rest = np.sqrt(q(eb, en) ** 2 + q(en, eb) ** 2 + q(ep, en) ** 2 + q(en, ep) ** 2 + (q(eb, ep) - q(ep, eb)) ** 2)
    return parts, rest


def fit_alpha(pos, alpha, degree, consts, weights=None):
    """the four parts of alpha in the frame: bb, pp, nn symmetric, bp = (y1 - y2) times a symmetric polynomial."""
    parts, _ = alpha_in_frame(pos, alpha)
    s, d2, c, a = variables(pos, consts, np)
    out = {"degree": degree}
    for i, k in enumerate(ALPHA_PARTS):
        anti = k == "bp"
        pw = powers(max(degree - 1, 0) if anti else degree)
        B = design(s, d2, c, pw, np) * (a[:, None] if anti else 1.0)
        out[k] = {"powers": pw, "coef": _lstsq(B, parts[:, i], weights).tolist()}
    return out


def data_range(pos):
    r1, r2, c, _, _ = internal(np.asarray(pos, float), np)
    r = np.concatenate([r1, r2])
    th = np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
    return {"r_bohr": [float(r.min()), float(r.max())], "theta_deg": [float(th.min()), float(th.max())]}


def fit_surfaces(pos, energy, dipole, alpha, degrees, gamma=GAMMA_TTM, consts=None, weights=None, provenance=None):
    """the three surfaces from a reference's monomers: positions (n, 3, 3) bohr, energies (n,) hartree, dipoles (n, 3)
    e bohr, polarisabilities (n, 3, 3) bohr^3; degrees {"energy": D, "dipole": D, "alpha": D}.  Returns the fit's dict
    (MonomerSurfaces(fit) evaluates it; json-serialisable)."""
    consts = consts or consts_dict()
    pos = np.asarray(pos, float)
    w = None if weights is None else {k: weights.get(k) for k in ("energy", "dipole", "alpha")}
    fit = {"version": 1, "units": "atomic (bohr, hartree, e, bohr^3); positions O, H1, H2", **consts,
           "gamma": float(gamma), "range": data_range(pos), "n_data": int(len(pos)),
           "energy": fit_energy(pos, energy, degrees["energy"], consts, None if w is None else w["energy"]),
           "dipole": fit_dipole(pos, dipole, degrees["dipole"], consts, gamma, None if w is None else w["dipole"]),
           "alpha": fit_alpha(pos, alpha, degrees["alpha"], consts, None if w is None else w["alpha"]),
           "provenance": provenance or {}}
    return fit


def errors(fit, pos, energy=None, dipole=None, alpha=None):
    """rms and largest errors of a fit on data (hartree, e bohr, bohr^3): energy, the dipole's components, alpha's
    elements."""
    m = MonomerSurfaces(fit)
    pos = np.asarray(pos, float)
    out = {}
    if energy is not None:
        d = np.asarray(m.energy(pos)) + m.e_ref - np.asarray(energy, float)
        out["energy"] = {"rms": float(np.sqrt(np.mean(d ** 2))), "max": float(np.abs(d).max())}
    if dipole is not None:
        d = np.asarray(m.dipole(pos)) - np.asarray(dipole, float)
        out["dipole"] = {"rms": float(np.sqrt(np.mean(d ** 2))), "max": float(np.abs(d).max())}
    if alpha is not None:
        d = np.asarray(m.alpha(pos)) - np.asarray(alpha, float)
        out["alpha"] = {"rms": float(np.sqrt(np.mean(d ** 2))), "max": float(np.abs(d).max())}
    return out


# ---- geometries ----
def place(r1, r2, theta):
    """(n, 3, 3) bohr: O at the origin, the bisector along +x, the molecule in the xy-plane, H1 at +y."""
    r1, r2, theta = (np.atleast_1d(np.asarray(x, float)) for x in (r1, r2, theta))
    h = 0.5 * theta
    pos = np.zeros((len(r1), 3, 3))
    pos[:, 1, 0], pos[:, 1, 1] = r1 * np.cos(h), r1 * np.sin(h)
    pos[:, 2, 0], pos[:, 2, 1] = r2 * np.cos(h), -r2 * np.sin(h)
    return pos


def sample_geometries(n, seed, r_ang=(0.8, 1.3), theta_deg=(85.0, 130.0), core=0.4, core_sigma=(0.05, 6.0)):
    """n monomers (n, 3, 3) bohr, in place()'s frame: a fraction `core` drawn around the expansion's centre (Gaussian,
    sigma 0.05 A and 6 deg, clipped to the range), the rest uniform in r1, r2 and theta over the range (r1 and r2
    independently, so the asymmetric stretch is covered as well as the symmetric one)."""
    rng = np.random.default_rng(seed)
    nc = int(round(core * n))
    nu = n - nc
    r_lo, r_hi = r_ang
    t_lo, t_hi = theta_deg
    r0, t0 = R0 / BOHR_PER_ANGSTROM, math.degrees(THETA0)
    r1 = np.concatenate([rng.uniform(r_lo, r_hi, nu), np.clip(rng.normal(r0, core_sigma[0], nc), r_lo, r_hi)])
    r2 = np.concatenate([rng.uniform(r_lo, r_hi, nu), np.clip(rng.normal(r0, core_sigma[0], nc), r_lo, r_hi)])
    th = np.concatenate([rng.uniform(t_lo, t_hi, nu), np.clip(rng.normal(t0, core_sigma[1], nc), t_lo, t_hi)])
    return place(r1 * BOHR_PER_ANGSTROM, r2 * BOHR_PER_ANGSTROM, np.radians(th))


def harmonic_frequencies(surface, masses_amu=(15.99491462, 1.00782503, 1.00782503), pos=None):
    """the three vibrational wavenumbers (cm^-1) of E1 at its minimum (found from pos, default the expansion's
    centre), from the mass-weighted Hessian with the six rigid-body modes projected out; and the minimum's positions."""
    from scipy.optimize import minimize
    from .units import CM1_PER_HARTREE
    AMU_ME = 1822.888486
    m = surface if hasattr(surface, "energy") else MonomerSurfaces(surface)     # anything with a JAX energy(pos)
    p0 = place(R0, R0, THETA0)[0] if pos is None else np.asarray(pos, float)
    f = jax.jit(lambda x: m.energy(x.reshape(3, 3)))
    g = jax.jit(jax.grad(lambda x: m.energy(x.reshape(3, 3))))
    res = minimize(lambda x: float(f(x)), p0.reshape(-1), jac=lambda x: np.asarray(g(x)), method="BFGS",
                   options={"gtol": 1e-10})
    x = res.x
    H = np.asarray(jax.hessian(lambda y: m.energy(y.reshape(3, 3)))(jnp.asarray(x)))
    mass = np.repeat(np.asarray(masses_amu) * AMU_ME, 3)
    Hm = H / np.sqrt(np.outer(mass, mass))
    # project out translations and rotations
    P = x.reshape(3, 3)
    com = (np.asarray(masses_amu)[:, None] * P).sum(0) / sum(masses_amu)
    vecs = []
    for i in range(3):
        t = np.zeros((3, 3)); t[:, i] = 1.0
        vecs.append(t.reshape(-1))
        e = np.zeros(3); e[i] = 1.0
        vecs.append(np.cross(e, P - com).reshape(-1))
    V = np.array([v * np.sqrt(mass) for v in vecs]).T
    Q, _ = np.linalg.qr(V)                                  # the six rigid-body directions (water is not linear)
    Pr = np.eye(9) - Q @ Q.T
    w2 = np.linalg.eigvalsh(Pr @ Hm @ Pr)
    w2 = np.sort(w2)[-3:]
    return np.sqrt(np.clip(w2, 0, None)) * CM1_PER_HARTREE, P
