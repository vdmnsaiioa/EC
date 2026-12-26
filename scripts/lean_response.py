#!/usr/bin/env python
"""lean_response.py -- our electrostatics' response to its own charges and to a field, without the rest of the model:
the same numbers as sseft.model's (tests/test_ours_c.py) at a small part of the cost, so that the response can be
fitted on a CPU (26 Dec 2026; notes/interface-comparison.md section 2).

What it computes, for whole water molecules (O, H, H each; bohr), open or in a cell under tin-foil:
  - the permanent charges: the monomer's surfaces' and the hydrogen-bond charge flux's (gamma, c0);
  - every atom's polarisability C_i: its environment-dependent part from the pair read-out's order 0,
        C_i = a(Z_i) 1 - 2 sum_j [w0(r_ij; Z_i, Z_j) 1 + w1(r_ij; Z_i, Z_j) n n^T],      j within the read-out's cutoff,
    and a third of what its molecule lacks of its own DFT polarisability (flexible.alpha_correction, whole): a lone
    molecule's is DFT's whatever C is;
  - the induced dipoles mu = (1 - C T)^-1 C E, E the charges' field smeared at l_field, T the dipoles' at l_mutual;
  - M = the dipole; dM/dx, every atom's field force per unit field (the Born charges); dM/dE, the polarisability.

C's parameters (theta).  The read-out's coefficients depend on the species pair alone (bandfields.init_readout_species),
so all its order 0 can do is 4 ordered pairs x 2 invariants x n radial functions and 2 node terms: 66 numbers at 8
radial functions.  to_readout() writes them into the network's output layer, which gives them back exactly.  Orders 1
and 2 stay zero.
"""
import math
import os
import sys

import numpy as np
import jax
import jax.numpy as jnp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from sseft import bandfields as BF, flexible as FX, kernels as kn                     # noqa: E402
from sseft.e0 import rbf                                                              # noqa: E402

B_MAX = 4.0                                              # the k-sums' reach, |k| <= 2 B_MAX / l (Rung.ewald_b_max)
KIND = np.array([0, 1, 1])                               # O, H, H


def n_theta(nr):
    return 4 * 2 * nr + 2


def split(theta, nr):
    """(the pair coefficients (2, 2, 2, nr): Z_i, Z_j, invariant, radial; the node terms (2,)), Z in the order O, H."""
    return theta[:-2].reshape(2, 2, 2, nr), theta[-2:]


def settings(rung):
    """what of a Rung the response needs."""
    e0 = rung.e0
    return {"r_cut": float(e0["r_cut"]), "nr": int(e0.get("n_rbf_readout", e0["n_rbf"])),
            "l_field": float(rung.bf_l if rung.bf_l > 0 else rung.l1),
            "l_mutual": float(rung.bf_l_mutual if rung.bf_l_mutual > 0 else (rung.bf_l if rung.bf_l > 0 else rung.l1)),
            "unit": BF.SPECIES_UNIT / float(rung.bf_E_ref) ** 2}


def k_half(cell, l, b_max=B_MAX):
    """(K, 3) one of every pair +-k of the cell's reciprocal vectors with 0 < |k| <= 2 b_max / l (NumPy)."""
    cell = np.asarray(cell, float)
    kmax = 2 * b_max / l
    n = int(np.ceil(np.max(np.linalg.norm(cell, axis=-1)) * kmax / (2 * math.pi) - 1e-9))
    g = np.arange(-n, n + 1)
    N = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    N = N[(N[:, 0] > 0) | ((N[:, 0] == 0) & (N[:, 1] > 0)) | ((N[:, 0] == 0) & (N[:, 1] == 0) & (N[:, 2] > 0))]
    k = N @ (2 * math.pi * np.linalg.inv(cell).T)
    return k[np.sum(k * k, 1) <= kmax ** 2]


def _dipole_tensor(d, l):
    """grad grad erf(r/l)/r at the vectors d (..., 3)."""
    r = jnp.sqrt(jnp.sum(d * d, -1))
    n = d / r[..., None]
    nn = n[..., :, None] * n[..., None, :]
    return kn.d2g_long(r, l)[..., None, None] * nn + (kn.dg_long(r, l) / r)[..., None, None] * (jnp.eye(3) - nn)


def charges(S, p, cell):
    """(n, 4) the charges on O, H1, H2, M: the surfaces' and, where S has one, the flux's."""
    q = S.charges(p)
    if FX.charge_flux(S) is not None:
        q = q + FX.hbond_charge_flux(S, p, jnp.ones(p.shape[0], bool), 1e6 * jnp.eye(3) if cell is None else cell)
    return q


def local_c(S, p, theta, st, cell):
    """(3n, 3, 3) bohr^3: every atom's polarisability (the module's docstring)."""
    n = p.shape[0]
    x, mol, z = p.reshape(-1, 3), jnp.repeat(jnp.arange(n), 3), jnp.tile(jnp.asarray(KIND), n)
    pair, node = split(theta, st["nr"])
    D = x[:, None] - x[None]
    if cell is not None:
        D = D - jax.lax.stop_gradient(jnp.round(D @ jnp.linalg.inv(cell))) @ cell
    off = ~jnp.eye(3 * n, dtype=bool)
    D = jnp.where(off[..., None], D, 1.0)
    r = jnp.sqrt(jnp.sum(D * D, -1))
    on = off & (r < st["r_cut"])
    B = rbf(r, {"n_rbf": st["nr"], "r_cut": st["r_cut"]})[0] * on[..., None]
    w = jnp.einsum("ijmn,ijn->ijm", pair[z[:, None], z[None]], B)
    u = D / r[..., None]

    def total(sel):
        return -2.0 * (jnp.sum(w[..., 0] * sel, 1)[:, None, None] * jnp.eye(3)
                       + jnp.einsum("ij,ija,ijb->iab", w[..., 1] * sel, u, u))
    own = mol[:, None] == mol[None]
    a = node[z][:, None, None] * jnp.eye(3)
    lone = (a + total(own)).reshape(n, 3, 3, 3).sum(1) * st["unit"]                    # a molecule's own, alone
    return (a + total(1.0)) * st["unit"] + jnp.repeat((S.alpha(p) - lone) / 3.0, 3, axis=0)


def fields(S, p, st, cell, kE=None, kT=None, slab=False):
    """(the charges' field at the atoms (3n, 3), the dipoles' tensor (3n, 3, 3n, 3), the molecules' dipole (3,)): every
    molecule but the atom's own, and in a cell every image; kE, kT: k_half of the cell at l_field and l_mutual.  slab:
    the cell holds a slab with vacuum along z, under the slab's boundary condition (Rung.slab_dipole_correction)."""
    n = p.shape[0]
    x, X, q = p.reshape(-1, 3), S.sites(p).reshape(-1, 3), charges(S, p, cell).reshape(-1)
    ma, ms = jnp.repeat(jnp.arange(n), 3), jnp.repeat(jnp.arange(n), 4)
    own_s, own_a = ma[:, None] == ms[None], ma[:, None] == ma[None]
    lE, lT = st["l_field"], st["l_mutual"]
    here = own_s & (jnp.tile(jnp.arange(3), n)[:, None] == jnp.tile(jnp.arange(4), n)[None])  # the atom's own site

    def direct(sel):                                                       # the field of the sites sel, no image
        d = jnp.where(sel[..., None], x[:, None] - X[None], 1.0)
        r = jnp.sqrt(jnp.sum(d * d, -1))
        return jnp.sum(jnp.where(sel, -q[None] * kn.dg_long(r, lE) / r, 0.0)[..., None] * d, 1)

    def tensor(sel):
        T = _dipole_tensor(jnp.where(sel[..., None], x[:, None] - x[None], 1.0), lT)
        return jnp.where(sel[..., None, None], T, 0.0)
    if cell is None:
        E, T = direct(~own_s), tensor(~own_a)
    else:
        V = jnp.abs(jnp.linalg.det(cell))
        k2 = jnp.sum(kE * kE, -1)
        f = 2 * 4 * math.pi / V * jnp.exp(-0.25 * k2 * lE ** 2) / k2                # 2: the other half of the k
        a, b = kE @ x.T, kE @ X.T
        Sr, Si = jnp.cos(b) @ q, jnp.sin(b) @ q
        E = jnp.einsum("ki,ka->ia", (f * Sr)[:, None] * jnp.sin(a) - (f * Si)[:, None] * jnp.cos(a), kE)
        E = E - direct(own_s & ~here)
        k2 = jnp.sum(kT * kT, -1)
        g = jnp.sqrt(2 * 4 * math.pi / V * jnp.exp(-0.25 * k2 * lT ** 2) / k2)
        a = kT @ x.T
        A = jnp.concatenate([((g[:, None] * h(a))[:, :, None] * kT[:, None, :]).reshape(kT.shape[0], -1)
                             for h in (jnp.cos, jnp.sin)])
        T = -(A.T @ A).reshape(3 * n, 3, 3 * n, 3).transpose(0, 2, 1, 3)
        T = T + (4.0 / (3.0 * math.sqrt(math.pi) * lT ** 3)) * jnp.eye(3 * n)[..., None, None] * jnp.eye(3)
        T = T - tensor(own_a & ~jnp.eye(3 * n, dtype=bool))
        if slab:                                                       # the field -(4 pi / V) (M . z) z of every dipole
            zz = jnp.zeros((3, 3)).at[2, 2].set(4 * math.pi / V)
            E, T = E - (zz @ jnp.sum(q[:, None] * X, 0))[None], T - zz
    return E, T.transpose(0, 2, 1, 3), jnp.sum(q[:, None] * X, 0)


def respond(C, E, T):
    """(the induced dipoles (N, 3) in the field E (N, 3), the whole response to a uniform field (3, 3))."""
    N = C.shape[0]
    c = jnp.einsum("ij,iab->iajb", jnp.eye(N), C).reshape(3 * N, 3 * N)
    u = jnp.tile(jnp.eye(3), (N, 1))
    y = jnp.linalg.solve(jnp.eye(3 * N) - c @ T.reshape(3 * N, 3 * N), c @ jnp.concatenate([E.reshape(-1, 1), u], 1))
    return y[:, 0].reshape(N, 3), u.T @ y[:, 1:]


def dipole(x, S, theta, st, cell=None, kE=None, kT=None, slab=False):
    """(M (3,) e bohr, the clamped-nuclei polarisability (3, 3) bohr^3) of whole molecules at x (3n, 3) bohr; a slab's
    along z are the response to the field in the vacuum."""
    p = x.reshape(-1, 3, 3)
    E, T, M = fields(S, p, st, cell, kE, kT, slab)
    mu, a = respond(local_c(S, p, theta, st, cell), E, T)
    return M + mu.sum(0), a


def born(x, S, theta, st, cell=None, kE=None, kT=None, slab=False):
    """(3, 3n, 3) e: dM_j / dx, the force on every atom per unit field along j."""
    return jax.jacrev(lambda y: dipole(y, S, theta, st, cell, kE, kT, slab)[0])(x)


def to_readout(params, theta, nr):
    """the read-out of a model's parameters with theta in its output layers (orders 1 and 2 zero)."""
    ro = jax.tree_util.tree_map(np.asarray, params["readout"])
    e, pair, node = ro["embed"][np.array([8, 1])], *split(np.asarray(theta, float), nr)
    hidden = lambda net, s: np.asarray(_hidden(net, jnp.asarray(s)))                  # noqa: E731
    sij = np.stack([np.concatenate([e[i], e[j]]) for i in (0, 1) for j in (0, 1)])
    out = np.zeros((4, ro["theta"][-1]["b"].shape[0]))
    out[:, :2 * nr] = pair.reshape(4, 2 * nr)
    wt = np.linalg.pinv(hidden(ro["theta"], sij)) @ out
    wi = np.linalg.pinv(hidden(ro["iso"], e)) @ node[:, None]
    new = dict(ro)
    new["theta"] = ro["theta"][:-1] + [{"w": wt, "b": np.zeros_like(ro["theta"][-1]["b"])}]
    new["iso"] = ro["iso"][:-1] + [{"w": wi, "b": np.zeros_like(ro["iso"][-1]["b"])}]
    return jax.tree_util.tree_map(jnp.asarray, new)


def _hidden(net, s):
    """the last hidden layer's features of e0's mlp: mlp with an output layer that hands them on."""
    from sseft.e0 import mlp
    F = net[-1]["w"].shape[0]
    return mlp(net[:-1] + [{"w": jnp.eye(F), "b": jnp.zeros(F)}], s)
