"""Neutral uiu with its induced dipoles solved together (28 Dec 2026; notes/interface-comparison.md section 14): the
ablation that changes one thing in MACELES-uiu with neutral molecules (les_patch.py), how the induced dipoles answer.

    bash run_fs.sh uiunsc <seed> both      # train.sh with MODEL=MACELES_UIU LES=baselines/mace/les_uiu_neutral_sc.yaml

ONE STEP (LES's own).  u_i = alpha_i E_i, E the field of the latent charges and permanent dipoles alone; the energy
is -1/2 sum_i E_i . u_i.  The induced dipoles do not feel each other.
TOGETHER (here).  u_i = alpha_i (E_i + sum_j T_ij u_j), the same E and the same alpha_i, T the field that LES's own
smeared dipoles make at each other's atoms, over the same pairs as in E: every other atom, those of the same molecule
too, and all periodic images.  The energy is again -1/2 sum_i E_i . u_i: the minimum over u of
    sum_i (u_i . alpha_i^-1 . u_i / 2 - E_i . u_i) - sum_ij u_i . T_ij . u_j / 2.
To first order in alpha the two are the same.  Read-outs, parameters, k points and smearing are untouched.  The dipoles
come from a direct solution of (1 - alpha T) u = alpha E, one structure at a time (solved()), so that energies, forces
and the forces' derivatives by the parameters are exact.
THE GUARD.  One step has an answer for any alpha; together there is one only while alpha stays within bounds.  T's
eigenvalues are at most LES's self term, 3.83 V/(e A^2), and in the liquid at least about -18.  So 1 - alpha T is never
singular with every eigenvalue of every alpha_i below 3.76 A^3 and above about -0.8 A^3 (the matrix alpha^-1 - T is then
positive definite where alpha is positive and negative definite where it is negative).  Early in a training the read-out
goes far beyond, to -5 A^3, in the one-step model too.  So only guarded(alpha) is coupled, and what is left of alpha
answers in one step, as in uiu:  u_i = g_i (E_i + sum_j T_ij v_j) + (alpha_i - g_i) E_i,  v the first part.  g is alpha
itself where atoms of water lie (O about 1, H 0.1 to 0.9 A^3 by direction: to 0.02), and between -0.71 and 3.01 A^3
whatever the read-out.  A read-out far out trains as uiu's does, and nothing can blow up.  `python
baselines/mace/les_sc.py <model> ...` prints a trained uiu's own alphas and how many of its atoms the guard touches.
HfO2's atoms are more polarisable (DFT's eps_inf takes 2.2 A^3 on every atom, or 2.8 on O alone), so its LES yaml has a
guard of its own (31 Dec 2026): `guard: [1.6, 1.754, 1.3]`, MID, WIDE and SKEW, keeps g between -0.45 and 3.65 A^3 and
leaves an alpha of 0.1 to 2.9 as it is to 0.05, or one of 0.5 to 2.6 whose three values are up to 0.8 apart.  T's
eigenvalues are above -14 V/(e A^2) there (69 public cells, the densest at 9.8 A^3 an atom, and three films), so that
anything above -1 A^3 is safe.

WHAT ITS OUTPUTS MEAN.  latent_dipoles hold the induced ones, as LES's own do.  latent_alphas are not the read-out's but
what every atom's dipole answers to a uniform field, all atoms together: summed over a cluster, its polarisability; over
a cell, the one that gives chi (the field being the macroscopic one).  Every reader here sums them.
ISOLATED SLABS.  In a periodic box a slab with a dipole along z also feels its images.  With one step the answer is
linear in 1 / V and the readers take it out with two boxes; solved together it is not.  isolated(model) gives the box
the slab's own boundary instead (Yeh and Berkowitz 1999): the energy 2 pi k M_z^2 / V and its field -4 pi k M_z / V on
every charge and dipole, the induced ones in M_z.  Energies, forces and dM_z/dx are then those of the slab by itself in
vacuum.  For reading only: it is off unless asked for, and training never asks.

THE HOOK is les_patch.py's: patch_model changes the classes of a built MACELES's Les and Ewald, which gain no parameter
or buffer.  The model pickles them by the names below, so loading it needs baselines/mace on sys.path."""
import contextlib

import torch
from les import Les
from les.module.ewald import Ewald
from les.module.make_kernels import make_kernels
from les_patch import ZeroNetChargeLes

K_E = 14.3996454784255                                      # eV A / e^2: A^3 in an e A^2/V
MID, WIDE, SKEW = 1.15, 1.55, 1.25                          # A^3, the guard's, for water
LOWEST, HIGHEST = -0.8, 3.76                                # A^3: what a guard may let through at all


def matrix(alpha):
    """(n, 3, 3) of LES's alpha, isotropic (n,) or a tensor (n, 3, 3)."""
    return alpha if alpha.dim() == 3 else alpha.reshape(-1, 1, 1) * torch.eye(3, dtype=alpha.dtype, device=alpha.device)


def bounds(guard):
    """(the least, the largest eigenvalue, A^3) that guarded() lets through."""
    mid, wide, skew = guard
    r = (wide ** 2 + 2 / 3 * skew ** 2) ** 0.5
    return mid - r, mid + r


def guarded(alpha, guard=(MID, WIDE, SKEW)):
    """the part of alpha (n, 3, 3), e A^2/V, that can be coupled (see the top): alpha pulled back on the straight line
    to MID.  With a its mean (A^3), B the rest and N^2 = ((a - MID) / WIDE)^2 + |B|^2 / SKEW^2, the distance to MID is
    divided by (1 + N^8)^(1/8), which keeps N below 1 and leaves it as it is where it is well below."""
    mid, wide, skew = guard
    eye = torch.eye(3, dtype=alpha.dtype, device=alpha.device)
    x = alpha * K_E
    a = x.diagonal(dim1=1, dim2=2).mean(1)
    N2 = ((a - mid) / wide) ** 2 + ((x - a[:, None, None] * eye) ** 2).sum((1, 2)) / skew ** 2
    return (mid * eye + ((1 + N2 ** 4) ** -0.125)[:, None, None] * (x - mid * eye)) / K_E


def solved(A, b):
    """A^-1 b with one inversion.  The inverse is held fixed, and two refinements x + A^-1 (b - A x), which change no
    value, put the derivatives by A and b in: the first refinement makes the first derivatives exact, the second the
    second ones.  Forces in a loss take no more; torch.linalg.solve would factorise A anew in each backward pass."""
    with torch.no_grad():
        inverse = torch.linalg.inv(A)
    x = inverse @ b
    for _ in range(2):
        x = x + inverse @ (b - A @ x)
    return x


class SelfConsistentEwald(Ewald):
    """les's Ewald with the induced dipoles solved together."""
    slab = False                                            # isolated(): the slab's boundary along z
    guard = (MID, WIDE, SKEW)                               # patch_model(guard=...) sets another on the instance

    def solve(self, out, alpha, T, field=None):
        """LES's result out of the permanent charges and dipoles (their energy and field) with the induced dipoles of
        alpha added; T (3n, 3n) the dipoles' field at each other; field: a further one on every atom, (3,)."""
        n, g = len(alpha), guarded(alpha, self.guard)
        E = out["field"].reshape(n, 3) + (0.0 if field is None else field)
        eye = torch.eye(3 * n, dtype=E.dtype, device=E.device)
        A = eye - torch.einsum("icd,idj->icj", g, T.reshape(n, 3, 3 * n)).reshape(3 * n, 3 * n)
        b = torch.cat([torch.einsum("icd,id->ic", g, E).reshape(-1, 1), g.reshape(-1, 3)], 1)
        x = solved(A, b)                                    # the dipoles, and their answers to a uniform field
        u = x[:, 0].reshape(n, 3) + torch.einsum("icd,id->ic", alpha - g, E)
        self.answers.append(x[:, 1:].reshape(n, 3, 3) + alpha - g)
        return {**out, "pot": out["pot"] - 0.5 * (E * u).sum(), "u_induced": u}

    def compute_potential_realspace(self, r_raw, q, u=None, quad=None, kappa=None, alpha=None, compute_field=False,
                                    e_ext=None):
        self.check(q, quad, kappa, alpha, e_ext)
        out = super().compute_potential_realspace(r_raw=r_raw, q=q, u=u, compute_field=True)
        f_uu = make_kernels(r_raw, self.sigma, self.norm_factor / self.twopi, compute_u=True, compute_Q=False)[2]
        n = len(r_raw)
        return self.solve(out, matrix(alpha), f_uu.permute(0, 2, 1, 3).reshape(3 * n, 3 * n))

    def compute_potential_triclinic(self, r_raw, q, cell_now, u=None, quad=None, kappa=None, alpha=None,
                                    compute_potential=False, compute_field=False, e_ext=None):
        self.check(q, quad, kappa, alpha, e_ext)
        out = super().compute_potential_triclinic(r_raw=r_raw, q=q, cell_now=cell_now, u=u, compute_field=True)
        T, field = self.dipole_tensor(r_raw, cell_now), None
        if self.slab:
            q1, z = q.reshape(-1), torch.tensor([0.0, 0.0, 1.0], dtype=r_raw.dtype, device=r_raw.device)
            c = 2.0 * self.norm_factor / torch.det(cell_now)                                # 4 pi k / V
            M = torch.sum((q1 - q1.mean()) * r_raw[:, 2]) + (0.0 if u is None else u.reshape(-1, 3)[:, 2].sum())
            zz = z.repeat(len(r_raw))
            out["pot"], field, T = out["pot"] + 0.5 * c * M ** 2, -c * M * z, T - c * torch.outer(zz, zz)
        return self.solve(out, matrix(alpha), T, field)

    def dipole_tensor(self, r, cell):
        """T (3n, 3n), V/(e A^2): the field at one atom of a unit dipole at another and all its images, LES's reciprocal
        sum (its k points, its smearing) without the dipole's field at its own atom."""
        V, G = torch.det(cell), self.twopi * torch.linalg.inv(cell).T
        N = [max(1, int(x.item() / self.dl)) for x in torch.norm(cell, dim=1)]
        nv = torch.cartesian_prod(*[torch.arange(-m, m + 1, device=r.device) for m in N]).to(r.dtype)
        k = nv @ G
        k2 = (k ** 2).sum(1)
        first = torch.gather(nv, 1, (nv != 0).to(torch.int).argmax(1, keepdim=True))[:, 0]
        keep = (k2 > 0) & (k2 <= self.k_sq_max) & (first > 0)                       # one of each pair k, -k
        k, k2 = k[keep], k2[keep]
        w = torch.sqrt(4.0 * self.norm_factor * torch.exp(-self.sigma_sq_half * k2) / k2 / V)
        kr = r @ k.T
        B = torch.cat([(w * f(kr))[:, None, :] * k.T[None] for f in (torch.cos, torch.sin)], 2).reshape(3 * len(r), -1)
        own = 4.0 / (3.0 * torch.pi ** 0.5) * (self.sigma * 2.0 ** 0.5) ** -3 * self.norm_factor / self.twopi
        return own * torch.eye(len(B), dtype=r.dtype, device=r.device) - B @ B.T

    def check(self, q, quad, kappa, alpha, e_ext):
        if alpha is None or quad is not None or kappa is not None or e_ext is not None or q.numel() != len(q):
            raise ValueError("les_sc.py solves dipoles induced by latent charges and dipoles only: no quadrupoles, "
                             "induced charges, external field or second charge channel")
        if not self.remove_self_interaction or self.use_epsilon_r_scaling:
            raise ValueError("les_sc.py needs remove_self_interaction and no epsilon_r scaling, uiu's settings")


class SelfConsistentLes(ZeroNetChargeLes):
    """les_patch.py's neutral Les whose Ewald solves the induced dipoles together."""

    def forward(self, *args, **kwargs):
        self.ewald.answers = []
        try:
            out = super().forward(*args, **kwargs)
            out["latent_alphas"] = torch.cat(self.ewald.answers)                    # a batch's structures, in order
        finally:
            del self.ewald.answers                          # one pass's tensors: never pickled with the model
        return out


def is_self_consistent(model) -> bool:
    return isinstance(getattr(model, "les", None), SelfConsistentLes)


def patch_model(model, guard=None):
    """solve a built MACELES's induced dipoles together, in place; les_patch.patch_model(model, ...) first.  guard: MID,
    WIDE and SKEW where not water's."""
    les = model.les
    if guard is not None:
        guard = tuple(float(v) for v in guard)
        lo, hi = bounds(guard)
        if len(guard) != 3 or hi >= HIGHEST or lo < LOWEST:
            raise ValueError(f"guard {guard} lets {lo:.2f} to {hi:.2f} A^3 through: not safe ({LOWEST} to {HIGHEST})")
    if isinstance(les, SelfConsistentLes):
        if guard is not None and les.ewald.guard != guard:
            raise ValueError(f"solved together already, with the guard {les.ewald.guard}, not {guard}")
        return model
    if type(les) is not ZeroNetChargeLes or not isinstance(les, Les) or type(les.ewald) is not Ewald:
        raise TypeError(f"model.les is a {type(les).__name__} on {type(les.ewald).__name__}: les_sc.py changes a "
                        "neutral uiu (les_patch.py) on les's own Ewald only")
    if not getattr(model, "use_induced_dipoles", False) or getattr(model, "use_quads", False):
        raise ValueError("les_sc.py needs a model with induced dipoles and without quadrupoles")
    les.__class__, les.ewald.__class__ = SelfConsistentLes, SelfConsistentEwald
    if guard is not None:
        les.ewald.guard = guard
    return model


@contextlib.contextmanager
def isolated(model):
    """periodic boxes inside this are slabs by themselves in vacuum along z, their molecules whole (see the top).
    Yields whether that is so: only for a model whose dipoles are solved together, any other is left as it is."""
    on = is_self_consistent(model)
    if on:
        model.les.ewald.slab = True
    try:
        yield on
    finally:
        if on:
            del model.les.ewald.slab


def main():
    """the eigenvalues of every atom's own latent polarisability of trained uiu models, one step or together, A^3: O and
    H, on B2a's test clusters of 16 and three test cells, as the read-out gives them, and the share of the atoms whose
    alpha the guard changes by more than 0.02 A^3."""
    import os
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(here)), "scripts"), here]
    import phaseb_read as PR                                                           # scripts'
    from a3_periodic import atoms_cell
    from mace.calculators import MACECalculator
    from mace.tools import torch_tools
    from separability import atoms_of
    cells = PR.test_cells()
    sets = {"clusters": [atoms_of(x["positions"]) for x in PR.test_items() if x["set"] == "test_16"],
            "cells": [atoms_cell(p, cells["cell"]) for p in cells["positions"][:3]]}
    print(f"{'the read-out, A^3':44s}{'O: least':>10s}{'mean':>7s}{'most':>7s}{'H: least':>10s}{'mean':>7s}{'most':>7s}"
          "   atoms the guard changes")
    for path in sys.argv[1:]:
        calc = MACECalculator(model_paths=path, device="cpu", default_dtype="float64", compute_stress=False)
        m, seen = calc.models[0], []
        hook = m.les.register_forward_pre_hook(lambda _, a, kw: seen.append(matrix(kw["latent_alphas"]).detach()),
                                               with_kwargs=True)
        for name, frames in sets.items():
            seen.clear()
            with torch_tools.default_dtype("float64"):
                for at in frames:
                    m(calc._atoms_to_batch(at).to_dict(), compute_force=False)
            al = torch.cat(seen)
            w, off = torch.linalg.eigvalsh(al) * K_E, torch.linalg.eigvalsh(guarded(al) - al).abs().amax(1) * K_E
            O, H = w[0::3], torch.cat([w[1::3], w[2::3]])
            print(f"{os.path.basename(path).removesuffix('_stagetwo.model') + ', ' + name:44s}"
                  + "".join(f"{float(x.min()):10.2f}{float(x.mean()):7.2f}{float(x.max()):7.2f}" for x in (O, H))
                  + f"{100 * float((off > 0.02).double().mean()):12.1f} %", flush=True)
        hook.remove()


if __name__ == "__main__":
    main()
