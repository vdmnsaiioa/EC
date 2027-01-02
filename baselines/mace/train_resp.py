"""The control of notes/interface-comparison.md section 7 (26 Dec 2026): MACELES-uiu with neutral molecules trained on
energies, forces and the response labels our electrostatics is calibrated on.  train_uiu.py with one more term in the
loss, made here without editing mace-torch.

    RESP=data/e4/fs/response_both.npz RESP_WEIGHT=10 python baselines/mace/train_resp.py <mace_run_train's arguments>
        --model=MACELES --les_arguments=baselines/mace/les_uiu_neutral.yaml        # train.sh's MODEL=MACELES_RESP

THE TERM.  Every RESP_EVERY-th step (2) the optimiser's gradient gets RESP_WEIGHT * RESP_EVERY * (forces weight / 1000)
times that of
  - RESP_CLUSTERS (8) labelled clusters, drawn: the mean square of the dipole's error over mu_rms and of W (3) times the
    polarisability's error over alpha_mean a molecule;
  - one labelled cell and one direction j, drawn: the mean square of the error of d P_j / d x over the Born charges'
    rms, and W^2 / 10 times chi's relative error squared;
ours_c.py's calibration, drawn a piece at a time.  The forces weight goes from 1000 to 100 in stage two, and the term
with it.

IONS (2 Jan 2027; notes/hfo2-films.md section 16).  With RESP one of scripts/hfo2_train.py's response files the labels
are HfO2's, Born charges and eps_inf of bulk cells and films in DFT's box, the ones our electrostatics is calibrated on,
and the term is that of one structure, one direction j and one atom c, drawn: the mean square of the error of d P_j / d
x of c and the atoms bonded to it over the bulk's rms, and W^2 / 10 times that of eps_inf over the bulk's chi.  Along
and across a film count alike, as in ions_width.py.  A crystal's charges pass between ions, so in P = sum q r the
positions are taken from c, through the nearest image: what charge comes to an atom counts from where it came.
    RESP=results/hfo2/response_thin.npz ... --les_arguments=baselines/mace/les_hfo2_sc.yaml       # run_hf.sh scr

THE LATENT QUANTITIES AS PHYSICAL ONES.  In vacuum a uiu model's dipole is sum q r + sum u, its polarisability the sum
of its atoms'.  In a cell they are its published scheme's at eps_e = 1: chi = sum alpha / (eps_0 V), so eps_inf = 1 +
chi is the model's own and need not be given.  With neutral molecules the polarisation needs no phase: P = sum q r +
sum u, the molecules whole, and its derivative by the positions is the Born charges exactly (resp_read.py says how the
published formula differs in a small cell)."""
import importlib
import logging
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import train_uiu                                                                       # noqa: E402

K_E = 14.3996454784255                                                                 # eV A / e^2
W, FORCES = 3.0, 1000.0


def latents(out, n):
    """(q (n,), u (n, 3), alpha (n, 3, 3)) of a MACELES output: the induced dipoles are in u."""
    q, u, a = (out[k] for k in ("latent_charges", "latent_dipoles", "latent_alphas"))
    a = a.reshape(n, -1)
    a = a.reshape(n, 3, 3) if a.shape[1] == 9 else a[:, :1, None] * torch.eye(3, dtype=a.dtype, device=a.device)
    return q.reshape(n, -1).sum(1), u.reshape(n, -1, 3).sum(1), a


def born(model, d, js, training):
    """([dP_j / dx (n, 3) e for j in js], the atoms' polarisabilities) of a batch's one cell, its molecules whole:
    P = sum q r + sum u of a model with neutral molecules.  training: keep the graph of the derivatives."""
    d["positions"].requires_grad_(True)
    q, u, a = latents(model(d, training=training, compute_force=False, compute_stress=False), len(d["batch"]))
    return [torch.autograd.grad((q * d["positions"][:, j]).sum() + u[:, j].sum(), d["positions"],
                                create_graph=training, retain_graph=True)[0] for j in js], a


def susceptibility(a, V):
    """chi of a cell of volume V (A^3) from its atoms' polarisabilities a (n, 3, 3), e A^2 / V."""
    return torch.trace(a.sum(0)) / 3 * 4 * np.pi * K_E / V


class Batches:
    """frames [(positions A, cell A or None)] as mace-torch's loader would batch them, for a model: waters, or whatever
    numbers (a frame's atomic numbers each) says."""

    def __init__(self, frames, model, numbers=None):
        from ase import Atoms
        from mace import data as D
        from mace.tools import torch_tools, utils
        z = utils.AtomicNumberTable(sorted(int(x) for x in model.atomic_numbers))
        heads, self.items = list(getattr(model, "heads", ["Default"])), []
        keys = D.KeySpecification(info_keys={}, arrays_keys={})
        with torch_tools.default_dtype("float64"):
            for k, (pos, cell) in enumerate(frames):
                at = Atoms("OHH" * (len(pos) // 3) if numbers is None else numbers[k], positions=pos, cell=cell,
                           pbc=cell is not None)
                c = D.config_from_atoms(at, key_specification=keys, head_name=heads[0])
                self.items.append(D.AtomicData.from_config(c, z_table=z, cutoff=float(model.r_max), heads=heads))

    def __call__(self, ix, device):
        from mace.tools import torch_geometric
        return torch_geometric.batch.Batch.from_data_list([self.items[i] for i in ix]).to(device)


class Response:
    """the labels of ours_c.py response, and a model's loss and errors on them."""

    def __init__(self, path, model, device):
        z = np.load(path, allow_pickle=False)
        t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float64, device=device)                 # noqa: E731
        off, self.device = z["cluster_offsets"], device
        self.n = t(np.diff(off) // 3)
        self.M, self.A, self.held = t(z["cluster_dipole"]), t(z["cluster_alpha"]), z["cluster_held"]
        self.clusters = Batches([(z["cluster_pos"][off[i]:off[i + 1]], None) for i in range(len(off) - 1)], model)
        self.Z, self.chi, self.cell_held = t(z["cell_Z"]), t(z["cell_chi"]), z["cell_held"]
        self.cells = Batches([(p, z["cell"]) for p in z["cell_pos"]], model)
        self.V = float(abs(np.linalg.det(z["cell"])))
        self.mu, self.al = float(z["mu_rms"]), float(z["alpha_mean"])
        self.sign = 1.0                                     # resp_read.py: -1 where the charges came out the other way
        self.rms = torch.sqrt((self.Z ** 2).mean((1, 2, 3)))

    def cluster_values(self, model, ix, training=True):
        """(the dipoles (k, 3) e A, the polarisabilities (k, 3, 3) A^3) of clusters ix."""
        b = self.clusters(ix, self.device)
        d = b.to_dict()
        q, u, a = latents(model(d, training=training, compute_force=False, compute_stress=False), len(d["batch"]))
        M = torch.zeros((len(ix), 3), dtype=q.dtype, device=self.device)
        A = torch.zeros((len(ix), 3, 3), dtype=q.dtype, device=self.device)
        return (M.index_add(0, d["batch"], self.sign * (q[:, None] * d["positions"] + u)),
                A.index_add(0, d["batch"], a) * K_E)

    def cluster_loss(self, model, ix):
        M, A = self.cluster_values(model, ix)
        ix = torch.as_tensor(ix, device=self.device)
        rM, rA = (M - self.M[ix]) / self.mu, W * (A - self.A[ix]) / (self.al * self.n[ix, None, None])
        return ((rM ** 2).sum() + (rA ** 2).sum()) / (12 * len(ix))

    def cell_values(self, model, i, js, training=True):
        """([dP_j / dx (3n, 3) e for j in js], chi) of cell i."""
        Z, a = born(model, self.cells([i], self.device).to_dict(), js, training)
        return [self.sign * z for z in Z], susceptibility(a, self.V)

    def cell_loss(self, model, i, j):
        (Z,), chi = self.cell_values(model, i, [j])
        return (((Z - self.Z[i, j]) / self.rms[i]) ** 2).mean() + W ** 2 / 10 * (chi / self.chi[i] - 1) ** 2

    def errors(self, model, held):
        """{dipole, alpha: over the clusters; Z, chi: over the cells} of the held-out labels or the fitted ones:
        rms(error) / mu_rms, mean |relative error| of the isotropic part, rms(error) / rms, mean relative error; and
        loss, the term's own loss over all of them (the clusters' mean plus the cells')."""
        out = {"loss": 0.0}
        ix = np.flatnonzero(self.held == held)
        if len(ix):
            v = [self.cluster_values(model, ix[k:k + 8].tolist(), False) for k in range(0, len(ix), 8)]
            M, A = (torch.cat([x[k].detach() for x in v]) for k in (0, 1))
            tr = lambda x: x.diagonal(dim1=1, dim2=2).sum(1)                                          # noqa: E731
            out.update(dipole=float(((M - self.M[ix]) ** 2).mean().sqrt() / self.mu),
                       alpha=float((tr(A) / tr(self.A[ix]) - 1).abs().mean()), clusters=len(ix))
            rA = W * (A - self.A[ix]) / (self.al * self.n[ix, None, None])
            out["loss"] += (3 * out["dipole"] ** 2 + 9 * float((rA ** 2).mean())) / 12
        ix = np.flatnonzero(self.cell_held == held)
        if len(ix):
            e, c = [], []
            for i in ix:
                Z, chi = self.cell_values(model, int(i), [0, 1, 2], False)
                e.append(torch.stack(Z).detach() - self.Z[i])
                c.append(float(chi / self.chi[i]) - 1)
            out.update(Z=float((torch.stack(e) ** 2).mean().sqrt() / (self.Z[ix] ** 2).mean().sqrt()),
                       chi=float(np.mean(c)), cells=len(ix))
            out["loss"] += float(np.mean([float((x ** 2).mean() / self.rms[i] ** 2) + W ** 2 / 10 * y ** 2
                                          for i, x, y in zip(ix, e, c)]))
        return out


class Ions:
    """the labels of scripts/hfo2_train.py response and a model's loss on them, a piece at a time (see the top)."""
    NEAR = 2.6                                             # A: an ion's neighbours share its pass

    def __init__(self, path, model, device):
        z = np.load(path, allow_pickle=False)
        o, t = z["offsets"], lambda x: torch.tensor(np.asarray(x), dtype=torch.float64, device=device)
        cut, kinds = [slice(a, b) for a, b in zip(o[:-1], o[1:])], np.where(z["hf"], 72, 8)
        self.device, self.size, self.chi = device, float(z["size"]), float(z["eps_bulk"]) - 1
        self.frames = Batches([(z["x"][s], c) for s, c in zip(cut, z["cell"])], model, [kinds[s] for s in cut])
        self.Z = [t(z["Z"][s]) for s in cut]                                    # (n, P's direction, the atom's) e
        self.cell, self.eps, self.wZ, self.we = (t(z[k]) for k in ("cell", "eps", "wZ", "we"))

    def values(self, model, i, j, c, training=True):
        """(which atoms are near atom c, their dP_j / dx (m, 3) e, eps (3, 3)) of structure i."""
        d = self.frames([i], self.device).to_dict()
        d["positions"].requires_grad_(True)
        x, one = d["positions"], torch.eye(3, dtype=torch.float64, device=self.device)
        q, u, a = latents(model(d, training=training, compute_force=False, compute_stress=False), len(x))
        with torch.no_grad():
            s = (x - x[c]) @ torch.linalg.inv(self.cell[i])
            r = (s - torch.round(s)) @ self.cell[i]
            near = torch.linalg.norm(r, dim=1) < self.NEAR
        g = torch.autograd.grad((q * r[:, j]).sum() + u[:, j].sum(), x, create_graph=training)[0]
        eps = one + 4 * np.pi * K_E * a.sum(0) / torch.linalg.det(self.cell[i]).abs()
        return near, g[near] + q[near, None] * one[j], eps

    def loss(self, model, rng):
        i, j = int(rng.integers(len(self.Z))), int(rng.integers(3))
        near, Z, eps = self.values(model, i, j, int(rng.integers(len(self.Z[i]))))
        dZ = (Z - self.Z[i][near, j]) * self.wZ[i, j] / self.size
        return (dZ ** 2).mean() + W ** 2 / 10 * (((eps - self.eps[i]) * self.we[i] / self.chi) ** 2).sum() / 3


class Term:
    """the response labels in the training step: built at the first step, when there is a model."""
    SHOW = 500                                             # the loss goes into the log, averaged over this many draws

    def __init__(self, path, weight, every=2, clusters=8, seed=0):
        self.path, self.weight, self.every, self.k = path, float(weight), int(every), int(clusters)
        self.rng, self.step, self.resp, self.log = np.random.default_rng(seed), 0, None, []

    def backward(self, model, loss_fn, device):
        """adds the term's gradient to the parameters', on the steps that have it."""
        self.step += 1
        if self.weight == 0 or self.step % self.every:
            return
        if self.resp is None:
            ions = "offsets" in np.load(self.path, allow_pickle=False).files
            self.resp = (Ions if ions else Response)(self.path, model, device)
            what = f"{len(self.resp.Z)} structures" if ions else (
                f"{int((~self.resp.held).sum())} clusters and {int((~self.resp.cell_held).sum())} cells")
            logging.info(f"train_resp.py: {what} of {self.path} in the loss, weight {self.weight} every {self.every} "
                         "steps")
        r, w = self.resp, self.weight * self.every * float(loss_fn.forces_weight) / FORCES
        if isinstance(r, Ions):
            x = w * r.loss(model, self.rng)
            x.backward()
            return self.show(0.0, float(x.detach()) / w)
        a, c = 0.0, 0.0
        fit = np.flatnonzero(~r.held)
        if len(fit):
            x = w * r.cluster_loss(model, self.rng.choice(fit, min(self.k, len(fit)), replace=False).tolist())
            x.backward()
            a = float(x.detach()) / w
        fit = np.flatnonzero(~r.cell_held)
        if len(fit):
            x = w * r.cell_loss(model, int(self.rng.choice(fit)), int(self.rng.integers(3)))
            x.backward()
            c = float(x.detach()) / w
        self.show(a, c)

    def show(self, a, c):
        self.log.append((a, c))
        if len(self.log) == self.SHOW:
            m = np.mean(self.log, 0)
            logging.info(f"train_resp.py: step {self.step}: response loss, clusters {m[0]:.5f}, cells {m[1]:.5f}")
            self.log = []


def step_with(term):
    """mace.tools.train.take_step with the term's gradient added before the clipping and the optimiser's step."""
    from mace.tools.torch_tools import to_numpy

    def take_step(model, loss_fn, batch, optimizer, ema, output_args, max_grad_norm, device):
        t0 = time.time()
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        out = model(batch.to_dict(), training=True, compute_force=output_args["forces"],
                    compute_virials=output_args["virials"], compute_stress=output_args["stress"])
        loss = loss_fn(pred=out, ref=batch)
        loss.backward()
        del out
        term.backward(model, loss_fn, device)
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        optimizer.step()
        if ema is not None:
            ema.update()
        return loss, {"loss": to_numpy(loss), "time": time.time() - t0}
    return take_step


def main():
    train = importlib.import_module("mace.tools.train")           # the module; the attribute of that name is a function
    path = os.environ.get("RESP")
    if not path or not os.path.exists(path):
        raise SystemExit(f"train_resp.py needs RESP, the response labels (scripts/ours_c.py response): {path!r}")
    seed = next((int(x.split("=")[1]) for x in sys.argv if x.startswith("--seed=")), 0)
    assert callable(train.take_step)
    train.take_step = step_with(Term(path, os.environ.get("RESP_WEIGHT", 10), os.environ.get("RESP_EVERY", 2),
                                     os.environ.get("RESP_CLUSTERS", 8), seed))
    train_uiu.main()


if __name__ == "__main__":
    sys.exit(main())
