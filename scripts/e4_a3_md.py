"""
e4_a3_md.py -- exploratory (16 Dec 2026; notes/e4-a3-gpu-week2.md): rigid-water MD with A3's models -- our arms from
scripts/e4_a3_bulk.py's runs (the registered ones, "a3", or a variant's) and the MACE family's -- for stability, structure
and the static dielectric constant under two boundary conditions.

    python scripts/e4_a3_md.py run --run born_tf_s0 [--md configs/e4_a3_md.yaml] [--smoke]
    python scripts/e4_a3_md.py epsinf --model born [--frames 8]      # the model's eps_inf on A1's validation cells
    python scripts/e4_a3_md.py read                                  # every trajectory: stability, g_OO, eps_s
    python scripts/e4_a3_md.py list                                  # the config's runs, one an array task

A run (configs/e4_a3_md.yaml: runs, each naming a model of its models) is sseft.rigidmd's integrator, as E4's MD
(scripts/e4_md.py): velocity Verlet with SHAKE/RATTLE, 2 fs, the Bussi thermostat at 300 K (tau 100 fs), the centre of
mass held; from one of A1's cells (training frames, or a replica of one: rep), with checkpoints every ckpt_min minutes
and a stop before max_hours, so that sending the same task again continues it exactly.

Boundaries, for our arms:
- tinfoil: the cell's own (Ewald with conducting boundaries), as trained.
- fixedD: the electric displacement along z held at D (V/A): Rung.slab_dipole_correction on the bulk cell with
  b["E_ext"] = D along z, i.e. H = U_tinfoil + (2 pi / V) M_z^2 - D M_z (Stengel, Souza and Vanderbilt, Nat. Phys. 5,
  304 (2009); Zhang and Sprik, PRB 93, 144201 (2016)). v0.0.53's slab term is exactly this; in a bulk cell "the field in
  the vacuum" is D. The model needs no change and no retraining: only its boundary is changed.
A saved frame keeps the positions and the cell's whole dipole M = -dE/dE_ext (the pinned sources and the induced dipoles;
e A), from which read takes
  tinfoil:  eps_s = eps_inf + (4 pi / 3 V k T) <dM^2>                     (polarisable: M the total dipole)
  fixedD:   eps_s = D / <E_z>,  E_z = D - 4 pi <M_z> / V                   (no eps_inf needed)
  fixedD at D = 0:  1 / eps_s = 1 / eps_inf - (4 pi / V k T) <dM_z^2>     (beside: needs eps_inf to 0.1 %)
eps_inf from the epsinf command (sseft.model.dielectric_inf on A1's validation cells, clamped nuclei). The two first
estimators rest on different boundaries and different statistics: for a model whose response is the energy's they must
agree.

The MACE family (engine mace, env mace-polar): MACECalculator on the same integrator; positions only (no physical M):
stability and structure.

Single precision (x32, the default in the config for our arms): sseft runs in double, which a 3090 does at about 1/64
of its single-precision rate. scripts/precision_check.py tells, per model, whether single precision is fit for MD; with
it the response's GMRES tolerance is raised to 1e-6 (1e-10 is out of single precision's reach; on a 64-molecule cell the
forces are the same to 6e-6 either way).
"""
import argparse
import glob
import json
import math
import os
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

MD_CONFIG = "configs/e4_a3_md.yaml"
DT_FS, TAU_FS, T_K = 2.0, 100.0, 300.0
LOG_EVERY = 50
KE = 14.399645478425668                          # e^2 / (4 pi eps_0), eV A
KB_EV = 8.617333262e-5                           # eV / K
V_A_PER_AU = 51.42206747632595
EV_KCAL = 23.060547830619
BOHR_A = 0.529177210903
HARTREE_KCAL = 627.5094740631
BLOCK_PS = 10.0
X32_TOL = 1e-6


# --------------------------------------------------------------------------------------------------- the config
RUN_KEYS = {"label", "model", "boundary", "D_V_A", "rep", "start_frame", "traj_seed", "equil_ps", "sample_ps",
            "save_every", "max_hours", "ckpt_min", "group"}
MODEL_KEYS = {"engine", "variant", "arm", "seed", "x32", "path", "dtype", "bulk"}


def load_md(path=MD_CONFIG):
    """the config: {defaults, models, runs}; every run with the defaults filled in, checked."""
    import yaml
    raw = yaml.safe_load(open(path)) or {}
    defaults, models, runs = raw.get("defaults") or {}, raw.get("models") or {}, raw.get("runs") or []
    for name, m in models.items():
        bad = set(m) - MODEL_KEYS
        if bad or m.get("engine") not in ("harness", "mace"):
            raise SystemExit(f"{path}: model {name}: engine harness|mace, keys {sorted(MODEL_KEYS)} (not {sorted(bad)})")
        if m["engine"] == "harness" and not all(k in m for k in ("variant", "arm", "seed")):
            raise SystemExit(f"{path}: model {name}: a harness model names variant, arm and seed")
        if m["engine"] == "mace" and "path" not in m:
            raise SystemExit(f"{path}: model {name}: a MACE model names its path")
    out, seen = [], set()
    for r in runs:
        r = {**defaults, **r}
        bad = set(r) - RUN_KEYS
        if bad:
            raise SystemExit(f"{path}: run {r.get('label')}: unknown keys {sorted(bad)}")
        if r["label"] in seen:
            raise SystemExit(f"{path}: run {r['label']} twice")
        seen.add(r["label"])
        if r["model"] not in models:
            raise SystemExit(f"{path}: run {r['label']}: no model {r['model']}")
        if r.get("boundary", "tinfoil") not in ("tinfoil", "fixedD"):
            raise SystemExit(f"{path}: run {r['label']}: boundary tinfoil|fixedD")
        if r.get("boundary") == "fixedD" and models[r["model"]]["engine"] != "harness":
            raise SystemExit(f"{path}: run {r['label']}: a fixed D needs our model's own dipole (engine harness)")
        r.setdefault("boundary", "tinfoil")
        r.setdefault("D_V_A", 0.0)
        r.setdefault("group", r["model"])
        out.append(r)
    return {"defaults": defaults, "models": models, "runs": out, "out": raw.get("out", "results/e4_a3_md")}


def find_run(cfg, label):
    for r in cfg["runs"]:
        if r["label"] == label:
            return r
    raise SystemExit(f"no run {label!r} ({', '.join(r['label'] for r in cfg['runs'])})")


# --------------------------------------------------------------------------------------------- the start
def start_cell(frame, rep):
    """A1's cell `frame` (results/e4_a1/a1_cells_n64.npz, a training frame) replicated rep = (a, b, c) times: (positions
    A, cell A, site_q, site_gamma)."""
    import e4_a3_train as TR
    X = TR.cell_arrays("results/e4_a1/a1_cells_n64.npz")
    if X["split"][frame] != "train":
        raise SystemExit(f"cell {frame} is not a training frame")
    P, cell = np.asarray(X["positions"][frame], float), np.asarray(X["cell"], float)
    reps = [P + (i * cell[0] + j * cell[1] + k * cell[2]) for i in range(rep[0]) for j in range(rep[1])
            for k in range(rep[2])]
    return np.concatenate(reps), cell * np.asarray(rep, float)[:, None], X["site_q"], X["site_gamma"]


# --------------------------------------------------------------------------------------------- the engines
class HarnessEngine:
    """one of our runs (e4_a3_bulk.load_run) as the Hamiltonian in a cell: energy (kcal/mol) and forces (kcal/mol/A),
    under tin-foil boundaries or a fixed D along z; observe() the cell's whole dipole M = -dE/dE_ext (e A)."""

    def __init__(self, model, pos0, cell, boundary="tinfoil", D_V_A=0.0, bulk="configs/e4_a3_bulk.yaml"):
        from dataclasses import replace
        import jax
        import jax.numpy as jnp
        import e4_a3_bulk as B
        import e4_water as E4
        from sseft import model as M, water as W
        from sseft.structure import pad_batch
        cfg, j18, a3, setup, params, rec = B.load_run(model["variant"], model["arm"], int(model["seed"]), bulk)
        self.params = jax.tree_util.tree_map(jnp.asarray, params)
        K, om = int(cfg["model"]["K"]), float(cfg["model"]["omega0"])
        d3 = json.load(open(a3["pins"]))["d3"]
        import e4_a3_train as TR
        X = TR.cell_arrays(a3["cells"], a3["d3"])
        st = B.wp5_pin(X, d3, K, om)([pos0], cell)[0]
        rung = E4.in_cell(setup["rung_cell"], W.ang_to_bohr(np.asarray(cell, float)))
        x32 = not jax.config.jax_enable_x64
        if x32 and rung.bf_mutual:
            rung = replace(rung, bf_tol=max(float(rung.bf_tol), X32_TOL))
        if boundary == "fixedD":
            rung = replace(rung, slab_dipole_correction=True)
        rung_M = rung if boundary == "fixedD" else replace(rung, field_on_permanent=True)
        b0 = {k: jnp.asarray(v[0]) for k, v in pad_batch([st], n_freq=rung.K).items()}
        ext = np.zeros(3)
        if boundary == "fixedD":
            ext[2] = float(D_V_A) / V_A_PER_AU
        E_ext = jnp.asarray(ext)
        self.m = st.n_atoms
        self._ef = jax.jit(lambda p, x: M.energy_forces_single(p, rung, {**b0, "positions": x, "E_ext": E_ext}))
        self._M = jax.jit(lambda p, x: -jax.grad(
            lambda e: M.energy_single(p, rung_M, {**b0, "positions": x, "E_ext": e})[0])(E_ext))
        self.f_unit = HARTREE_KCAL / BOHR_A
        self.info = {"engine": "harness", "model": model, "boundary": boundary, "D_V_A": float(D_V_A),
                     "x32": x32, "bf_tol": float(rung.bf_tol), "rung": repr(rung)[:2000]}

    def force(self, pos, cell):
        from sseft.units import ang_to_bohr
        E, F = self._ef(self.params, ang_to_bohr(np.asarray(pos, float)))
        return float(E) * HARTREE_KCAL, np.asarray(F, np.float64)[:self.m] * self.f_unit

    def observe(self, pos, cell):
        from sseft.units import ang_to_bohr
        return {"M": np.asarray(self._M(self.params, ang_to_bohr(np.asarray(pos, float))), np.float64) * BOHR_A}


class MaceEngine:
    """a MACE-family model (MACECalculator) on the same integrator; positions only."""

    def __init__(self, model, pos0, cell):
        import torch
        from ase import Atoms
        from mace.calculators import MACECalculator
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.calc = MACECalculator(model_paths=model["path"], device=device, default_dtype=model.get("dtype", "float32"))
        self.atoms = Atoms("OHH" * (len(pos0) // 3), positions=np.asarray(pos0, float), cell=np.asarray(cell, float),
                           pbc=True)
        self.atoms.info["charge"], self.atoms.info["spin"] = 0, 1
        self.atoms.calc = self.calc
        self.info = {"engine": "mace", "model": model, "device": device}

    def force(self, pos, cell):
        self.atoms.positions = np.asarray(pos, float)
        return (float(self.atoms.get_potential_energy()) * EV_KCAL,
                np.asarray(self.atoms.get_forces(), np.float64) * EV_KCAL)

    def observe(self, pos, cell):
        return {}


def make_engine(cfg, r, pos0, cell):
    m = cfg["models"][r["model"]]
    if m["engine"] == "mace":
        return MaceEngine(m, pos0, cell)
    return HarnessEngine(m, pos0, cell, r["boundary"], r["D_V_A"], m.get("bulk", "configs/e4_a3_bulk.yaml"))


# --------------------------------------------------------------------------------------------- the run
def _save(path, arrays, meta):
    tmp = path + ".tmp.npz"
    np.savez(tmp, meta=np.array(json.dumps(meta)), **arrays)
    os.replace(tmp, path)


def simulate(engine, pos0, cell, path, seed_seq, meta, equil_ps, sample_ps, save_every, ckpt_min=10.0, max_hours=46.0,
             stop_after_steps=None, say=print):
    """the trajectory at `path`, continued from it if it is there (scripts/e4_md.py's simulate, with the engine's own
    observables in place of the sites)."""
    from sseft import rigidmd as R
    cell = np.asarray(cell, float)
    n_equil = int(round(equil_ps * 1000 / DT_FS))
    n_total = n_equil + int(round(sample_ps * 1000 / DT_FS))
    frames, log = {"positions": [], "time_ps": []}, []
    if os.path.exists(path):
        d = np.load(path, allow_pickle=False)
        old = json.loads(str(d["meta"]))
        if old.get("completed") or old.get("stopped"):
            say(f"{path}: {'completed' if old.get('completed') else 'stopped: ' + old['stopped']}; nothing to do")
            return old
        md = R.RigidWaterMD(d["X"].reshape(-1, 3), cell, engine.force, dt_fs=DT_FS, T_K=T_K, tau_fs=TAU_FS, seed=0)
        md.V, md.time_fs, md.heat = d["V"].copy(), float(d["time_fs"]), float(d["heat"])
        md.d = d["d"].copy()
        md.rng.bit_generator.state = json.loads(str(d["rng"]))
        step = int(d["step"])
        frames = {k: list(d[k]) for k in old["frame_keys"]}
        log = [tuple(x) for x in d["log"]]
        meta = {**old, "continued": old.get("continued", 0) + 1}
        say(f"{path}: continued at step {step} of {n_total} ({md.time_fs / 1000:.2f} ps)")
    else:
        md = R.RigidWaterMD(pos0, cell, engine.force, dt_fs=DT_FS, T_K=T_K, tau_fs=TAU_FS, seed=seed_seq)
        md.init_velocities()
        step = 0
        extra = engine.observe(md.positions(), cell)
        frames.update({k: [] for k in extra})
        meta = {**meta, "dt_fs": DT_FS, "tau_fs": TAU_FS, "T_K": T_K, "equil_ps": equil_ps, "sample_ps": sample_ps,
                "save_every": save_every, "completed": False, "stopped": None, "continued": 0,
                "engine_info": engine.info, "frame_keys": list(frames)}
        log.append((0.0, md.temperature(), md.E_pot, md.constraint_error(), md.conserved()))

    def write():
        arr = {k: np.asarray(v, np.float64 if k in ("time_ps", "M") else np.float32) for k, v in frames.items()}
        meta.update(step=step, sampled_ps=len(frames["time_ps"]) * save_every * DT_FS / 1000.0)
        _save(path, {**arr, "log": np.asarray(log, float).reshape(-1, 5), "X": md.X, "V": md.V, "d": md.d,
                     "time_fs": np.array(md.time_fs), "heat": np.array(md.heat), "step": np.array(step),
                     "rng": np.array(json.dumps(md.rng.bit_generator.state))}, meta)

    t_start = t_ckpt = time.time()
    done_here = 0
    while step < n_total:
        try:
            md.step()
        except RuntimeError as err:                 # SHAKE failing: the forces tore a molecule apart (a model's blow-up)
            meta["stopped"] = f"{err} at step {step + 1} ({md.time_fs / 1000:.3f} ps)"
            say(f"{path}: {meta['stopped']}")
            break
        step += 1
        done_here += 1
        if step % 100 == 0:
            md.remove_com_velocity()
        if not (np.isfinite(md.E_pot) and np.all(np.isfinite(md.A)) and np.all(np.isfinite(md.V))):
            meta["stopped"] = f"non-finite energy or forces at step {step} ({md.time_fs / 1000:.3f} ps)"
            say(f"{path}: {meta['stopped']}")
            break
        if step % LOG_EVERY == 0:
            log.append((md.time_fs / 1000.0, md.temperature(), md.E_pot, md.constraint_error(), md.conserved()))
        if step > n_equil and (step - n_equil) % save_every == 0:
            pos = md.positions()
            for k, v in engine.observe(pos, cell).items():
                frames[k].append(v)
            frames["positions"].append(pos)
            frames["time_ps"].append(md.time_fs / 1000.0)
        over = (time.time() - t_start) > max_hours * 3600.0 or (stop_after_steps is not None and done_here >= stop_after_steps)
        if over or time.time() - t_ckpt > ckpt_min * 60.0:
            write()
            t_ckpt = time.time()
            if over:
                say(f"{path}: stopped for the time limit at step {step} of {n_total} ({md.time_fs / 1000:.2f} ps); "
                    f"send the same task again to continue")
                return meta
    meta["completed"] = meta["stopped"] is None and step >= n_total
    meta["seconds_last_job"] = time.time() - t_start
    write()
    say(f"{path}: {'completed' if meta['completed'] else 'stopped'} at step {step} ({md.time_fs / 1000:.2f} ps), "
        f"{len(frames['time_ps'])} frames")
    return meta


def run_run(a):
    cfg = load_md(a.md)
    r = find_run(cfg, a.run)
    m = cfg["models"][r["model"]]
    if m["engine"] == "harness" and m.get("x32", True):
        import sseft  # noqa: F401 -- sseft turns x64 on at import; single precision is set after it
        import jax
        jax.config.update("jax_enable_x64", False)
    rep = tuple(int(x) for x in r.get("rep", (1, 1, 1)))
    pos0, cell, _, _ = start_cell(int(r.get("start_frame", 0)), rep)
    os.makedirs(cfg["out"], exist_ok=True)
    path = os.path.join(cfg["out"], f"traj_{r['label']}" + ("_smoke" if a.smoke else "") + ".npz")
    t0 = time.time()
    eng = make_engine(cfg, r, pos0, cell)
    print(f"{r['label']}: {len(pos0) // 3} molecules, {eng.info['engine']} {r['model']}, {r['boundary']}"
          + (f" D {r['D_V_A']} V/A" if r["boundary"] == "fixedD" else "") + f"  [setup {time.time() - t0:.0f} s]",
          flush=True)
    seq = np.random.SeedSequence([int(r.get("traj_seed", 0)), len(pos0), zlib.crc32(r["label"].encode())])
    meta = {"label": r["label"], "run": r, "n": len(pos0) // 3, "rep": list(rep), "cell": np.asarray(cell).tolist(),
            "exploratory": True}
    if a.smoke:
        simulate(eng, pos0, cell, path, seq, meta, equil_ps=0.0, sample_ps=0.04, save_every=5, ckpt_min=1e9,
                 max_hours=1.0, stop_after_steps=a.smoke_steps)
        return
    simulate(eng, pos0, cell, path, seq, meta, equil_ps=float(r["equil_ps"]), sample_ps=float(r["sample_ps"]),
             save_every=int(r["save_every"]), ckpt_min=float(r.get("ckpt_min", 10.0)),
             max_hours=float(r.get("max_hours", 46.0)))


# --------------------------------------------------------------------------------------------- eps_inf
def run_epsinf(a):
    """the model's clamped-nuclei eps_inf (sseft.model.dielectric_inf, tin-foil, double precision) on the first --frames
    of A1's validation cells: its isotropic part, mean and spread, into <out>/epsinf_<model>.json."""
    import jax
    import jax.numpy as jnp
    import e4_a3_bulk as B
    import e4_a3_train as TR
    import e4_water as E4
    from sseft import model as M, water as W
    from sseft.structure import pad_batch
    cfg = load_md(a.md)
    m = cfg["models"][a.model]
    if m["engine"] != "harness":
        raise SystemExit("eps_inf is our arms' (the MACE family has no response here)")
    mc, j18, a3, setup, params, rec = B.load_run(m["variant"], m["arm"], int(m["seed"]),
                                                 m.get("bulk", "configs/e4_a3_bulk.yaml"))
    K, om = int(mc["model"]["K"]), float(mc["model"]["omega0"])
    X = TR.cell_arrays(a3["cells"], a3["d3"])
    d3 = json.load(open(a3["pins"]))["d3"]
    rung = E4.in_cell(setup["rung_cell"], W.ang_to_bohr(X["cell"]))
    frames = np.flatnonzero(X["split"] == "valid")[:a.frames]
    sts = B.wp5_pin(X, d3, K, om)([X["positions"][f] for f in frames], X["cell"])
    eps = jax.jit(lambda p, b: M.dielectric_inf(p, rung, b))
    vals = []
    for st in sts:
        b = {k: jnp.asarray(v[0]) for k, v in pad_batch([st], n_freq=rung.K).items()}
        vals.append(np.asarray(eps(jax.tree_util.tree_map(jnp.asarray, params), b)))
    iso = [float(np.trace(e) / 3) for e in vals]
    rec = {"model": a.model, "spec": m, "frames": [int(f) for f in frames], "eps_inf_iso": iso,
           "mean": float(np.mean(iso)), "sd": float(np.std(iso, ddof=1)) if len(iso) > 1 else None,
           "written": time.strftime("%Y-%m-%d %H:%M")}
    os.makedirs(cfg["out"], exist_ok=True)
    json.dump(rec, open(os.path.join(cfg["out"], f"epsinf_{a.model}.json"), "w"), indent=1)
    print(f"{a.model}: eps_inf {rec['mean']:.4f} (sd {rec['sd']}) on {len(iso)} validation cells")


# --------------------------------------------------------------------------------------------- the reading
def blocks_of(t_ps, block_ps=BLOCK_PS):
    t = np.asarray(t_ps, float)
    return np.floor((t - t[0]) / block_ps).astype(int) if len(t) else np.zeros(0, int)


def jackknife(values_by_block, stat):
    """(the statistic on every block together, its jackknife standard error over the blocks)."""
    ids = sorted(values_by_block)
    full = stat(np.concatenate([values_by_block[i] for i in ids]))
    if len(ids) < 3:
        return float(full), float("nan")
    loo = np.array([stat(np.concatenate([values_by_block[j] for j in ids if j != i])) for i in ids])
    n = len(ids)
    return float(full), float(np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2)))


def eps_estimates(M, t_ps, V, boundary, D_V_A, eps_inf=None, T=T_K):
    """eps_s (and its jackknife error) from the cell's whole dipole M (F, 3) e A in a cell of volume V A^3."""
    kT = KB_EV * T
    C = 4.0 * math.pi * KE / (V * kT)                       # (e A)^-2: 4 pi / (V k T) in units where M is in e A
    b = blocks_of(t_ps)
    byb = {int(i): np.asarray(M)[b == i] for i in np.unique(b)}
    out = {}
    if boundary == "tinfoil":
        var = lambda x: float(np.sum(np.var(x, axis=0)))                          # noqa: E731
        out["var_M"] = jackknife(byb, var)
        if eps_inf is not None:
            out["eps_s"] = jackknife(byb, lambda x: eps_inf + C / 3.0 * var(x))
    else:
        if abs(D_V_A) > 0:
            Ez = lambda x: D_V_A - 4.0 * math.pi * KE * float(np.mean(x[:, 2])) / V        # noqa: E731
            out["E_z_V_A"] = jackknife(byb, Ez)
            out["eps_s"] = jackknife(byb, lambda x: D_V_A / Ez(x))
        elif eps_inf is not None:
            out["eps_s_from_D0"] = jackknife(byb, lambda x: 1.0 / (1.0 / eps_inf - C * float(np.var(x[:, 2]))))
    return out


def run_read(a):
    from sseft import rigidmd as R
    cfg = load_md(a.md)
    rows = []
    for path in sorted(glob.glob(os.path.join(cfg["out"], "traj_*.npz"))):
        if path.endswith("_smoke.npz") and not a.smoke:
            continue
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        r = meta["run"]
        log = np.asarray(d["log"])
        cell = np.asarray(meta["cell"], float)
        V = abs(np.linalg.det(cell))
        n = meta["n"]
        row = {"label": r["label"], "model": r["model"], "group": r.get("group", r["model"]), "boundary": r["boundary"],
               "D_V_A": r.get("D_V_A", 0.0), "n": n, "sampled_ps": meta.get("sampled_ps"),
               "completed": meta.get("completed"), "stopped": meta.get("stopped")}
        if len(log) > 2:
            t, T, cons = log[:, 0], log[:, 1], log[:, 4]
            row["T_mean"] = float(np.mean(T[len(T) // 5:]))
            span = (t[-1] - t[0]) / 1000.0
            row["conserved_drift_kcal_per_mol_per_ns_per_molecule"] = (
                float(np.polyfit(t, cons, 1)[0] * 1000.0 / n) if span > 0 else None)
            row["constraint_error_max"] = float(np.max(log[:, 3]))
        P = np.asarray(d["positions"]) if "positions" in d.files else np.zeros((0, 3 * n, 3))
        if len(P):
            sub = P[::max(1, len(P) // 200)]
            rr, g = R.rdf_oo(sub, cell)
            k = int(np.argmax(g))
            row["g_OO_peak"] = {"r_A": float(rr[k]), "g": float(g[k])}
            row["g_OO"] = {"r_A": [float(x) for x in rr], "g": [float(x) for x in g]}
        if "M" in d.files and len(d["M"]):
            ei = None
            ep = os.path.join(cfg["out"], f"epsinf_{r['model']}.json")
            if os.path.exists(ep):
                ei = json.load(open(ep))["mean"]
            row["eps_inf"] = ei
            row["dielectric"] = eps_estimates(d["M"], d["time_ps"], V, r["boundary"], float(r.get("D_V_A", 0.0)), ei)
        rows.append(row)
    if not rows:
        raise SystemExit(f"no trajectories in {cfg['out']}")
    print("label / model / boundary: molecules, ps sampled (status) | T | drift (kcal/mol/ns/molecule) | g_OO peak | eps_s")
    for row in rows:
        dd = row.get("dielectric", {})
        e = dd.get("eps_s") or dd.get("eps_s_from_D0")
        print(f"{row['label']:20s} {row['model']:12s} {row['boundary']:7s}"
              + (f" D={row['D_V_A']:g}" if row["boundary"] == "fixedD" else "      ")
              + f": {row['n']:4d}, {row['sampled_ps'] or 0:8.1f} ps ({'done' if row['completed'] else row['stopped'] or 'running'})"
              f" | {row.get('T_mean', float('nan')):6.1f} | {row.get('conserved_drift_kcal_per_mol_per_ns_per_molecule') or float('nan'):+.3f}"
              f" | {row.get('g_OO_peak', {}).get('r_A', float('nan')):.2f} A, {row.get('g_OO_peak', {}).get('g', float('nan')):.2f}"
              f" | " + (f"{e[0]:.1f} +- {e[1]:.1f}" if e else "-"))
    groups = {}
    for row in rows:
        e = row.get("dielectric", {}).get("eps_s")
        if e:
            groups.setdefault(row["group"], []).append((row["label"], row["boundary"], e))
    if groups:
        print("\neps_s by boundary, each group one model (tin-foil's fluctuation against the fixed D's response):")
        for gname, es in groups.items():
            print(f"  {gname}: " + "; ".join(f"{lab} ({bd}) {e[0]:.1f} +- {e[1]:.1f}" for lab, bd, e in es))
    os.makedirs(cfg["out"], exist_ok=True)
    json.dump({"rows": rows, "written": time.strftime("%Y-%m-%d %H:%M"), "exploratory": True},
              open(os.path.join(cfg["out"], "read.json"), "w"), indent=1)
    print(f"\nwritten {os.path.join(cfg['out'], 'read.json')}")


def run_list(a):
    cfg = load_md(a.md)
    for i, r in enumerate(cfg["runs"]):
        m = cfg["models"][r["model"]]
        print(f"{i:3d} {r['label']:22s} {m['engine']:7s} {r['model']:12s} {r['boundary']:7s} D={r['D_V_A']:<5g} "
              f"rep={r.get('rep')} {r.get('sample_ps')} ps")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--md", default=MD_CONFIG)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--run", default=None)
    p.add_argument("--index", type=int, default=None, help="the run by its place in the config (an array task)")
    p.add_argument("--smoke", action="store_true", help="a few steps, written apart (_smoke)")
    p.add_argument("--smoke_steps", type=int, default=10)
    e = sub.add_parser("epsinf")
    e.add_argument("--model", required=True)
    e.add_argument("--frames", type=int, default=8)
    r = sub.add_parser("read")
    r.add_argument("--smoke", action="store_true")
    sub.add_parser("list")
    a = ap.parse_args()
    os.chdir(REPO)
    if a.cmd == "run":
        if a.run is None:
            if a.index is None:
                raise SystemExit("--run or --index")
            a.run = load_md(a.md)["runs"][a.index]["label"]
        run_run(a)
    elif a.cmd == "epsinf":
        run_epsinf(a)
    elif a.cmd == "read":
        run_read(a)
    else:
        run_list(a)


if __name__ == "__main__":
    main()
