"""
e4_job17p.py -- E4 job 17P (notes/e4-job17p-preregistration.md): does a learned response do what ours does where
nothing screens?  PolarMACE (charges, atomic multipoles and their response to the field, learned) and MACE-LES with a
dipole loss, trained on job 18's clusters and training probes with MB-pol's energies, forces and dipoles, read on job
17's far field (cluster pairs, far probes, slabs) and on the clusters' polarisability, beside job 18's runs of our model,
the dagger, our learned charges, E_0 alone, MACE-LES and MACE.  MB-pol is the truth (circular for our model, whose pins
are MB-pol's; not for PolarMACE, which learns everything from the same data).

    python scripts/e4_job17p.py make --mbx external/mbx/build/MBX     # CPU: MB-pol's dipoles and response; the sets
    python scripts/e4_job17p.py harness --run results/e4_job18p/M_16C2pm_us_d20_seed0   # GPU: dipoles and response
    python scripts/e4_job17.py harness --run results/e4_job18p/M_16C2pm_us_d20_seed0 --out_dir results/e4_job17p
    python baselines/mace/energies.py <model> data/e4/job17_clusters.extxyz data/e4/job17_slabs.extxyz \
        data/e4/probes_mbpol_far.extxyz                                   # GPU: --tag job17 (and job18, job18m)
    python baselines/mace/response.py <model> data/e4/job17p_response.extxyz          # GPU: --tag job17p
    python scripts/e4_job17p.py read                                      # NumPy only

`make` writes, from job 18's files (data/e4/job18_{train,valid}.extxyz, job18_clusters.npz), job 17's
(data/e4/job17_mbpol.npz) and the probes (data/e4/probes_mbpol.npz):
  data/e4/job17p_train.extxyz    job 18's training clusters with MB-pol's dipole (REF_dipole, e A), then the training
                                 probes (core and probe molecule) and their cores, each with energy, forces and dipole
  data/e4/job17p_valid.extxyz    job 18's validation clusters with their dipoles
  data/e4/job17p_response.extxyz the response set, open: an isolated monomer; job 17's single clusters (A and B of every
                                 pair, 8 and 16 molecules); job 18's test clusters of 6, 16, 32 and 64 molecules
  data/e4/job17p_response.npz    MB-pol on the response set: the dipole (permanent and induced), the induced dipole at
                                 zero field and the response to a uniform field (clamped nuclei, A^3)
  data/e4/job17p_done.json       last, with the files' hashes

`harness` reads one of job 18's harness runs (its json and .params.pkl) on the response set: the dipole of its charges
plus the read-out's induced dipole, and the read-out's response to a uniform field.  30 Nov (the first run's task 0
stalled compiling sseft.model.induced_response -- jacfwd of a gradient through the whole model -- on the large
clusters): the response is the induced dipole's central difference at +-DELTA, each dipole one gradient (a force
evaluation's cost), and a structure that still fails is recorded as NaN and the rest go on.  v0.0.49: the dipole is the
whole structure's (sseft.model.whole_induced_dipole), as MB-pol's is; energy_single's field derivative on an open
structure is the interaction's alone.

`read` reads K17P.1-K17P.6 (the pre-registration's section 5) and the readings beside them.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e4_job17 as J17                                       # noqa: E402  (NumPy only)
import e4_job18 as J18                                       # noqa: E402  (NumPy only at import)

KCAL = J18.KCAL
EV_PER_HARTREE = J18.EV_PER_HARTREE
BOHR_PER_ANGSTROM = J18.BOHR_PER_ANGSTROM
EV_ANG_PER_HARTREE_BOHR = J18.EV_ANG_PER_HARTREE_BOHR

PAIRS_NPZ = J17.TRUTH                                        # data/e4/job17_mbpol.npz
CLUSTERS = J18.OUT                                           # data/e4/job18_clusters.npz
PROBES = J18.PROBES                                          # data/e4/probes_mbpol.npz
XYZ_IN = {"train": J18.XYZ["train"], "valid": J18.XYZ["valid"]}
XYZ = {"train": "data/e4/job17p_train.extxyz", "valid": "data/e4/job17p_valid.extxyz"}
RESP_XYZ = "data/e4/job17p_response.extxyz"
RESP = "data/e4/job17p_response.npz"
DONE = "data/e4/job17p_done.json"
OUT_DIR = "results/e4_job17p"
MACE_DIR = "results/e4_job18_mace"
RESP_SIZES = (6, 16, 32, 64)                                 # job 18's test clusters read for the response
DELTA = J18.DELTA                                            # e/A^2, MB-pol's field step

# the harness's runs (job 18's), by role: (directory, rung, seeds)
HARNESS = {"ours": ("results/e4_job18p", "M_16C2pm_us_d20", (0, 1)),       # E4's model, read-out on the probes alone
           "calibrated": ("results/e4_job18", "M_16C2pm_us_d20", (0, 1)),  # the same, calibrated on clusters (beside)
           "dagger": ("results/e4_job18", "M_16pm_us_d20", (0, 1)),
           "learned": ("results/e4_job18", "M_1w100", (0, 1)),
           "cutoff": ("results/e4_job18", "M_inf", (0, 1))}
# the MACE models (results/e4_job18_mace/<group>_s<seed>/<group>_job18_s<seed>_stagetwo*.npz)
MACE_GROUPS = ("polarmace", "polarmace1", "lesdip", "maceles", "mace")
POLAR = ("polarmace", "polarmace1")
FAR_GAP = J17.FAR_GAP                                        # 9 A: the registered gaps start here
TAIL = (16.0, 30.0)                                          # the decay read beside: interaction rms at 30 A over 16 A
NET_GAP = 30.0                                               # K17P.6's gap
K17P_1, K17P_2, K17P_3, K17P_4, K17P_5, K17P_6 = 0.05, 0.15, 0.05, 0.10, 0.10, 0.01


# ---------------------------------------------------------------- make (CPU, MBX) -----------------------------------
def read_xyz(path):
    """[(positions (A), REF_energy eV or None, REF_forces eV/A or None, tags {name: str})] of an extxyz written by
    e4_job18.write_extxyz or write_xyz here (open frames, species O H H)."""
    out = []
    with open(path) as fh:
        lines = fh.read().splitlines()
    k = 0
    while k < len(lines):
        if not lines[k].strip():
            k += 1
            continue
        n = int(lines[k]); head = lines[k + 1]
        rows = [ln.split() for ln in lines[k + 2:k + 2 + n]]
        k += 2 + n
        tags = {}
        for tok in head.replace('pbc="F F F"', "").split():
            if "=" in tok and not tok.startswith("Properties="):
                key, val = tok.split("=", 1)
                tags[key] = val
        pos = np.array([[float(x) for x in r[1:4]] for r in rows])
        F = np.array([[float(x) for x in r[4:7]] for r in rows]) if len(rows[0]) >= 7 else None
        E = float(tags.pop("REF_energy")) if "REF_energy" in tags else None
        out.append((pos, E, F, tags))
    return out


def write_xyz(path, frames):
    """open frames (pbc F F F): [(positions A, energy eV or None, forces eV/A or None, dipole e A (3,), tags)]."""
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        for pos, E, F, mu, tags in frames:
            props = "species:S:1:pos:R:3" + (":REF_forces:R:3" if F is not None else "")
            head = (f'Properties={props} REF_dipole="{mu[0]:.10f} {mu[1]:.10f} {mu[2]:.10f}" pbc="F F F"'
                    + (f" REF_energy={E:.12f}" if E is not None else "")
                    + "".join(f" {a}={b}" for a, b in tags.items()))
            fh.write(f"{len(pos)}\n{head}\n")
            for i, (s, (x, y, z)) in enumerate(zip(np.tile(["O", "H", "H"], len(pos) // 3), pos)):
                line = f"{s} {x:.10f} {y:.10f} {z:.10f}"
                if F is not None:
                    line += " " + " ".join(f"{v:.10f}" for v in F[i])
                fh.write(line + "\n")
    os.replace(tmp, path)
    return path


def dipole(truth, pos):
    """the truth's dipole of an open structure at zero field (e A): its sites' charges and induced dipoles."""
    truth.set_external_field(pos, None)
    s = truth.sites(pos)
    return (np.asarray(s["charges"])[:, None] * np.asarray(s["xyz"])).sum(axis=0) + np.asarray(s["induced"]).sum(axis=0)


def probe_frames(truth, path):
    """the training probes (core and probe molecule) and each core once: [(positions, E eV, F eV/A, mu, tags)]."""
    d = np.load(path, allow_pickle=False)
    off = np.asarray(d["train_offsets"], int)
    ids = np.asarray(d["train_core_id"])
    out, seen = [], set()
    for i in range(len(off) - 1):
        pos = np.asarray(d["train_positions"][off[i]:off[i + 1]], float)
        for kind, p in (("probe", pos), ("probe_core", pos[:-3])):
            if kind == "probe_core":
                if int(ids[i]) in seen:
                    continue
                seen.add(int(ids[i]))
            e, f = truth.energy_forces(p)
            out.append((p, e * EV_PER_HARTREE, np.asarray(f) * EV_ANG_PER_HARTREE_BOHR, dipole(truth, p),
                        {"n_mol": len(p) // 3, "kind": kind}))
    return out


def response_structures(clusters_path=CLUSTERS, pairs_path=PAIRS_NPZ, sizes=RESP_SIZES):
    """[(kind, n molecules, positions)]: an isolated monomer; job 17's single clusters A and B; job 18's test clusters."""
    d = np.load(clusters_path, allow_pickle=False)
    P = J18.unragged(np.asarray(d["train_positions"]), np.asarray(d["train_offsets"]))
    out = [("monomer", 1, next(p for p in P if len(p) == 3))]
    q = np.load(pairs_path, allow_pickle=False)
    for n in sorted({int(k[1:].split("_")[0]) for k in q.files if k.startswith("c") and k.endswith("_A")}):
        A, B = np.asarray(q[f"c{n}_A"]), np.asarray(q[f"c{n}_B"])
        for p in range(len(A)):
            out.append(("pairA", n, A[p]))
            out.append(("pairB", n, B[p, 0]))
    T = J18.unragged(np.asarray(d["test_positions"]), np.asarray(d["test_offsets"]))
    size = np.asarray(d["test_size"], int)
    for k in np.flatnonzero(np.isin(size, sizes)):
        out.append(("test", int(size[k]), T[k]))
    return out


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def make(truth, a):
    t0 = time.time()
    for split in ("train", "valid"):
        fr = read_xyz(a.xyz_in[split])
        out = []
        for k, (pos, E, F, tags) in enumerate(fr):
            if k % 100 == 0:                                   # the files and the truth agree
                e = truth.energy(pos) * EV_PER_HARTREE
                if abs(e - E) > 1e-6:
                    raise RuntimeError(f"{a.xyz_in[split]} frame {k}: REF_energy {E} eV, the truth's {e} eV")
            out.append((pos, E, F, dipole(truth, pos), tags))
        if split == "train":
            pr = probe_frames(truth, a.probes)
            out += pr
            print(f"  {len(pr)} probe frames added to training ({sum(1 for f in pr if f[4]['kind'] == 'probe')} probes)",
                  flush=True)
        write_xyz(a.xyz[split], out)
        mus = np.array([f[3] for f in out])
        print(f"  {a.xyz[split]}: {len(out)} frames, dipole rms {np.sqrt(np.mean(np.sum(mus ** 2, 1))):.4f} e A  "
              f"[{time.time() - t0:.0f} s]", flush=True)
    rs = response_structures(a.clusters, a.pairs, a.sizes)
    MU, M0, R = [], [], []
    for k, (kind, n, pos) in enumerate(rs):
        mu = dipole(truth, pos)
        m0, r = J18.cluster_response(truth, pos, DELTA)
        MU.append(mu); M0.append(m0); R.append(r)
    MU, M0, R = np.array(MU), np.array(M0), np.array(R)
    kinds = np.array([k for k, _, _ in rs]).astype("U8")
    ns = np.array([n for _, n, _ in rs], int)
    P, off = J18.ragged([p for _, _, p in rs])
    write_xyz(a.resp_xyz, [(p, None, None, mu, {"n_mol": n, "kind": kind}) for (kind, n, p), mu in zip(rs, MU)])
    tmp = a.resp + ".tmp.npz"
    np.savez(tmp, kind=kinds, size=ns, positions=P, offsets=off, dipole=MU, induced=M0, response=R)
    os.replace(tmp, a.resp)
    iso = np.trace(R, axis1=1, axis2=2) / 3 / ns
    for kind in ("monomer", "pairA", "test"):
        for n in sorted(set(ns[kinds == kind].tolist())):
            s = (kinds == kind) & (ns == n)
            print(f"  MB-pol, {kind} of {n}: polarisability per molecule {iso[s].mean():.4f} +- {iso[s].std():.4f} A^3, "
                  f"dipole rms {np.sqrt(np.mean(np.sum(MU[s] ** 2, 1))):.4f} e A", flush=True)
    done = {"seconds": time.time() - t0, **{os.path.basename(p): file_hash(p) for p in
                                              (a.xyz["train"], a.xyz["valid"], a.resp_xyz, a.resp)}}
    with open(a.done, "w") as fh:
        json.dump(done, fh)
    print(f"written {', '.join(list(a.xyz.values()) + [a.resp_xyz, a.resp])}; done  [{time.time() - t0:.0f} s]",
          flush=True)


def run_make(a):
    from sseft.mbpol import MBPol
    make(MBPol(a.mbx), a)


# ---------------------------------------------------------------- harness (GPU) -------------------------------------
def load_response(path=RESP):
    d = np.load(path, allow_pickle=False)
    return {"kind": np.asarray(d["kind"]), "size": np.asarray(d["size"], int),
            "positions": J18.unragged(np.asarray(d["positions"]), np.asarray(d["offsets"])),
            "dipole": np.asarray(d["dipole"]), "induced": np.asarray(d["induced"]), "response": np.asarray(d["response"])}


def load_run(run, clusters):
    """(params, the open rung, the clusters (J18.load_clusters), rung name, seed) of one of job 18's harness runs, the
    rung rebuilt as e4_job18.py train built it."""
    import pickle
    import jax
    import e4_water as E4
    from sseft import water as W
    with open(run + ".json") as fh:
        js = json.load(fh)
    with open(run + ".params.pkl", "rb") as fh:
        params = jax.tree_util.tree_map(jax.numpy.asarray, pickle.load(fh))
    cfg = E4.merge(E4.load_config(None), js["config"])
    name, seed = js["rung"], int(js["seed"])
    K, om = int(cfg["model"]["K"]), float(cfg["model"]["omega0"])
    C = J18.load_clusters(clusters)
    cell = np.eye(3) * J17.cubic_length(np.asarray(np.load(C["meta"]["train_source"])["cell"]).reshape(-1, 3, 3)[0]) \
        * BOHR_PER_ANGSTROM
    _, rung_open = E4.rungs_for(name, cfg, cell)
    rung_open = E4.warm_started(name, rung_open, W.pin_rigid_site_model(
        [W.water_structure(C["train"][0][0], pinned_q=False)], C["site_q"], C["site_gamma"], K, om,
        dispersion=C.get("dispersion")))
    return params, rung_open, C, name, seed


def permanent_dipole(b, q, P, msites):
    """the model's permanent charges' dipole (e A) of an open structure with atoms at P (n, 3) A: the atoms' charges q
    and, for a rung with M-sites, each site's charge at the site.  1 Dec (v0.0.49): the sites were left out, so a rung
    with M-sites read the dipole of a structure carrying +1.2 e a molecule, depending on the origin (relative errors of
    49-278 in the first read)."""
    mask = np.asarray(b["mask"], bool)
    perm = (np.asarray(q)[mask][:, None] * P).sum(axis=0)
    if msites:
        on = np.asarray(b["vs_mask"], bool)
        Pp = np.zeros((len(mask), 3))
        Pp[mask] = P
        perm = perm + (np.asarray(b["vs_q"])[on][:, None] * (np.asarray(b["vs_w"]) @ Pp)[on]).sum(axis=0)
    return perm


def run_harness(a):
    """one of job 18's runs on the response set: its charges' dipole plus the read-out's induced dipole at zero field
    (e A), and the read-out's response to a uniform field (A^3)."""
    J17.no_gpu_autotune()
    import jax
    import sseft
    from sseft import model as M, structure as S, water as W
    params, rung_open, C, name, seed = load_run(a.run, a.clusters)
    K, om = int(rung_open.K), float(rung_open.omega0)
    R = load_response(a.resp)
    structs = W.pin_rigid_site_model([W.water_structure(p, pinned_q=False) for p in R["positions"]], C["site_q"],
                                     C["site_gamma"], K, om, dispersion=C.get("dispersion"))
    print(f"{a.run}: {name} seed {seed} (sseft {sseft.__version__}, JAX {jax.__version__}, {jax.devices()}); "
          f"{len(structs)} response structures", flush=True)
    h = DELTA / BOHR_PER_ANGSTROM ** 2                     # MB-pol's field step, e/A^2, in e/bohr^2
    # v0.0.49: the WHOLE structure's dipole (sseft.model.whole_energy): energy_single's interaction energy subtracts each
    # molecule alone in the same field, so its derivatives would leave out every molecule's own response
    dip = jax.jit(lambda b, ext: M.whole_induced_dipole(params, rung_open, {**b, "E_ext": ext}))
    aux = jax.jit(lambda b: M.energy_single(params, rung_open, b)[1])
    t0 = time.time()
    mu, m0, rr, failed = [], [], [], []
    for k, st in enumerate(structs):
        b = {kk: v[0] for kk, v in S.pad_batch([st], n_freq=rung_open.K).items()}
        try:
            if rung_open.band_fields >= 0:
                z = jax.numpy.zeros(3, b["positions"].dtype)
                Mi = np.asarray(dip(b, z))
                Ri = np.zeros((3, 3))
                for j in range(3):
                    e = np.zeros(3); e[j] = h
                    Ri[:, j] = (np.asarray(dip(b, z + e)) - np.asarray(dip(b, z - e))) / (2 * h)
                Mi, Ri = Mi / BOHR_PER_ANGSTROM, Ri / BOHR_PER_ANGSTROM ** 3
            else:
                Mi, Ri = np.zeros(3), np.zeros((3, 3))
            ax = aux(b)
            if "q" in ax:
                perm = permanent_dipole(b, ax["q"], np.asarray(R["positions"][k]), bool(rung_open.msites))
            else:
                perm = np.full(3, np.nan)
        except Exception as e:                          # noqa: BLE001 -- out of memory, say: recorded, the rest go on
            print(f"  structure {k} ({R['kind'][k]}, {R['size'][k]} molecules) FAILED: {type(e).__name__}: "
                  f"{str(e)[:200]}", flush=True)
            failed.append(k)
            Mi, Ri, perm = np.full(3, np.nan), np.full((3, 3), np.nan), np.full(3, np.nan)
        mu.append(perm + Mi); m0.append(Mi); rr.append(Ri)
        if (k + 1) % 25 == 0 or k + 1 == len(structs):
            print(f"  {k + 1} of {len(structs)} ({R['size'][k]} molecules)  [{time.time() - t0:.0f} s]", flush=True)
    out = {"run": a.run, "rung": name, "seed": seed, "sseft": sseft.__version__, "response_hash": file_hash(a.resp),
           "dipole": np.array(mu).tolist(), "induced": np.array(m0).tolist(), "response": np.array(rr).tolist(),
           "failed": failed, "field_step_au": h, "seconds": time.time() - t0}
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, "response__" + J17.harness_tag(a.run) + ".json")
    with open(path, "w") as fh:
        json.dump(out, fh)
    print(f"written {path}  [{time.time() - t0:.0f} s]", flush=True)


# ---------------------------------------------------------------- the readings (NumPy) ------------------------------
def response_errors(model_R, model_mu, truth):
    """by group (kind, size): the isotropic polarisability per molecule, model and truth (A^3), the relative rms error
    of the isotropic polarisability and of the dipole over the group's structures."""
    iso_m = np.trace(np.asarray(model_R), axis1=1, axis2=2) / 3
    iso_t = np.trace(truth["response"], axis1=1, axis2=2) / 3
    mu_m, mu_t = np.asarray(model_mu), truth["dipole"]
    out = {}
    for kind in ("monomer", "pair", "test"):
        sel_k = np.char.startswith(truth["kind"].astype(str), kind)
        for n in sorted(set(truth["size"][sel_k].tolist())):
            s = sel_k & (truth["size"] == n)
            dm = mu_m[s] - mu_t[s]
            ok = bool(np.all(np.isfinite(iso_m[s])))           # a group with a failed structure is not read
            out[f"{kind}{n}"] = {
                "alpha_model": float(np.mean(iso_m[s]) / n) if ok else None, "alpha_truth": float(np.mean(iso_t[s]) / n),
                "alpha_rel_rms": (float(np.sqrt(np.mean((iso_m[s] - iso_t[s]) ** 2)) / np.sqrt(np.mean(iso_t[s] ** 2)))
                                  if ok else None),
                "dipole_rel_rms": (float(np.sqrt(np.mean(np.sum(dm ** 2, 1))) / np.sqrt(np.mean(np.sum(mu_t[s] ** 2, 1))))
                                   if np.all(np.isfinite(dm)) else None)}
    return out


def mace_paths(group, seed, tag, mace_dir=MACE_DIR):
    return os.path.join(mace_dir, f"{group}_s{seed}", f"{group}_job18_s{seed}_stagetwo_{tag}.npz")


def mace_pairs(z, T):
    """a MACE model on job 17's pairs: its interaction (kcal/mol, (P, G) by size) and, from its charges, each cluster's
    net charge in AB (A's atoms' sum, (P, G)) when it has charges."""
    fr = J17.cluster_frames(T)
    stem = os.path.splitext(os.path.basename(J17.CLUSTERS_XYZ))[0]
    E, Q = J17.les_set(z, stem)
    if len(E) != len(fr):
        raise ValueError(f"{len(E)} energies for {len(fr)} cluster frames")
    inter, net, k = {}, {}, 0
    for n in T["sizes"]:
        c = T["clusters"][n]
        P, G = c["B"].shape[:2]
        inter[n], net[n] = np.zeros((P, G)), np.full((P, G), np.nan)
        for p in range(P):
            eA, eB = E[k], E[k + 1]
            nA = len(c["A"][p])
            k += 2
            for g in range(G):
                inter[n][p, g] = (E[k] - eA - eB) * J17.KCAL_PER_EV
                if len(Q[k]):
                    net[n][p, g] = float(np.sum(Q[k][:nA]))
                k += 1
    return inter, net


def tail_ratio(inter, T):
    """the interaction's rms at TAIL[1] over at TAIL[0], the sizes pooled (MB-pol keeps about 0.22-0.25: R^-3)."""
    g = list(T["gaps"])
    a, b = g.index(TAIL[0]), g.index(TAIL[1])
    return float(J17.rms(J17.pooled(inter, T["sizes"], b)) / J17.rms(J17.pooled(inter, T["sizes"], a)))


def seed_mean(vals):
    v = [x for x in vals if x is not None]
    return float(np.mean(v)) if v else None


def evaluate(T, S, truth_resp, harness, harness_resp, mace, far_path=PROBES):
    """the readings: T job 17's truth (J17.load_truth), S its slabs (npz), truth_resp the response set's truth
    (load_response); harness {role: {seed: J17 harness json}}, harness_resp {role: {seed: response json}}; mace {group:
    {seed: {"job17": npz path, "job17p": ..., "job18m": ...}}}."""
    import e4_far
    ref = J17.truth_interactions(T)
    tot = {n: ref[n]["total"] for n in T["sizes"]}
    gaps = list(T["gaps"])
    far = [k for k, g in enumerate(gaps) if g >= FAR_GAP]
    ev = {"gaps": gaps, "truth": {"tail": tail_ratio(tot, T),
                                  "induced_share": [float(J17.rel_rmse(J17.pooled(tot, T["sizes"], k) - J17.pooled(
                                      {n: ref[n]["induced"] for n in T["sizes"]}, T["sizes"], k),
                                      J17.pooled(tot, T["sizes"], k))) for k in range(len(gaps))]},
          "arms": {}}
    dt = J17.slab_changes(S["energy"], S["slab_frame"], S["slab_gap"])
    for role, by in harness.items():
        arm = {}
        for s, run in by.items():
            r = {"pairs": J17.by_gap(J17.harness_interactions(T, run), tot, T),
                 "tail": tail_ratio(J17.harness_interactions(T, run), T)}
            dm = J17.slab_changes(np.asarray(run["slabs"]), S["slab_frame"], S["slab_gap"])
            r["slabs"] = {g: J17.rel_rmse(dm[g], dt[g]) for g in sorted(dm)}
            src = run.get("source_readings") or {}
            if src.get("probes"):
                p = src["probes"]["by_distance_angstrom"]
                r["probes_left"] = [p[d]["nonadditive_rmse"] / p[d]["nonadditive_rms"] for d in ("10", "12", "15")
                                    if d in p]
            if src.get("far_trimers"):
                r["T5_slope"] = src["far_trimers"]["slope"]
            hr = harness_resp.get(role, {}).get(s)
            if hr is not None:
                r["response"] = response_errors(hr["response"], hr["dipole"], truth_resp)
            arm[s] = r
        ev["arms"][role] = arm
    stem_f = os.path.splitext(os.path.basename(J17.FAR_XYZ))[0]
    for g, by in mace.items():
        arm = {}
        for s, paths in by.items():
            r = {}
            if paths.get("job17") and os.path.exists(paths["job17"]):
                z = np.load(paths["job17"], allow_pickle=False)
                inter, net = mace_pairs(z, T)
                r["pairs"] = J17.by_gap(inter, tot, T)
                r["tail"] = tail_ratio(inter, T)
                if np.all(np.isfinite(J17.pooled(net, T["sizes"], gaps.index(NET_GAP)))):
                    r["net_charge_rms"] = [float(J17.rms(J17.pooled(net, T["sizes"], k))) for k in range(len(gaps))]
                Es = np.asarray(z[f"{os.path.splitext(os.path.basename(J17.SLABS_XYZ))[0]}__energy"]) / EV_PER_HARTREE
                dm = J17.slab_changes(Es, S["slab_frame"], S["slab_gap"])
                r["slabs"] = {gg: J17.rel_rmse(dm[gg], dt[gg]) for gg in sorted(dm)}
                if f"{stem_f}__energy" in z.files and os.path.exists(far_path):
                    mono = None
                    if paths.get("job18m") and os.path.exists(paths["job18m"]):
                        zm = np.load(paths["job18m"], allow_pickle=False)
                        ms = os.path.splitext(os.path.basename(J17.MONO_XYZ))[0]
                        mono = zm[f"{ms}__energy"] if f"{ms}__energy" in zm.files else None
                    rf = e4_far.readings(far_path, z[f"{stem_f}__energy"], monomers_ev=mono)
                    p = rf["probes"]["by_distance_angstrom"]
                    r["probes_left"] = [p[d]["nonadditive_rmse"] / p[d]["nonadditive_rms"] for d in ("10", "12", "15")
                                        if d in p]
                    if rf.get("far_trimers"):
                        r["T5_slope"] = rf["far_trimers"]["slope"]
            if paths.get("job17p") and os.path.exists(paths["job17p"]):
                zr = np.load(paths["job17p"], allow_pickle=False)
                st = os.path.splitext(os.path.basename(RESP_XYZ))[0]
                r["response"] = response_errors(zr[f"{st}__alpha"], zr[f"{st}__dipole"], truth_resp)
                r["response_energy"] = response_errors(zr[f"{st}__alpha_energy"], zr[f"{st}__dipole"], truth_resp)
            if r:
                arm[s] = r
        if arm:
            ev["arms"][g] = arm
    A = ev["arms"]

    def sm_pairs(g):
        by = A.get(g, {})
        if not by:
            return None
        return [seed_mean([r["pairs"][k] for r in by.values() if "pairs" in r]) for k in range(len(gaps))]

    def resp_groups(g, key="alpha_rel_rms"):
        by = A.get(g, {})
        keys = sorted({k for r in by.values() for k in r.get("response", {})})
        return {k: seed_mean([r["response"][k][key] for r in by.values() if k in r.get("response", {})]) for k in keys}

    ev["seed_means"] = {g: {"pairs": sm_pairs(g), "response": resp_groups(g)} for g in A}
    better = None
    cands = [g for g in POLAR if ev["seed_means"].get(g, {}).get("pairs") and None not in
             [ev["seed_means"][g]["pairs"][k] for k in far]]
    if cands:
        better = min(cands, key=lambda g: np.mean([ev["seed_means"][g]["pairs"][k] for k in far]))
    ev["better_polarmace"] = better
    two = lambda g: len([r for r in A.get(g, {}).values() if "pairs" in r]) == 2
    ours = A.get("ours", {})
    ev["K17P.1"] = {"by_seed": {s: [r["pairs"][k] for k in far] for s, r in ours.items()}, "band": K17P_1}
    ev["K17P.1"]["holds"] = (bool(all(r["pairs"][k] <= K17P_1 for r in ours.values() for k in far))
                             if two("ours") else None)
    ld = ev["seed_means"].get("lesdip", {}).get("pairs")
    ev["K17P.2"] = {"seed_mean": [ld[k] for k in far] if ld else None, "band": K17P_2}
    ev["K17P.2"]["holds"] = bool(all(ld[k] >= K17P_2 for k in far)) if two("lesdip") else None
    bp = ev["seed_means"][better]["pairs"] if better else None
    ev["K17P.3"] = {"config": better, "seed_mean": [bp[k] for k in far] if bp else None, "band": K17P_3}
    ev["K17P.3"]["holds"] = bool(all(bp[k] <= K17P_3 for k in far)) if better and two(better) else None
    br = resp_groups(better) if better else {}
    ev["K17P.4"] = {"config": better, "by_group": br, "band": K17P_4}
    ev["K17P.4"]["holds"] = (bool(all(v <= K17P_4 for v in br.values() if v is not None))
                             if better and br and None not in br.values() else None)
    orr = resp_groups("ours")
    ev["K17P.5"] = {"by_group": orr, "band": K17P_5}
    ev["K17P.5"]["holds"] = bool(all(v <= K17P_5 for v in orr.values())) if orr and None not in orr.values() else None
    ng = gaps.index(NET_GAP)
    nets = [r["net_charge_rms"][ng] for r in A.get(better, {}).values() if "net_charge_rms" in r] if better else []
    ev["K17P.6"] = {"config": better, "net_charge_rms": seed_mean(nets) if nets else None, "band": K17P_6}
    ev["K17P.6"]["holds"] = bool(ev["K17P.6"]["net_charge_rms"] <= K17P_6) if len(nets) == 2 else None
    pm = ev["K17P.3"]["holds"] is True and ev["K17P.4"]["holds"] is True
    ev["gate"] = ("PolarMACE matches ours on the far field and the response: the pivot of the programme's section 3 is "
                  "likely" if pm else
                  ("PolarMACE does not match ours on both: Phase A as planned" if None not in
                   (ev["K17P.3"]["holds"], ev["K17P.4"]["holds"]) else "not every reading is there"))
    return ev


def _verdict(h):
    return {True: "holds", False: "FAILS", None: "not read (missing runs)"}[h]


def report(ev):
    f = lambda x, d=3: "-" if x is None else f"{x:.{d}f}"
    gl = lambda v: "-" if v is None else " / ".join(f(x) for x in v)
    far_g = [g for g in ev["gaps"] if g >= FAR_GAP]
    L = ["E4, job 17P (notes/e4-job17p-preregistration.md): a learned response against ours where nothing screens",
         f"  relative rmse of the clusters' interaction at {', '.join(f'{g:g}' for g in far_g)} A unless stated; MB-pol's "
         f"induced share there {gl([s for g, s in zip(ev['gaps'], ev['truth']['induced_share']) if g >= FAR_GAP])}"]
    k = ev["K17P.1"]
    L.append(f"  K17P.1: {_verdict(k['holds'])} (ours, every seed, at most {k['band']:g}): "
             + "; ".join(f"seed {s} {gl(v)}" for s, v in sorted(k["by_seed"].items())))
    k = ev["K17P.2"]
    L.append(f"  K17P.2: {_verdict(k['holds'])} (MACE-LES with dipoles, at least {k['band']:g}): {gl(k['seed_mean'])}")
    k = ev["K17P.3"]
    L.append(f"  K17P.3: {_verdict(k['holds'])} (the better PolarMACE, {k['config']}, at most {k['band']:g}): "
             f"{gl(k['seed_mean'])}")
    k = ev["K17P.4"]
    L.append(f"  K17P.4: {_verdict(k['holds'])} (its polarisability, relative rms at most {k['band']:g} in every group): "
             + ", ".join(f"{g} {f(v)}" for g, v in k["by_group"].items()))
    k = ev["K17P.5"]
    L.append(f"  K17P.5: {_verdict(k['holds'])} (ours, the same): " + ", ".join(f"{g} {f(v)}" for g, v in k["by_group"].items()))
    k = ev["K17P.6"]
    L.append(f"  K17P.6: {_verdict(k['holds'])} (the better PolarMACE's net charge on each cluster at {NET_GAP:g} A, rms, "
             f"at most {k['band']:g} e): {f(k['net_charge_rms'], 4)}")
    L.append(f"  gate: {ev['gate']}")
    L.append("")
    L.append(f"  Beside, not registered (MB-pol's tail, rms at {TAIL[1]:g} over {TAIL[0]:g} A: {f(ev['truth']['tail'])})")
    for g, by in ev["arms"].items():
        for s, r in sorted(by.items()):
            line = f"    {g} seed {s}:"
            if "pairs" in r:
                line += " pairs " + " / ".join(f"{x:.3f}" for x in r["pairs"]) + f" (7-30 A); tail {f(r.get('tail'))}"
            if r.get("net_charge_rms"):
                line += f"; net charge rms {f(r['net_charge_rms'][ev['gaps'].index(NET_GAP)], 4)} e"
            if r.get("slabs"):
                line += "; slabs " + " / ".join(f"{v:.3f}" for _, v in sorted(r["slabs"].items()))
            if r.get("probes_left"):
                line += "; probes left " + " / ".join(f"{v:.3f}" for v in r["probes_left"])
            if "T5_slope" in r:
                line += f"; T5 slope {f(r['T5_slope'], 4)}"
            if r.get("response"):
                line += "; alpha per molecule (truth) " + ", ".join(
                    f"{k} {f(v['alpha_model'])} ({v['alpha_truth']:.3f})" for k, v in r["response"].items())
                dp = [v["dipole_rel_rms"] for v in r["response"].values() if v["dipole_rel_rms"] is not None]
                if dp:
                    line += f"; dipoles rel. rms {min(dp):.3f}-{max(dp):.3f}"
            if r.get("response_energy"):
                line += "; alpha from its energy " + ", ".join(
                    f"{k} {f(v['alpha_model'])}" for k, v in r["response_energy"].items())
            L.append(line)
    return "\n".join(L)


def load_harness(out_dir, T, roles=HARNESS):
    return J17.load_harness(out_dir, T, roles=roles)


def load_harness_response(out_dir, resp_path, roles=HARNESS):
    out, h = {}, file_hash(resp_path)
    for role, (d, rung, seeds) in roles.items():
        for s in seeds:
            p = os.path.join(out_dir, f"response__{os.path.basename(d)}__{rung}__seed{s}.json")
            if not os.path.exists(p):
                continue
            with open(p) as fh:
                r = json.load(fh)
            if r["response_hash"] != h:
                raise ValueError(f"{p} was read on another response set")
            out.setdefault(role, {})[s] = r
    return out


def load_mace(mace_dir=MACE_DIR, groups=MACE_GROUPS):
    out = {}
    for g in groups:
        for d in sorted(glob.glob(os.path.join(mace_dir, f"{g}_s*"))):
            s = int(d.rsplit("_s", 1)[1])
            out.setdefault(g, {})[s] = {t: mace_paths(g, s, t, mace_dir) for t in ("job17", "job17p", "job18m")}
    return out


def run_read(a):
    T = J17.load_truth(a.pairs)
    S = np.load(a.slabs, allow_pickle=False)
    R = load_response(a.resp)
    ev = evaluate(T, S, R, load_harness(a.out_dir, T), load_harness_response(a.out_dir, a.resp), load_mace(a.mace_dir),
                  far_path=a.probes)
    print(report(ev))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(ev, fh, indent=1, default=float)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--mbx", required=True)
    m.add_argument("--clusters", default=CLUSTERS)
    m.add_argument("--pairs", default=PAIRS_NPZ)
    m.add_argument("--probes", default=PROBES)
    m.add_argument("--done", default=DONE)
    m.add_argument("--resp", default=RESP)
    m.add_argument("--resp_xyz", default=RESP_XYZ)
    m.set_defaults(xyz_in=XYZ_IN, xyz=XYZ, sizes=RESP_SIZES)
    h = sub.add_parser("harness")
    h.add_argument("--run", required=True, help="results/e4_job18p/M_16C2pm_us_d20_seed0 (its .json and .params.pkl)")
    h.add_argument("--clusters", default=CLUSTERS)
    h.add_argument("--resp", default=RESP)
    h.add_argument("--out_dir", default=OUT_DIR)
    r = sub.add_parser("read")
    r.add_argument("--pairs", default=PAIRS_NPZ)
    r.add_argument("--slabs", default=J17.SLABS)
    r.add_argument("--resp", default=RESP)
    r.add_argument("--probes", default=PROBES)
    r.add_argument("--out_dir", default=OUT_DIR)
    r.add_argument("--mace_dir", default=MACE_DIR)
    r.add_argument("--out", default=None)
    a = ap.parse_args()
    {"make": run_make, "harness": run_harness, "read": run_read}[a.cmd](a)


if __name__ == "__main__":
    main()
