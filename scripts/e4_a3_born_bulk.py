"""Phase A, A3, exploratory (16 Dec 2026, after the Born refit): the Born-refitted read-out's zero-field bulk score.

The read-out of a registered run (ours_calibrated seed 0), refitted on 15 WP5 cells' Born-charge torques
(scripts/e4_a3_born_fit.py), is put back into that run with its E_0 unchanged. The run is then scored as the bulk
diagnosis scores one (scripts/e4_a3_bulk.py score): A1's training and validation cells and clusters, rigid-body forces
at zero field. The question: does the refit cost the zero-field forces, since E_0 was trained under the old read-out,
or does it help them, through the response's share of the bulk error (notes/e4-a3-bulk-diagnosis.md, R4)?
Training files only; no test structure. CPU: one force evaluation of a 64-molecule cell takes ~15 s on 8 cores.

    python scripts/e4_a3_born_bulk.py --fit results/e4_a3_born/fit/ours_calibrated_seed0_last_w0.1
        -> results/e4_a3_born/bulk/scores/born_last_w0.1_ours_calibrated_seed0.json
    python scripts/e4_a3_born_bulk.py --fit ... --control      # the registered read-out itself, by the same path
"""
import argparse
import json
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e4_a3_bulk as B  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fit", required=True, help="a refit's stem: <stem>.json and <stem>.readout.pkl")
    ap.add_argument("--out", default="results/e4_a3_born/bulk")
    ap.add_argument("--control", action="store_true", help="keep the registered read-out (checks the path)")
    ap.add_argument("--chunk", type=int, default=64, help="clusters per evaluation")
    ap.add_argument("--max_cells", type=int, default=None, help="score only the first N training cells")
    ap.add_argument("--max_clusters", type=int, default=None)
    ap.add_argument("--again", action="store_true")
    a = ap.parse_args()

    import jax
    import jax.numpy as jnp
    import numpy as np
    rec = json.load(open(a.fit + ".json"))
    if rec.get("smoke"):
        raise SystemExit(f"{a.fit}: a smoke run")
    new = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(a.fit + ".readout.pkl", "rb")))
    load_run0, load_bulk0 = B.load_run, B.load_bulk

    def load_run(variant, arm, seed, path=B.BULK_CONFIG):
        cfg, j18, a3, setup, params, r = load_run0("a3", arm, seed, path)        # the registered run, as trained
        old = params["readout"]
        assert jax.tree_util.tree_structure(old) == jax.tree_util.tree_structure(new)
        assert all(np.shape(x) == np.shape(y) for x, y in zip(jax.tree_util.tree_leaves(old),
                                                              jax.tree_util.tree_leaves(new)))
        dev = max(float(jnp.max(jnp.abs(x - y))) for x, y in zip(jax.tree_util.tree_leaves(old),
                                                                 jax.tree_util.tree_leaves(new)))
        print(f"read-out: {'registered (control)' if a.control else a.fit}; largest change from the registered "
              f"{dev:.3e}", flush=True)
        return cfg, j18, a3, setup, (params if a.control else {**params, "readout": new}), r

    def load_bulk(path=B.BULK_CONFIG):
        return {**load_bulk0(path), "out": a.out}

    B.load_run, B.load_bulk = load_run, load_bulk
    variant = "control" if a.control else f"born_{rec['variant']}_w{float(rec['w_born']):g}"
    B.run_score(argparse.Namespace(variant=variant, arm=rec["arm"], seed=int(rec["seed"]), bulk=B.BULK_CONFIG,
                                   chunk=a.chunk, max_cells=a.max_cells, max_clusters=a.max_clusters,
                                   again=a.again))


if __name__ == "__main__":
    main()
