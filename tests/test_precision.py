"""Single precision (16 Dec 2026, for the 3090s): the pair distances' epsilon is the dtype's (jnp.finfo(dtype).tiny), so
that a float32 evaluation has finite forces -- with 1e-300, which is 0 in float32, every force was NaN -- and float64 is
unchanged.  Each precision runs in its own process (JAX's x64 flag is process-wide; sseft turns it on at import)."""
import json
import os
import subprocess
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CHILD = r'''
import json, os, sys
import numpy as np
sys.path[:0] = [{repo!r}, os.path.join({repo!r}, "scripts")]
os.chdir({repo!r})
import jax, jax.numpy as jnp
import e4_a3_train as TR, e4_water as E4, speed_bench as SB
from sseft import model as M, water as W
from sseft.structure import pad_batch
if {f32}:
    jax.config.update("jax_enable_x64", False)
cfg, j18, a3 = TR.load_config("configs/e4_a3.yaml")
K, om = int(cfg["model"]["K"]), float(cfg["model"]["omega0"])
X = TR.cell_arrays(a3["cells"], a3["d3"])
d3 = json.load(open(a3["pins"]))["d3"]
_, ro = (TR.with_d3(r) for r in E4.rungs_for("M_16C2pm_us_d20_rs", cfg, W.ang_to_bohr(X["cell"])))
Q = X["positions"][0].reshape(-1, 3, 3)
near = np.argsort(np.linalg.norm(Q[:, 0] - Q[0, 0], axis=1))[:4]
st = W.water_structure(Q[near].reshape(-1, 3), pinned_q=False)
W.pin_rigid_site_model([st], X["site_q"], X["site_gamma"], K, om)
W.pin_d3_dispersion([st], d3, K, om)
b = {{k: v[0] for k, v in pad_batch([st], n_freq=K).items()}}
p = np.load({params!r}, allow_pickle=True).item() if os.path.exists({params!r}) else None
if p is None:
    p0 = M.init_params(jax.random.PRNGKey(0), ro, energy_scale=1e-3)
    rng = np.random.default_rng(0)
    p0 = {{k: (v if k == "readout" else jax.tree_util.tree_map(lambda x: np.asarray(x) + 0.05 * rng.standard_normal(np.shape(x)), v)) for k, v in p0.items()}}
    p = jax.tree_util.tree_map(np.asarray, SB.switched_on(p0, C=3.0))
    np.save({params!r}, p, allow_pickle=True)
pj = jax.tree_util.tree_map(jnp.asarray, p)
e, f = jax.jit(lambda pp, bb: M.energy_forces_single(pp, ro, bb))(pj, b)
np.save({out!r}, np.asarray(f, np.float64))
print(json.dumps({{"dtype": str(f.dtype), "energy": float(e)}}))
'''


def _run(tmp, f32):
    out = str(tmp / ("f32.npy" if f32 else "f64.npy"))
    code = CHILD.format(repo=REPO, f32=f32, params=str(tmp / "params.npy"), out=out)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1]), np.load(out)


def test_single_precision_forces(tmp_path):
    m64, f64 = _run(tmp_path, False)                     # writes the shared parameters first
    m32, f32 = _run(tmp_path, True)
    assert m64["dtype"] == "float64" and m32["dtype"] == "float32"
    assert np.all(np.isfinite(f32))
    assert np.abs(f32 - f64).max() <= 1e-4 * np.abs(f64).max()
