"""Reproducibility and representation switches on a temporary copy under demo."""

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocess import DATA, ROOT, SPLITS, build, generate_splits, load_bundle, old
from utils.data_utils import scale


def must_reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected version guard")


def check(root):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    raw = old.jread(DATA / "manifest.json")
    for name in ["manifest.json", *raw["files"]]:
        (root / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(DATA / name, root / name)
    with np.load(DATA / "data_splits.npz") as ref:
        generate_splits(root, cfg["seed"], "reserved" in ref)
        with np.load(root / "data_splits.npz") as z:
            for k in ref.files:
                assert np.array_equal(z[k], ref[k])
    must_reject(lambda: generate_splits(root, 99))
    build(root, "mlp", cfg)
    changed = dict(
        seed=cfg["seed"],
        mlp=dict(mode="relative", points=400, min_hz=1e5, max_hz=1e11),
        gnn=dict(mode="complex", points=200, min_hz=1e9, max_hz=6e10),
    )
    must_reject(lambda: load_bundle("mlp", root, changed))
    must_reject(lambda: build(root, "mlp", changed))
    build(root, "mlp", changed, replace=True)
    build(root, "gnn", changed)
    mlp, sm, m = load_bundle("mlp", root, changed)
    gnn, sg, g = load_bundle("gnn", root, changed)
    assert m["dimension"] == 800 and g["dimension"] == 400
    for k in SPLITS:
        x, label = mlp[k][0]
        item = gnn[k][0]
        assert item.circuit_type_code == label
        y = scale(x.numpy()[None, :], sm, inverse=True)[0]
        h = scale(item.y_normalized.numpy(), sg, inverse=True)[0]
        with np.load(root / item.circuit_type / "ac_response.npz") as z:
            (i,) = np.flatnonzero(z["sample_ids"] == item.sample_id)
            p = np.unwrap(z["phase_deg"][i], period=360)
            np.testing.assert_allclose(y[400:], (p - p[0])[m["indices"]], atol=2e-5, rtol=1e-6)
            np.testing.assert_allclose(
                h,
                np.r_[z["H_real"][i, g["indices"]], z["H_imag"][i, g["indices"]]],
                atol=1e-5,
                rtol=1e-6,
            )
    # Corrupt only temporary files. No access to Inverse-main or falcon_code.
    with (root / "performance_scaler_mlp.pkl").open("ab") as stream:
        stream.write(b"mismatch")
    must_reject(lambda: load_bundle("mlp", root, changed))
    print(
        "PASS reproducible split, stale bundles rejected, 400-point relative and band-limited complex"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        check(Path(tmp))
