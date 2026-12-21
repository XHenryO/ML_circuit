"""Read only the two published development bundles. No split generation or input fitting."""

import joblib
import numpy as np
import pandas as pd
import torch

from data_modules.unisize_dataset import (
    CLASSES,
    SPLITS,
    TopologyData,
    limits,
    outside,
    schema_for,
)
from utils.data_utils import scale
from utils.io_tools import (
    DEMO,
    ROOT,
    fingerprint,
    read,
    release,
    require,
    settings,
    sha,
)

SPLIT_SHA = "f1b39a16f07ff55f02c9db3244da25eb3e57f2f479f8c20e46d5a051669ed0df"
SCALER = "performance_scaler_mlp.pkl"
BUNDLE = "performance_class_data.pt"


def stats_sha(scalers):
    return fingerprint(
        [
            [
                float(s.mean_[0]),
                float(s.var_[0]),
                float(s.scale_[0]),
                int(s.n_samples_seen_),
            ]
            for s in scalers
        ]
    )


def check_hash(path, digest):
    require(sha(path) == digest, f"SHA-256 mismatch: {path}")


class Release:
    def __init__(self, cfg):
        pin = release(cfg)
        self.cfg = cfg
        self.root = root = (ROOT / cfg["dataset_root"]).resolve()
        abc = cfg["experiment"] == "UNISIZE-ABC-01"
        if abc:
            lock = read(ROOT / "configs/dataset_4abc.lock.json")
            require(lock["version"] == cfg["dataset_version"], "ABC release lock")
            for file, key in [
                ("manifest.json", "manifest"),
                ("data_splits.npz", "split"),
                ("splits.csv", "splits_csv"),
            ]:
                check_hash(root / file, lock[key + "_sha256"])
        else:
            check_hash(root / "data_splits.npz", SPLIT_SHA)
        check_hash(root / "mlp_config.json", pin["bundle"])
        self.meta = m = read(root / "mlp_config.json")
        checksum = m.pop("checksum")
        require(checksum == fingerprint(m), "invalid bundle checksum")
        sig = m["signature"]
        model_cfg = settings(
            DEMO / "configs" / ("mlp_abc_01.yaml" if abc else "mlp_01.yaml")
        )
        require(
            sig["config"] == model_cfg["mlp"]
            and sig["seed"] == 42
            and sig["kind"] == "mlp"
            and m["points"] == m["dimension"] == 200
            and m["order"] == ["magnitude_db"],
            "MLP feature mismatch",
        )
        check_hash(root / "manifest.json", sig["manifest_sha"])
        check_hash(root / "data_splits.npz", sig["split_sha"])
        self.manifest = manifest = read(root / "manifest.json")
        require(
            manifest["version"] == cfg["dataset_version"]
            and manifest["classes"] == m["classes"] == CLASSES,
            "version or label mismatch",
        )
        check_hash(root / "sample_index.csv", manifest["files"]["sample_index.csv"])
        frame = pd.read_csv(root / "sample_index.csv")
        self.rows = rows = pd.read_csv(root / "splits.csv")
        require(
            rows[frame.columns].equals(frame)
            and rows.uid.is_unique
            and rows.ac_valid.all()
            and rows.global_row.eq(rows.index).all()
            and rows.label.equals(rows.topology.map(CLASSES))
            and rows.duplicate_group.notna().all()
            and rows.groupby("duplicate_group").split.nunique().max() == 1,
            "UID, label, duplicate group or row identity mismatch",
        )
        with np.load(root / "data_splits.npz") as z:
            require(
                z["manifest_sha"].item() == sig["manifest_sha"]
                and z["seed"].item() == 42,
                "invalid split",
            )
            self.ids = ids = {k: z[k] for k in SPLITS}
        require(
            np.array_equal(np.sort(np.concatenate(list(ids.values()))), rows.index),
            "missing/overlapping rows",
        )
        counts = (7600, 950, 950) if abc else (4000, 500, 500)
        for (k, ii), n in zip(ids.items(), counts, strict=True):
            part = rows.iloc[ii]
            require(
                part.split.eq(k).all()
                and np.array_equal(part.position, np.arange(len(ii)))
                and part.topology.value_counts().to_dict() == dict.fromkeys(CLASSES, n),
                f"{k} position/count",
            )
        for file in (SCALER, BUNDLE):
            check_hash(root / file, m["files"][file])
        self.scalers = joblib.load(root / SCALER)
        require(
            len(self.scalers) == 200
            and all(s.n_samples_seen_ == len(ids["train"]) for s in self.scalers),
            "input scaler fit size",
        )
        self.hz = np.array(m["frequency_hz"])
        self.indices = np.array(m["indices"])
        require(
            np.array_equal(
                self.indices, np.rint(np.linspace(0, 1200, 200)).astype(int)
            ),
            "frequency indices",
        )
        self.identity = {
            "version": manifest["version"],
            "classes": m["classes"],
            "signature": sig,
            "splits_csv": sha(root / "splits.csv"),
            "indices": m["indices"],
            "frequency_hz": m["frequency_hz"],
            "input_scaler": {
                "file": cfg["dataset_root"] + "/" + SCALER,
                "sha": m["files"][SCALER],
                "stats": stats_sha(self.scalers),
            },
            "bundle": pin["bundle"],
        }
        self.blocks = {}
        self.x = torch.empty(len(rows), 200)
        for t in CLASSES:
            self._block(t, pin)
        # Compare every feature and label to the actual MLP tensors in frozen split order.
        sets = torch.load(root / BUNDLE, map_location="cpu", weights_only=True)
        for k, ii in ids.items():
            x, y = zip(*sets[k], strict=True)
            require(
                torch.equal(self.x[ii], torch.stack(x))
                and np.array_equal(y, rows.label.iloc[ii]),
                f"{k} normalized MLP tensor or label mismatch",
            )

    def _block(self, t, pin):
        folder = self.root / t
        for file in ("design.json", "template.scs", "dataset.csv", "ac_response.npz"):
            check_hash(folder / file, self.manifest["files"][f"{t}/{file}"])
        check_hash(folder / "graph.json", pin["graphs"][t])
        schema = schema_for(
            t, read(folder / "design.json"), read(folder / "graph.json")["bindings"]
        )
        check_hash(folder / "template.scs", schema["template_sha256"])
        part = self.rows[self.rows.topology == t].sort_values("merged_row").copy()
        names = schema["order"]
        cols = [
            "uid",
            "sample_id",
            "merged_row",
            "global_row",
            "npz_row",
            "stage",
            "topology",
            "label",
            "numeric_op_pass",
            "sampling_group",
        ]
        table = pd.read_csv(
            folder / "dataset.csv", float_precision="round_trip", usecols=cols + names
        )
        require(
            np.array_equal(part.merged_row, np.arange(len(part)))
            and table[cols].equals(part[cols].reset_index(drop=True))
            and [c for c in table if c in names] == names,
            f"{t} CSV UID/metadata or order mismatch",
        )
        part[names] = table[names].to_numpy()
        _, flags = limits(part[names].to_numpy(), schema)
        require(
            not flags["nonfinite"].any() and not flags["off_grid"].any(),
            f"{t} nonfinite or off grid",
        )
        for (stage, group), block in part.groupby(["stage", "sampling_group"]):
            box = schema["sampling_boxes"][f"{stage}/{group}"]
            require(
                not outside(block[names].to_numpy(), box).any(),
                f"{t} {stage}/{group} sampling bounds",
            )
        with np.load(folder / "ac_response.npz") as z:
            f = z["frequency"]
            require(
                np.array_equal(part.uid, z["sample_ids"])
                and len(f) == 1201
                and np.all(np.diff(f) > 0)
                and np.array_equal(f[self.indices], self.hz),
                f"{t} NPZ UID/axis mismatch",
            )
            full = z["magnitude_db"]
            require(
                full.shape == (len(part), 1201) and np.isfinite(full).all(),
                "invalid AC",
            )
            db = full[:, self.indices]
            # Same full-resolution target windows as demo/evaluation/abc_baseline_analysis.py.
            peak = full.argmax(1)
            ghz = f[peak] / 1e9
            boost = full.max(1) - full[:, 0]
            interior = (peak > 0) & (peak < len(f) - 1)
            part["core_target"] = (
                interior & (ghz >= 10) & (ghz < 40) & (boost >= 3) & (boost < 10)
            )
            part["extended_target"] = interior & (ghz >= 40) & (ghz < 60) & (boost >= 3)
        x = torch.tensor(scale(db, self.scalers), dtype=torch.float32)
        require(torch.isfinite(x).all(), f"{t} invalid normalized AC")
        self.x[part.global_row.to_numpy()] = x
        self.blocks[t] = (schema, part, db, x)

    def topology(self, t, smoke=False):
        return TopologyData(
            *self.blocks[t],
            self.hz,
            self.identity,
            self.cfg["smoke"] if smoke else None,
        )
