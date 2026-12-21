"""Read only the two published development bundles. No split generation or input fitting."""

from sklearn.preprocessing import StandardScaler
import joblib
import numpy as np
import pandas as pd
import torch

from data_modules.unisize_dataset import (
    CLASSES,
    SPLITS,
    UniSizeDataset,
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
        for k in ("train", "val"):
            ii = ids[k]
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
        keep = part.split.ne("test").to_numpy()
        live = part.loc[keep].copy()
        _, flags = limits(live[names].to_numpy(), schema)
        require(
            not flags["nonfinite"].any() and not flags["off_grid"].any(),
            f"{t} nonfinite or off grid",
        )
        for (stage, group), block in live.groupby(["stage", "sampling_group"]):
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
            full = z["magnitude_db"][keep]
            require(
                full.shape == (len(live), 1201) and np.isfinite(full).all(),
                "invalid AC",
            )
            db = np.full((len(part), 200), np.nan)
            db[keep] = full[:, self.indices]
            # Same full-resolution target windows as demo/evaluation/abc_baseline_analysis.py.
            peak = full.argmax(1)
            ghz = f[peak] / 1e9
            boost = full.max(1) - full[:, 0]
            interior = (peak > 0) & (peak < len(f) - 1)
            part.loc[keep, "core_target"] = (
                interior & (ghz >= 10) & (ghz < 40) & (boost >= 3) & (boost < 10)
            )
            part.loc[keep, "extended_target"] = (
                interior & (ghz >= 40) & (ghz < 60) & (boost >= 3)
            )
        x = torch.empty(len(part), 200)
        x[keep] = torch.tensor(scale(db[keep], self.scalers), dtype=torch.float32)
        require(torch.isfinite(x[keep]).all(), f"{t} invalid normalized AC")
        self.x[part.global_row.to_numpy()] = x
        self.blocks[t] = (schema, part, db, x)

    def topology(self, t, smoke=False):
        block = LiveBlock(
            self.blocks[t][0],
            self.blocks[t][1].query("split != 'test'"),
            *self.blocks[t][2:],
            self.hz,
            self.identity,
            self.cfg["smoke"] if smoke else None,
        )

        # Only test split identity is kept in the historical scaler fingerprint.
        block.identity["uid_sha"]["test"] = fingerprint(
            self.blocks[t][1]
            .query("split == 'test'")
            .sort_values("position")
            .uid.tolist()
        )
        return block


class LiveBlock:
    def __init__(self, schema, rows, db, x, hz, identity, smoke=None):
        self.schema, self.topology = schema, schema["topology"]
        self.names = schema["order"]
        parts = {
            k: rows[rows.split == k].sort_values("position") for k in ("train", "val")
        }
        if smoke:
            for k in ("train", "val"):
                require(0 < smoke[k] <= len(parts[k]), "invalid smoke subset")
                parts[k] = parts[k].iloc[: smoke[k]]
        train = parts["train"]
        targets = train[self.names].to_numpy(np.float64)
        self.scaler = s = StandardScaler().fit(targets)
        require(
            np.all(s.var_ > 0)
            and np.all(np.sqrt(s.var_) > np.max(abs(targets), axis=0) * 1e-12),
            "constant or near-constant training parameter",
        )
        self.stats = {
            "version": identity["version"],
            "topology": self.topology,
            "smoke": bool(smoke),
            "names": self.names,
            "units": [p["unit"] for p in schema["parameters"]],
            "n": int(s.n_samples_seen_),
            "uid_sha": fingerprint(train.uid.tolist()),
            "train_min": targets.min(0).tolist(),
            "train_max": targets.max(0).tolist(),
            "mean": s.mean_.tolist(),
            "scale": s.scale_.tolist(),
            "variance": s.var_.tolist(),
        }
        self.sets = {
            k: UniSizeDataset(part, db, x, hz, self.names, s)
            for k, part in parts.items()
        }
        self.identity = dict(
            **identity,
            topology=self.topology,
            parameter_names=self.names,
            output_dim=len(self.names),
            smoke=bool(smoke),
            schema_sha=fingerprint(schema),
            parameter_scaler_sha=fingerprint(self.stats),
            uid_sha={k: fingerprint(v.rows.uid.tolist()) for k, v in self.sets.items()},
        )
