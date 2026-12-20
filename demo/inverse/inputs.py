"""Read the pinned development run and validate the inputs used by Step 4A."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from torch_geometric.data import Data

from ctle_dataset_loader import jread, sha
from preprocess import fingerprint
from train.baseline import make_model, runtime

DEMO = Path(__file__).resolve().parents[1]
TOPS = {"SD-CTLE": 6, "CTLE-IND": 7, "CTLE-RC": 8, "CTLE-Path": 11}


def ensure(condition, reason):
    if not condition:
        raise ValueError(reason)


class Inputs:
    def __init__(self, config):
        self.config = config
        checkpoint = DEMO / config["checkpoint"]
        parent = checkpoint.parent
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        trained = yaml.safe_load((parent / "config.yaml").read_text(encoding="utf-8"))
        identity = jread(parent / "identity.json")
        self.root = root = DEMO / trained["dataset_root"]
        self.meta = meta = jread(root / "gnn_config.json")
        checksum = meta.pop("checksum")
        ensure(fingerprint(meta) == checksum, "GNN metadata checksum")
        signature = meta["signature"]
        ensure(
            checkpoint.name == "best.pt" and state["epoch"] == state["best_epoch"]
            == jread(parent / "summary.json")["best_epoch"]
            and state["config"] == trained and state["identity"] == identity
            and trained["model"] == identity["model"] and meta == identity["data"]
            and state["runtime"] == jread(parent / "runtime.json")
            and trained["gnn"] == signature["config"] and meta["order"] == ["magnitude_db"]
            and trained["dimension"] == meta["dimension"] == 200,
            "Validation-best checkpoint/config identity mismatch",
        )
        for relative, digest in identity["sources"].items():
            ensure(sha(DEMO / relative) == digest, f"Source identity mismatch: {relative}")
        for relative, digest in meta["files"].items():
            # This serialized split is unused. Only its released identity is recorded.
            if relative != "gnn_test_data.pt":
                ensure(sha(root / relative) == digest, f"GNN artifact mismatch: {relative}")
        release = jread(DEMO / "configs/dataset_4abc.lock.json")
        for file, key, expected in (
            ("manifest.json", "manifest_sha256", signature["manifest_sha"]),
            ("data_splits.npz", "split_sha256", signature["split_sha"]),
            ("splits.csv", "splits_csv_sha256", identity["splits_csv"]),
        ):
            ensure(sha(root / file) == expected == release[key], file)
        self.raw_identity = jread(root / "manifest.json")["files"]
        for key in ("samples", "scaler"):
            suffix = "csv" if key == "samples" else "pkl"
            ensure(sha(parent / f"{key}.{suffix}") == state[f"{key}_file_sha"], key)
        self.scalers = joblib.load(parent / "scaler.pkl")
        fit = [[float(s.mean_[0]), float(s.var_[0]), float(s.scale_[0]), int(s.n_samples_seen_)]
               for s in self.scalers]
        ensure(fingerprint(fit) == identity["scaler_stats_sha"] and len(fit) == 200
               and all(r[3] == 30400 for r in fit), "Train scaler mismatch")
        bundle = torch.load(root / "gnn_data.pt", map_location="cpu", weights_only=False)
        ensure(set(bundle) == {"train", "val"}, "Expected train/val-only GNN bundle")
        self.frames = {}
        split_frame = pd.read_csv(root / "splits.csv")
        run_frame = pd.read_csv(parent / "samples.csv")
        with np.load(root / "data_splits.npz", allow_pickle=False) as splits:
            ensure(splits["seed"].item() == 42, "Frozen split seed")
            for split, n in (("train", 30400), ("val", 3800)):
                rows = run_frame[run_frame.split == split].reset_index(drop=True)
                expected = split_frame.iloc[splits[split]].reset_index(drop=True)
                ensure(rows[expected.columns].equals(expected) and len(rows) == n
                       and fingerprint(rows.uid.tolist()) == identity["uid_sha"][split]
                       and [r[0] for r in bundle[split].base_dataset.records] == rows.uid.tolist(),
                       f"Split alignment: {split}")
                self.frames[split] = rows
        device = config["device"]
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                                   if device == "auto" else device)
        if self.device.type == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.model = make_model("gnn", root, trained, self.device)
        self.model.load_state_dict(state["state_dict"], strict=True)
        self.model.eval().requires_grad_(False)
        self.snapshot = state["state_dict"]
        self.templates = self.model.edge_encoder.param_templates
        self.mean = torch.tensor([r[0] for r in fit], dtype=torch.float64, device=self.device)
        self.scale = torch.tensor([r[2] for r in fit], dtype=torch.float64, device=self.device)
        self.indices = np.asarray(meta["indices"])
        self.hz = np.asarray(meta["frequency_hz"])
        a, b = config["core_hz"]
        self.core = (self.hz >= a) & (self.hz <= b)
        self.weights = np.full(200, config["full_band_weight"] / 200)
        self.weights[self.core] += config["core_band_weight"] / self.core.sum()
        self.weight_tensor = self.mean.new_tensor(self.weights)
        self.val = bundle["val"]
        self.archive = np.load(parent / "validation/responses.npz", allow_pickle=False)
        ensure(np.array_equal(self.archive["uid"], self.frames["val"].uid)
               and np.array_equal(self.archive["frequency_hz"], self.hz)
               and np.array_equal(self.archive["indices"], self.indices),
               "Saved Validation prediction alignment")
        self.archived_pred = self.archive["predicted_db"]
        self.archived_true = self.archive["true_db"]
        self.provenance = dict(
            checkpoint=config["checkpoint"], best_epoch=state["epoch"],
            checkpoint_sha256=sha(checkpoint), identity_sha256=sha(parent / "identity.json"),
            identity=identity, checkpoint_runtime=state["runtime"],
            runtime=runtime(self.device), core_points=int(self.core.sum()),
            validation_predictions_sha256=sha(parent / "validation/responses.npz"),
        )

    def predict(self, batch):
        return self.model(batch) * self.scale + self.mean

    def unchanged(self):
        ensure(not self.model.training and all(not p.requires_grad and p.grad is None
                   for p in self.model.parameters()) and all(torch.equal(v.cpu(), self.snapshot[k])
                   for k, v in self.model.state_dict().items()), "Model or BatchNorm state changed")


class Topology:
    def __init__(self, inputs, name):
        self.inputs, self.name = inputs, name
        directory = inputs.root / name
        for file in ("design.json", "dataset.csv", "ac_response.npz"):
            ensure(sha(directory / file) == inputs.raw_identity[f"{name}/{file}"],
                   f"Released {name}/{file} mismatch")
        self.design = jread(directory / "design.json")
        self.design_sha = sha(directory / "design.json")
        self.names = self.design["order"]
        specs = {p["field"]: p for p in self.design["parameters"]}
        ensure(len(self.names) == TOPS[name] == len(specs), name)
        self.steps = np.array([specs[k].get("step", 0) for k in self.names])
        self.logs = np.array([specs[k]["sampling_scale"] == "log" for k in self.names])
        base = np.array([[specs[k][bound] for k in self.names] for bound in ("min", "max")])
        self.base_coords = self.coordinates(base)
        cols = self.names + ["uid", "sample_id", "lf_gain_db", "peak_gain_db", "peaking_db",
                            "peak_frequency_hz", "post_peak_3db_frequency_hz", "power_w"]
        design = pd.read_csv(directory / "dataset.csv", usecols=cols, float_precision="round_trip")
        self.archive = np.load(directory / "ac_response.npz", allow_pickle=False)
        self.full_hz = self.archive["frequency"]
        ensure(len(self.full_hz) == 1201
               and np.array_equal(self.full_hz[inputs.indices], inputs.hz)
               and np.array_equal(self.archive["sample_ids"], design.uid),
               f"{name} raw response alignment")
        self.train = self.frame("train", design).query("numeric_op_pass and ac_valid").reset_index(drop=True)
        # Validation parameter columns never enter selection, NN, or optimization.
        self.val = self.frame("val", design.drop(columns=self.names))
        mag = self.archive["magnitude_db"]
        self.train_db = mag[np.ix_(self.train.merged_row, inputs.indices)]
        self.val_db = mag[np.ix_(self.val.merged_row, inputs.indices)]
        self.val_full_db = mag[self.val.merged_row]
        ensure(np.allclose(self.val_db, inputs.archived_true[self.val.position], atol=1e-5, rtol=0)
               and np.isfinite(self.train_db).all(), f"{name} raw/PT discrepancies")
        self.train_si = self.train[self.names].to_numpy()
        self.train_points = self.global_coords(self.train_si)
        self.domains = {}
        for key, group in self.train.groupby(["stage", "sampling_group"]):
            stage, label = key
            overrides = self.design["sampling"][stage]["groups"][label]["bounds_si"]
            if stage == "4C":
                overrides = {k: (v["lower"], v["upper"]) for k, v in overrides.items()}
            configured = np.array([overrides.get(field, base[:, i])
                                   for i, field in enumerate(self.names)]).T
            x = self.train_si[group.index]
            eps = np.max(np.abs(configured), axis=0) * 1e-10
            ensure(np.all(x >= configured[0] - eps) and np.all(x <= configured[1] + eps),
                   f"{name} {key} Train outside source group")
            self.domains[key] = np.stack((np.maximum(x.min(axis=0), configured[0]),
                                          np.minimum(x.max(axis=0), configured[1])))
        # Shared, parameter-free topology template.
        raw_graph = jread(directory / "graph.json")
        self.graph = Data(
            x=torch.tensor(raw_graph["x"], dtype=torch.float32, device=inputs.device),
            edge_index=torch.tensor(raw_graph["edge_index"], dtype=torch.long, device=inputs.device),
        )
        self.graph.flat_edge_attrs = list(raw_graph["edge_attr_dict"].values())
        self.graph.param_names = self.names
        self.points = [tuple(x) for x in self.quantize(self.train_si)]
        self.unique = np.unique(self.points, axis=0, return_index=True)[1]

    def frame(self, key, design):
        rows = self.inputs.frames[key]
        rows = rows[rows.topology == self.name].reset_index(drop=True)
        values = design.iloc[rows.merged_row].reset_index(drop=True)
        ensure(rows.uid.equals(values.uid), f"{self.name} {key} UID")
        return pd.concat([rows, values.drop(columns=["uid", "sample_id"])], axis=1)

    def coordinates(self, x):
        return np.where(self.logs, np.log(x), x)

    def global_coords(self, x):
        a, b = self.base_coords
        return (self.coordinates(x) - a) / (b - a)

    def distance(self, x):
        ds = np.sqrt(((self.train_points - self.global_coords(x)) ** 2).mean(axis=1))
        i = int(ds.argmin())
        return float(ds[i]), self.train.iloc[i].uid

    def quantize(self, si):
        out = si.copy()
        use = self.steps > 0
        out[..., use] = np.rint(out[..., use] / self.steps[use]) * self.steps[use]
        return out

    def response(self, rows):
        return self.archive["H_real"][rows] + 1j * self.archive["H_imag"][rows]

    def starts(self, target_db, rng):
        error = (self.train_db - target_db) ** 2 @ self.inputs.weights
        ranked = np.lexsort((self.train.uid.to_numpy(), error))
        count = self.inputs.config["n_starts"]
        first = {}
        for i in ranked:
            first.setdefault(self.points[i], int(i))
            if len(first) == count:
                break
        random = rng.choice(self.unique, count, replace=False)
        return random.tolist(), list(first.values()), error
