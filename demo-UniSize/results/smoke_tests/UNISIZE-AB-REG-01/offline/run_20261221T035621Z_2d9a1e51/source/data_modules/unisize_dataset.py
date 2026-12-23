"""Independent SI targets. Every row keeps its frozen UID and original split position."""

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset

from utils.io_tools import fingerprint, require

COMMON = ["w_finger_m", "l_m", "rl_ohm", "rs_ohm", "cs_f", "ibias_a"]
ORDERS = {
    "SD-CTLE": COMMON,
    "CTLE-IND": COMMON + ["ind_h"],
    "CTLE-RC": COMMON + ["rlf_ohm", "clf_f"],
    "CTLE-Path": COMMON[:2]
    + ["ws_finger_m", "ls_m"]
    + COMMON[2:]
    + ["rmul_ohm", "cmul_f", "ibiass_a"],
}
CLASSES = {t: i for i, t in enumerate(ORDERS)}
SPLITS = ("train", "val", "test")


def schema_for(t, design, bindings):
    names = design["order"]
    rules = design["parameters"]
    require(
        names == ORDERS[t] == [r["field"] for r in rules],
        f"{t} parameter order changed: {names}",
    )
    for name, r in zip(names, rules, strict=True):
        unit = {"m": "m", "ohm": "ohm", "a": "A", "f": "F", "h": "H"}[
            name.split("_")[-1]
        ]
        require(
            unit == r["unit"] and bindings[name] and r["min"] < r["max"],
            f"{t}: invalid {name}",
        )
    groups = {}
    for stage, plan in design["sampling"].items():
        for group, record in plan["groups"].items():
            box = []
            for rule in rules:
                bounds = record["bounds_si"].get(
                    rule["field"], [rule["min"], rule["max"]]
                )
                box.append(
                    [bounds["lower"], bounds["upper"]]
                    if isinstance(bounds, dict)
                    else bounds
                )
            groups[f"{stage}/{group}"] = box
    return dict(
        topology=t,
        bindings=bindings,
        sampling_boxes=groups,
        **{
            k: design[k]
            for k in (
                "order",
                "parameters",
                "template_sha256",
                "fixed",
                "mos",
                "conditions",
                "ports",
            )
        },
    )


def outside(values, box):
    lo, hi = np.asarray(box).T
    return (values < lo * (1 - 1e-10)) | (values > hi * (1 + 1e-10))


def limits(values, schema, process=False):
    """Only sampling bounds and declared steps. No inferred PDK rules."""
    rules = schema["parameters"]
    lo, hi = (np.array([p[k] for p in rules]) for k in ("min", "max"))
    require(values.shape[-1] == len(rules), "parameter width mismatch")
    out = outside(values, np.stack([lo, hi], axis=1))
    uncovered = np.ones_like(out)
    for box in schema["sampling_boxes"].values():
        uncovered &= outside(values, box)
    off = np.zeros_like(out)
    y = np.clip(values, lo, hi) if process else values.copy()
    for j, r in enumerate(rules):
        if step := r.get("step"):
            q = (values[..., j] - lo[j]) / step
            off[..., j] = abs(q - np.rint(q)) > 1e-6
            if process:
                y[..., j] = np.clip(lo[j] + np.rint(q) * step, lo[j], hi[j])
    return y, {
        "nonfinite": ~np.isfinite(values),
        "negative": values < 0,
        "out_of_range": out,
        "outside_sampling": uncovered,
        "off_grid": off,
    }


class UniSizeDataset(TensorDataset):
    def __init__(self, rows, db, normalized, hz, names, scaler):
        self.rows = rows.reset_index(drop=True)
        self.parameter_names = names
        self.frequency_hz = hz
        self.input_magnitude_db = db[rows.merged_row.to_numpy()]
        self.si = rows[names].to_numpy(np.float64)
        self.z = scaler.transform(self.si)
        require(
            np.isfinite(self.z).all()
            and np.allclose(
                scaler.inverse_transform(self.z), self.si, rtol=1e-12, atol=0
            ),
            "unstable parameter scaler",
        )
        super().__init__(
            normalized[rows.merged_row.to_numpy()],
            torch.tensor(self.z, dtype=torch.float32),
        )


class TopologyData:
    def __init__(self, schema, rows, db, x, hz, identity, smoke=None):
        self.schema, self.topology = schema, schema["topology"]
        self.names = schema["order"]
        parts = {k: rows[rows.split == k].sort_values("position") for k in SPLITS}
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
