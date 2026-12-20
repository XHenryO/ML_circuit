"""Only pinned, trusted full-size baseline best checkpoints are accepted."""

import joblib
import numpy as np
import pandas as pd
import torch

from models.mlp_classifier import MLPClassifier
from train.inputs import Release, check_hash, stats_sha
from utils.io_tools import (
    DEMO,
    ROOT,
    fingerprint,
    read,
    release,
    require,
    settings,
)


def classifier(data: Release, device):
    pin = release(data.cfg)
    run = ROOT / pin["mlp_run"]
    check_hash(run / "best.pt", pin["best"])
    state = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    ident = read(run / "identity.json")
    cfg = settings(run / "config.yaml")
    summary = read(run / "summary.json")
    require(
        ident == state["identity"]
        and cfg == state["config"]
        and ident["experiment"] == cfg["experiment"] == run.parent.name
        and ident["kind"] == "mlp"
        and ident["curve"] is None
        and cfg["dimension"] == 200
        and cfg["model"] == ident["model"] == {"hidden_dim": 256, "dropout": 0.2}
        and state["epoch"] == state["best_epoch"] == summary["best_epoch"]
        and summary["training_count"] == len(data.ids["train"]),
        "not the accepted validation-best MLP",
    )
    require(
        ident["version"] == pin["dataset_version"]
        and ident["data"] == data.meta
        and ident["splits_csv"] == data.identity["splits_csv"]
        and cfg["mlp"] == data.meta["signature"]["config"]
        and cfg["dataset_root"] == data.root.name,
        "MLP bundle, split or frequency mismatch",
    )
    for root in (ROOT, DEMO):
        check_hash(
            root / "models/mlp_classifier.py",
            ident["sources"]["models/mlp_classifier.py"],
        )
    check_hash(run / "scaler.pkl", state["scaler_file_sha"])
    check_hash(run / "samples.csv", state["samples_file_sha"])
    require(
        stats_sha(joblib.load(run / "scaler.pkl"))
        == ident["scaler_stats_sha"]
        == stats_sha(data.scalers),
        "MLP scaler mismatch",
    )
    samples = pd.read_csv(run / "samples.csv")
    for k, ii in data.ids.items():
        block = samples[samples.split == k].sort_values("run_position")
        uids = data.rows.uid.iloc[ii].tolist()
        require(
            np.array_equal(block.run_position, np.arange(len(ii)))
            and block.uid.tolist() == uids
            and fingerprint(uids) == ident["uid_sha"][k],
            f"{k} MLP UID mismatch",
        )
    model = MLPClassifier(200, 256, 4, dropout=0.2)
    model.load_state_dict(state["state_dict"], strict=True)
    return model.to(device).requires_grad_(False).eval()
