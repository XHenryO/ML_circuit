"""Select the audited 4ABC split for the existing baseline CLI."""

import argparse
from contextlib import contextmanager
from pathlib import Path

from prepare_dataset import ROOT, old, require

from train import baseline, inputs

VERSION = "ctle-4abc-development-1"
# Set from the accepted release. The old split pin remains in train/inputs.py.
RELEASE_LOCK = ROOT / "configs" / "dataset_4abc.lock.json"


@contextmanager
def split_policy(kind, cfg):
    root = (ROOT / cfg["dataset_root"]).resolve()
    abc = cfg[kind].get("dataset_version") == VERSION
    require(
        abc == cfg["experiment"].startswith(f"{kind.upper()}-ABC-"),
        "Dataset version and experiment namespace disagree",
    )
    if not abc:
        yield
        return
    pin = old.jread(RELEASE_LOCK)
    require(
        pin["version"] == VERSION
        and old.sha(root / "manifest.json") == pin["manifest_sha256"]
        and old.sha(root / "data_splits.npz") == pin["split_sha256"]
        and old.sha(root / "splits.csv") == pin["splits_csv_sha256"],
        "Expected the reviewed Stage 4ABC Development dataset and split",
    )
    previous = inputs.SPLIT_SHA
    # The existing read_data continues to enforce its full split and bundle checks.
    inputs.SPLIT_SHA = pin["split_sha256"]
    try:
        yield
    finally:
        inputs.SPLIT_SHA = previous


def main(kind):
    # Only identify the configuration. The baseline owns CLI validation and execution.
    picker = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    picker.add_argument("--config", type=Path)
    picker.add_argument("--resume", type=Path)
    picker.add_argument("--evaluate", type=Path)
    args, _ = picker.parse_known_args()
    checkpoint = args.resume or args.evaluate
    cfg_path = args.config or (checkpoint.with_name("config.yaml") if checkpoint else None)
    if cfg_path is None:
        baseline.main(kind)
        return
    cfg = baseline.settings(cfg_path, kind)
    with split_policy(kind, cfg):
        baseline.main(kind)
