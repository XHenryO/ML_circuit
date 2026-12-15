"""Strict training-only nested curves, using the same baseline fit and validation path."""

import argparse
from copy import deepcopy
from itertools import product
from pathlib import Path

import pandas as pd
from evaluation.plots import curve_plot
from prepare_dataset import ROOT, require, write_yaml
from train.baseline import execute, new_run, settings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["mlp", "gnn"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--subset-seeds", type=int, nargs="+")
    parser.add_argument("--training-seeds", type=int, nargs="+")
    args = parser.parse_args()
    path = args.config or ROOT / "configs" / f"{args.kind}_01.yaml"
    cfg = settings(path, args.kind)
    if args.device:
        cfg["training"]["device"] = args.device
    plan = cfg["curve"]
    for key in ("subset_seeds", "training_seeds"):
        if getattr(args, key):
            plan[key] = getattr(args, key)
    root = ROOT / cfg["results_root"] / args.kind / cfg["experiment"] / "curves"
    require(
        not root.resolve().is_relative_to((ROOT / cfg["dataset_root"]).resolve()),
        "invalid output path",
    )
    parent = new_run(root)
    write_yaml(parent / "plan.yaml", cfg)
    records = []
    for subset_seed, training_seed, size in product(
        plan["subset_seeds"], plan["training_seeds"], sorted(plan["per_topology"])
    ):
        active = deepcopy(cfg)
        active["training"]["seed"] = training_seed
        run, result = execute(
            args.kind, active, path, parent=parent, curve=dict(size=size, seed=subset_seed)
        )
        records.append(
            dict(
                run=run.name,
                subset_seed=subset_seed,
                training_seed=training_seed,
                per_topology=size,
                training_count=result["training_count"],
                best_epoch=result["best_epoch"],
                **result["val"],
            )
        )
        frame = pd.DataFrame(records)
        frame.to_csv(parent / "learning_curve.csv", index=False)
    curve_plot(parent, frame, "accuracy" if args.kind == "mlp" else "rmse_db")


if __name__ == "__main__":
    main()
