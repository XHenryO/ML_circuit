"""Strict training-only nested curves, using the same baseline fit and validation path."""

import argparse
import json
from copy import deepcopy
from itertools import product
from pathlib import Path

import pandas as pd
import torch

from evaluation.curve_analysis import overview, summarize
from prepare_dataset import ROOT, old, require, write_yaml
from train.baseline import execute, new_run, settings


def active_config(cfg, seed):
    active = deepcopy(cfg)
    active["training"]["seed"] = seed
    return active


def completed(parent, cfg, kind, jobs, retry):
    """execute writes summary.json last. Ignore interrupted attempts, never merge duplicates."""
    done = {}
    for file in sorted(parent.glob("run_*/summary.json")):
        run = file.parent
        try:
            result = old.jread(file)
        except json.JSONDecodeError:
            print("Incomplete summary", file)
            continue
        identity = old.jread(run / "identity.json")
        curve = identity["curve"]
        active = settings(run / "config.yaml", kind)
        require(
            identity["kind"] == kind and curve and "val" in result and "test" not in result,
            f"Not a validation curve: {run}",
        )
        key = curve["seed"], active["training"]["seed"], curve["size"]
        require(
            key in jobs and key not in done and active == active_config(cfg, key[1]),
            f"Duplicate or incompatible run: {run}",
        )
        if retry:
            require(
                identity["splits_csv"] == old.sha(ROOT / cfg["dataset_root"] / "splits.csv")
                and all(old.sha(ROOT / name) == sha for name, sha in identity["sources"].items()),
                f"Baseline code or split changed since {run}. Start a new plan.",
            )
        done[key] = overview(run, key, result, active)
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["mlp", "gnn"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--subset-seeds", type=int, nargs="+")
    parser.add_argument("--training-seeds", type=int, nargs="+")
    parser.add_argument("--sizes", type=int, nargs="+", help="Training samples per topology")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--summarize", type=Path, help="Rebuild tables and plots only")
    modes.add_argument("--retry-missing", type=Path, help="Run unfinished combinations only")
    args = parser.parse_args()
    existing = args.summarize or args.retry_missing
    if existing and any(
        [args.config, args.device, args.sizes, args.subset_seeds, args.training_seeds]
    ):
        parser.error("Existing runs use their saved plan.yaml without overrides")
    path = (
        existing / "plan.yaml"
        if existing
        else args.config or ROOT / "configs" / f"{args.kind}_01.yaml"
    )
    cfg = settings(path, args.kind)
    if args.device:
        cfg["training"]["device"] = args.device
    require(
        cfg["training"]["device"] != "cuda" or torch.cuda.is_available(),
        "CUDA requested, but this PyTorch build has no usable CUDA support. "
        f"torch={torch.__version__}, torch.version.cuda={torch.version.cuda}. "
        "Install a CUDA-enabled PyTorch build or use --device cpu.",
    )
    plan = cfg["curve"]
    for key, values in [
        ("per_topology", args.sizes),
        ("subset_seeds", args.subset_seeds),
        ("training_seeds", args.training_seeds),
    ]:
        if values:
            plan[key] = values
        lower, upper = (1, 4000) if key == "per_topology" else (0, 2**32 - 1)
        require(
            plan[key]
            and len(set(plan[key])) == len(plan[key])
            and all(type(x) is int and lower <= x <= upper for x in plan[key]),
            f"Invalid or duplicate {key}",
        )
    jobs = list(product(plan["subset_seeds"], plan["training_seeds"], sorted(plan["per_topology"])))
    root = (ROOT / cfg["results_root"] / args.kind / cfg["experiment"] / "curves").resolve()
    require(
        root.is_relative_to((ROOT / "results").resolve())
        and root.is_relative_to(ROOT.resolve())
        and not root.is_relative_to((ROOT / cfg["dataset_root"]).resolve()),
        "invalid output path",
    )
    if existing:
        parent = existing.resolve()
        require(
            parent.parent == root and parent.name.startswith("run_"),
            "Expected curve parent under curves/",
        )
    else:
        parent = new_run(root)
        write_yaml(parent / "plan.yaml", cfg)
    done = completed(parent, cfg, args.kind, jobs, retry=bool(args.retry_missing))
    print(
        f"{parent} | {len(jobs)} planned, {len(done)} completed, {0 if args.summarize else len(jobs) - len(done)} to train",
        flush=True,
    )
    if not args.summarize:
        for job in jobs:
            if job in done:
                continue
            subset_seed, training_seed, size = job
            active = active_config(cfg, training_seed)
            print(f"subset={subset_seed} training={training_seed} per_topology={size}", flush=True)
            try:
                run, result = execute(
                    args.kind,
                    active,
                    path,
                    parent=parent,
                    curve={"size": size, "seed": subset_seed},
                )
            except (Exception, KeyboardInterrupt) as exc:
                failure = {
                    "subset_seed": subset_seed,
                    "training_seed": training_seed,
                    "per_topology": size,
                    "error": repr(exc),
                }
                with (parent / "failures.jsonl").open("a", encoding="utf8") as stream:
                    print(json.dumps(failure), file=stream)
                print(failure, flush=True)
                if isinstance(exc, KeyboardInterrupt):
                    raise
                continue
            done[job] = overview(run, job, result, active)
            pd.DataFrame(list(done.values())).to_csv(parent / "learning_curve.csv", index=False)
    if done:
        summarize(parent, cfg, args.kind, [done[j] for j in jobs if j in done])
    missing = [job for job in jobs if job not in done]
    if missing:
        raise SystemExit(f"Incomplete (subset seed, training seed, per topology): {missing}")


if __name__ == "__main__":
    main()
