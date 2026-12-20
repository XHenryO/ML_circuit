"""Real release, CPU/device, restart, evaluation and routing acceptance."""

import argparse

import torch

from evaluation.plots import comparison
from tests.acceptance import check_model, check_release, checkpoint_test, routing
from train.baseline import train
from train.classifier import classifier
from train.inputs import CLASSES, Release
from utils.io_tools import (
    AB,
    ABC,
    RESULTS,
    ROOT,
    device_for,
    dump,
    new_run,
    read,
    require,
    runtime,
    settings,
)


def validate(cfg, device):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    out = new_run(RESULTS / "smoke_tests" / "acceptance")
    data = Release(cfg)
    other = Release(settings(AB if cfg["experiment"] == "UNISIZE-ABC-01" else ABC))
    history, current = (
        (data, other) if len(data.rows) < len(other.rows) else (other, data)
    )
    for split, ids in history.ids.items():
        h = history.rows.iloc[ids].uid
        require(
            h.isin(current.rows[current.rows.split == split].uid).all(),
            "historical split drift",
        )
    reports = {d.cfg["experiment"]: check_release(d, device) for d in (data, other)}
    dump(out / "data_summary.json", reports)
    print("Both releases and formal MLPs verified", flush=True)
    devices = [torch.device("cpu")] + ([device] if device.type == "cuda" else [])
    models = {}
    for dev in devices:
        models[str(dev)] = {}
        for t in CLASSES:
            s = check_model(data, t, dev)
            print(dev, t, s["parameters"], s["initial"], s["final"], flush=True)
            models[str(dev)][t] = s
    dump(out / "model_summary.json", models)
    frozen = classifier(data, device)
    snapshot = {k: v.clone() for k, v in frozen.state_dict().items()}
    sd, checks = checkpoint_test(data, other, device)
    runs = {"SD-CTLE": sd}
    for t in list(CLASSES)[1:]:
        runs[t] = train(data, t, device, True)
    require(
        all(
            torch.equal(snapshot[k], p) and p.grad is None
            for k, p in frozen.named_parameters()
        ),
        "MLP updated",
    )
    comparison(out, runs)
    router = routing(data, runs, device, out)
    summary = {
        "status": "PASS" if device.type == "cuda" else "PASS_WITH_WARNINGS",
        "tests": {
            "cpu": "TESTED",
            "cuda": "TESTED" if device.type == "cuda" else "NOT_RUN",
            "data": "TESTED",
            "MLP": "TESTED",
            "checkpoints": "TESTED",
            "routing": "TESTED",
            "validation": "TESTED",
            "formal_training": "NOT_RUN",
            "simulation": "NOT_RUN",
        },
        "runtime": runtime(device),
        "config": cfg,
        "path": out.relative_to(ROOT).as_posix(),
        "checkpoints": checks,
        "routing": router,
        "smoke": {t: read(r / "summary.json") for t, r in runs.items()},
    }
    dump(out / "validation_summary.json", summary)
    print(summary["status"], out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=ABC)
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    args = p.parse_args()
    validate(settings(args.config), device_for(args.device))
