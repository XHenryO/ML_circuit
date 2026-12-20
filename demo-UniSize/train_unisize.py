"""Train selected topology or all four in fixed label order."""

import argparse
from pathlib import Path

from train.baseline import train
from train.checkpoints import inspect_checkpoint
from train.inputs import CLASSES, Release
from utils.io_tools import (
    ABC,
    RESULTS,
    ROOT,
    device_for,
    dump,
    new_run,
    read,
    require,
    settings,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path)
    p.add_argument("--topology", choices=[*CLASSES, "all"])
    p.add_argument("--device", choices=["auto", "cpu", "cuda"])
    p.add_argument("--resume", type=Path)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument(
        "--stop-after", type=int, help="pause after this epoch without changing T_max"
    )
    args = p.parse_args()
    resume = (ROOT / args.resume).resolve() if args.resume else None
    cfg = settings(args.config or (resume.with_name("config.yaml") if resume else ABC))
    choice = args.topology or "all"
    if resume:
        choice = inspect_checkpoint(resume, args.smoke_test)["identity"]["topology"]
        require(args.topology in (None, choice), "resume topology mismatch")
    device = device_for(args.device or cfg["training"]["device"])
    data = Release(cfg)
    runs = {}
    for t in CLASSES if choice == "all" else [choice]:
        runs[t] = train(data, t, device, args.smoke_test, resume, args.stop_after)
    if choice == "all" and all(
        read(r / "summary.json")["complete"] for r in runs.values()
    ):
        from evaluation.plots import comparison

        folder = new_run(
            RESULTS
            / ("smoke_tests" if args.smoke_test else "unisize")
            / cfg["experiment"]
            / "summary"
        )
        dump(
            folder / "registry.json",
            {t: (r / "best.pt").relative_to(ROOT).as_posix() for t, r in runs.items()},
        )
        comparison(folder, runs)


if __name__ == "__main__":
    main()
