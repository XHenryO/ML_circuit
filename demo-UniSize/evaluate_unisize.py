import argparse
from pathlib import Path

from evaluation.unisize_eval import evaluate
from train.checkpoints import companions, inspect_checkpoint, load
from train.inputs import Release
from utils.io_tools import RESULTS, ROOT, device_for, dump, new_run, runtime, settings


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--config", type=Path)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--postprocess", action="store_true")
    args = p.parse_args()
    path = (ROOT / args.checkpoint).resolve()
    t = inspect_checkpoint(path, args.smoke_test)["identity"]["topology"]
    cfg = settings(args.config or path.with_name("config.yaml"))
    device = device_for(args.device)
    block = Release(cfg).topology(t, args.smoke_test)
    model, _ = load(path, block, cfg, device)
    run = new_run(
        RESULTS
        / ("smoke_tests" if args.smoke_test else "unisize")
        / cfg["experiment"]
        / t
        / "evaluation"
    )
    companions(run, block, cfg)
    dump(run / "runtime.json", runtime(device))
    dump(
        run / "summary.json",
        evaluate(model, block, args.split, run, device, path, args.postprocess),
    )


if __name__ == "__main__":
    main()
