"""Project-local output, release pins and reproducible runs."""

import hashlib
import json
import platform
import random
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT.parent / "demo"
ABC = ROOT / "configs/unisize_abc_01.yaml"
AB = ROOT / "configs/unisize_01.yaml"
RESULTS = ROOT / "results"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(data) -> str:
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf8"))


def dump(path: Path, obj):
    require(path.resolve().is_relative_to(ROOT), "output outside project")
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf8",
    )


def settings(path=ABC):
    return yaml.safe_load((ROOT / path).read_text(encoding="utf8"))


def release(cfg):
    pin = read(ROOT / "configs/releases.json").get(cfg["experiment"])
    require(
        pin
        and all(
            cfg[k] == pin[k] for k in ("dataset_version", "dataset_root", "mlp_run")
        ),
        "dataset, experiment or formal MLP release mismatch",
    )
    return pin


def new_run(parent: Path):
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = parent / f"run_{stamp}_{uuid4().hex[:8]}"
    require(path.resolve().is_relative_to(ROOT / "results"), "invalid result path")
    path.mkdir(parents=True, exist_ok=False)
    print(path, flush=True)
    return path


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    require(
        name == "cpu" or (name == "cuda" and torch.cuda.is_available()),
        f"unavailable device {name}",
    )
    return torch.device(name)


def runtime(device):
    return {
        "python": platform.python_version(),
        "device": str(device),
        "cuda": torch.version.cuda,
        "hardware": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else platform.machine(),
        "packages": {
            k: version(k)
            for k in [
                "torch",
                "numpy",
                "pandas",
                "PyYAML",
                "joblib",
                "scikit-learn",
                "matplotlib",
            ]
        },
    }


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
