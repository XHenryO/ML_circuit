"""Export same-candidate results and verify the complete offline review."""

import gzip
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .core import CONF, ROOT, A, B, C, D, G, atomic, csv, read, require, rows, sha
from .recompute import K, P, curves, rebuild, write

HERE = Path(__file__).parent


def archive():
    info = read(B / "recheck.json")
    require(
        info["checks"] == sha(B / "checkpoints.csv")
        and info["reference"] == sha(D / "reference.npz")
        and info["count"] == 60,
        "recheck",
    )
    ck = csv(B / "checkpoints.csv")
    g = csv(B / "groups.csv")
    plan = read(B / "plan.json")
    names = plan["scaler"]["names"]
    curves_dir = B / "curves"
    curves_dir.mkdir(exist_ok=True)
    dec = {}
    for p, root in zip(P, [G, A]):
        z = joblib.load(root / "scaler.pkl")
        for k in ["mean", "scale"]:
            dec[p + "_" + k] = np.array([getattr(x, k + "_")[0] for x in z])
    write(B / "decoder.csv", pd.DataFrame(dec))
    curve_index = []

    def save(key, p, y):
        buf = y.astype("<f8")
        if p in P[:2]:
            std, mu = dec[p + "_scale"], dec[p + "_mean"]
            f = ((y - mu) / std).astype("<f4")
            if np.array_equal(f * std + mu, y):
                buf = f
        fn = curves_dir / f"{key}_{p}.bin.gz"
        fn.write_bytes(gzip.compress(buf.tobytes(), compresslevel=4, mtime=0))
        require(np.array_equal(curves(B, key, p), y), "lossless curves")
        curve_index.append(
            dict(
                key=key,
                proxy=p,
                path=fn.relative_to(B).as_posix(),
                dtype=buf.dtype.str,
                rows=500,
                points=200,
                scaled=buf.itemsize == 4,
                sha256=sha(fn),
            )
        )

    with np.load(D / "reference.npz") as z:
        truth = z["truth"]
        target = z["target"]
        save("shared", "target", target)
        for p in P:
            save("truth", p, z[p])
    core = csv(B / "axis.csv").frequency_hz.between(1e10, 4e10).to_numpy()
    seen = set()
    frames = []
    for r in ck.itertuples():
        folder = D / r.name
        npz = folder / (r.checkpoint + ".npz")
        require(
            sha(npz) == r.arrays_sha256
            and sha(folder / (r.checkpoint + ".pt")) == r.model_sha256,
            r.name,
        )
        key = r.name + "_" + str(r.epoch)
        meta = dict(
            target_uid=g.uid,
            target_sample_id=g.sample_id,
            difficulty=g.difficulty,
            stage=g.stage,
            experiment_id=C["task"],
            model_id=r.name,
            variant=r.variant,
            seed=r.seed,
            checkpoint=r.checkpoint,
            epoch=r.epoch,
            curve_key=key,
            curve_row=np.arange(500),
            model_sha256=r.model_sha256,
            data_sha256=r.data_sha256,
        )
        with np.load(npz) as z:
            for k in ["truth", "output", "raw", "continuous", "candidate"]:
                x = truth if k == "truth" else z[k]
                for j, n in enumerate(names):
                    meta[k + "_" + n] = x[:, j]
            for p in P:
                y = z[p]
                if key not in seen:
                    save(key, p, y)
                else:
                    require(np.array_equal(curves(B, key, p), y), "same epoch")
                sq = (y - target) ** 2
                for k, v in [("full", sq), ("core", sq[:, core])]:
                    meta[p + "_" + k] = np.sqrt(v.mean(1))
            meta.update(
                original_z_mse=z["z"],
                joint_out=z["joint_out"],
                clamp_fraction=z["clamp"].mean(1),
                outside=z["clamp"].any(1),
                box=z["box"],
                distance=np.sqrt(z["distance2"]),
                boundary=z["boundary"],
                grid_change=z["offgrid"].any(1),
                box_clip=z["box_clip"].any(1),
                projected=(z["candidate"] != z["raw"]).any(1),
            )
            frames.append(pd.DataFrame(meta))
        seen.add(key)
    write(B / "curves.csv", curve_index)
    allrows = write(B / "candidates.csv.gz", pd.concat(frames, ignore_index=True))
    sel = csv(B / "phase1c.csv")
    matched = allrows.merge(
        sel[["target_uid", "target_sample_id", "target_index", "weight"]],
        on=["target_uid", "target_sample_id"],
        validate="many_to_one",
    )
    require(
        len(matched) == 2400
        and matched.groupby(["model_id", "checkpoint"])
        .target_uid.nunique()
        .eq(40)
        .all(),
        "Phase 1C",
    )
    write(
        B / "phase1c_candidates.csv",
        matched.sort_values(["target_index", "seed", "variant", "checkpoint"]),
    )
    phase1c_match(matched, names)
    print("Matched 40 targets across 60 selections.")


def phase1c_match(matched, names):
    import torch

    from oxf_core import tensor_hash

    phase = (
        ROOT.parent
        / "Inverse-main/dataset/setup/inverse/unisize_phase1c/run_reg01_s44_20261221/CTLE-RC"
    )
    summary = read(phase / "summary.json")
    old = phase / "data/sampling_manifest.csv"
    require(sha(old) == summary["data_sha256"][old.name], "Phase 1C provenance")
    df = pd.read_csv(
        old,
        usecols=["target_uid", "model_id", "state_sha256", "checkpoint_epoch", *names],
        float_precision="round_trip",
    )
    s2 = df.query("model_id=='S2'").sort_values("target_uid")
    new = matched.query(
        "variant=='F1' and seed==44 and checkpoint=='best_freq_gnn01'"
    ).sort_values("target_uid")
    require(
        len(new) == len(s2) == 40
        and np.array_equal(s2.target_uid, new.target_uid)
        and np.array_equal(s2.checkpoint_epoch, new.epoch),
        "S2 identity",
    )
    require(
        np.allclose(
            s2[names].to_numpy(),
            new[["candidate_" + n for n in names]].to_numpy(),
            rtol=1e-13,
            atol=0,
        ),
        "S2 candidates",
    )
    checks = []
    for seed in [44, 45, 46]:
        for oldk, k in [
            ("best_freq", "best_freq_gnn01"),
            ("best_param", "best_param"),
            ("last", "final"),
        ]:

            def state(f):
                return tensor_hash(
                    torch.load(f, map_location="cpu", weights_only=True)["model"]
                )

            h = state(
                ROOT
                / f"results/unisize/UNISIZE-AB-REG-01/reg01/R2/CTLE-RC/seed_{seed}/{oldk}.pt"
            )
            require(h == state(D / f"O2_F1_R2_s{seed}/{k}.pt"), "R2 state")
            if seed == 44 and oldk == "best_freq":
                require((s2.state_sha256 == h).all(), "S2 tensor hash")
            checks.append(dict(seed=seed, old=oldk, new=k, equal=True, tensor_sha256=h))
    atomic(
        B / "historical_replay.json",
        dict(
            weights=checks,
            S2=40,
            manifest_sha256=sha(old),
            exact_si=bool(
                np.array_equal(
                    s2[names].to_numpy(),
                    new[["candidate_" + n for n in names]].to_numpy(),
                )
            ),
        ),
    )


def inventory():
    excluded = []
    for p in [
        *D.rglob("*.pt"),
        *D.rglob("*.npz"),
        G / "best.pt",
        A / "best.pt",
        G / "scaler.pkl",
        A / "scaler.pkl",
    ]:
        if p.parent in [G, A]:
            why = "代理模型独立重推"
        elif p.suffix == ".npz":
            why = "本地原始复评数组，包内最终数值已无损保留"
        elif p.stem in K:
            why = "独立重载 UniSize 检查点"
        else:
            why = "断点恢复或内部保存，无需用于表格复算"
        excluded.append(
            dict(
                path=p.relative_to(ROOT.parent).as_posix(),
                bytes=p.stat().st_size,
                needed_for=why,
            )
        )
    write(B / "local_only.csv", sorted(excluded, key=lambda r: r["path"]))
    idx = []
    for r in rows():
        p = D / r["name"]
        info = read(p / "complete.json")
        hp = B / "histories" / (r["name"] + ".csv")
        require(
            sha(hp) == info["history"] and info["plan"] == sha(B / "plan.json"), "log"
        )
        git = subprocess.run(
            ["git", "check-ignore", "--no-index", "--", str(hp.relative_to(ROOT))],
            cwd=ROOT,
            capture_output=True,
        )
        require(git.returncode == 1, "history ignored")
        idx.append(
            dict(
                name=r["name"],
                seed=r["seed"],
                variant=r["variant"],
                source=r["source"],
                epochs=300,
                steps=37500,
                seconds=csv(hp).seconds.sum(),
                initial=r["initial"],
                history_sha=sha(hp),
                git_ignored=False,
                **info["best"],
            )
        )
    write(B / "run_index.csv", idx)


def package():
    inventory()
    src = B / "source"
    src.mkdir(exist_ok=True)
    for p in HERE.glob("*.py"):
        shutil.copyfile(p, src / p.name)
    shutil.copyfile(CONF, src / CONF.name)
    shutil.copyfile(HERE / "findings.json", src / "findings.json")
    for p in ["recompute.py", "plots.py", "README.md"]:
        shutil.copyfile(HERE / p, B / p)
    # Figures are recreated from CSV tables and lossless response data.
    files = sorted(
        p
        for p in B.rglob("*")
        if p.is_file()
        and p.suffix in [".csv", ".json", ".gz", ".py", ".md"]
        and not set(p.parts) & {"__pycache__", "recomputed"}
        and p.name != "files.csv"
    )
    write(
        B / "files.csv",
        [dict(path=p.relative_to(B).as_posix(), bytes=p.stat().st_size) for p in files],
    )
    files.append(B / "files.csv")
    sums = B / "SHA256SUMS.txt"
    sums.write_text(
        "".join(sha(p) + "  " + p.relative_to(B).as_posix() + "\n" for p in files),
        encoding="utf8",
    )
    files.append(sums)
    # Split on ordinary ZIP boundaries so every part is independently extractable.
    parts = [[]]
    size = 0
    for p in sorted(files, key=lambda f: ("curves" in f.parts, f.name)):
        if size + p.stat().st_size > 85_000_000:
            parts.append([])
            size = 0
        parts[-1].append(p)
        size += p.stat().st_size
    review = B / "review"
    review.mkdir(exist_ok=True)
    from tempfile import TemporaryDirectory

    hashes = []
    with TemporaryDirectory(dir=D) as temp:
        for i, chunk in enumerate(parts, 1):
            dest = review / f"phase2a_{i:02}_of_{len(parts):02}.zip"
            with zipfile.ZipFile(
                dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5
            ) as z:
                for p in chunk:
                    z.write(p, p.relative_to(B).as_posix())
            with zipfile.ZipFile(dest) as z:
                require(
                    z.testzip() is None
                    and not any(
                        n.endswith((".npz", ".pt", ".pkl")) for n in z.namelist()
                    ),
                    "archive exclusions",
                )
                z.extractall(temp)
            hashes.append(sha(dest) + "  " + dest.name)
        subprocess.run(
            [sys.executable, "-I", "-B", "recompute.py"], cwd=temp, check=True
        )
    (review / "SHA256SUMS.txt").write_text("\n".join(hashes) + "\n", encoding="utf8")
    print("Verified", len(files), "files in", len(parts), "ZIPs")


def process(cmd):
    if cmd == "analyze":
        archive()
        inventory()
        rebuild(B, B / "tables")
    if cmd in ["plot", "analyze"]:
        from .plots import plot

        plot(B)
    if cmd == "verify":
        from .report import report

        report()
        package()
