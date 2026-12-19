"""Build the Stage 4ABC development bundle in a separate dataset directory."""

import argparse
import shutil
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from prepare_dataset import AC_KEYS, CLASSES, DATA, ROOT, SOURCE, dump, old, require
from preprocess import (
    SPLITS,
    features,
    fingerprint,
    index_for,
    save_gnn_data,
    save_mlp_data,
)
from train.inputs import SPLIT_SHA
from utils.data_utils import fit_performance_scaler, scale

TARGET = ROOT / "dataset_4abc"
VERSION = "ctle-4abc-development-1"
QUOTAS = {"train": 3600, "val": 450, "test": 450}
OP_COUNTS = dict(zip(CLASSES, (7290, 6670, 7002, 7515), strict=True))
DATA_FILES = {"ac_response.npz", "frequency.npy", *(f"{name}.csv" for name in old.TABLES)}


def configs(kind, abc=True):
    suffix = "_abc_01" if abc else "_01"
    return yaml.safe_load((ROOT / "configs" / f"{kind}{suffix}.yaml").read_text(encoding="utf8"))


def verified_files(directory, hashes):
    for name, digest in hashes.items():
        require(
            Path(name).name == name and old.sha(directory / name) == digest,
            f"Source hash mismatch: {directory / name}",
        )


def release_metadata(source):
    reports = source / "reports"
    audit = old.jread(reports / "stage4c_acceptance/audit_summary.json")
    require(audit["global_status"] == "PASS", "Stage 4C acceptance failed")
    accepted = {r["topology"]: r for r in audit["topologies"] if r["split"] == "development"}
    joint = old.jread(reports / "stage4abc_joint_analysis/run_metadata.json")
    require(joint["n"] == 38000 and not joint["smoke"], "Expected formal joint analysis")
    analyzed = {x["path"]: x for x in joint["inputs"] if x["stage"] == "4C"}
    freeze = source / "dataset/setup/stage4/stage4c_preflight/stage4c_preflight_config.json"
    tables = {r["topology"]: r["groups"] for r in old.jread(freeze)["topologies"]}
    return accepted, analyzed, old.sha(freeze), tables


def stage4c(source, t, spec, metadata):
    accepted, analyzed, freeze_sha, tables = metadata
    path = source / "dataset/setup/stage4" / t / "stage4c"
    data = path / "data"
    release = old.jread(path / "summary.json")
    plan = old.jread(path / "sampling_plan.json")
    audit = accepted[t]
    require(
        release["topology"] == t
        and release["split"] == "development"
        and release["integrity_verified"]
        and release["technical_failure_count"] == release["replacement_count"] == 0
        and release["ac_valid_count"] == audit["published"] == 4500
        and audit["status"] in ("PASS", "PASS_WITH_WARNINGS")
        and release["numeric_op_pass_count"] == audit["numeric_op_pass_count"]
        and plan["split"] == "development"
        and plan["freeze_config_sha256"] == freeze_sha,
        f"{t}: unexpected Stage 4C release",
    )
    rel = data.relative_to(source).as_posix()
    require(
        set(release["data_sha256"]) == DATA_FILES
        and analyzed[rel]["n"] == 4500
        and analyzed[rel]["sha256"]
        == {k: v for k, v in release["data_sha256"].items() if k != "mos_op.csv"},
        f"{t}: joint analysis input mismatch",
    )
    verified_files(data, release["data_sha256"])
    verified_files(path, release["metadata_sha256"])
    block = old.load_block(old.Source(t, "4C", path, data, path))
    require(not block.issues, (t, block.issues))
    x = block.index.copy()
    require(
        len(x) == 4500
        and x.ac_valid.all()
        and x.numeric_op_pass.notna().all()
        and int(x.numeric_op_pass.sum()) == release["numeric_op_pass_count"],
        f"{t}: Stage 4C rows",
    )
    require(
        spec["source_template_sha256"]
        == block.topology["template_sha256"]
        == release["metadata_sha256"]["template.scs"]
        and all(spec[k] == block.topology[k] for k in ("ports", "response_definition"))
        and [
            {k: d[k] for k in ("name", "d", "g", "s", "b", "role")}
            for d in block.topology["devices"]
        ]
        == spec["devices"]
        and all(block.config[k] == v for k, v in (spec["mos"] | spec["conditions"]).items())
        and spec["fixed"]
        == {
            k: block.config[v]
            for k, v in {
                "Vdd": "vdd_v",
                "Vin": "vin_cm_v",
                "Vdc": "vac_per_side_v",
                "CL": "cl_per_output_f",
            }.items()
        },
        f"{t}: Stage 4C physical topology differs",
    )
    names = spec["order"]
    actual = {v["field"]: v for v in block.topology["parameters"]}
    require(
        set(names) == set(actual)
        and all(
            v["netlist"] == actual[v["field"]]["netlist"]
            and v.get("step") == actual[v["field"]].get("step")
            for v in spec["parameters"]
        ),
        f"{t}: parameter binding differs",
    )
    groups = {g["name"]: g for g in tables[t] if g["development_count"]}
    require(
        x.sampling_group.value_counts().to_dict()
        == release["sampling_group_counts"]
        == plan["groups"]
        == {k: v["development_count"] for k, v in groups.items()},
        f"{t}: sampling group totals",
    )
    params = block.tables["parameters"].loc[x.sample_id, names].reset_index(drop=True)
    bounds = {}
    for group, g in groups.items():
        bounds[group] = {
            "count": g["development_count"],
            "seed": g["development_seed"],
            "bounds_si": g["parameter_bounds"],
        }
        for name, rule in g["parameter_bounds"].items():
            values = params.loc[x.sampling_group.eq(group), name].to_numpy(float)
            low, high, step = (rule[k] for k in ("lower", "upper", "quantization_step"))
            require(
                np.isfinite(values).all()
                and ((values >= low - 1e-20) & (values <= high + 1e-20)).all()
                and (
                    step is None
                    or np.allclose(values / step, np.rint(values / step), rtol=0, atol=1e-6)
                ),
                f"{t}: {group}/{name} bounds or grid",
            )
    spec["sampling"]["4C"] = {
        "split": "development",
        "global_bounds": plan["global_bounds"],
        "groups": bounds,
        "freeze_config_sha256": freeze_sha,
    }
    x["source"] = rel + "/ac_response.npz"
    x["label"] = CLASSES[t]
    x["step1_quality"] = audit["status"]
    x["data_quality"] = audit["status"]
    x["duplicate_group"] = [old.param_key(t, v) for v in params.to_numpy(float)]
    x["parameter_exact_key"] = x.duplicate_group
    peak = block.magnitude_db.argmax(1)
    x["grid_peak_hz"] = block.frequency[peak]
    metrics = block.tables["response_metrics"].loc[x.sample_id].reset_index(drop=True)
    recorded = metrics.peak_frequency_hz.to_numpy(float)
    x["peak_tie_review"] = ~np.isclose(x.grid_peak_hz, recorded, rtol=1e-8)
    require(
        np.allclose(
            block.magnitude_db.max(1), metrics.peak_gain_db.to_numpy(float), rtol=0, atol=1e-8
        ),
        f"{t}: peak gain mismatch",
    )
    ties = []
    for j in np.flatnonzero(x.peak_tie_review):
        k = abs(block.frequency - recorded[j]).argmin()
        delta = float(block.magnitude_db[j, peak[j]] - block.magnitude_db[j, k])
        require(
            np.isclose(block.frequency[k], recorded[j]) and delta < 1e-10, f"{t}: unresolved peak"
        )
        ties.append(
            {
                "uid": x.uid[j],
                "recorded_hz": recorded[j],
                "grid_hz": x.grid_peak_hz[j],
                "delta_db": delta,
            }
        )
    frames = [params, x.drop(columns=names), metrics.drop(columns="sample_id")]
    for name in ("validation", "sampling_manifest"):
        table = block.tables[name].loc[x.sample_id].reset_index(drop=True)
        if name == "sampling_manifest":
            require(
                table.split.eq("development").all()
                and table.include_in_formal_stage4.map(old.truth).all(),
                f"{t}: non-development row",
            )
            table = table.rename(columns={"split": "published_split"})
        used = {k for frame in frames for k in frame} | {"diagnostics_path"}
        frames.append(table.drop(columns=list(used & set(table.columns))))
    op = block.tables["circuit_op"].loc[x.sample_id].reset_index(drop=True)
    op.insert(0, "uid", x.uid)
    mos = block.tables["mos_op"].copy()
    mos.insert(0, "uid", mos.sample_id.map(dict(zip(x.sample_id, x.uid, strict=True))))
    require(
        not mos.uid.isna().any()
        and not mos.duplicated(["uid", "device_name"]).any()
        and set(mos.device_name) == {d["name"] for d in spec["devices"]}
        and len(mos) == len(x) * len(spec["devices"]),
        f"{t}: MOS coverage",
    )
    info = {
        "path": rel,
        "sha256": release["data_sha256"]["ac_response.npz"],
        "rows": len(x),
        "checkpoint": False,
        "publication_sha256": old.sha(path / "summary.json"),
        "data_sha256": release["data_sha256"],
        "metadata_sha256": release["metadata_sha256"],
    }
    return pd.concat(frames, axis=1), op, mos, block, info, ties


def assemble_abc(out, source):
    history = old.jread(DATA / "manifest.json")
    for name, digest in history["files"].items():
        require(old.sha(DATA / name) == digest, f"Historical raw file changed: {name}")
    historical_index = old.read_csv(DATA / "sample_index.csv")
    info = dict(
        history,
        version=VERSION,
        stages=["4A", "4B", "4C"],
        historical_manifest_sha=old.sha(DATA / "manifest.json"),
    )
    metadata = release_metadata(source)
    indices = []
    for t in CLASSES:
        base, target = DATA / t, out / t
        target.mkdir()
        spec = old.jread(base / "design.json")
        new, op, mos, block, release, ties = stage4c(source, t, spec, metadata)
        info["blocks"].append(release)
        info["peak_review"].extend(ties)
        history_rows = old.read_csv(base / "dataset.csv")
        require(not set(history_rows.uid) & set(new.uid), f"{t}: repeated UID")
        merged = pd.concat([history_rows, new], ignore_index=True)
        merged["merged_row"] = np.arange(len(merged))
        merged["global_row"] = merged.merged_row + len(indices) * 9500
        require(
            len(merged) == 9500
            and int(merged.numeric_op_pass.map(old.truth).sum()) == OP_COUNTS[t],
            t,
        )
        for name, frame in [
            ("dataset", merged),
            ("op_data", pd.concat([old.read_csv(base / "op_data.csv"), op])),
            ("mos_op", pd.concat([old.read_csv(base / "mos_op.csv"), mos])),
        ]:
            frame.to_csv(target / (name + ".csv"), index=False, lineterminator="\n")
        indices.append(merged[historical_index.columns])
        with np.load(base / "ac_response.npz") as z:
            require(np.array_equal(z["frequency"], block.frequency), f"{t}: frequency grid")
            np.savez(
                target / "ac_response.npz",
                frequency=block.frequency,
                sample_ids=merged.uid.to_numpy(str),
                **{k: np.concatenate((z[k], getattr(block, k))) for k in AC_KEYS},
            )
        for name in ("template.scs", "values.yaml"):
            shutil.copyfile(base / name, target / name)
        dump(target / "design.json", spec)
        info["topologies"][t].update(
            rows=9500, stages={"4A": 1000, "4B": 4000, "4C": 4500}, numeric_op_pass=OP_COUNTS[t]
        )
        print("Integrated", t, flush=True)
    index = pd.concat(indices, ignore_index=True)
    require(
        index.uid.is_unique and not index.duplicated(["source", "npz_row"]).any(),
        "UID or source row collision",
    )
    index.to_csv(out / "sample_index.csv", index=False, lineterminator="\n")
    info.update(
        rows=len(index),
        duplicate_excess=int(index.duplicate_group.duplicated().sum()),
        files={
            p.relative_to(out).as_posix(): old.sha(p) for p in sorted(out.rglob("*")) if p.is_file()
        },
    )
    dump(out / "manifest.json", info)


def historical_splits(index):
    ref = index_for(DATA)
    readable = pd.read_csv(DATA / "splits.csv")
    require(
        ref.equals(readable[ref.columns])
        and len(ref) == 20000
        and old.sha(DATA / "data_splits.npz") == SPLIT_SHA,
        "Historical split version mismatch",
    )
    mapping = index.set_index("uid").global_row
    require(
        set(index.loc[index.stage.ne("4C"), "uid"]) == set(ref.uid),
        "Historical UID membership changed",
    )
    with np.load(DATA / "data_splits.npz") as z:
        require(
            z["manifest_sha"].item() == old.sha(DATA / "manifest.json") and z["seed"].item() == 42,
            "Historical manifest or seed changed",
        )
        parts = {k: mapping.loc[ref.uid.iloc[z[k]]].to_numpy() for k in SPLITS}
        for k in SPLITS:
            require(
                readable.iloc[z[k]].split.eq(k).all()
                and np.array_equal(readable.iloc[z[k]].position, np.arange(len(z[k]))),
                f"Historical readable split mismatch: {k}",
            )
    return parts


def assign_duplicates(groups, remaining):
    """Exact capacity assignment for non-singleton groups, leaving slots for singles."""
    if not groups:
        return []
    from scipy.optimize import Bounds, LinearConstraint, milp

    sizes = np.array([len(rows) for rows in groups])
    group_constraints = np.repeat(np.eye(len(groups)), 3, axis=1)
    capacity = np.tile(np.eye(3), len(groups)) * np.repeat(sizes, 3)
    fit = milp(
        c=np.tile(np.arange(3, dtype=float), len(groups)),
        integrality=np.ones(3 * len(groups)),
        bounds=Bounds(0, 1),
        constraints=[
            LinearConstraint(group_constraints, 1, 1),
            LinearConstraint(capacity, 0, list(remaining.values())),
        ],
    )
    require(fit.success, f"Duplicate designs cannot fit quotas {remaining}, sizes={sizes.tolist()}")
    return np.argmax(fit.x.reshape(-1, 3), axis=1).tolist()


def allocate(counts, total):
    """Largest remainder with exact total and no allocation to empty strata."""
    if total == 0:
        return np.zeros_like(counts)
    target = counts * total / counts.sum()
    allot = np.floor(target).astype(int)
    order = np.argsort(-(target - allot), kind="stable")
    allot[order[: total - int(allot.sum())]] += 1
    return allot


def inherited_parts(index):
    parts = historical_splits(index)
    labels = np.full(len(index), "", dtype="<U5")
    for k, rows in parts.items():
        labels[rows] = k
    fixed = index.assign(split=labels).loc[index.stage.ne("4C")]
    require(
        fixed.groupby("duplicate_group").split.nunique().max() == 1,
        "Historical design crosses splits",
    )
    owner = fixed.drop_duplicates("duplicate_group").set_index("duplicate_group").split
    rng = np.random.default_rng(42)
    for t in CLASSES:
        stage = index.loc[index.stage.eq("4C") & index.topology.eq(t)]
        require(len(stage) == 4500, f"{t}: unexpected 4C count")
        forced = stage.duplicate_group.map(owner)
        labels[forced.dropna().index] = forced.dropna()
        remaining = {k: QUOTAS[k] - int(forced.eq(k).sum()) for k in SPLITS}
        require(
            min(remaining.values()) >= 0,
            f"{t}: historical duplicate pins exceed quotas {remaining}",
        )
        free = stage.loc[forced.isna()]
        dup = free.duplicate_group.duplicated(keep=False)
        groups = [g.index.to_numpy() for _, g in free.loc[dup].groupby("duplicate_group")]
        for rows, j in zip(groups, assign_duplicates(groups, remaining), strict=True):
            k = SPLITS[j]
            labels[rows] = k
            remaining[k] -= len(rows)
        strata = [
            rng.permutation(g.index)
            for _, g in free.loc[~dup].groupby(["sampling_group", "numeric_op_pass"], sort=True)
        ]
        counts = np.array([len(s) for s in strata], dtype=int)
        vals = allocate(counts, remaining["val"])
        tests = allocate(counts - vals, remaining["test"])
        for rows, v, q in zip(strata, vals, tests, strict=True):
            labels[rows[:v]], labels[rows[v : v + q]], labels[rows[v + q :]] = (
                "val",
                "test",
                "train",
            )
        require(
            pd.Series(labels[stage.index]).value_counts().to_dict() == QUOTAS,
            f"{t}: 4C quotas unattainable",
        )
    require(
        (labels != "").all()
        and index.assign(split=labels).groupby("duplicate_group").split.nunique().max() == 1,
        "Missing rows or cross-split duplicate",
    )
    return {
        k: np.concatenate(
            [parts[k], rng.permutation(np.flatnonzero(index.stage.eq("4C") & (labels == k)))]
        )
        for k in SPLITS
    }


def write_splits(out, index, parts):
    readable = index.copy()
    for k, rows in parts.items():
        readable.loc[rows, "split"] = k
        readable.loc[rows, "position"] = np.arange(len(rows))
    readable["position"] = readable.position.astype(int)
    readable.to_csv(out / "splits.csv", index=False, lineterminator="\n")
    np.savez(out / "data_splits.npz", **parts, seed=42, manifest_sha=old.sha(out / "manifest.json"))


def build_models(out, index, parts):
    for kind in ("mlp", "gnn"):
        cfg = configs(kind)
        settings = cfg[kind]
        values, axis = features(out, index, settings)
        scalers = fit_performance_scaler(values, parts["train"])
        normalized = torch.tensor(scale(values, scalers), dtype=torch.float32)
        require(torch.isfinite(normalized).all(), f"{kind}: nonfinite model inputs")
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            staging = Path(tmp)
            joblib.dump(scalers, staging / f"performance_scaler_{kind}.pkl")
            if kind == "mlp":
                save_mlp_data(staging, index, parts, normalized)
            else:
                save_gnn_data(out, staging, index, parts, values, normalized, scalers)
            files = {
                p.relative_to(staging).as_posix(): old.sha(p)
                for p in sorted(staging.rglob("*"))
                if p.is_file()
            }
            sig = {
                "config": settings,
                "seed": 42,
                "split_sha": old.sha(out / "data_splits.npz"),
                "manifest_sha": old.sha(out / "manifest.json"),
                "kind": kind,
                "schema": 1,
            }
            meta = dict(
                signature=sig,
                files=files,
                classes=CLASSES,
                scaler="StandardScaler per column, train only, including zeros",
                **axis,
            )
            for name in files:
                (staging / name).rename(out / name)
            dump(out / f"{kind}_config.json", dict(**meta, checksum=fingerprint(meta)))
        print("Model bundle", kind, tuple(normalized.shape), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=TARGET)
    parser.add_argument("--source-root", type=Path, default=SOURCE)
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args()
    output = args.dataset_root.resolve()
    report_dir = args.report_dir or ROOT / "reports" / (
        "stage4abc_dataset_preparation" if output == TARGET else output.name + "_preparation"
    )
    require(
        output.parent == ROOT and output.name.startswith("dataset_4abc") and not output.exists(),
        f"Use a new dataset_4abc directory under demo: {output}",
    )
    # A failed build cannot leave a partially populated target.
    with tempfile.TemporaryDirectory(prefix=".stage4abc-", dir=ROOT) as temp:
        staged = Path(temp) / "dataset"
        staged.mkdir()
        assemble_abc(staged, args.source_root.resolve())
        index = index_for(staged)
        parts = inherited_parts(index)
        write_splits(staged, index, parts)
        build_models(staged, index, parts)
        # Full acceptance runs before a bundle is published.
        from validate_4abc import validate

        with tempfile.TemporaryDirectory(prefix=".audit-", dir=temp) as report:
            validate(staged, args.source_root.resolve(), Path(report))
            staged.rename(output)
            report_dir.mkdir(parents=True, exist_ok=True)
            for path in Path(report).iterdir():
                shutil.copyfile(path, report_dir / path.name)
    print("Published", output)
