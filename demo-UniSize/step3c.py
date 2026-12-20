"""Frozen Model B Step 3C. Only prepare on an empty run invokes a network."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from data_modules.unisize_dataset import limits, outside
from predict_unisize import normalize
from train.checkpoints import load
from train.inputs import Release
from utils.io_tools import (
    ABC,
    DEMO,
    ROOT,
    device_for,
    dump,
    fingerprint,
    read,
    require,
    runtime,
    settings,
    sha,
)

REG = (
    ROOT
    / "results/unisize/UNISIZE-ABC-01/summary/run_20261220T034237Z_fd048dea/registry.json"
)
REG_SHA = "748108975940afaeb7a01e2b8c789357a0d675e97058027dd27629c0509e7ada"
PINS = {
    "SD-CTLE": (
        40,
        6,
        "69672be6bb437c246ee7130627f467c2291682820993375f4c65b07743602791",
    ),
    "CTLE-IND": (
        41,
        7,
        "734279c6b354d0a5e2a57d8f0c62eecd909de73992d0ec1a5fb729fe0b2f7842",
    ),
    "CTLE-RC": (
        24,
        8,
        "67e49e608f36cd0b65d3663df9a326a27d8277f7a39f3c282caf7e57c223f335",
    ),
    "CTLE-Path": (
        26,
        11,
        "b076550775f6fa7c11cd04923c3168e76dde6038bcbebf8cffb24cc406ba338e",
    ),
}
SOURCE = DEMO / "results/inverse/STEP4A/run_20261219T145748Z"
OLD_SHA = "6b8930ca357a916688b97f323d63cd2453bb44a5ce494ba6ee609b71de5be37e"
RUN = "run_20261220T071908Z_unisize40"
OUT = ROOT / "results/inverse/STEP3C" / RUN
SCRIPT = ROOT.parent / "Inverse-main/script"
MAN = "spectre_candidate_manifest.json"
TOL = 1e-4


def targets(data):
    meta = read(SOURCE / "run_metadata.json")
    require(
        meta["run_id"] == SOURCE.name
        and sha(SOURCE / MAN) == meta["manifest_sha256"] == OLD_SHA,
        "Step 4A source",
    )
    doc = read(SOURCE / MAN)
    files = {
        f: sha(SOURCE / f)
        for f in ("targets.csv", "targets.npz", "run_metadata.json", MAN)
    }
    require(
        all(files[f] == doc["files"][f] for f in ("targets.csv", "targets.npz"))
        and files["targets.csv"] == meta["targets_sha256"]
        and doc["run_id"] == SOURCE.name,
        "Target file hash",
    )
    frame = pd.read_csv(SOURCE / "targets.csv")
    require(
        len(frame) == frame.target_uid.nunique() == 40
        and frame.numeric_op_pass.eq(True).all(),
        "target IDs",
    )
    require(
        Counter(
            (c["topology"], c["target_uid"], c["method"]) for c in doc["candidates"]
        )
        == Counter(
            (r.topology, r.target_uid, m)
            for r in frame.itertuples()
            for m in ("NN", "Random_GNN", "NN_GNN")
        ),
        "Source coverage",
    )
    with np.load(SOURCE / "targets.npz", allow_pickle=False) as z:
        hz, ix, h, db = z["frequency_hz"], z["indices"], z["response"], z["target_db"]
        require(
            hz.shape == (1201,)
            and h.shape == (40, 1201)
            and db.shape == (40, 200)
            and np.array_equal(z["target_uid"], frame.target_uid)
            and np.array_equal(ix, data.indices)
            and np.array_equal(z["hz200"], hz[ix])
            and np.array_equal(data.hz, hz[ix])
            and np.allclose(hz, np.logspace(5, 11, 1201), rtol=1e-10, atol=0)
            and np.iscomplexobj(h)
            and np.all(np.abs(h) > 0)
            and np.isfinite(db).all()
            and np.allclose(20 * np.log10(abs(h[:, ix])), db, rtol=0, atol=1e-8),
            "Physical target axes/dB",
        )
    rows = data.rows.set_index("uid").loc[frame.target_uid]
    require(
        rows.split.eq("val").all()
        and rows.numeric_op_pass.eq(True).all()
        and rows.ac_valid.eq(True).all()
        and np.array_equal(rows.position, frame.validation_position)
        and np.array_equal(rows.topology, frame.topology),
        "Validation membership",
    )
    for top in PINS:
        part = frame[frame.topology == top]
        require(
            Counter(part.category) == dict(core=6, ordinary=2, difficult=2),
            "Category balance",
        )
        ii = part.index.to_numpy()
        jj = rows.merged_row.to_numpy()[ii]
        with np.load(data.root / top / "ac_response.npz") as z:
            require(
                np.array_equal(z["frequency"], hz)
                and np.array_equal(z["sample_ids"][jj], part.target_uid)
                and np.array_equal(h[ii], z["H_real"][jj] + 1j * z["H_imag"][jj])
                and np.array_equal(db[ii], z["magnitude_db"][jj][:, ix]),
                "ABC response " + top,
            )
    return frame, db, files


def project(raw, block):
    """Project onto one full ABC box. Never combine coordinate ranges across boxes."""
    schema = block.schema
    scale = block.scaler.scale_
    require(
        raw.shape == scale.shape and np.isfinite(raw).all() and np.all(scale > 0),
        "Invalid SI vector",
    )
    _, flags = limits(raw, schema)
    choices = []
    steps = np.array([r.get("step") or 0 for r in schema["parameters"]])
    discrete = steps > 0
    rounded = raw.copy()
    rounded[discrete] = np.rint(raw[discrete] / steps[discrete]) * steps[discrete]
    for name, box in sorted(schema["sampling_boxes"].items()):
        low, high = np.array(box, float).T
        for j in np.flatnonzero(discrete):
            s = steps[j]
            low[j] = np.ceil(low[j] / s - 1e-8) * s
            high[j] = np.floor(high[j] / s + 1e-8) * s
        if np.any(low > high):
            continue
        point = np.clip(rounded, low, high)
        distance = float(np.sum(((point - raw) / scale) ** 2))
        violations = outside(raw, box)
        choices.append((bool(violations.any()), distance, name, point, violations))
    require(choices, "Empty grid")
    corrected, distance, name, point, violations = min(choices, key=lambda x: x[:3])
    require(
        np.all(point > 0)
        and np.isfinite(point).all()
        and not outside(point, schema["sampling_boxes"][name]).any()
        and not limits(point, schema)[1]["off_grid"].any(),
        "Final grid/bounds",
    )
    audit = []
    for i, k in enumerate(block.names):
        audit.append(
            dict(
                parameter_name=k,
                unit=block.stats["units"][i],
                step_si=steps[i],
                raw_prediction_si=raw[i],
                parameters_si=point[i],
                outside_default=flags["out_of_range"][i],
                outside_selected_box=violations[i],
                outside_all_1d=flags["outside_sampling"][i],
                quantized=bool(discrete[i] and point[i] != raw[i]),
                clipped=bool(point[i] != rounded[i]),
                delta_si=point[i] - raw[i],
                delta_train_std=(point[i] - raw[i]) / scale[i],
            )
        )
    return dict(
        domain=name,
        boundary_corrected=corrected,
        distance_squared_std=distance,
        domain_reason="nearest_joint_box" if corrected else "raw_inside_joint_box",
        raw_prediction_si=dict(zip(block.names, raw.tolist())),
        parameters_si=dict(zip(block.names, point.tolist())),
    ), audit


def baseline(data, top, device):
    path = ROOT / read(REG)[top]
    run = path.parent
    epoch, width, digest = PINS[top]
    info = read(run / "summary.json")
    score = read(run / "validation/metrics.json")
    require(
        path.name == "best.pt"
        and path.stat().st_size > 1000000
        and digest == sha(path) == score["sha256"]
        and score["checkpoint"] == read(REG)[top]
        and score["split"] == "val"
        and score["n"] == 950
        and score["topology"] == info["topology"] == top
        and not score["smoke"]
        and not info["smoke"]
        and info["complete"]
        and info["epoch"] == 300
        and info["best_epoch"] == epoch
        and info["train_n"] == 7600,
        top + " run",
    )
    block = data.topology(top)
    net, state = load(path, block, data.cfg, device)
    require(
        net.topology == top
        and not net.training
        and state["epoch"] == epoch
        and len(block.names) == width
        and state["best_loss"] == info["best_val_mse"],
        "Best model",
    )
    ref = pd.read_csv(
        run / "validation/predictions.csv",
        usecols=[
            "uid",
            "topology",
            "split",
            "parameter_name",
            "unit",
            "predicted_value_si",
        ],
        float_precision="round_trip",
    )
    require(
        ref.topology.eq(top).all()
        and ref.split.eq("val").all()
        and len(ref) == 950 * width,
        "Prediction identity",
    )
    ref = ref.set_index(["uid", "parameter_name"], verify_integrity=True)
    identity = dict(
        checkpoint_sha256=digest,
        epoch=epoch,
        checkpoint=read(REG)[top],
        design_sha256=sha(data.root / top / "design.json"),
        schema_sha256=sha(run / "parameter_schema.json"),
        scaler_sha256=sha(run / "parameter_scaler.json"),
        input_scaler_sha256=data.identity["input_scaler"]["sha"],
        predictions_sha256=sha(run / "validation/predictions.csv"),
        identity_sha256=sha(run / "identity.json"),
    )
    return block, net, ref, identity


def dependencies():
    import importlib
    import types

    if os.name == "nt":
        sys.modules.setdefault("fcntl", types.ModuleType("fcntl"))
    sys.path.insert(0, str(SCRIPT))
    import inverse_step4a as old
    import stage4c_batch_support as base

    result = {}
    for stem, top in old.TOPS.items():
        adapter = importlib.import_module(stem + "_stage4c")
        driver = base.BatchDriver(
            adapter, SCRIPT / (stem + "_stage4c_v01.json"), "inverse", OUT / top
        )
        driver.reference_metadata()
        result[top] = dict(
            driver.code_hashes(),
            **{"inverse_step4a.py": sha(SCRIPT / "inverse_step4a.py")},
        )
    return result


@torch.inference_mode()
def build(device, existing=None):
    require(sha(REG) == REG_SHA, "Wrong registry")
    start = perf_counter()
    data = Release(settings(ABC))
    frame, db, source = targets(data)
    config = dict(
        method="UniSizeNet",
        registry_sha256=REG_SHA,
        baseline_sha256=sha(ABC),
        data_lock=sha(ROOT / "configs/dataset_4abc.lock.json"),
        source_run=SOURCE.name,
        source=source,
        input="200 physical dB, known topology",
        grid="zero-origin rint nearest even, continuous unchanged",
        policy="containing ABC box first, then minimum sum squared train std displacement, lexical tie",
        validation_tol_std=TOL,
        version="step3c-v1",
        dependencies=dependencies(),
    )
    config_id = fingerprint(config)
    elapsed = {"release_and_targets_s": perf_counter() - start}
    slots = [None] * 40
    audit = []
    models = {}
    for top in PINS:
        t = perf_counter()
        block, net, ref, identity = baseline(data, top, device)
        elapsed[top] = {"load_s": perf_counter() - t}
        models[top] = identity
        part = frame[frame.topology == top]
        x = torch.cat(
            [
                normalize(
                    data,
                    dict(
                        quantity="magnitude_db",
                        frequency_unit="Hz",
                        normalized=False,
                        frequency_hz=data.hz,
                        magnitude_db=db[i],
                    ),
                )
                for i in part.index
            ]
        )
        require(
            torch.equal(
                x,
                data.x[
                    data.rows.set_index("uid")
                    .loc[part.target_uid]
                    .global_row.to_numpy()
                ],
            ),
            "Input normalization",
        )
        if existing is None:
            inputs = x.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t = perf_counter()
            z = net(inputs).cpu().numpy().astype(float)
            elapsed[top]["forward_and_copy_s"] = perf_counter() - t
            raw = block.scaler.inverse_transform(z)
        else:
            raw = np.array(
                [
                    [existing[i]["raw_prediction_si"][k] for k in block.names]
                    for i in part.index
                ]
            )
        require(raw.shape == (10, len(block.names)), "Regression shape")
        t = perf_counter()
        for row, v in zip(part.itertuples(), raw, strict=True):
            i = row.Index
            uid = row.target_uid
            result, notes = project(v, block)
            cid = f"S3C_{i + 1:03d}"
            slots[i] = dict(
                candidate_uid=cid,
                target_uid=uid,
                topology=top,
                category=row.category,
                method="UniSizeNet",
                prediction_row=i,
                config_sha256=config_id,
                **identity,
                **result,
            )
            for j, note in enumerate(notes):
                r = ref.loc[(uid, block.names[j])]
                diff = abs(v[j] - r.predicted_value_si) / block.scaler.scale_[j]
                require(
                    r.unit == note["unit"] and diff <= TOL,
                    f"Prediction mismatch {cid} {block.names[j]} {diff}",
                )
                audit.append(
                    dict(
                        candidate_uid=cid,
                        target_uid=uid,
                        topology=top,
                        domain=result["domain"],
                        boundary_corrected=result["boundary_corrected"],
                        validation_diff_std=diff,
                        **note,
                    )
                )
        elapsed[top]["projection_and_audit_s"] = perf_counter() - t
    doc = dict(
        run_id=RUN,
        config=config,
        config_sha256=config_id,
        models=models,
        candidates=slots,
    )
    return doc, pd.DataFrame(audit), elapsed


def prepare(device):
    doc, audit, elapsed = build(device)
    # The distributed driver is pinned to this experiment only. A changed
    # device/build must not overwrite or silently replace the published manifest.
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT.parent) as tmp:
        dest = Path(tmp) / RUN
        dest.mkdir()
        (dest / MAN).write_bytes(
            (
                json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
            ).encode("utf8")
        )
        require(
            sha(dest / MAN) == sha(SCRIPT / "unisize_step3c_candidates.json"),
            "Replayed inference differs from the pinned transfer. Do not replace this run.",
        )
        audit.to_csv(dest / "parameter_audit.csv", index=False)
        pd.DataFrame(
            [
                {
                    k: v
                    for k, v in c.items()
                    if k not in ("parameters_si", "raw_prediction_si")
                }
                | c["parameters_si"]
                for c in doc["candidates"]
            ]
        ).to_csv(dest / "candidates.csv", index=False)
        meta = dict(
            run_id=RUN,
            manifest_sha256=sha(dest / MAN),
            config_sha256=doc["config_sha256"],
            registry_sha256=REG_SHA,
            source=doc["config"]["source"],
            files={f: sha(dest / f) for f in ("parameter_audit.csv", "candidates.csv")},
            timing=elapsed,
            runtime=runtime(device),
            max_diff_std=float(audit.validation_diff_std.max()),
            corrected=[
                c["candidate_uid"] for c in doc["candidates"] if c["boundary_corrected"]
            ],
            quantized=int(audit[audit.quantized].candidate_uid.nunique()),
            pdk="NOT_TESTED",
        )
        dump(dest / "run_metadata.json", meta)
        dest.rename(OUT)
    print(
        OUT,
        meta["manifest_sha256"],
        meta["max_diff_std"],
        meta["corrected"],
        meta["quantized"],
    )


def check():
    meta = read(OUT / "run_metadata.json")
    doc = read(OUT / MAN)
    require(
        sha(OUT / MAN)
        == meta["manifest_sha256"]
        == sha(SCRIPT / "unisize_step3c_candidates.json")
        and all(sha(OUT / k) == h for k, h in meta["files"].items()),
        "Changed frozen artifacts",
    )
    rebuilt, audit, _ = build(torch.device("cpu"), doc["candidates"])
    require(
        doc == rebuilt and meta["config_sha256"] == doc["config_sha256"],
        "Frozen identity",
    )
    require(
        (
            json.dumps(rebuilt, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        ).encode()
        == (OUT / MAN).read_bytes(),
        "Manifest serialization",
    )
    pd.testing.assert_frame_equal(
        audit,
        pd.read_csv(OUT / "parameter_audit.csv", float_precision="round_trip"),
        check_exact=True,
    )
    for stem in ("sd_ctle", "ctle_ind", "ctle_rc", "ctle_path"):
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(SCRIPT / "unisize_step3c.py"),
                stem,
                "--offline",
            ],
            check=True,
        )
    print("PASS", RUN, len(doc["candidates"]), len(audit), meta["manifest_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "check", "evaluate"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--run", choices=[RUN], default=RUN)
    a = parser.parse_args()
    if a.action == "evaluate":
        subprocess.run(
            [sys.executable, "-B", str(ROOT / "step3c_physical.py"), RUN],
            cwd=DEMO,
            check=True,
        )
    elif a.action == "prepare" and not OUT.exists():
        prepare(device_for(a.device))
    else:
        if a.action == "prepare":
            print(
                "Already frozen. Checking existing files without rerunning inference.",
                flush=True,
            )
        check()
