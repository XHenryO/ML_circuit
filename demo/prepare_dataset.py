"""Merge formal AC blocks with the unmodified Step 1 loader. No model preprocessing."""

import argparse
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import ctle_dataset_loader as old

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "Inverse-main"
DATA = ROOT / "dataset"
CLASSES = {t: i for i, t in enumerate(old.TOPOLOGIES)}
UNITS = dict(m="m", ohm="ohm", a="A", f="F", h="H")
AC_KEYS = ("H_real", "H_imag", "magnitude_db", "phase_deg")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dump(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )


def write_yaml(path, obj):
    path.write_text(yaml.safe_dump(obj, sort_keys=False), encoding="utf8")


def sources(source, t, stages):
    found, issues = old.discover(source, (t,), stages)
    require(not issues, issues)
    if "4C" in stages:
        base = source / "dataset/setup/stage4" / t / "stage4c"
        dirs = (
            [base / "data"]
            if (base / "data/ac_response.npz").exists()
            else sorted(p.parent for p in base.glob("_checkpoints/batch_*/data/ac_response.npz"))
        )
        require(dirs, f"{t} missing Stage 4C")
        found.extend(old.Source(t, "4C", base, d, base, d != base / "data") for d in dirs)
    return found


def design(block, plan):
    groups = plan["groups"]
    if isinstance(groups, list):
        groups = {g["name"]: g for g in groups}
    bounds = {}
    for name, g in groups.items():
        ranges = g.get("bounds_si", g.get("bounds", g.get("overrides", {})))
        if "bounds_and_steps" in g:
            ranges = {v["field"]: [v["min"], v["max"]] for v in g["bounds_and_steps"]}
        bounds[name] = ranges
    plan["groups"] = {
        n: dict(count=g["count"], bounds_si=bounds[n], seed=g.get("group_seed"))
        for n, g in groups.items()
    }
    top, cfg = block.topology, block.config
    fields = list(block.tables["parameters"].columns[1:])
    specs = {p["field"]: p.copy() for p in top["parameters"]}
    require(set(fields) == set(specs) == set(block.parameter_names), "parameter mismatch")
    for k, p in specs.items():
        p.pop("description", None)  # IND differs only by the stage name in prose
        p["unit"] = UNITS[k.split("_")[-1]]
        p["sampling_scale"] = cfg.get("lhs_scales", {}).get(
            k, p.get("sampling_scale", "log" if "log" in p["distribution"] else "linear")
        )
        vals = block.tables["parameters"][k].astype(float).to_numpy()
        group = block.tables["sampling_manifest"].loc[
            block.tables["parameters"].index, "sampling_group"
        ]
        for name in group.unique():
            lo, hi = bounds[name].get(k, [p["min"], p["max"]])
            subset = vals[group.to_numpy() == name]
            require(
                np.isfinite(subset).all()
                and subset.min() >= lo * (1 - 1e-10)
                and subset.max() <= hi * (1 + 1e-10),
                f"{name} {k} bounds {lo} {hi} {subset.min()} {subset.max()}",
            )
        if p.get("step"):
            q = (vals - p["min"]) / p["step"]
            require(np.allclose(q, q.round(), rtol=0, atol=1e-6), f"{k} grid")
    fixed = {
        k: cfg[v]
        for k, v in dict(
            Vdd="vdd_v", Vin="vin_cm_v", Vdc="vac_per_side_v", CL="cl_per_output_f"
        ).items()
    }
    return dict(
        order=fields,
        parameters=[specs[k] for k in fields],
        fixed=fixed,
        mos={k: cfg[k] for k in ("number_of_fingers", "multiplicity", "mos_cell")},
        conditions={
            k: cfg[k]
            for k in (
                "phase_plus_deg",
                "phase_minus_deg",
                "corner",
                "temperature_c",
                "points_per_decade",
            )
        },
        ports=top["ports"],
        devices=[{k: d[k] for k in ("name", "d", "g", "s", "b", "role")} for d in top["devices"]],
        response_definition=top["response_definition"],
    )


def assemble(source, out, stages):
    analysis = source / "dataset/analysis/stage4ab"
    audit = old.read_csv(analysis / "validation/dataset_index.csv").set_index("uid")
    handoff = old.read_csv(analysis / "joint_analysis/input_audit.csv")
    audit_hash = dict(
        zip(handoff.source_path.str.replace("\\", "/", regex=False), handoff.npz_sha, strict=True)
    )
    info = dict(
        version="ctle-2.5.1",
        stages=stages,
        classes=CLASSES,
        source="Inverse-main",
        blocks=[],
        topologies={},
        peak_review=[],
    )
    indices = []
    axis = None
    offset = 0
    for t, label in CLASSES.items():
        folder = out / t
        folder.mkdir()
        rows, mos, circuit, plans = [], [], [], {}
        ac = {k: [] for k in AC_KEYS}
        spec = template = None
        for s in sources(source, t, stages):
            b = old.load_block(s)
            require(not b.issues, (s.data, b.issues))
            x = b.index.copy()
            rel = s.data.relative_to(source).as_posix()
            digest = old.sha(s.data / "ac_response.npz")
            require(x.ac_valid.all() and x.numeric_op_pass.notna().all(), rel)
            require(x.batch_id.ne("").all() and x.sampling_group.ne("").all(), rel)
            if s.stage != "4C":
                prev = audit.loc[x.uid]
                require(audit_hash[rel.removeprefix("dataset/setup/")] == digest, rel)
                require(
                    np.array_equal(prev.response_exact_key, x.response_exact_key)
                    and np.array_equal(prev.numeric_op_pass.map(old.truth), x.numeric_op_pass)
                    and prev.op_complete_measured.map(old.truth).all(),
                    f"Step 1 mismatch {rel}",
                )
                x["step1_quality"] = prev.data_quality.to_numpy()
                x["step1_duplicate_group"] = prev.duplicate_group.to_numpy()
            x["source"] = rel + "/ac_response.npz"
            x["label"] = label
            x["data_quality"] = "PASS_WITH_WARNINGS"
            if axis is None:
                axis = b.frequency
                require(np.allclose(axis, np.logspace(5, 11, 1201), atol=0, rtol=1e-8), "AC grid")
            require(np.array_equal(axis, b.frequency), "inconsistent axes")
            for key in AC_KEYS:
                arr = getattr(b, key)
                require(np.isfinite(arr).all(), f"{rel} {key}")
                ac[key].append(arr)
            plan = old.jread(s.root / "sampling_plan.json")
            meta = design(b, plan)
            path = s.root / "template.scs"
            sha = old.sha(path) if path.exists() else None
            require(not sha or sha == b.topology["template_sha256"], f"template mismatch {t}")
            if spec is None:
                spec, template = meta, sha
                if sha:
                    # Only instance statements belong in the graph. ADE defaults and
                    # model include paths are superseded by the formal run settings.
                    text = path.read_text(encoding="utf8").replace("\\\n", " ")
                    instances = [
                        line.strip()
                        for line in text.splitlines()
                        if re.match(r"^\s*\S+\s+\(", line)
                    ]
                    (folder / "template.scs").write_text(
                        "\n".join(instances) + "\n", encoding="utf8", newline="\n"
                    )
            require(template == sha and spec == meta, f"{t} inconsistent design between stages")
            plans[s.stage] = {
                k: plan[k]
                for k in (
                    "seed",
                    "random_seed",
                    "groups",
                    "sampling_scales",
                    "sampling_config",
                    "parameter_specs",
                    "bounds_si",
                    "methods",
                )
                if k in plan
            }
            info["blocks"].append(
                dict(path=rel, sha256=digest, rows=len(x), checkpoint=s.checkpoint)
            )
            ids = x.sample_id

            def aligned(name, b=b, ids=ids):
                return b.tables[name].loc[ids].reset_index(drop=True)

            # Preserve original decimal strings, including Path's original CSV order.
            params = aligned("parameters")[spec["order"]]
            x = x.drop(columns=list(b.parameter_names))
            x["parameter_exact_key"] = [old.param_key(t, v) for v in params.to_numpy(float)]
            x["duplicate_group"] = x.parameter_exact_key
            metrics = aligned("response_metrics")
            peak = b.magnitude_db.argmax(1)
            x["grid_peak_hz"] = axis[peak]
            x["peak_tie_review"] = ~np.isclose(
                x.grid_peak_hz, metrics.peak_frequency_hz.astype(float), rtol=1e-8
            )
            require(
                np.allclose(
                    b.magnitude_db.max(1), metrics.peak_gain_db.astype(float), atol=1e-8, rtol=0
                ),
                f"peak gain mismatch {rel}",
            )
            for j in np.flatnonzero(x.peak_tie_review):
                recorded = float(metrics.peak_frequency_hz[j])
                i = abs(axis - recorded).argmin()
                delta = float(b.magnitude_db[j, peak[j]] - b.magnitude_db[j, i])
                require(np.isclose(axis[i], recorded) and delta < 1e-10, "unresolved peak mismatch")
                info["peak_review"].append(
                    dict(
                        uid=x.uid[j],
                        recorded_hz=recorded,
                        grid_hz=x.grid_peak_hz[j],
                        delta_db=delta,
                    )
                )
            extra = [params, x, metrics.drop(columns="sample_id")]
            for name in ("validation", "sampling_manifest"):
                df = aligned(name)
                seen = {k for frame in extra for k in frame} | {"diagnostics_path"}
                extra.append(df[[k for k in df if k not in seen]])
            rows.append(pd.concat(extra, axis=1))
            op = aligned("circuit_op")
            op.insert(0, "uid", x.uid)
            circuit.append(op)
            devices = b.tables["mos_op"].copy()
            devices.insert(0, "uid", devices.sample_id.map(dict(zip(ids, x.uid, strict=True))))
            require(
                not devices.uid.isna().any()
                and not devices.duplicated(["uid", "device_name"]).any()
                and set(devices.device_name) == {d["name"] for d in spec["devices"]}
                and len(devices) == len(ids) * len(spec["devices"]),
                f"MOS alignment {rel}",
            )
            mos.append(devices)
        table = pd.concat(rows, ignore_index=True)
        require(not table.duplicated(["stage", "sample_id"]).any(), t)
        counts = table.stage.value_counts().to_dict()
        require(counts["4A"] == 1000 and counts["4B"] == 4000, counts)
        if "4C" in stages:
            require(counts["4C"] == 5000, counts)
        table["merged_row"] = np.arange(len(table))
        table["global_row"] = table.merged_row + offset
        offset += len(table)
        indices.append(
            table[
                "global_row uid sample_id topology label stage sampling_group batch_id source npz_row merged_row ac_valid numeric_op_pass data_quality step1_quality duplicate_group response_exact_key peak_tie_review".split()
            ]
        )
        for name, frame in [
            ("dataset", table),
            ("op_data", pd.concat(circuit)),
            ("mos_op", pd.concat(mos)),
        ]:
            frame.to_csv(folder / (name + ".csv"), index=False, lineterminator="\n")
        np.savez(
            folder / "ac_response.npz",
            frequency=axis,
            sample_ids=table.uid.to_numpy(str),
            **{k: np.concatenate(v) for k, v in ac.items()},
        )
        dump(
            folder / "design.json",
            dict(
                spec,
                sampling=plans,
                source_template_sha256=template,
                template_sha256=old.sha(folder / "template.scs") if template else None,
            ),
        )
        write_yaml(folder / "values.yaml", spec["fixed"])
        info["topologies"][t] = dict(
            rows=len(table),
            stages=counts,
            order=spec["order"],
            numeric_op_pass=int(table.numeric_op_pass.sum()),
        )
        print(t, info["topologies"][t], flush=True)
    index = pd.concat(indices, ignore_index=True)
    require(index.uid.is_unique, "UID collision")
    index.to_csv(out / "sample_index.csv", index=False, lineterminator="\n")
    info.update(
        points=len(axis),
        rows=len(index),
        duplicate_excess=int(index.duplicate_group.duplicated().sum()),
        files={
            p.relative_to(out).as_posix(): old.sha(p) for p in sorted(out.rglob("*")) if p.is_file()
        },
    )
    dump(out / "manifest.json", info)


def prepare_dataset(source=SOURCE, root=DATA, include_4c=False):
    source, root = source.resolve(), root.resolve()
    require(not root.is_relative_to(source), "source is read-only")
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        out = Path(tmp) / "raw"
        out.mkdir()
        assemble(source, out, ["4A", "4B"] + (["4C"] if include_4c else []))
        if root.exists() and any(root.iterdir()):
            manifest = old.jread(root / "manifest.json")
            require(
                manifest == old.jread(out / "manifest.json")
                and all(old.sha(root / p) == h for p, h in manifest["files"].items()),
                "different data or modified files, use another --dataset-root",
            )
            print("Identical raw dataset verified. No changes.")
        else:
            if root.exists():
                root.rmdir()
            out.rename(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=SOURCE)
    parser.add_argument("--dataset-root", type=Path, default=DATA)
    parser.add_argument("--include-4c", action="store_true")
    args = parser.parse_args()
    prepare_dataset(args.source_root, args.dataset_root, args.include_4c)
