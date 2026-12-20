"""Known-topology recovery metrics. Physical errors retain independent SI units."""

import numpy as np
import pandas as pd
import torch

from data_modules.unisize_dataset import limits
from utils.io_tools import ROOT, dump, require, sha

from .metrics import grouped, normalized, physical, relative, validation
from .plots import recovery


@torch.inference_mode()
def evaluate(model, block, split, run, device, checkpoint, process=False):
    require(
        model.topology == block.topology and split in ("val", "test"),
        "evaluation routing mismatch",
    )
    ds = block.sets[split]
    model.eval()
    pred = (
        torch.cat([model(x.to(device)).cpu() for x in ds.tensors[0].split(256)])
        .numpy()
        .astype(float)
    )
    out = run / ("validation" if split == "val" else "development_test")
    out.mkdir()
    raw = block.scaler.inverse_transform(pred)
    if not np.isfinite(raw).all():
        dump(out / "nonfinite.json", validation(raw, block.schema))
        raise ValueError("nonfinite prediction, see nonfinite.json")
    processed, flags = limits(raw, block.schema, process)
    scale = np.maximum(abs(block.scaler.mean_), block.scaler.scale_)
    re = relative(ds.si, raw, scale)
    scores = {
        "n": len(ds),
        "split": split,
        "topology": block.topology,
        "version": block.identity["version"],
        "smoke": block.identity["smoke"],
        "checkpoint": checkpoint.relative_to(ROOT).as_posix()
        if checkpoint.is_relative_to(ROOT)
        else checkpoint.name,
        "sha256": sha(checkpoint),
        "normalized": normalized(ds.z, pred, block.names),
        "physical": physical(ds.si, raw, re, block.schema),
        "validation": validation(raw, block.schema),
        "postprocess": process,
    }
    if process:
        scores["processed"] = {
            "physical": physical(
                ds.si, processed, relative(ds.si, processed, scale), block.schema
            ),
            "normalized": normalized(
                ds.z, block.scaler.transform(processed), block.names
            ),
            "validation": validation(processed, block.schema),
        }
    dump(out / "metrics.json", scores)
    pd.DataFrame(grouped(ds.rows, ds.z, pred, re, block.names)).to_csv(
        out / "groups.csv", index=False
    )
    cols = [
        "uid",
        "topology",
        "split",
        "stage",
        "sampling_group",
        "numeric_op_pass",
        "core_target",
        "extended_target",
    ]
    frame = pd.concat(
        [
            ds.rows[cols].assign(
                parameter_name=name,
                unit=block.stats["units"][j],
                true_value_si=ds.si[:, j],
                predicted_value_si=raw[:, j],
                processed_value_si=processed[:, j],
                absolute_error=abs(raw[:, j] - ds.si[:, j]),
                relative_error=re[:, j],
                out_of_range_flag=flags["out_of_range"][:, j],
                outside_sampling=flags["outside_sampling"][:, j],
                off_grid=flags["off_grid"][:, j],
            )
            for j, name in enumerate(block.names)
        ],
        ignore_index=True,
    )
    frame.to_csv(out / "predictions.csv", index=False)
    frame.nlargest(25, "relative_error").to_csv(out / "high_error.csv", index=False)
    recovery(out, block, ds.si, raw, re, scores)
    return {k: v for k, v in scores["normalized"].items() if k != "per_parameter"} | {
        "n": len(ds)
    }
