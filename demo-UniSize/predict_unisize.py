"""Single physical target, known topology or frozen MLP top-k routing."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data_modules.unisize_dataset import limits
from evaluation.metrics import validation
from train.checkpoints import load
from train.classifier import classifier
from train.inputs import CLASSES, Release
from utils.data_utils import scale
from utils.io_tools import (
    ABC,
    RESULTS,
    ROOT,
    device_for,
    dump,
    new_run,
    read,
    release,
    require,
    settings,
    sha,
)


def normalize(data, response):
    require(
        response.get("quantity") == "magnitude_db"
        and response.get("frequency_unit") == "Hz"
        and response.get("normalized") is False,
        "expected physical magnitude_db, Hz, normalized=false",
    )
    hz = np.asarray(response["frequency_hz"], dtype=np.float64)
    db = np.asarray(response["magnitude_db"], dtype=np.float64)
    require(
        hz.shape == db.shape == (200,)
        and np.isfinite(db).all()
        and np.allclose(hz, data.hz, atol=0, rtol=1e-10),
        "expected 200 finite dB points on the frozen frequency axis",
    )
    x = torch.tensor(scale(db[None, :], data.scalers), dtype=torch.float32)
    require(torch.isfinite(x).all(), "invalid scaled response")
    return x


@torch.inference_mode()
def predict(
    data,
    response,
    registry,
    device,
    *,
    topology=None,
    top_k=1,
    smoke=False,
    process=False,
):
    require(
        1 <= top_k <= 4 and (topology is None or topology in CLASSES), "invalid routing"
    )
    x = normalize(data, response).to(device)
    classification = None
    if topology is None:
        logits = classifier(data, device)(x)[0]
        require(torch.isfinite(logits).all(), "nonfinite MLP logits")
        probs = logits.softmax(0)
        labels = sorted(data.meta["classes"], key=data.meta["classes"].get)
        order = logits.argsort(descending=True).tolist()
        routes = [(labels[i], float(probs[i])) for i in order[:top_k]]
        classification = {
            "classes": labels,
            "logits": logits.tolist(),
            "probabilities": probs.tolist(),
            "top_1": labels[order[0]],
            "run": data.cfg["mlp_run"],
            "sha256": release(data.cfg)["best"],
        }
    else:
        routes = [(topology, None)]
    candidates = []
    for rank, (t, probability) in enumerate(routes, 1):
        if not registry.get(t) or not (ROOT / registry[t]).is_file():
            raise FileNotFoundError(
                f"{t}: missing explicit best.pt in registry: {registry.get(t)}"
            )
        path = (ROOT / registry[t]).resolve()
        block = data.topology(t, smoke)
        net, state = load(path, block, data.cfg, device)
        z = net(x).cpu().numpy().astype(np.float64)
        require(np.isfinite(z).all(), f"{t}: nonfinite model output")
        raw = block.scaler.inverse_transform(z)
        processed, flags = limits(raw, block.schema, process)
        candidates.append(
            {
                "topology": t,
                "rank": rank,
                "classification_probability": probability,
                "parameter_names": block.names,
                "units": block.stats["units"],
                "normalized_parameters": z[0].tolist(),
                "raw_prediction_si": raw[0].tolist(),
                "processed_prediction_si": processed[0].tolist(),
                "out_of_range_flags": flags["out_of_range"][0].tolist(),
                "parameter_validation": validation(raw, block.schema),
                "processed_validation": validation(processed, block.schema),
                "spectre_parameters_si": {
                    p["netlist"]: v
                    for p, v in zip(
                        block.schema["parameters"], processed[0].tolist(), strict=True
                    )
                },
                "template": f"{data.cfg['dataset_root']}/{t}/template.scs",
                "schema": block.schema,
                "checkpoint_identity": {
                    "path": registry[t],
                    "sha256": sha(path),
                    "epoch": state["epoch"],
                    "parameter_scaler_sha": block.identity["parameter_scaler_sha"],
                },
            }
        )
    return {
        "smoke": smoke,
        "postprocess": process,
        "dataset": data.identity,
        "target": response,
        "classification": classification,
        "candidates": candidates,
    }


def export(result):
    out = new_run(
        RESULTS / ("smoke_tests" if result["smoke"] else "unisize") / "predictions"
    )
    dump(out / "prediction.json", result)
    rows = []
    for candidate in result["candidates"]:
        for j, rule in enumerate(candidate["schema"]["parameters"]):
            rows.append(
                {
                    "smoke": result["smoke"],
                    "topology": candidate["topology"],
                    "rank": candidate["rank"],
                    "classification_probability": candidate[
                        "classification_probability"
                    ],
                    "parameter_name": rule["field"],
                    "netlist": rule["netlist"],
                    "unit": rule["unit"],
                    "raw_prediction_si": candidate["raw_prediction_si"][j],
                    "processed_prediction_si": candidate["processed_prediction_si"][j],
                    "out_of_range_flag": candidate["out_of_range_flags"][j],
                    "checkpoint_sha": candidate["checkpoint_identity"]["sha256"],
                }
            )
    pd.DataFrame(rows).to_csv(out / "parameters.csv", index=False)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=ABC)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--postprocess", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--topology", choices=list(CLASSES))
    group.add_argument("--top-k", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    export(
        predict(
            Release(settings(args.config)),
            read(ROOT / args.input),
            read(ROOT / args.registry),
            device_for(args.device),
            topology=args.topology,
            top_k=args.top_k,
            smoke=args.smoke_test,
            process=args.postprocess,
        )
    )


if __name__ == "__main__":
    main()
