"""From demo run python -B -m inverse.step4a. Each run gets a new directory."""

import json
from datetime import datetime, timezone
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import yaml

from ctle_dataset_loader import sha
from inverse.inputs import DEMO, TOPS, Inputs, Topology, ensure
from inverse.optimizer import Search, audit

CONFIG = DEMO / "configs/inverse_step4a.yaml"
METRICS = ["lf_gain_db", "peak_gain_db", "peaking_db", "peak_frequency_hz",
           "post_peak_3db_frequency_hz", "power_w"]


def save(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, ensure_ascii=False, indent=2), encoding="utf8")


def freeze(tops, run):
    inputs = tops[0].inputs
    rng = np.random.default_rng(inputs.config["seed"])
    rows, responses, targets = [], [], []
    for top in tops:
        val = top.val
        passed = val.numeric_op_pass & val.ac_valid
        core = val.peak_frequency_hz.between(1e10, 4e10) & val.peaking_db.between(3, 10)
        band = inputs.hz <= 1e8 if top.name == "CTLE-Path" else np.ones(200, dtype=bool)
        historical = inputs.archived_pred[val.position] - top.val_db
        scores = np.sqrt((historical[:, band] ** 2).mean(1))
        hard = np.argsort(-np.where(passed, scores, -np.inf), kind="stable")[:2]
        eligible = passed & ~val.index.isin(hard)
        selected = {"core": rng.choice(val.index[eligible & core], 6, replace=False),
                    "ordinary": rng.choice(val.index[eligible & ~core], 2, replace=False),
                    "difficult": hard}
        ordered = []
        for group, indices in selected.items():
            for idx in indices:
                r = val.iloc[idx]
                rows.append(dict(target_uid=r.uid, topology=top.name, category=group,
                                 stage=r.stage, sampling_group=r.sampling_group,
                                 numeric_op_pass=bool(r.numeric_op_pass), validation_position=int(r.position),
                                 difficulty_rmse_db=scores[idx], **r[METRICS].to_dict()))
                targets.append(top.val_db[idx])
                ordered.append(int(r.merged_row))
        responses.extend(top.response(ordered))
    frame = pd.DataFrame(rows)
    ensure(len(frame) == frame.target_uid.nunique() == 40 and frame.numeric_op_pass.all(), "Targets")
    frame.to_csv(run / "targets.csv", index=False)
    np.savez_compressed(run / "targets.npz", target_uid=frame.target_uid.to_numpy(str),
                        frequency_hz=tops[0].full_hz, indices=inputs.indices, hz200=inputs.hz,
                        response=np.array(responses), target_db=targets)
    return frame, np.asarray(targets)


def errors(pred, target, inputs):
    err = (pred-target)**2
    return dict(loss_db2=float(err @ inputs.weights), full_rmse_db=float(np.sqrt(err.mean())),
                core_rmse_db=float(np.sqrt(err[inputs.core].mean())),
                lf_rmse_db=float(np.sqrt(err[inputs.hz <= 1e8].mean())))


def record(top, search, j, method, target_uid, target, query_time):
    inputs = top.inputs
    idx = search.idx[j]
    origin = top.train.iloc[idx]
    initial = search.initial[j]
    nn = method == "NN"
    final = initial if nn else search.quantized[j]
    cont = initial if nn else search.continuous[j]
    initial_pred = search.pred_initial[j]
    pred = initial_pred if nn else search.pred[j]
    before = initial_pred if nn else search.pred_cont[j]
    baseline = errors(top.train_db[idx], target, inputs)
    score = errors(pred, target, inputs)
    nearest, nearest_uid = top.distance(final)
    lo, hi = search.bounds[j]
    boundary = np.isclose(final, lo, atol=0, rtol=1e-9) | np.isclose(final, hi, atol=0, rtol=1e-9)
    initial_loss = errors(initial_pred, target, inputs)["loss_db2"]
    best = 0 if nn else int(search.best[j])
    iters = 0 if nn else len(search.log)-1
    status = "database" if nn else ("plateau_20" if iters-best >= 20 else "budget")
    result = dict(target_uid=target_uid, topology=top.name, method=method, start=j+1,
                  init_uid=origin.uid, init_stage=origin.stage, init_group=origin.sampling_group,
                  **{"init_true_"+k: v for k, v in baseline.items()},
                  **{"init_"+k: origin[k] for k in METRICS},
                  initial_pred_loss_db2=initial_loss,
                  continuous_loss_db2=errors(before, target, inputs)["loss_db2"],
                  **score, quantization_rmse_db=float(np.sqrt(((pred-before)**2).mean())),
                  improved=score["loss_db2"] < initial_loss,
                  changed=not np.allclose(initial, final, rtol=1e-12, atol=0),
                  iterations=iters, best_iteration=best, convergence=status,
                  query_s=query_time if method != "Random_GNN" else 0.0,
                  optimization_s=0.0 if nn else search.seconds, boundary_count=int(boundary.sum()),
                  boundary_fields=",".join(np.array(top.names)[boundary]),
                  nearest_train_rms=nearest, nearest_train_uid=nearest_uid,
                  novel_vs_op_train=nearest > 1e-12, legal=True)
    for label, vector in (("init", initial), ("continuous", cont), ("quantized", final),
                          ("local_min", lo), ("local_max", hi)):
        result[label+"_si"] = json.dumps(dict(zip(top.names, vector.tolist())), separators=(",", ":"))
    return result, (initial_pred, before, pred)


def optimize(run, tops, targets, db, metadata):
    inputs = tops[0].inputs
    rng = np.random.default_rng(inputs.config["seed"])
    results, starts, predictions, manifest, references = [], [], [], [], []
    by_name = {top.name: top for top in tops}
    history_file = run / "optimization_history.csv"
    for n, row in enumerate(targets.itertuples()):
        top = by_name[row.topology]
        then = perf_counter()
        random, nearest, _ = top.starts(db[n], rng)
        query_time = perf_counter() - then
        for method, indices in (("Random_GNN", random), ("NN_GNN", nearest)):
            trial = Search(top, indices, db[n]).run(inputs.config["max_iterations"])
            selected = int(trial.loss.argmin())
            for j in range(len(indices)):
                info, arrays = record(top, trial, j, method, row.target_uid, db[n], query_time)
                starts.append(dict(info, selected=j == selected))
                table = pd.DataFrame(trial.log[:, j, 1:], columns=["z_"+k for k in top.names])
                for k, values in zip(top.names, trial.grad[:, j].T, strict=True):
                    table["grad_"+k] = values
                table["loss_db2"] = trial.log[:, j, 0]
                table["target_uid"], table["method"], table["start"] = row.target_uid, method, j+1
                table["iteration"] = np.arange(len(table))
                fields = list(dict.fromkeys(k for t in tops for k in t.names))
                columns = ["target_uid", "method", "start", "iteration", "loss_db2"]
                columns += [p+k for p in ("z_", "grad_") for k in fields]
                table.reindex(columns=columns).to_csv(history_file, index=False, mode="a",
                                                       header=not history_file.exists())
            choices = [(method, selected)]
            if method == "NN_GNN":
                choices.insert(0, ("NN", 0))
            for label, j in choices:
                info, arrays = record(top, trial, j, label, row.target_uid, db[n], query_time)
                cid = "S4A_%03d" % (len(results)+1)
                info["candidate_uid"] = cid
                info["prediction_row"] = len(results)
                results.append(info)
                predictions.append(arrays)
                if label == "NN":
                    references.append((cid, top.name, int(top.train.iloc[nearest[0]].merged_row)))
                manifest.append(dict(
                    candidate_uid=cid, target_uid=row.target_uid, method=label, topology=top.name,
                    parameters_si=json.loads(info["quantized_si"]), init_uid=info["init_uid"],
                    stage=info["init_stage"], sampling_group=info["init_group"],
                    local_min_si=json.loads(info["local_min_si"]), local_max_si=json.loads(info["local_max_si"]),
                    prediction_row=info["prediction_row"], loss_db2=info["loss_db2"],
                    full_rmse_db=info["full_rmse_db"], core_rmse_db=info["core_rmse_db"],
                    design_sha256=top.design_sha, config_sha256=metadata["config_sha256"],
                    config_version=inputs.config["parameter_config_version"]))
        print(n+1, top.name, row.category, [round(x["loss_db2"], 5) for x in results[-3:]], flush=True)
    inputs.unchanged()
    ensure(len(results) == 120 and len(starts) == 240, "Incomplete experiment")
    pd.DataFrame(starts).to_csv(run / "all_starts.csv", index=False)
    pd.DataFrame(results).to_csv(run / "candidate_results.csv", index=False)
    pd.DataFrame([dict(candidate_uid=c["candidate_uid"], target_uid=c["target_uid"],
                       topology=c["topology"], method=c["method"], **c["parameters_si"])
                  for c in manifest]).to_csv(run / "candidate_parameters.csv", index=False)
    actual = []
    for top in tops:
        actual.extend(top.response([i for _, name, i in references if name == top.name]))
    np.savez_compressed(run / "nn_responses.npz", candidate_uid=[r[0] for r in references],
                        response=actual, frequency_hz=tops[0].full_hz)
    initial, continuous, quantized = np.array(predictions).transpose(1, 0, 2)
    np.savez_compressed(run / "predictions.npz", candidate_uid=[r["candidate_uid"] for r in results],
                        hz200=inputs.hz, initial_db=initial, continuous_db=continuous,
                        quantized_db=quantized)
    files = ["targets.csv", "targets.npz", "optimization_config.yaml", "predictions.npz",
             "candidate_results.csv", "candidate_parameters.csv", "nn_responses.npz",
             "optimization_history.csv", "all_starts.csv", "gradient_checks.json"]
    digests = {name: sha(run / name) for name in files}
    ensure(metadata["targets_sha256"] == digests["targets.csv"] and
           metadata["config_sha256"] == digests["optimization_config.yaml"], "Frozen inputs changed")
    path = run / "spectre_candidate_manifest.json"
    save(path, dict(run_id=run.name, files=digests, checkpoint_sha256=metadata["checkpoint_sha256"],
                    candidates=manifest))
    metadata.update(gnn_inverse_optimization="COMPLETE", state_unchanged=True,
                    manifest_sha256=sha(path), candidates=len(results),
                    optimization_seconds=sum(r["optimization_s"] for r in results))
    save(run / "run_metadata.json", metadata)


def main():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf8"))
    torch.manual_seed(cfg["seed"])
    inputs = Inputs(cfg)
    tops = [Topology(inputs, name) for name in TOPS]
    run = DEMO / "results/inverse/STEP4A" / datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
    run.mkdir(parents=True)
    print(run, flush=True)
    (run / "optimization_config.yaml").write_bytes(CONFIG.read_bytes())
    targets, db = freeze(tops, run)
    metadata = dict(inputs.provenance, run_id=run.name, config_sha256=sha(CONFIG),
                    targets_sha256=sha(run / "targets.csv"), gnn_inverse_optimization="RUNNING",
                    spectre_verification="PENDING_SPECTRE", final_physical_evaluation="PENDING",
                    inverse_sources={p.name:sha(p) for p in (DEMO/"inverse").glob("*.py")},
                    train_pool={t.name:len(t.train) for t in tops})
    save(run / "run_metadata.json", metadata)
    checks = [audit(top, targets.target_uid) for top in tops]
    save(run / "gradient_checks.json", checks)
    print("Gradient checks passed", flush=True)
    optimize(run, tops, targets, db, metadata)


if __name__ == "__main__":
    main()

