"""Reconcile fixed Spectre results with frozen targets and post-quantization predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ctle_dataset_loader import jread, sha, truth
from evaluation.metrics import compare_circuit
from inverse.inputs import DEMO, TOPS, ensure

RUN = "run_20261219T145748Z"
SPECTRE = DEMO.parent / "Inverse-main/dataset/setup/inverse/step4a"
TOLERANCES = (0.25, 0.5, 1, 2)


def errors(prefix, x, y, hz):
    square = (x-y)**2
    core = (hz >= 1e10) & (hz <= 4e10)
    full = square.mean()
    mid = square[core].mean()
    return {prefix+"_full": float(np.sqrt(full)), prefix+"_core": float(np.sqrt(mid)),
            prefix+"_lf": float(np.sqrt(square[hz <= 1e8].mean())),
            prefix+"_weighted": float(np.sqrt((full + mid)/2))}


def load_physical(folder, candidates, digest, hz):
    summary = jread(folder / "summary.json")
    data = folder / "data"
    ensure(summary["manifest_sha256"] == digest and summary["requested"] == len(candidates)
           and all(sha(data/file) == h for file, h in summary["data_sha256"].items()), "Spectre identity")
    ensure(np.allclose(np.load(data/"frequency.npy"), hz, rtol=1e-10, atol=0), "AC frequency grid")

    def read(name):
        table = pd.read_csv(data/(name+".csv"), float_precision="round_trip", keep_default_na=False)
        return table.set_index("sample_id", verify_integrity=True)

    manifest, valid, op, params = map(read, ("sampling_manifest", "validation", "circuit_op", "parameters"))
    ensure(set(manifest.index) == {c["candidate_uid"] for c in candidates}, "Candidate coverage")
    accepted = manifest.index[manifest.technical_success.map(truth)].tolist()
    ensure(len(accepted) == summary["technical_success"] and
           all(list(t.index) == accepted for t in (params, valid, op)), "Technical status alignment")
    with np.load(data/"ac_response.npz", allow_pickle=False) as z:
        ensure(list(z["sample_ids"]) == accepted, "AC sample order")
        response = z["H_real"] + 1j*z["H_imag"]
    ensure(response.shape == (len(accepted), len(hz)) and np.isfinite(response).all(), "Invalid AC")
    physical = {}
    for c in candidates:
        cid = c["candidate_uid"]
        row = manifest.loc[cid]
        ensure(row.target_uid == c["target_uid"] and row.method == c["method"]
               and row.topology == c["topology"] == summary["topology"]
               and row.config_sha256 == c["config_sha256"], "Spectre mapping")
        for key, x in c["parameters_si"].items():
            ensure(float(row[key]) == x and (cid not in accepted or params.loc[cid, key] == x),
                   f"Changed SI values {cid} {key}")
        info = dict(technical_success=cid in accepted, launches=int(row.launch_count),
                    technical_reason=row.technical_reason, op_pass=None, power_w=np.nan)
        if cid in accepted:
            passed = truth(valid.loc[cid, "numeric_op_pass"])
            ensure(passed == truth(row.numeric_op_pass) and
                   (passed is not None or valid.loc[cid, "numeric_op_pass"] == "unknown"),
                   "OP disagreement")
            info.update(op_pass=passed, op_status=str(valid.loc[cid, "numeric_op_pass"]),
                        power_w=float(op.loc[cid, "p_vdd_w"]),
                        ac=response[accepted.index(cid)])
        physical[cid] = info
    ensure(sum(x["launches"] for x in physical.values()) == summary["launches"], "Launch count")
    return physical


def parameter_checks(top, frame):
    folder = DEMO/"dataset_4abc"/top
    design = jread(folder/"design.json")
    names = design["order"]
    split = pd.read_csv(folder.parent/"splits.csv", usecols=["topology", "split", "uid"])
    train = split[(split.topology == top) & (split.split == "train")]
    data = pd.read_csv(folder/"dataset.csv", usecols=["uid", *names], float_precision="round_trip")
    values = data.set_index("uid").loc[train.uid, names].to_numpy()
    fields = {s["field"]: s for s in design["parameters"]}
    result = {}
    for r in frame.itertuples():
        x = json.loads(r.quantized_si)
        init = json.loads(r.init_si)
        low, high = json.loads(r.local_min_si), json.loads(r.local_max_si)
        step_pass = all(abs(x[k]/s["step"] - round(x[k]/s["step"])) < 1e-7
                        for k, s in fields.items() if s.get("step"))
        within = all(low[k]*(1-1e-10) <= x[k] <= high[k]*(1+1e-10) for k in names)
        ensure(step_pass and within, "Candidate outside quantized local box")
        relative = {k: x[k]/init[k]-1 for k in names}
        novel = not np.any(np.isclose(values, [x[k] for k in names], rtol=1e-12, atol=0).all(1))
        result[r.candidate_uid] = dict(novel_vs_all_train=novel, legal_grid_and_box=within and step_pass,
                                       delta_relative=json.dumps(relative),
                                       max_relative_change=max(map(abs, relative.values())))
    return result


def evaluate(run, spectre, out):
    source = run/"spectre_candidate_manifest.json"
    digest = sha(source)
    doc = jread(source)
    ensure(digest == jread(run/"run_metadata.json")["manifest_sha256"] and run.name == doc["run_id"]
           and all(sha(run/f) == h for f, h in doc["files"].items()), "Windows result identity")
    rows = pd.read_csv(run/"candidate_results.csv", float_precision="round_trip")
    with np.load(run/"targets.npz", allow_pickle=False) as z:
        hz, indices = z["frequency_hz"], z["indices"]
        target = dict(zip(z["target_uid"], 20*np.log10(abs(z["response"])), strict=True))
        ensure(np.allclose(np.array(list(target.values()))[:,indices], z["target_db"], atol=1e-8),
               "Target response mismatch")
    with np.load(run/"predictions.npz", allow_pickle=False) as z:
        ensure(np.array_equal(z["candidate_uid"], rows.candidate_uid)
               and np.array_equal(z["hz200"], hz[indices]), "Prediction mapping")
        predicted = z["quantized_db"]
    full_target = np.stack([target[uid] for uid in rows.target_uid])
    with np.load(run/"nn_responses.npz", allow_pickle=False) as z:
        reference = dict(zip(z["candidate_uid"], 20*np.log10(abs(z["response"])), strict=True))
    out.mkdir(parents=True, exist_ok=True)
    pending, physical, checks = [], {}, {}
    for top in TOPS:
        candidates = [c for c in doc["candidates"] if c["topology"] == top]
        checks.update(parameter_checks(top, rows[rows.topology == top]))
        folder = spectre/run.name/top
        if not (folder/"summary.json").is_file():
            pending.append(top)
        else:
            physical.update(load_physical(folder, candidates, digest, hz))
    records = []
    for i, r in enumerate(rows.itertuples()):
        c = doc["candidates"][i]
        ensure(c["candidate_uid"] == r.candidate_uid and c["prediction_row"] == i
               and c["target_uid"] == r.target_uid and c["method"] == r.method
               and c["parameters_si"] == json.loads(r.quantized_si), "Manifest order")
        wanted, pred = full_target[i], predicted[i]
        info = dict(candidate_uid=r.candidate_uid, target_uid=r.target_uid, topology=r.topology,
                    method=r.method, init_uid=r.init_uid, optimization_s=r.optimization_s,
                    query_s=r.query_s, nearest_train_rms=r.nearest_train_rms,
                    **checks[r.candidate_uid], **errors("pred200", pred, wanted[indices], hz[indices]))
        ensure(np.isclose(info["pred200_weighted"]**2, r.loss_db2, atol=1e-8), "Loss replay")
        if r.method == "NN":
            known = reference[r.candidate_uid]
            info.update(errors("database1201", known, wanted, hz))
            info.update(errors("database200", known[indices], wanted[indices], hz[indices]))
            info.update(errors("database_surrogate200", known[indices], pred, hz[indices]))
            ensure(np.isclose(info["database200_weighted"]**2, r.init_true_loss_db2), "NN loss replay")
        if r.candidate_uid in physical:
            actual = physical[r.candidate_uid].copy()
            ac = actual.pop("ac", None)
            info.update(actual)
            if ac is not None and (np.abs(ac) > 0).all():
                measured = 20*np.log10(abs(ac))
                info.update(errors("true1201", measured, wanted, hz))
                info.update(errors("true200", measured[indices], wanted[indices], hz[indices]))
                info.update(errors("surrogate200", measured[indices], pred, hz[indices]))
                diff = compare_circuit(hz, wanted[None], measured[None]).iloc[0]
                for field in ("lf_gain_db", "peak_gain_db", "peaking_db", "peak_frequency_ghz", "post_3db_ghz"):
                    info["abs_"+field+"_error"] = abs(diff[field+"_error"])
                info["post_3db_available"] = bool(diff.both_crossed)
                for ghz in (10, 25, 40, 50):
                    info[f"abs_gain_{ghz}ghz_error_db"] = abs(np.interp(
                        np.log10(ghz*1e9), np.log10(hz), measured-wanted))
            for tol in TOLERANCES:
                info[f"success_{tol}db"] = bool(info["technical_success"] and info["op_pass"]
                    and max(info.get("true1201_full", np.inf), info.get("true1201_core", np.inf)) <= tol)
        records.append(info)
    result = pd.DataFrame(records)
    result.to_csv(out/"candidate_comparison.csv", index=False)
    status = dict(run_id=run.name, manifest_sha256=digest, pending=pending,
                  status="PENDING_SPECTRE" if pending else "COMPLETE")
    if not pending:
        summarize(result, out)
    (out/"status.json").write_text(json.dumps(status, indent=2), encoding="utf8")
    print(status)


def summarize(result, out):
    metrics = [f"{prefix}_{band}" for prefix in ("true1201", "true200", "surrogate200")
               for band in ("full", "core", "lf", "weighted")]
    data = result.reindex(columns=result.columns.union(metrics, sort=False))
    summaries = []
    for scope, block in [("ALL", data), *data.groupby("topology")]:
        for method, group in block.groupby("method"):
            ok = group[group.technical_success]
            record = dict(topology=scope, method=method, n=len(group), launches=group.launches.sum(),
                          technical_rate=group.technical_success.mean(), op_rate_all=group.op_pass.eq(True).mean(),
                          op_rate_technical=ok.op_pass.eq(True).mean(), optimization_s=group.optimization_s.sum(),
                          query_s=group.query_s.sum())
            for tol in TOLERANCES:
                record[f"success_{tol}db"] = group[f"success_{tol}db"].mean()
            for field in metrics + ["power_w"] + [k for k in group if k.startswith("abs_")]:
                record[field+"_median"] = group[field].median()
                record[field+"_n"] = group[field].count()
            valid = group.dropna(subset=["surrogate200_full"])
            if len(valid) >= 3 and valid.nearest_train_rms.nunique() > 1:
                record["distance_surrogate_spearman"] = valid.nearest_train_rms.corr(
                    valid.surrogate200_full, method="spearman")
            summaries.append(record)
    pd.DataFrame(summaries).to_csv(out/"method_statistics.csv", index=False)
    baseline = data[data.method == "NN"].set_index("target_uid")
    optimized = data[data.method == "NN_GNN"].set_index("target_uid")
    pair = baseline.add_prefix("nn_").join(optimized.add_prefix("opt_"), validate="one_to_one")
    counts = {}
    for metric in ("pred200_weighted", "true200_weighted", "true1201_weighted",
                   "true1201_full", "true1201_core"):
        delta = pair["opt_"+metric]-pair["nn_"+metric]
        pair["delta_"+metric] = delta
        counts[metric] = dict(improved=int((delta < -1e-9).sum()), worse=int((delta > 1e-9).sum()),
                              tied=int((delta.abs() <= 1e-9).sum()), unavailable=int(delta.isna().sum()))
    paired = pair.delta_true1201_weighted.notna()
    better = pair.delta_pred200_weighted.lt(-1e-9) & paired
    opposite = better & pair.delta_true1201_weighted.gt(1e-9)
    pair["predicted_better_true_worse"] = opposite.where(paired)
    pair["op_change"] = pair.opt_op_pass.astype(float)-pair.nn_op_pass.astype(float)
    counts.update(comparable=int(paired.sum()), predicted_improvement=int(better.sum()),
                  opposite=int(opposite.sum()), opposite_share_of_comparable=float(opposite.sum()/paired.sum())
                  if paired.any() else None, opposite_share_of_predicted_improvements=float(opposite.sum()/better.sum())
                  if better.any() else None, op_gained=int(pair.op_change.eq(1).sum()),
                  op_lost=int(pair.op_change.eq(-1).sum()))
    if better.any() and not (pair.loc[better, "delta_true1201_weighted"] < -1e-9).any():
        counts["interpretation"] = "代理模型逆向有效性不足，预测改善未转化为真实改善"
    pair.to_csv(out/"nn_gnn_vs_nn.csv")
    (out/"paired_statistics.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=DEMO/"results/inverse/STEP4A"/RUN)
    parser.add_argument("--spectre", type=Path, default=SPECTRE)
    args = parser.parse_args()
    evaluate(args.run, args.spectre, DEMO/"reports/inverse_step4a"/args.run.name)

