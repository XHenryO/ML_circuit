"""Portable analysis. Reuse REG-01 definitions, adding joint checkpoints and divergence."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import reg_stats as reg
from dropout_select import selections
from reg_stats import arrays, csv, ensure, error_data, load_arrays, read, sha, write

RATES = {
    "R0": 0.003,
    "R1": 0.1,
    "D0": 0.2,
    "D1": 0.25,
    "D2": 0.30,
    "D3": 0.4,
    "D4": 0.5,
}
VAR = list(RATES)
PAIRS = [(v, b) for b in ["R0", "D0"] for v in VAR if v != b] + [
    ("D2", "D1"),
    ("D3", "D2"),
    ("D4", "D3"),
    ("D1", "D3"),  # Exploratory contrast between accuracy and stability picks.
]


def tail(y):
    y = np.asarray(y)
    n = int(y.argmin() + 1)
    slope = float(np.polyfit(np.arange(50), y[-50:], 1)[0])
    drift = y[-10:].mean() - y[-50:-40].mean()
    return dict(
        epoch=n,
        first105=np.flatnonzero(y <= y.min() * 1.05)[0] + 1,
        slope50=slope,
        delta10=drift,
        possible_unconverged=n >= 250 and slope < 0 and drift < 0,
    )


def aggregate(data, keys):
    keep = [
        x for x in data.select_dtypes("number") if x not in [*keys, "seed", "dropout"]
    ]
    df = data.groupby(keys, sort=False)[keep].agg(
        ["mean", "std", "min", "max", "median"]
    )
    df.columns = ["_".join(x) for x in df.columns]
    df = df.reset_index()
    df.insert(1, "dropout", df.variant.map(RATES))
    return df.sort_values("dropout", kind="stable")


def rebuild(root, out):
    saved = (reg.VAR, reg.PAIRS)
    try:
        reg.VAR, reg.PAIRS = VAR, PAIRS
        reg.rebuild(root, out)
    finally:
        reg.VAR, reg.PAIRS = saved
    tables = out / "tables"
    schema = read(root / "dataset_audit.json")["scaler"]
    shared = load_arrays(root / "shared.npz")
    groups = csv(root / "groups.csv")
    availability = csv(root / "availability.csv").fillna("")
    primary = csv(root / "fixed.csv")
    data = csv(root / "run_index.csv")
    ensure(dict(zip(data.variant, data.dropout)) == RATES, "dropout")
    divergence = []
    device = []
    by_uid = []
    trajectories = []
    choices = []
    convergence = []
    classes = [
        "both_better",
        "param_worse_freq_better",
        "param_better_freq_worse",
        "both_worse",
        "tie",
    ]
    for r in data.itertuples():
        tag = dict(variant=r.variant, dropout=r.dropout, seed=r.seed, origin=r.origin)
        h = csv(root / "histories" / (r.name + ".csv"))
        flag, selected = selections(h)
        trajectories.append(
            h[
                [
                    "epoch",
                    "optimizer_steps",
                    "z_mse",
                    "candidate_mean",
                    "candidate_core_mean",
                    "train_eval_original_z_mse",
                    "train_eval_full_frequency_rmse",
                    "frequency_generalization_gap",
                    "parameter_generalization_gap",
                ]
            ].assign(**tag, pareto=flag)
        )
        for label, metric in [("param", "z_mse"), ("freq", "candidate_mean")]:
            convergence.append(dict(**tag, metric=label, **tail(h[metric])))
        for key, n in selected.items():
            w = availability[
                (availability.name == r.name) & (availability.rule == key)
            ].iloc[0]
            ensure(
                n == w.epoch and (r.origin != "NEW" or w.status == "VERIFIED"),
                "tradeoff status",
            )
            row = h.iloc[n - 1]
            choices.append(
                dict(
                    **tag,
                    rule=key,
                    epoch=n,
                    steps=125 * n,
                    pareto=flag[n - 1],
                    z_mse=row.z_mse,
                    frequency=row.candidate_mean,
                    core=row.candidate_core_mean,
                    z_penalty_pct=100 * (row.z_mse / h.z_mse.min() - 1),
                    frequency_penalty_pct=100
                    * (row.candidate_mean / h.candidate_mean.min() - 1),
                    gap_z=row.parameter_generalization_gap,
                    gap_frequency=row.frequency_generalization_gap,
                    status=w.status,
                    weight_path=w.weight_path,
                    weight_sha=w.weight_sha,
                )
            )
        vals = []
        for key in ["best_param", "best_freq"]:
            a = arrays(root, SimpleNamespace(name=r.name, checkpoint=key), shared)
            e, _, z2 = error_data(a, schema)
            vals.append((a, e, z2))
        (pa, p, pz), (fa, f, fz) = vals
        zd = f["z_mse"] - p["z_mse"]
        fd = f["candidate"] - p["candidate"]
        quadrant = np.select(
            [
                (zd < 0) & (fd < 0),
                (zd > 0) & (fd < 0),
                (zd < 0) & (fd > 0),
                (zd > 0) & (fd > 0),
            ],
            classes[:4],
            default="tie",
        )
        by_uid.append(
            pd.DataFrame(
                dict(
                    **tag,
                    uid=shared["uid"],
                    sample_id=groups.sample_id,
                    difficulty=groups.difficulty,
                    z_at_param=p["z_mse"],
                    z_at_freq=f["z_mse"],
                    freq_at_param=p["candidate"],
                    freq_at_freq=f["candidate"],
                    z_delta=zd,
                    freq_delta=fd,
                    category=quadrant,
                    raw_oob_at_param=p["outside_uid"],
                    raw_oob_at_freq=f["outside_uid"],
                )
            )
        )
        change = (fz - pz).mean(0)
        frac = (
            100 * change / change.sum()
            if abs(change.sum()) > 1e-14
            else np.full_like(change, np.nan)
        )
        for i, name in enumerate(schema["names"]):
            d1 = pa["raw"][:, i] - pa["truth"][:, i]
            d2 = fa["raw"][:, i] - fa["truth"][:, i]
            device.append(
                dict(
                    **tag,
                    parameter=name,
                    unit=schema["units"][i],
                    mae_at_param=np.abs(d1).mean(),
                    mae_at_freq=np.abs(d2).mean(),
                    mae_delta=np.abs(d2).mean() - np.abs(d1).mean(),
                    rmse_at_param=np.sqrt((d1**2).mean()),
                    rmse_at_freq=np.sqrt((d2**2).mean()),
                    z2_at_param=pz[:, i].mean(),
                    z2_at_freq=fz[:, i].mean(),
                    z2_delta=change[i],
                    delta_to_overall_z=change[i] / 8,
                    net_contribution_pct=frac[i],
                )
            )
        ep = selected["best_param"]
        ef = selected["best_freq"]
        ensure(
            np.isclose(change.sum() / 8, zd.mean())
            and np.isclose(zd.mean(), h.z_mse.iloc[ef - 1] - h.z_mse.iloc[ep - 1]),
            "device decomposition",
        )
        divergence.append(
            dict(
                **tag,
                param_epoch=ep,
                freq_epoch=ef,
                epoch_delta=ef - ep,
                distance=abs(ef - ep),
                z_at_param=p["z_mse"].mean(),
                z_at_freq=f["z_mse"].mean(),
                freq_at_param=p["candidate"].mean(),
                freq_at_freq=f["candidate"].mean(),
                z_delta=zd.mean(),
                freq_delta=fd.mean(),
                raw_oob_at_param=p["outside_uid"].mean(),
                raw_oob_at_freq=f["outside_uid"].mean(),
                oob_change_pp=100 * (f["outside_uid"].mean() - p["outside_uid"].mean()),
                rlf_pct=frac[-2],
                clf_pct=frac[-1],
                weak_delta=change[-2:].sum() / 8,
                **{k: int((quadrant == k).sum()) for k in classes},
            )
        )
    traj = write(tables / "trajectory.csv", pd.concat(trajectories, ignore_index=True))
    write(tables / "pareto_front.csv", traj[traj.pareto])
    trade = write(tables / "tradeoff_checkpoints.csv", choices)
    write(tables / "tradeoff_by_dropout.csv", aggregate(trade, ["variant", "rule"]))
    conv = write(tables / "convergence.csv", convergence)
    div = write(tables / "parameter_frequency_divergence.csv", divergence)
    write(tables / "divergence_by_dropout.csv", aggregate(div, ["variant"]))
    write(tables / "divergence_by_device.csv", device)
    write(tables / "divergence_by_uid.csv.gz", pd.concat(by_uid, ignore_index=True))
    summ = csv(out / "summary_by_seed.csv")
    summ.insert(1, "dropout", summ.variant.map(RATES))
    summ.insert(
        2,
        "origin",
        data.set_index("variant")
        .origin.groupby(level=0)
        .first()
        .reindex(summ.variant)
        .to_numpy(),
    )
    summ = summ.merge(
        div[
            [
                "variant",
                "seed",
                "distance",
                "z_delta",
                "freq_delta",
                "param_worse_freq_better",
                "weak_delta",
            ]
        ],
        on=["variant", "seed"],
    )
    sc = conv[conv.metric == "freq"][
        ["variant", "seed", "first105", "slope50", "possible_unconverged"]
    ]
    summ = summ.merge(sc, on=["variant", "seed"])
    write(out / "summary_by_seed.csv", summ)
    write(out / "summary_by_dropout.csv", aggregate(summ, ["variant"]))
    summary = csv(out / "summary.csv")
    summary.insert(1, "dropout", summary.variant.map(RATES))
    summary = summary.sort_values("dropout")
    write(out / "summary.csv", summary)
    for file in [
        "success_rates",
        "boundary_metrics",
        "parameter_metrics",
        "Full",
        "Regular",
        "Difficult",
    ]:
        frame = csv(tables / (file + ".csv"))
        keys = ["variant", "checkpoint"] + [
            k for k in ["group", "band", "threshold", "parameter"] if k in frame
        ]
        if file == "success_rates":
            pairkeys = ["seed", "checkpoint", "group", "band", "threshold"]
            ref = frame[frame.variant == "D0"][pairkeys + ["pct"]].rename(
                columns={"pct": "D0_pct"}
            )
            frame = frame.merge(ref, on=pairkeys, validate="many_to_one")
            frame["delta_vs_D0_pp"] = frame.pct - frame.D0_pct
            write(tables / (file + ".csv"), frame)
        tmp = frame.copy()
        if "threshold" in tmp:
            tmp["threshold"] = tmp.threshold.map(str)
        write(tables / (file + "_by_dropout.csv"), aggregate(tmp, keys))
    ensure(len(primary) == 63 and len(trade) == 147 and len(traj) == 6300, "incomplete")
    print("Divergence and Pareto replay complete.", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("recomputed"))
    out = cli.parse_args().out
    root = Path(__file__).resolve().parent
    for line in (root / "SHA256SUMS.txt").read_text(encoding="utf8").splitlines():
        h, path = line.split("  ", 1)
        ensure(sha(root / path) == h, path)
    rebuild(root, out)
    for file in out.rglob("*.csv*"):
        pd.testing.assert_frame_equal(
            csv(file), csv(root / file.relative_to(out)), rtol=1e-10, atol=1e-12
        )
    print("All recomputed analysis tables match.")
