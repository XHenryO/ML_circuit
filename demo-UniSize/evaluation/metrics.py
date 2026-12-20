import numpy as np

from data_modules.unisize_dataset import limits, outside


def errors(y, p):
    e = p - y
    mse = float(np.mean(e**2))
    denom = float(np.sum((y - y.mean()) ** 2))
    return {
        "mse": mse,
        "rmse": mse**0.5,
        "mae": float(np.mean(abs(e))),
        "r2": float(1 - np.sum(e**2) / denom) if denom > 0 and np.ptp(y) > 0 else None,
    }


def normalized(y, p, names):
    parts = {name: errors(y[:, j], p[:, j]) for j, name in enumerate(names)}
    r2 = [m["r2"] for m in parts.values() if m["r2"] is not None]
    e = y - p
    mse = float(np.mean(e**2))
    return {
        "mse": mse,
        "rmse": mse**0.5,
        "mae": float(np.mean(abs(e))),
        "r2": float(np.mean(r2)) if r2 else None,
        "r2_defined": len(r2),
        "per_parameter": parts,
    }


def relative(y, p, scale):
    threshold = 64 * np.finfo(np.float64).eps * scale
    return np.divide(
        abs(y - p), abs(y), out=np.full_like(y, np.nan), where=abs(y) > threshold
    )


def physical(y, p, re, schema):
    result = {}
    for i, rule in enumerate(schema["parameters"]):
        vals = re[:, i]
        vals = vals[np.isfinite(vals)]
        metrics = errors(y[:, i], p[:, i])
        metrics.update(
            unit=rule["unit"],
            undefined_re=len(y) - len(vals),
            mean_re=float(vals.mean()) if len(vals) else None,
        )
        for q in (50, 75, 90, 95):
            metrics["median_re" if q == 50 else f"p{q}_re"] = (
                float(np.percentile(vals, q)) if len(vals) else None
            )
        for k in (2, 5, 10, 20):
            metrics[f"re_lt_{k}pct"] = (
                float(np.mean(vals < k / 100)) if len(vals) else None
            )
        metrics["re_gt_20pct"] = float(np.mean(vals > 0.2)) if len(vals) else None
        result[rule["field"]] = metrics
    return result


def validation(p, schema):
    _, flags = limits(p, schema)
    joint = np.zeros(len(p), dtype=bool)
    for box in schema["sampling_boxes"].values():
        joint |= ~outside(p, box).any(1)
    joint &= ~(flags["nonfinite"] | flags["off_grid"] | flags["negative"]).any(1)
    grid = [i for i, r in enumerate(schema["parameters"]) if r.get("step")]
    agg = {k: float(v.mean()) for k, v in flags.items()}
    agg["off_grid"] = float(flags["off_grid"][:, grid].mean()) if grid else None
    return {
        "element_rates": agg,
        "all_within_default_and_grid": float(
            (
                ~np.logical_or.reduce(
                    [
                        flags[k]
                        for k in ["nonfinite", "negative", "off_grid", "out_of_range"]
                    ]
                )
            )
            .all(1)
            .mean()
        ),
        "any_joint_sampling_box_and_grid": float(joint.mean()),
        "pdk": "NOT_VERIFIED",
        "design_limits": "NOT_VERIFIED",
        "by_parameter": {
            name: {
                k: float(a[:, j].mean()) if k != "off_grid" or j in grid else None
                for k, a in flags.items()
            }
            for j, name in enumerate(schema["order"])
        },
    }


def grouped(rows, y, p, re, names):
    for key in (
        "topology",
        "stage",
        "sampling_group",
        "numeric_op_pass",
        "core_target",
        "extended_target",
    ):
        for value, idx in rows.groupby(key).indices.items():
            m = normalized(y[idx], p[idx], names)
            m.pop("per_parameter")
            r = re[idx]
            yield dict(
                group=key,
                value=value,
                n=len(idx),
                descriptive_only=len(idx) < 30,
                **m,
                median_re=float(np.nanmedian(r)) if np.isfinite(r).any() else None,
            )
