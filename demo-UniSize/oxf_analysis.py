"""Final reports and an offline, losslessly compressed review package."""

import io
import zipfile
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from threadpoolctl import threadpool_limits
from oxf_stats import read, ensure, sha, csv, load_arrays, process, CONFIGS, RULES

PALETTE = ["#1b4965", "#d66c25", "#238f87", "#865b91", "#ba4556"]
TS = ["SD-CTLE", "CTLE-IND", "CTLE-RC", "CTLE-Path"]


def save(fig, path):
    fig.savefig(path, dpi=145, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figures(root, rep):
    tab = rep / "tables"
    figs = rep / "figures"
    figs.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#afbac6",
            "axes.labelcolor": "#34465b",
            "text.color": "#1b3449",
            "axes.titleweight": "bold",
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.18,
        }
    )
    plan = read(rep / "plan.json")
    hist = {
        (r["topology"], r["trial"]): pd.read_csv(root / r["run"] / "history.csv")
        for r in plan["index"]
    }
    for t in TS:
        fig, axes = plt.subplots(
            5, 4, figsize=(15, 11), sharex=True, layout="constrained"
        )
        for i, c in enumerate(CONFIGS):
            h = hist[t, c]
            for j, (val, train, name) in enumerate(
                [
                    ("z_mse", "base", "Z MSE / online base"),
                    ("candidate_mean", "continuous_mean", "candidate / continuous dB"),
                ]
            ):
                ax = axes[i // 2, 2 * (i % 2) + j]
                ax.semilogy(h.epoch, h[train], color="#df884a", lw=0.85, alpha=0.85)
                ax.semilogy(h.epoch, h[val], color="#15577b", lw=0.9)
                best = h[val].idxmin()
                ax.plot(best + 1, h[val][best], "o", color="#168276", ms=4)
                ax.set_title(f"{c}   {name}", loc="left", fontsize=9)
        fig.suptitle(
            t
            + "   |   Blue = validation selection metric     Orange = comparison     Dot = best epoch"
        )
        save(fig, figs / (t + "_history.png"))
        fig, axes = plt.subplots(
            5, 2, figsize=(12, 11), sharex=True, layout="constrained"
        )
        for ax, c in zip(axes.flat, CONFIGS):
            h = hist[t, c]
            for k, color in zip(
                ["total", "val_total", "param", "weighted_freq", "weighted_bound"],
                ["#1a5276", "#ba4556", "#91669c", "#d27a33", "#238f87"],
            ):
                if h[k].max() > 0:
                    ax.plot(h.epoch, h[k].where(h[k] > 0), label=k, color=color, lw=1.0)
            ax.set_yscale("log")
            ax.set_title(c, loc="left")
            ax.legend(fontsize=7, ncol=3, frameon=False)
        fig.suptitle(
            t + "   |   Training components and validation total (diagnostic only)"
        )
        save(fig, figs / (t + "_loss.png"))
    eq = pd.read_csv(tab / "equal.csv")
    topo = pd.read_csv(tab / "topology.csv")
    diag = pd.read_csv(tab / "robust.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for ax, key, title in zip(
        axes, ["candidate", "z_rmse"], ["Candidate response", "Raw parameter Z"]
    ):
        p = (
            diag[(diag.metric == key) & (diag.rule == "best_freq")]
            .pivot(index="trial", columns="topology", values="top1_pct")
            .loc[CONFIGS, TS]
        )
        im = ax.imshow(p, cmap="YlOrRd", aspect="auto", vmin=0, vmax=p.to_numpy().max())
        for (i, j), v in np.ndenumerate(p.to_numpy()):
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                color="white" if im.norm(v) > 0.6 else "#132c43",
            )
        ax.grid(False)
        ax.set_xticks(range(4), TS)
        ax.set_yticks(range(10), CONFIGS)
        ax.set_title(title)
    fig.suptitle("Largest single UID share of squared error (%)   |   best_freq")
    save(fig, figs / "influence.png")
    for rule in RULES:
        y = eq[(eq.rule == rule) & (eq.group == "Full")].set_index("trial").loc[CONFIGS]
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
        for ax, k, title in zip(
            axes,
            ["candidate", "candidate_p95", "z_rmse"],
            ["Mean candidate RMSE (dB)", "Mean of topology P95 (dB)", "Raw Z RMSE"],
        ):
            for j, color in enumerate(PALETTE):
                v = y[k].iloc[j * 2 : j * 2 + 2]
                ax.plot([0, 1], v, "o-", label="O" + str(j), color=color, lw=2)
            ax.set_xticks([0, 1], ["F0", "F1"])
            ax.set_xlim(-0.25, 1.25)
            ax.set_title(title)
        axes[2].legend(frameon=False, bbox_to_anchor=(1, 1))
        fig.suptitle(rule + "   |   Validation, equal topology weights")
        save(fig, figs / (rule + ".png"))
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
        for ax, t in zip(axes.flat, TS):
            p = (
                topo[(topo.rule == rule) & (topo.topology == t)]
                .pivot(index="trial", columns="group", values="candidate")
                .loc[CONFIGS]
            )
            for j, k in enumerate(
                ["Full", "Regular", "Difficult", "OP Pass", "OP Fail"]
            ):
                ax.plot(range(10), p[k], "o-", lw=1.2, ms=3, label=k, color=PALETTE[j])
            ax.set_xticks(range(10), CONFIGS, rotation=45)
            ax.set_yscale("log")
            ax.set_title(t, loc="left")
        axes[0, 1].legend(frameon=False, ncol=3, fontsize=8)
        fig.suptitle(rule + "   |   Predicted mean sample RMSE (dB), log axis")
        save(fig, figs / (rule + "_groups.png"))
    cases = pd.read_csv(tab / "case_pairs.csv")
    manifest = []
    for t in TS:
        run = [r for r in plan["index"] if r["topology"] == t]
        suite = {
            key: [load_arrays(root / r["run"] / (key + ".npz")) for r in run]
            for key in RULES
        }
        for j, uid in enumerate(suite["best_freq"][0]["uid"]):
            sub = cases[cases.uid == uid]
            if sub.empty:
                continue
            r = sub.iloc[0]
            slug = f"{t}_{j:03}"
            manifest.append(
                dict(
                    uid=uid,
                    topology=t,
                    case=slug,
                    difficulty=r.difficulty,
                    rank_sensitive=r.rank_sensitive,
                    max_influence=r.max_influence,
                    reference_db=r.reference_db,
                )
            )
            if not r.max_influence:
                continue
            fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
            for i, (key, items) in enumerate(suite.items()):
                hz = items[0]["frequency"] / 1e9
                target = items[0]["target"][j]
                axes[i, 0].semilogx(hz, target, "k", lw=2.2, label="Target")
                for q, a in enumerate(items):
                    style = dict(
                        color=PALETTE[q // 2],
                        ls="--" if q % 2 else "-",
                        lw=1.1,
                        label=CONFIGS[q],
                    )
                    axes[i, 0].semilogx(hz, a["candidate_db"][j], **style)
                    axes[i, 1].semilogx(hz, a["candidate_db"][j] - target, **style)
                for ax, k in zip(
                    axes[i], ["Magnitude (dB)", "Prediction minus target (dB)"]
                ):
                    ax.axvspan(10, 40, color="#aabfcc", alpha=0.15)
                    ax.set_title(key + "   |   " + k, loc="left")
                    ax.set_xlabel("GHz")
                axes[i, 0].legend(frameon=False, ncol=3, fontsize=7)
            fig.suptitle(t + "   |   " + r.sample_id)
            save(fig, figs / (slug + ".png"))
    csv(tab / "case_index.csv", manifest)


def additional(root, rep):
    """Include all flagged curves by exact index in the per-run NPZs."""
    audit = read(rep / "preflight.json")
    rows, cal, boxes, history = [], [], [], []
    for t, v in audit["topologies"].items():
        s = v["scaler"]
        for j, n in enumerate(s["names"]):
            common = dict(
                topology=t,
                parameter=n,
                unit=s["units"][j],
                step=s["step"][j],
                log=s["log"][j],
            )
            rows.append(
                dict(
                    **common,
                    **{
                        k: s[k][j]
                        for k in [
                            "lower",
                            "upper",
                            "mean",
                            "scale",
                            "mixed_mean",
                            "mixed_scale",
                        ]
                    },
                    train_uid_sha=s["uid_sha"],
                    bindings=s["symbol_slots"][n],
                )
            )
            for k, box in s["boxes"].items():
                boxes.append(
                    dict(
                        **common,
                        group=k,
                        lower=box[j][0],
                        upper=box[j][1],
                        empty=k in s["skipped"],
                    )
                )
        l = v["calibration"]
        cal.append(
            dict(
                topology=t,
                P0=l["P0"],
                D0=l["D0"],
                lam=l["lam"],
                **l["grad"],
                **v["reference"],
                largest_fd_error=max(g["relative"] for g in v["gradients"].values()),
            )
        )
    for r in read(rep / "plan.json")["index"]:
        h = pd.read_csv(root / r["run"] / "history.csv")
        history.append(
            dict(
                trial=r["trial"],
                topology=r["topology"],
                epoch_count=len(h),
                updates=len(h) * 125,
                old_point_diff=h.val_old_point_diff.sum(),
                **{
                    k: h[k].mean()
                    for k in [
                        "param",
                        "bound",
                        "weighted_bound",
                        "base",
                        "freq",
                        "weighted_freq",
                        "total",
                        "clamp_element",
                        "clamp_uid",
                        "raw_joint_out",
                        "continuous_joint_out",
                        "zero_outside_fraction",
                    ]
                },
            )
        )
    for name, values in [
        ("bounds", rows),
        ("boxes", boxes),
        ("lambda", cal),
        ("training", history),
    ]:
        csv(rep / "tables" / (name + ".csv"), values)


def pack(root, rep):
    plan = read(rep / "plan.json")
    pre = read(rep / "preflight.json")
    archive = rep.parent / (rep.name + "_review.zip")
    temp = archive.with_suffix(".tmp")
    scales = joblib.load(Path(pre["proxy"]["path"]) / "scaler.pkl")
    sd, mu = (np.array([getattr(s, k)[0] for s in scales]) for k in ["scale_", "mean_"])
    files = []

    def include(path, content=None):
        name = path.relative_to(root).as_posix()
        ensure(path.suffix != ".pt" and name not in files, "package content")
        data = path.read_bytes() if content is None else content
        z.writestr(name, data)
        files.append(name)
        sums.append(hashlib.sha256(data).hexdigest() + "  " + name)

    def arrays(path, a):
        stream = io.BytesIO()
        np.savez(stream, **a)
        include(path, stream.getvalue())

    sums = []
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for path in sorted(rep.rglob("*")):
            if path.is_file() and path.suffix not in (".lock", ".tmp", ".zip", ".pt"):
                include(path)
        for name in list(plan["code"]) + [
            "oxf_analysis.py",
            "oxf_stats.py",
            "oxf_report.py",
            "OXF_README.md",
            "configs/releases.json",
        ]:
            if name not in files:
                include(root / name)
        shared = {}
        for r in plan["index"]:
            folder = root / r["run"]
            t = r["topology"]
            for name in [
                "config.json",
                "metrics.json",
                "history.csv",
                "progress.json",
                "scaler.json",
            ]:
                include(folder / name)
            for k in [*RULES, "last"]:
                a = load_arrays(folder / (k + ".npz"))
                common = {
                    key: a.pop(key) for key in ["frequency", "truth", "target", "uid"]
                }
                if t not in shared:
                    shared[t] = common
                    arrays(
                        rep / (t + ".shared.npz"),
                        dict(**common, gnn_mean=mu, gnn_scale=sd),
                    )
                ensure(
                    all(np.array_equal(common[key], shared[t][key]) for key in common),
                    "shared target",
                )
                for field in ["candidate_db", "continuous_db"]:
                    norm = ((a[field] - mu) / sd).astype("float32")
                    if np.array_equal(norm * sd + mu, a[field]):
                        a[field] = norm
                arrays(folder / (k + ".compact.npz"), a)
        z.writestr("SHA256SUMS.txt", "\n".join(sums) + "\n")
    with zipfile.ZipFile(temp) as z:
        ensure(z.testzip() is None and len(files) == len(set(files)), "bad ZIP")
    temp.replace(archive)
    archive.with_suffix(".sha256").write_text(
        sha(archive) + "  " + archive.name + "\n", encoding="ascii"
    )
    print(archive, archive.stat().st_size, len(files))


def export(rep, root):
    plan = read(rep / "plan.json")
    ensure(
        read(rep / "recheck.json")["plan"] == sha(rep / "plan.json"),
        "run recheck first",
    )
    for r in plan["index"]:
        folder = root / r["run"]
        state = read(folder / "progress.json")
        ensure(state["status"] == "COMPLETE", "incomplete")
        for f, h in state["hashes"].items():
            ensure(sha(folder / f) == h, f)
    with threadpool_limits(limits=1):
        process(root, rep, rep / "tables")
        additional(root, rep)
        figures(root, rep)
        case_review(rep, root)
        from oxf_report import report

        report(root, rep)
        pack(root, rep)


def case_review(rep, root):
    """One row per selected UID and rule, including exact curve addresses."""
    tables = rep / "tables"
    data = pd.read_csv(tables / "case_pairs.csv")
    param = pd.read_csv(tables / "case_parameters.csv.gz")
    names = pd.read_csv(tables / "case_index.csv").set_index("uid")
    plan = read(rep / "plan.json")
    scales = read(rep / "preflight.json")["topologies"]
    cases = []
    hz = np.array(scales["SD-CTLE"]["scaler"]["identity"]["frequency_hz"])
    for t in TS:
        for rule in RULES:
            pred = {
                r["trial"]: load_arrays(root / r["run"] / (rule + ".npz"))
                for r in plan["index"]
                if r["topology"] == t
            }
            f = data[(data.topology == t) & (data.rule == rule)]
            p = param[(param.topology == t) & (param.rule == rule)]
            maxdev = p.loc[p.groupby(["uid", "trial"]).z2.idxmax()].set_index(
                ["uid", "trial"]
            )
            for uid, block in f.groupby("uid"):
                g = block.set_index("trial").loc[CONFIGS]
                best = g.candidate.idxmin()
                worst = g.candidate.idxmax()
                loc = int(names.loc[uid, "case"].split("_")[-1])
                a = pred[worst]
                ensure(a["uid"][loc] == uid, "case UID")
                delta = a["candidate_db"][loc] - a["target"][loc]
                j = abs(delta).argmax()
                d = g.candidate.values[1::2] - g.candidate.values[::2]
                driver = maxdev.loc[(uid, worst)]
                r = g.iloc[0]
                message = (
                    f"十组最低 {best} {g.loc[best, 'candidate']:.4f} dB，最高 {worst} {g.loc[worst, 'candidate']:.4f} dB。"
                    f"该最高误差组合在 {hz[j] / 1e9:.5g} GHz 偏差 {delta[j]:+.3f} dB，投影改变均值 {g.loc[worst, 'projection_db']:+.4f} dB。"
                    f"原始 Z 误差最大列 {driver.parameter}。同输出下 F1 有 {int((d < 0).sum())}/5 对改善。"
                )
                cases.append(
                    dict(
                        rule=rule,
                        topology=t,
                        uid=uid,
                        case=names.loc[uid, "case"],
                        difficulty=r.difficulty,
                        original_OP=r.numeric_op_pass,
                        core_target=r.core_target,
                        reference=r.reference_db,
                        baseline=r.candidate,
                        best=best,
                        best_db=g.loc[best, "candidate"],
                        worst=worst,
                        worst_db=g.loc[worst, "candidate"],
                        peak_abs_GHz=hz[j] / 1e9,
                        peak_delta_db=delta[j],
                        largest_z_column=driver.parameter,
                        worst_box=g.loc[worst, "box"],
                        corrected=driver.corrected,
                        F1_better=(d < 0).sum(),
                        all_above_1=bool(g.candidate.min() > 1),
                        notes=message,
                    )
                )
    csv(tables / "case_review.csv", cases)
