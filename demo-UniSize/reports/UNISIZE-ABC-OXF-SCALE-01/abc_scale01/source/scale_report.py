"""Offline package, learning curves and Chinese report."""

import shutil
import subprocess
import sys
import zipfile

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from oxf import atomic, now
from oxf_core import CLASSES, G
from oxf_report import html, table
from scale_data import BASE, OUT, PLAN, REP, ROOT, C, csv, read, require, sha
from scale_stats import load_arrays, recompute


def pack_run(r, scales, shared):
    src = OUT / r["new"]
    folder = BASE / r["new"]
    folder.mkdir(exist_ok=True)
    for f in ("scaler.json", "config.json", "progress.json"):
        shutil.copyfile(src / f, folder / f)
    for cohort, path in [("AB", ROOT / r["run"]), ("ABC", src)]:
        shutil.copyfile(path / "history.csv", folder / (cohort + ".csv"))
        (folder / cohort).mkdir(exist_ok=True)
        for item in sorted((src / cohort).glob("*/val.npz")):
            rec = read(item.parent / "metrics.json")
            require(sha(item) == rec["val_sha"], "changed prediction")
            a = load_arrays(item)
            t = r["topology"]
            common = {k: a.pop(k) for k in ["uid", "truth", "target", "frequency"]}
            if t not in shared:
                ref = load_arrays(BASE / (t + "_reference.npz"))
                common_ref = ref["response"][
                    pd.Index(ref["uid"]).get_indexer(common["uid"])
                ]
                shared[t] = common
                np.savez_compressed(
                    BASE / (t + ".shared.npz"), **common, reference=common_ref, **scales
                )
            require(
                all(np.array_equal(shared[t][k], v) for k, v in common.items()),
                "common",
            )
            for f in ("continuous_db", "candidate_db"):
                x = ((a[f] - scales["gnn_mean"]) / scales["gnn_scale"]).astype(
                    "float32"
                )
                if np.array_equal(x * scales["gnn_scale"] + scales["gnn_mean"], a[f]):
                    a[f] = x
            np.savez_compressed(folder / cohort / (item.parent.name + ".npz"), **a)


def bundle():
    plan = read(PLAN)["plan"]
    source = BASE / "source"
    codes = [
        *plan["source"],
        *read(REP / "plan.json")["code"],
        "scale_check.py",
        "scale_report.py",
        "oxf_report.py",
        "SCALE_README.md",
        "scale_findings.json",
        "scale_stats.py",
        "oxf_stats.py",
    ]
    for name in codes:
        p = source / name
        p.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / name, p)
    for f in ["scale_stats.py", "oxf_stats.py", "SCALE_README.md"]:
        shutil.copyfile(ROOT / f, BASE / f)
    for f in [
        "plan.json",
        "run_index.csv",
        "groups.csv",
        "tables/lambda.csv",
        "tables/gap.csv",
    ]:
        p = BASE / "ab01" / f
        p.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(REP / f, p)
    scalers = joblib.load(G / "scaler.pkl")
    scales = {
        "gnn_" + k: np.array([getattr(s, k + "_")[0] for s in scalers])
        for k in ["mean", "scale"]
    }
    shared = {}
    fixed = csv(BASE / "fixed.csv")
    for r in plan["index"]:
        path = OUT / r["new"]
        for rec in fixed[
            (fixed.trial == r["trial"]) & (fixed.topology == r["topology"])
        ].itertuples():
            require(
                sha(path / rec.cohort / rec.key / "val.npz") == rec.val_sha,
                "verify first",
            )
        pack_run(r, scales, shared)
    print("Lossless compact arrays ready", flush=True)


def archive():
    files = [
        f
        for f in BASE.rglob("*")
        if f.is_file()
        and f.name not in {"study.lock", "SHA256SUMS.txt", "delivery.json"}
        and "__pycache__" not in f.parts
        and f.suffix not in (".pt", ".tmp", ".pyc")
    ]
    files.sort()
    sums = BASE / "SHA256SUMS.txt"
    sums.write_text(
        "".join(f"{sha(p)}  {p.relative_to(BASE).as_posix()}\n" for p in files),
        encoding="utf8",
    )
    target = BASE.parent / (BASE.name + "_review.zip")
    with zipfile.ZipFile(
        target.with_suffix(".tmp"),
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=5,
    ) as z:
        for p in files + [sums]:
            z.write(p, p.relative_to(BASE).as_posix())
    target.with_suffix(".tmp").replace(target)
    # Two independently readable ZIPs for uploading the same files in smaller pieces.
    pieces = []
    for n, cohorts in enumerate([{"AB"}, {"ABC"}], 1):
        part = target.with_name(BASE.name + f"_part{n}.zip")
        with zipfile.ZipFile(
            part, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5
        ) as piece:
            for f in files + [sums]:
                rel = f.relative_to(BASE)
                is_prediction = (
                    len(rel.parts) == 3
                    and rel.parts[0].startswith("run_abc_scale01_")
                    and f.suffix == ".npz"
                )
                if (is_prediction and f.parent.name in cohorts) or (
                    not is_prediction and n == 1
                ):
                    piece.write(f, rel.as_posix())
        with zipfile.ZipFile(part) as piece:
            require(piece.testzip() is None, "part ZIP")
            pieces.extend(piece.namelist())
        part.with_suffix(".sha256").write_text(sha(part) + "  " + part.name + "\n")
    require(
        sorted(pieces)
        == sorted(f.relative_to(BASE).as_posix() for f in files + [sums]),
        "parts",
    )
    target.with_suffix(".sha256").write_text(sha(target) + "  " + target.name + "\n")
    from utils.io_tools import new_run

    check = new_run(ROOT / "results/smoke_tests" / C["task"] / "offline")
    with zipfile.ZipFile(target) as z:
        require(z.testzip() is None, "ZIP")
        z.extractall(check)
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import runpy,sys;sys.path.insert(0,'.');runpy.run_path('scale_stats.py',run_name='__main__')",
        ],
        cwd=check,
        check=True,
    )
    atomic(
        BASE / "delivery.json",
        dict(
            verified=now(),
            check=str(check),
            size=target.stat().st_size,
            sha=sha(target),
            files=len(files),
        ),
    )
    print(target, sha(target), flush=True)


def figures():
    dest = BASE / "figures"
    dest.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "Microsoft YaHei",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#bccbd1",
            "text.color": "#163348",
            "axes.labelcolor": "#163348",
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlesize": 12,
            "font.size": 10,
        }
    )
    colors = ["#c16230", "#007875"]
    runs = csv(BASE / "run_index.csv")
    fixed = csv(BASE / "fixed.csv")
    for trial in C["trials"]:
        for metric, label in [
            ("candidate_mean", "投影候选全频 RMSE 均值（dB）"),
            ("z_mse", "原始参数 Z-MSE"),
            ("total", "在线训练总损失"),
        ]:
            online = metric == "total"
            for mode, end in [
                ("epochs", 300),
                ("early", 80),
                ("steps", 37500),
                ("late", 300),
            ][: 1 if online else 4]:
                fig, axes = plt.subplots(2, 2, figsize=(12, 7.6))
                fig.subplots_adjust(
                    left=0.085,
                    right=0.974,
                    bottom=0.105,
                    top=0.81,
                    hspace=0.42,
                    wspace=0.21,
                )
                step = mode == "steps"
                for ax, t in zip(axes.flat, CLASSES):
                    name = runs[(runs.trial == trial) & (runs.topology == t)].new.item()
                    data = fixed[(fixed.trial == trial) & (fixed.topology == t)]
                    ax.set_title(t, pad=8)
                    ax.grid(axis="y", alpha=0.18)
                    for old, color in zip([True, False], colors):
                        cohort = "AB" if old else "ABC"
                        h = csv(BASE / name / (cohort + ".csv"))
                        x = h.epoch * ((125 if old else 238) if step else 1)
                        y = h[metric if old or online else "val_ab_" + metric]
                        take = (x <= end) & (x >= (200 if mode == "late" else 0))
                        ax.plot(x[take], y[take], color=color, lw=1.2)
                        if online:
                            continue
                        k = y.argmin()
                        if take.iloc[k]:
                            ax.scatter(
                                x.iloc[k],
                                y.iloc[k],
                                s=54,
                                color=color,
                                marker="*",
                                zorder=5,
                            )
                        if mode == "late":
                            ax.axhline(y.iloc[k], color=color, lw=0.9, ls=":")
                            ax.text(
                                0.99,
                                0.94 if old else 0.84,
                                f"{cohort}  +{100 * (y.iloc[-1] / y.iloc[k] - 1):.1f}%",
                                transform=ax.transAxes,
                                ha="right",
                                va="top",
                                fontsize=9,
                                color=color,
                                bbox=dict(
                                    facecolor="white", edgecolor="none", alpha=0.8
                                ),
                            )
                        if old:
                            dots = data[data.cohort == "AB"]
                            xx = dots.steps if step else dots.epoch
                            use = (xx <= end) & (xx >= (200 if mode == "late" else 0))
                            ax.scatter(
                                xx[use],
                                dots["train_ab_" + metric][use],
                                color=color,
                                s=32,
                                marker="x",
                                clip_on=False,
                                zorder=5,
                            )
                        elif mode != "late":
                            ax.plot(
                                x[take],
                                h["train_ab_" + metric][take],
                                ls="--",
                                color=color,
                                lw=1.1,
                                alpha=0.85,
                            )
                            if step:
                                row = data[data.key == "step37500"].iloc[0]
                                for split in ["val", "train"]:
                                    ax.scatter(
                                        end,
                                        row[split + "_ab_" + metric],
                                        s=20,
                                        color=color,
                                        clip_on=False,
                                    )
                    ax.set_yscale("log" if mode != "late" else "linear")
                    if mode != "late":
                        import matplotlib.ticker as mt

                        lo, hi = ax.get_ylim()
                        ax.yaxis.set_major_locator(
                            mt.FixedLocator(np.geomspace(lo, hi, 6))
                        )
                        ax.yaxis.set_major_formatter(
                            mt.FuncFormatter(lambda x, _: f"{x:.3g}")
                        )
                        ax.yaxis.set_minor_formatter(mt.NullFormatter())
                    ax.set_xlim(200 if mode == "late" else 0, end)
                kind = {
                    "epochs": "全部 300 轮",
                    "early": "前 80 轮",
                    "steps": "公共更新区间",
                    "late": "末 100 轮与历史最低值",
                }[mode]
                fig.text(
                    0.085,
                    0.934,
                    f"{trial}    /    {label}    ·    {kind}",
                    fontsize=17,
                    weight="bold",
                )
                labels = ["AB 在线", "ABC 在线"] if online else ["AB 验证", "ABC 验证"]
                legend = [
                    Line2D([], [], color=c, label=l) for c, l in zip(colors, labels)
                ]
                if not online:
                    legend += [
                        Line2D(
                            [],
                            [],
                            color=colors[0],
                            ls="",
                            marker="x",
                            label="AB 训练实测点",
                        )
                    ]
                    if mode != "late":
                        legend += [
                            Line2D(
                                [],
                                [],
                                color=colors[1],
                                ls="--",
                                label="ABC 模型 · 共同训练集",
                            ),
                            Line2D(
                                [],
                                [],
                                color="#31495b",
                                ls="",
                                marker="*",
                                label="验证最低轮",
                            ),
                        ]
                    else:
                        legend += [
                            Line2D(
                                [], [], color="#31495b", ls=":", label="各自验证最低值"
                            )
                        ]
                fig.legend(
                    handles=legend,
                    loc="upper left",
                    bbox_to_anchor=(0.078, 0.915),
                    frameon=False,
                    ncol=5,
                )
                fig.text(
                    0.52,
                    0.03,
                    ("累计更新次数" if step else "轮次")
                    + (
                        "   ·   对数纵轴"
                        if mode != "late"
                        else "   ·   末轮相对各自最低值的反弹比例"
                    ),
                    ha="center",
                )
                file = dest / f"{trial}_{metric}_{mode}"
                fig.savefig(file.with_suffix(".png"), dpi=150)
                fig.savefig(file.with_suffix(".pdf"))
                plt.close(fig)


def report():
    tab = BASE / "tables"

    def get(name):
        return csv(tab / (name + ".csv"))

    reb = get("rebound")
    eq = get("rebound_equal")
    pair = get("paired")
    gap = get("gap")

    fixed = csv(BASE / "fixed.csv")
    group = csv(BASE / "groups.csv")
    runs = csv(BASE / "run_index.csv")
    require(len(runs) == 8 and runs.steps.sum() == 571200, "incomplete")
    lead = read(ROOT / "scale_findings.json")
    lines = ["# 加入 Stage 4C 后，UniSize 的过拟合改善了吗？", lead["summary"]]
    add = lines.append
    for trial in C["trials"]:
        add(f"**{trial}**　" + lead[trial])
    add("## 共同验证集上的结论")
    add(
        "每个拓扑用相同的 500 条历史验证样本选轮和评价。参数选轮最小化未投影的原始 Z-MSE，频响选轮最小化投影候选的逐样本全频 RMSE 均值（dB）。各自取最早最低轮。下表按拓扑等权，反弹列为各拓扑反弹百分比的算术平均。"
    )
    add(
        table(
            eq,
            "trial metric cohort best last tail20 last_pct tail_pct step37500",
            "方案 指标 训练集 最佳 末轮 末20轮 末轮反弹% 末20轮反弹% 同步数",
        )
    )
    add("### 逐 UID 配对")
    p = pair[
        ((pair.rule == "param") & (pair.metric == "z_mse"))
        | ((pair.rule == "freq") & (pair.metric == "candidate"))
    ]
    add(
        "差值取 ABC 减 AB。以同一拓扑同一 UID 配对，负值代表误差下降。每个拓扑有放回抽样 2,000 次，同一视图复用相同抽样索引。四拓扑等权区间先逐次平均再取百分位数。胜率以新误差严格更低为准。区间只反映样本波动，未包括重复训练和选轮不确定性。"
    )
    add(
        table(
            p[p.view == "ab"].sort_values(["trial", "metric", "topology"]),
            "trial metric topology ab abc delta low high win_pct",
            "方案 指标 拓扑 AB ABC 差值 95%下限 95%上限 胜率%",
        )
    )
    add("### 三种验证视图")
    add(
        "AB 与 ABC 都固定使用共同 500 条选出的权重，然后分别评价原有 500 条、新增 450 条、全部 950 条。c 表示新增 4C，abc 表示完整验证集。不同视图之间不做配对。"
    )
    add(
        table(
            p[p.topology == "Equal"],
            "trial metric view n ab abc delta low high",
            "方案 指标 视图 样本数 AB ABC 差值 95%下限 95%上限",
        )
    )
    add("### 同样的更新次数")
    add(
        "AB 每轮 125 步，300 轮共 37,500 步。ABC 每轮 237 个整批和一个 16 条尾批，共 71,400 步。在第 158 轮第 134 批后另存 37,500 步权重。此时 ABC 学习率为 4.68747×10⁻⁵，AB 第 300 轮约 1.003×10⁻⁶。等步数对照仍有余弦进度差异。"
    )
    add(
        table(
            pair[
                (pair.topology == "Equal")
                & (pair.rule == "step37500")
                & (pair.view == "ab")
                & pair.metric.isin(["z_mse", "candidate", "candidate_core"])
            ],
            "trial metric ab abc delta low high",
            "方案 指标 AB末轮 ABC同步数 差值 95%下限 95%上限",
        )
    )
    add(
        "按相同更新数比较，两个 ABC 模型的共同验证参数和全频误差均低于各自 AB 末轮。数据量、样本组成与学习率进度的作用仍无法单独分离。"
    )
    add("## 训练差距与后期反弹")
    add(
        "同权重差距为共同验证 500 条减共同训练 4,000 条。全部训练与验证在轮末关闭 Dropout 后评估。历史训练只显示有保存权重的实测点。末轮反弹为 100% ×（末轮 / 最低值 − 1），末 20 轮用均值代入。原始曲线不平滑。"
    )
    for trial in C["trials"]:
        for metric, cn, rule in [
            ("z_mse", "参数恢复", "best_param"),
            ("candidate_mean", "全频预测", "best_freq"),
        ]:
            add(f"### {trial} · {cn}")
            d = reb[(reb.trial == trial) & (reb.metric == metric)].copy()
            g = gap[(gap.trial == trial) & (gap.metric == metric) & (gap.view == "ab")]
            for name, keys in [("最佳", [rule, rule + "_ab500"]), ("末轮", ["last"])]:
                x = g[g.key.isin(keys)][["cohort", "topology", "train", "gap"]]
                d = d.merge(
                    x.rename(columns={"train": name + "训练", "gap": name + "差距"}),
                    on=["cohort", "topology"],
                )
            add(
                table(
                    d,
                    "topology cohort epoch steps best 最佳训练 最佳差距 last 末轮训练 末轮差距",
                    "拓扑 训练集 最佳轮 更新数 最佳验证 训练 差距 末轮验证 训练 差距",
                )
            )
            add(
                table(
                    d,
                    "topology cohort tail20 last_abs last_pct tail_abs tail_pct step37500",
                    "拓扑 训练集 末20轮 末轮增量 反弹% 末20轮增量 反弹% 37500步",
                )
            )
            for mode in ["epochs", "early", "steps", "late"]:
                add(f"![{trial} {cn} {mode}](figures/{trial}_{metric}_{mode}.png)")
        add(f"![{trial} 在线损失](figures/{trial}_total_epochs.png)")
    add("## 核心带、弱参数与异常样本")
    add(lead["ind"])
    suc = get("success")
    add(
        table(
            suc[
                (suc.topology == "CTLE-IND")
                & (suc.band == "core")
                & (suc.view == "ab")
                & (suc.rule == "freq")
            ],
            "trial threshold n ab_count abc_count ab_pct abc_pct delta_pp",
            "IND方案 阈值dB 分母 AB数 ABC数 AB% ABC% 变化百分点",
        )
    )
    dev = get("devices")
    weak = dev[
        (dev.group == "Full")
        & (dev.view == "ab")
        & (dev.rule == "param")
        & dev.parameter.isin(["rlf_ohm", "clf_f", "ws_finger_m", "ls_m", "rmul_ohm"])
    ]
    add(
        "按共同验证集参数最佳权重查看弱参数。贡献指该器件占拓扑全部标准化平方误差的比例。完整器件明细见 tables/devices.csv。"
    )
    add(
        table(
            weak,
            "trial topology parameter cohort r2 mae_si median_rel_pct z2_share_pct",
            "方案 拓扑 参数 训练集 R² SI平均绝对误差 相对误差中位% 贡献%",
        )
    )
    add(
        "RC 的 RLF 和 CLF 仍占 ABC 两个模型参数平方误差的 52% 至 54%。Path 的 LS 在两个模型上的 R² 仍略低于零。整体误差下降未解决这些参数的恢复困难。"
    )
    add(lead["cases"])
    add("![Path](figures/path_cases.png)")
    cases = get("cases")
    s = cases[
        (cases.rule == "freq")
        & cases.sample_id.isin(
            ["MP_4A_000767", "MP_4B_002209", "MP_4B_003872", "MP_4B_000779"]
        )
    ]
    add(
        table(
            s.sort_values(["sample_id", "trial", "cohort"]),
            "sample_id trial cohort reference candidate candidate_core z_mse",
            "样本 方案 训练集 真实点参考 候选全频 核心带 参数Z-MSE",
        )
    )
    add(
        "对单个样本按 Q3 + 1.5 IQR 及中位数 + 3.5 × 1.4826 MAD 标记，参数使用每条样本的 Z-RMSE。敏感性分析同步排除任一侧任一规则命中的 UID。下表还给出逐一剔除同一 UID 时差值的范围。主结果保留所有样本。"
    )
    sens = get("sensitivity")
    add(
        table(
            sens[
                (sens.view == "ab")
                & (
                    ((sens.rule == "freq") & (sens.metric == "candidate"))
                    | ((sens.rule == "param") & (sens.metric == "z_mse"))
                )
            ],
            "trial topology metric excluded full_delta retained_delta loo_min loo_max",
            "方案 拓扑 指标 标记数 完整差值 去极端差值 留一最小 留一最大",
        )
    )
    add("## 代理可靠性和分组")
    group["view"] = np.where(group.stage == "4C", "4C", "AB")
    group["hard"] = group.difficulty == "Difficult"
    group["fail"] = ~group.numeric_op_pass
    summary = group.groupby(["view", "topology"], as_index=False).agg(
        n=("uid", "size"),
        reference=("reference_db", "mean"),
        fence=("fence", "first"),
        difficult=("hard", "sum"),
        fail=("fail", "sum"),
        core=("core_target", "sum"),
    )
    add(
        table(
            summary,
            "view topology n reference fence difficult fail core",
            "验证集 拓扑 条数 真实点参考dB 冻结阈值 困难数 原始OP失败 核心目标数",
        )
    )
    ref = group.groupby("view").reference_db.mean()
    add(
        f"GNN-01 第 47 轮在真实器件点的参考误差均值为 AB {ref['AB']:.6f} dB、4C {ref['4C']:.6f} dB。共同集保留原 1,892 条 Regular 和 108 条 Difficult，4C 使用原拓扑阈值。难度反映代理拟合真值的难度。核心目标区按原始全分辨率的内部峰值在 [10,40) GHz 且提升在 [3,10) dB 定义，区别于 200 点中 10–40 GHz 的频带误差。"
    )
    add(
        "代理未用 4C 训练，且训练损失和选轮共用该代理。预测误差用 GNN(候选器件) 对目标，真实参数点参考用 GNN(真实器件) 对目标。候选真实 RMSE、同一候选的代理 RMSE 和候选 OP 均为 PENDING_SPECTRE。没有验证真实电路改善。单种子、样本组成变化和每轮更新数增加限制了因果解释。"
    )
    add("## 独立的 950 条选轮结果")
    add("以下 ABC 权重按全部验证集选轮，仅作部署候选分析。")
    add(
        table(
            fixed[fixed.key.str.endswith("950")],
            "trial topology key epoch val_abc_z_mse val_abc_candidate_mean val_abc_core",
            "方案 拓扑 规则 轮次 Z-MSE 全频dB 核心dB",
        )
    )
    add("## 数据和运行记录")
    add(
        "采用历史 B0 模型、Adam、无权重衰减、余弦学习率、相同种子和各拓扑原 λ。ABC 从头训练，使用 AB 训练集逐频输入变换、混合 Log 和原始 Z 统计、联合采样盒和网格。各拓扑 7,600 训练、950 验证、950 开发测试。训练和验证核验完整频轴与共同 UID 的全部原始幅度和 SI。开发测试仅核验划分身份，未做模型评价，未使用盲测。"
    )
    add(
        table(
            runs,
            "trial topology seed epoch steps seconds best_param_ab500 best_freq_ab500",
            "方案 拓扑 种子 轮数 更新数 墙钟秒 参数最佳轮 频响最佳轮",
        )
    )
    wall = runs.seconds.sum()
    add(
        f"全部 8 项 571,200 步已完成，重载 24 份历史权重与 48 份新权重。训练各项计时合计 {wall / 3600:.3f} 小时。Windows 事件记录显示北京时间 2026-12-21 00:09:02 至 09:22:22 低功耗暂停，发生在首项第 197 轮，扣除约 33,200.4 秒后为 {(wall - 33200.406) / 60:.2f} 分钟。此估计含验证与保存，未计预检及复核。"
    )
    add(
        "固定权重六视图见 fixed.csv，逐组指标及分位数、越界和投影信息见 tables/Full.csv、Regular.csv、Difficult.csv 与 summary.csv。双阈值使用全频和核心带同时达标，详见 success.csv。异常样本的器件与频响见 case_parameters.csv 和 case_curves.csv.gz。运行命令和离线复算说明见 SCALE_README.md。"
    )
    html(BASE, "\n\n".join(lines))
    page = BASE / "report.html"
    page.write_text(
        page.read_text(encoding="utf8").replace(
            "历史 AB 消融实验", "UniSize | Stage 4C 泛化对照"
        ),
        encoding="utf8",
    )


def export():
    check = read(BASE / "recheck.json")
    require(
        check["fixed"] == sha(BASE / "fixed.csv") and check["plan"] == sha(PLAN),
        "recheck first",
    )
    bundle()
    recompute(BASE, BASE / "tables")
    figures()
    case_figures()
    report()
    archive()


def case_figures():
    # Actual 200-point curves. Compare the same target under four frozen models.
    curves = csv(BASE / "tables/case_curves.csv.gz")
    data = curves[curves.rule == "freq"]
    names = ["MP_4A_000767", "MP_4B_002209", "MP_4B_003872", "MP_4B_000779"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    fig.subplots_adjust(
        left=0.075, bottom=0.09, right=0.98, top=0.815, hspace=0.36, wspace=0.17
    )
    for ax, name in zip(axes.flat, names):
        part = data[data.sample_id == name]
        require(len(part) == 800, "missing Path case")
        ax.set_title(name)
        x = part.hz.iloc[:200].to_numpy() / 1e9
        ax.axvspan(10, 40, color="#8abbad", alpha=0.15)
        ax.semilogx(x, part.target.iloc[:200], color="#192e40", lw=2.3, label="目标")
        ax.plot(
            x,
            part.reference.iloc[:200],
            color="#8c6a97",
            lw=1.6,
            ls=":",
            label="GNN 真实参数点",
        )
        for tr, ls in zip(C["trials"], ["-", "--"]):
            for cohort, color in zip(["AB", "ABC"], ["#c16230", "#007875"]):
                z = part[(part.trial == tr) & (part.cohort == cohort)]
                ax.plot(
                    x,
                    z.candidate_db,
                    label=tr + " " + cohort,
                    ls=ls,
                    color=color,
                    lw=1.3,
                )
        ax.grid(alpha=0.18)
        ax.set_xlim(x[0], x[-1])
        from matplotlib.ticker import FuncFormatter

        ax.xaxis.set_major_formatter(FuncFormatter(lambda val, pos: f"{val:g}"))
    fig.text(
        0.075,
        0.93,
        "CTLE-Path    /    同一目标的候选响应（dB）",
        fontsize=17,
        weight="bold",
    )
    fig.text(0.5, 0.023, "频率（GHz）    ·    浅色区域为 10–40 GHz 核心带", ha="center")
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.065, 0.914),
        frameon=False,
        ncol=6,
    )
    for ext in ("png", "pdf"):
        fig.savefig(BASE / "figures" / ("path_cases." + ext), dpi=150)
    plt.close(fig)
