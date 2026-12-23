"""Recompute the paired Step 3 study from the frozen run index, using train/val only."""
from datetime import datetime
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from evaluation.data_scale_analysis import WEAK, csv
from evaluation.metrics import errors, normalized
from evaluation.plots import plt
from step3_reg import (BOOT_SEED, CLASSES, DEST, MATRIX, REGISTRY, REPEATS, ROOT, RUNS,
                       STUDY, preflight, verify_run)
from utils.io_tools import device_for, dump, read, require, sha

PAIRS = {"CTLE-RC": ("rlf_ohm", "clf_f"), "CTLE-Path": ("rmul_ohm", "cmul_f")}
TOPOLOGIES = list(CLASSES)
TRIALS = list(MATRIX)
ARMS = {"3A": ["B0", "D1", "D2", "D3", "D4"], "3B": ["B0", "W1", "W2", "W3"]}
COLORS = ["#475467", "#087f79", "#bd5629"]


def metrics(y, z, names):
    result = normalized(y, z, names)
    return {k: result[k] for k in ("mse", "rmse", "mae", "r2")}


def comparison(y, z, baseline, names):
    score = metrics(y, z, names)
    reference = metrics(y, baseline, names)
    win = np.mean((y-z)**2, 1) < np.mean((y-baseline)**2, 1)
    return dict(n=len(y), **score, uid_win_rate=float(win.mean()),
                **{f"delta_{k}": score[k]-reference[k] for k in score},
                **{f"change_{k}_pct": 100*(score[k]/reference[k]-1) for k in ("mse", "rmse", "mae")})


def details(tables, block, key, raw, raw0):
    ds = block.sets["val"]
    z, z0 = [block.scaler.transform(x) for x in (raw, raw0)]
    y = ds.z
    weak = WEAK.get(block.topology, [])
    for i, name in enumerate(block.names):
        score = errors(ds.si[:, i], raw[:, i])
        ref = errors(ds.si[:, i], raw0[:, i])
        diff = abs(z[:, i] - y[:, i])
        tables["parameters"].append(dict(**key, parameter_name=name, weak=name in weak, n=len(ds),
            unit=block.stats["units"][i], r2=score["r2"], delta_r2=score["r2"]-ref["r2"],
            mae_si=score["mae"], delta_mae_si=score["mae"]-ref["mae"],
            change_mae_pct=100*(score["mae"]/ref["mae"]-1), rmse_si=score["rmse"],
            mae_z=diff.mean(), mse_z=np.mean(diff**2), sse_share=np.sum(diff**2)/np.sum((z-y)**2)))
    if weak:
        a, b = [block.names.index(name) for name in PAIRS[block.topology]]
        actual, product, ref = [v[:, a]*v[:, b] for v in (ds.si, raw, raw0)]
        require(np.all(actual > 0), "invalid RC product denominator")
        r2, ref_r2 = [errors(actual, v)["r2"] for v in (product, ref)]
        re, ref_re = [np.median(abs(v-actual)/actual) for v in (product, ref)]
        tables["products"].append(dict(**key, n=len(ds), product=" * ".join(PAIRS[block.topology]),
            unit="s", r2=r2, delta_r2=r2-ref_r2, median_re=re, delta_median_re=re-ref_re))
        flag = np.isin(block.names, weak)
        for group, mask in [("weak", flag), ("other", ~flag)]:
            sq = (z-y)**2
            sq0 = (z0-y)**2
            tables["contribution"].append(dict(**key, group=group, n=len(y), outputs=int(mask.sum()),
                mse_z=sq[:, mask].mean(), sse_share=sq[:, mask].sum()/sq.sum(),
                contribution_to_mse=sq[:, mask].sum()/sq.size,
                delta_contribution=(sq[:, mask]-sq0[:, mask]).sum()/sq.size))
    groups = {"4A+B": ds.rows.stage.isin(["4A", "4B"]), "4C": ds.rows.stage.eq("4C"),
              "OP pass": ds.rows.numeric_op_pass, "core": ds.rows.core_target}
    require(groups["4A+B"].sum() == 500 and groups["4C"].sum() == 450, "validation strata")
    for group, mask in groups.items():
        tables["groups"].append(dict(**key, group=group, descriptive_only=int(mask.sum()) < 30,
            **comparison(y[mask], z[mask], z0[mask], block.names)))
    return comparison(y, z, z0, block.names), np.mean((z-y)**2, axis=1)


def study_tables(device):
    blocks, _ = preflight(device)
    index = csv(DEST / "run_index.csv").set_index(["trial", "topology"], verify_integrity=True)
    require(len(index) == 32 and index.status.value_counts().to_dict() == {"complete": 28, "reused": 4},
            "study incomplete")
    tables = defaultdict(list)
    histories = {}
    rng = np.random.default_rng(BOOT_SEED)
    boot = np.empty((len(TOPOLOGIES), len(TRIALS), REPEATS))
    for i, (t, block) in enumerate(blocks.items()):
        draws = rng.integers(0, 950, (REPEATS, 950), dtype=np.int32)
        for j, trial in enumerate(TRIALS):
            key = dict(trial=trial, topology=t)
            row = index.loc[trial, t]
            run = ROOT / row.run
            if trial == "B0":
                require(run == (ROOT / read(REGISTRY)[t]).parent, "B0 identity")
            else:
                require(run.parent == RUNS / trial / t and list(run.parent.glob("run_*")) == [run],
                        "unexpected trial directory")
            info, hist, raw = verify_run(run, trial, block, device)
            for name in ("best_sha", "last_sha", "history_sha"):
                require(info[name] == row[name], f"changed {trial} {t} {name}")
            histories[trial, t] = hist
            if trial == "B0":
                raw0 = raw
            score, squared = details(tables, block, key, raw, raw0)
            boot[i, j] = np.sqrt(squared[draws].mean(1))
            best = hist.val_mse.min()
            tail = hist.val_mse.tail(20).mean()
            elapsed = (datetime.fromisoformat(row.end_utc)-datetime.fromisoformat(row.start_utc)).total_seconds()
            tables["topology"].append(dict(**key, **score, best_epoch=info["best_epoch"], best_logged_mse=best,
                last_logged_mse=hist.val_mse.iloc[-1], last20_logged_mse=tail,
                rebound_pct=100*(hist.val_mse.iloc[-1]/best-1), late_rebound_pct=100*(tail/best-1),
                **{k: v for k, v in info.items() if k.endswith(("_gap", "_mse", "_updates"))},
                training_seconds=info["training_seconds"], wall_seconds=elapsed))
    tables = {k: pd.DataFrame(v) for k, v in tables.items()}
    topo = tables["topology"]
    for name in ("rebound_pct", "late_rebound_pct", "best_gap", "last_gap", "best_epoch"):
        refs = topo[topo.trial.eq("B0")].set_index("topology")[name]
        topo["delta_" + name.replace("_pct", "_pp")] = topo[name] - topo.topology.map(refs)
    macro = topo.groupby("trial", sort=False).mean(numeric_only=True).reset_index()
    for field in ("mse", "rmse", "mae"):
        macro["change_" + field + "_pct"] = (macro[field]/macro[field].iloc[0]-1)*100
    for field in ("training_seconds", "wall_seconds", "last_updates", "best_updates", "n"):
        macro[field] = topo.groupby("trial", sort=False)[field].sum().values
    macro.rename(columns={"best_epoch": "mean_best_epoch", "delta_best_epoch": "delta_mean_best_epoch"}, inplace=True)
    macro["dropout"] = [MATRIX[k][0] for k in TRIALS]
    macro["weight_decay"] = [MATRIX[k][1] for k in TRIALS]
    for frame in (topo, macro, tables["groups"]):
        frame.loc[frame.trial.eq("B0"), "uid_win_rate"] = np.nan
    for i, t in enumerate(TOPOLOGIES + ["macro"]):
        values = boot[i] if t != "macro" else boot.mean(axis=0)
        target = topo if t != "macro" else macro
        for j, trial in enumerate(TRIALS):
            mask = target.trial.eq(trial)
            if t != "macro":
                mask &= target.topology.eq(t)
            target.loc[mask, ["ci_low", "ci_high"]] = np.quantile(values[j]-values[0], [.025, .975])
    tables["summary"] = macro
    return tables, histories, index


def select(tables, index):
    macro = tables["summary"].set_index("trial")
    decisions = {}
    candidates = []
    for arm, trials in ARMS.items():
        ordered = macro.loc[trials].sort_values("rmse", kind="stable")
        winner = ordered.index[0]
        candidate = ordered.drop("B0").index[0]
        recommended = winner if ordered.loc[winner, "ci_high"] < 0 else "B0"
        decisions[arm] = dict(ranking=list(ordered.index), best_new=candidate, recommended=recommended,
                              dropout=MATRIX[recommended][0], weight_decay=MATRIX[recommended][1])
        for trial in dict.fromkeys(["B0", candidate]):
            for t in TOPOLOGIES:
                row = index.loc[trial, t]
                candidates.append(dict(arm=arm, trial=trial, topology=t, recommended=trial == recommended,
                                       checkpoint=row.run + "/best.pt", sha256=row.best_sha))
    tables["candidates"] = pd.DataFrame(candidates)
    return decisions


def figures(tables, histories, decisions):
    out = DEST / "figures"
    out.mkdir(exist_ok=True)
    macro = tables["summary"].set_index("trial")
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / (name + ".png"), dpi=155, bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.8))
    for i, (arm, trials) in enumerate(ARMS.items()):
        values = macro.loc[trials]
        field = "dropout" if arm == "3A" else "weight_decay"
        labels = [f"{k}\n{v:g}" for k, v in values[field].items()]
        for ax, metrics, ylabel in zip(axes[i], [("rmse",), ("rebound_pct", "late_rebound_pct"),
                 ("best_gap", "last_gap")], ["Best validation RMSE", "Validation rebound (%)", "Eval MSE gap"], strict=True):
            legend = {"rebound_pct": "Final epoch", "late_rebound_pct": "Last 20 mean",
                      "best_gap": "Best checkpoint", "last_gap": "Last checkpoint"}
            for j, metric in enumerate(metrics):
                ax.plot(labels, values[metric], "o-", color=COLORS[j+1], label=legend.get(metric, metric))
            ax.axhline(values[metrics[0]].iloc[0], color=COLORS[0], ls=":", lw=1)
            ax.set(ylabel=ylabel, xlabel="Residual dropout" if i == 0 else "Adam weight decay")
            ax.grid(axis="y", alpha=.2)
            if len(metrics)>1:
                ax.legend(fontsize=8)
    fig.suptitle("Stage 4ABC · equal mean across four topologies · 950 validation UIDs each")
    save(fig, "strength")
    chosen = ["B0", decisions["3A"]["best_new"], decisions["3B"]["best_new"]]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for j, t in enumerate(TOPOLOGIES):
        for i, cutoff in enumerate((300, 80)):
            ax = axes[i, j]
            for trial, color in zip(chosen, COLORS, strict=True):
                h = histories[trial, t]
                part = h.iloc[:cutoff]
                best = h.loc[h.val_mse.idxmin()]
                ax.plot(part.epoch, part.val_mse, c=color, lw=1.1, label=trial)
                ax.plot(part.epoch, part.train_mse, "--", c=color, lw=.8, alpha=.72)
                if best.epoch <= cutoff:
                    ax.scatter(best.epoch, best.val_mse, s=30, color=color, edgecolor="white", linewidth=.6, zorder=3)
            ax.set(xlabel="Epoch", ylabel="Normalized MSE", title=t, xlim=(1, cutoff))
            ax.grid(alpha=.16)
            ax.legend(fontsize=8)
    fig.suptitle("Stage 4ABC · validation (solid, n=950) vs training (dashed, n=7,600) · dots mark best epochs")
    save(fig, "curves")
    weak = tables["parameters"].query("weak").copy()
    weak["label"] = weak.topology.str.replace("CTLE-", "") + " / " + weak.parameter_name
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
    for ax, field, title in zip(axes, ("delta_r2", "change_mae_pct"), ("Δ R²", "MAE change (%)"), strict=True):
        p = weak.pivot(index="label", columns="trial", values=field)[TRIALS[1:]]
        bound = np.abs(p.values).max()
        ax.imshow(p, cmap="RdBu" if field=="delta_r2" else "RdBu_r", vmin=-bound, vmax=bound, aspect="auto")
        for (i,j), value in np.ndenumerate(p.values):
            ax.text(j, i, f"{value:+.3f}" if field=="delta_r2" else f"{value:+.1f}",
                    color="white" if abs(value)>.58*bound else "black", ha="center", va="center", fontsize=9)
        ax.set(xticks=np.arange(7), xticklabels=p.columns, yticks=np.arange(5), yticklabels=p.index, title=title)
    fig.suptitle("Raw SI predictions vs B0 · 950 validation UIDs per topology · blue = improvement")
    save(fig, "weak_parameters")



def table(header, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in
                     (header, ["---"] * len(header), *rows))


def report(tables, decisions, index):
    macro = tables["summary"].set_index("trial")
    topo = tables["topology"].set_index(["trial", "topology"])
    params = tables["parameters"].query("trial == 'D4' and weak").set_index("parameter_name")
    products = tables["products"].set_index(["trial", "topology"])
    contribution = tables["contribution"].set_index(["trial", "topology", "group"])
    arms = [decisions[k]["best_new"] for k in ARMS]
    selected = ["B0", *arms]
    new = index.drop("B0", level="trial")
    elapsed = (pd.to_datetime(new.end_utc, utc=True).max() -
               pd.to_datetime(new.start_utc, utc=True).min()).total_seconds()
    lines = [
        "# Model B · Step 3A / 3B 正则化实验",
        "## 工程验收",
        f"**PASS**　28 个新增模型均完成 300 轮、每轮 238 步。合计 {int(new.last_updates.sum()):,} 次 Adam 更新。"
        f"首个新运行开始到最后一个运行完成用时 {elapsed/3600:.2f} 小时，"
        f"其中逐轮训练与验证计时累计 {new.training_seconds.sum()/3600:.2f} 小时。每轮记录的时间不含保存检查点。"
        "四个 B0 从指定注册表复用。全部 32 个运行的 best 和 last 均在 CUDA 严格加载，并复算完整训练和验证误差。",
        "原训练入口、发布锁、模型和数据代码保持原样。独立入口复用原 run_epoch、检查点和评价函数，按真实拓扑分组。"
        "原加载器只为发布身份核验读取开发包与冻结划分。研究只使用训练和验证样本，开发测试集未参与前向、统计或选型。"
        "独立盲测未访问。研究结果独立存放，原注册表与默认设置保留。",
        "[完整运行索引](run_index.csv) · [冻结实验方案与实例化设置](plan.json) · "
        "[候选权重与 SHA-256](candidates.csv) · [选型记录](selection.json)",
        "## 研究结论",
    ]
    for arm, decision in decisions.items():
        k = decision["best_new"]
        v = macro.loc[k]
        recommendation = decision["recommended"]
        winners = int(topo.loc[k].delta_rmse.lt(0).sum())
        direction = "低于" if v.delta_rmse < 0 else "高于或等于"
        reason = ("配对区间上限低于零。" if recommendation != "B0" else
                  "最佳新增配置的配对区间覆盖零，保留 B0。" if v.ci_low <= 0 <= v.ci_high else
                  "新增配置的主指标未优于 B0，保留 B0。")
        lines.append(f"**Step {arm}**　按四拓扑等权 RMSE 由低到高排列为 {'、'.join(decision['ranking'])}。"
            f"最好的新增设置 {k} 在 {winners}/4 个拓扑降低 RMSE，等权值 {v.rmse:.6f}，"
            f"{direction} B0（变化 {v.change_rmse_pct:+.3f}%）。末轮反弹变化 {v.delta_rebound_pp:+.2f} 个百分点。"
            f"{reason}本组建议 **{recommendation}**，Dropout={decision['dropout']:g}，"
            f"weight_decay={decision['weight_decay']:g}。")
    lines += [
        "预先约定按平均 RMSE 排序。若排名第一的新增配置相对 B0 的配对区间覆盖零，或仅缓解反弹，则保留 B0。"
        "本轮 Dropout 组的最低误差低于衰减组的最低误差。两者均通过各自与 B0 的对照评价，未对两组赢家作独立显著性检验。",
        "## 统一配置的验证表现",
        "每拓扑 7,600 条训练、950 条验证，保留 Numeric OP Fail。固定 200 点标准化幅度为唯一输入。"
        "按完整验证 MSE 的最早最低轮选权重。每拓扑先对所有 UID 和输出求标准化 RMSE，再等权平均四个 RMSE。"
        "MSE、MAE、各拓扑的参数等权 R² 也分别取四拓扑均值。胜率按同一 UID 的全部输出均方误差严格下降计，持平不算胜。",
        table(["配置", "Dropout", "Adam 衰减", "RMSE", "ΔRMSE [95% 区间]", "相对变化", "MSE", "MAE", "R²", "胜率"],
            [[k, f"{v.dropout:g}", f"{v.weight_decay:g}", f"{v.rmse:.6f}",
              f"{v.delta_rmse:+.6f} [{v.ci_low:+.6f}, {v.ci_high:+.6f}]" if k != "B0" else "—",
              f"{v.change_rmse_pct:+.3f}%", f"{v.mse:.5f}", f"{v.mae:.5f}", f"{v.r2:.5f}",
              f"{v.uid_win_rate:.2%}" if k != "B0" else "—"] for k, v in macro.iterrows()]),
        f"配对 bootstrap 使用种子 {BOOT_SEED}，{REPEATS:,} 次。每个拓扑内有放回重采样 950 个 UID，"
        "保留单个 UID 全部参数，各配置共用对应抽样索引。每轮重算四拓扑平均 RMSE 差，取 2.5% 与 97.5% 分位。"
        "验证集同时用于选轮和筛选多种强度，区间仅作探索，未校正多重筛选。每拓扑只有一个训练种子，"
        "这些结果无法证明跨种子稳定性或独立测试表现。",
        "[等权汇总](summary.csv) · [32 个模型的误差、时间、更新和配对区间](topology.csv)",
        "## 反弹和固定权重差距",
        "反弹为 100 ×（末轮验证 MSE / 最佳验证 MSE − 1），末 20 轮用对应均值替换分子。"
        "Gap 在同一权重的 eval 模式下以完整 Val MSE 减完整 Train MSE，关闭梯度与 Dropout，使用纯 MSE。"
        "表中 Train 和 Gap 均以四拓扑等权。学习曲线中的 Train 则来自逐批更新时的训练日志。",
        table(["配置","末轮反弹","Δ pp","末20轮反弹","Δ pp","最佳 Train","最佳 Gap","末轮 Train","末轮 Gap","判断"],
            [[k, f"{v.rebound_pct:.2f}%", f"{v.delta_rebound_pp:+.2f}", f"{v.late_rebound_pct:.2f}%",
              f"{v.delta_late_rebound_pp:+.2f}", f"{v.best_train_mse:.5f}", f"{v.best_gap:.5f}",
              f"{v.last_train_mse:.5f}", f"{v.last_gap:.5f}", diagnosis(k,v,macro.loc["B0"])]
             for k,v in macro.iterrows()]),
        "判断按观测点估计给出。若最佳验证 RMSE 上升且最佳固定权重的训练误差也升高，标为欠拟合风险。"
        "验证反弹或 Gap 缩小可能来自训练拟合变弱，选型仍以最佳验证 RMSE 为主。",
        f"D4 的末轮验证 MSE 为 {macro.loc['D4','last_val_mse']:.5f}，与 B0 的 {macro.loc['B0','last_val_mse']:.5f} 接近。"
        "反弹增大主要与更低的最佳验证误差有关。末轮 Gap 缩小的同时，训练 MSE 约为 B0 的四倍，后期仍存在过拟合。"
        "D2 同时降低最佳验证误差和两种反弹，适合在同等重视反弹时作为备选。"
        "W2 的平均 RMSE、MAE 均升高，R² 下降。SD-CTLE 在 W2 下最佳 Train 和 Val MSE 同时上升，"
        "Gap 却缩小，存在局部欠拟合风险。CTLE-IND 同配置的训练误差降低、验证误差升高，退化原因可能因拓扑而异。",
        "![正则化强度与最佳验证误差、反弹、固定权重差距](figures/strength.png)",
        "## 四拓扑差异",
        "单元格依次给出标准化 RMSE、最佳轮次与末轮反弹。各拓扑以相同真值、单位及训练集参数尺度比较。",
        table(["配置", *TOPOLOGIES], [[k, *[f"{r.rmse:.5f} / {int(r.best_epoch)} / {r.rebound_pct:.1f}%"
            for r in topo.loc[k].loc[TOPOLOGIES].itertuples()]] for k in TRIALS]),
    ]
    for t in TOPOLOGIES:
        v = topo.xs(t, level="topology")
        delta = "，".join(f"{k} 为 {v.loc[k,'delta_rmse']:+.5f}（反弹 {v.loc[k,'delta_rebound_pp']:+.2f} pp）" for k in arms)
        lines.append(f"**{t}**　与 B0 的 RMSE 差值中，{delta}。本拓扑最低点出现在 {v.rmse.idxmin()}。")
    lines += [
        "各拓扑最低点用于定位差异。最终候选保持同一配置覆盖四个拓扑。",
        "D4 分拓扑的配对区间只有 Path 整体位于零以下。其余三种拓扑虽然点估计均降低，区间仍包含零。"
        "W3 的四个分拓扑区间都包含零。当前建议将 D4 的四个 best.pt 保留为下一轮验证候选。",
        "![各组代表模型的 300 轮及前 80 轮曲线](figures/curves.png)",
        "## 参数误差与时间常数",
        "以下使用逐 UID 的原始 SI 输出，未裁剪、未量化。弱参数误差份额为该组标准化残差平方和占本拓扑总残差平方和的比例。"
        "RC 关注 rlf_ohm、clf_f，Path 关注 ws_finger_m、ls_m、rmul_ohm。训练仍对所有输出等权。",
        table(["配置","拓扑","弱参数 MSE","其余 MSE","弱参数占比","弱参数对总 MSE 变化贡献","其余贡献"],
            [[k,t,f"{a.mse_z:.5f}",f"{b.mse_z:.5f}",f"{a.sse_share:.2%}",f"{a.delta_contribution:+.5f}",
              f"{b.delta_contribution:+.5f}"] for (k,t),g in tables["contribution"].groupby(["trial","topology"],sort=False)
              for a,b in [tuple(g.itertuples())] if k in selected]),
        "![五个弱参数相对 B0 的变化](figures/weak_parameters.png)",
        "D4 对 Path 的收益集中在其余八个参数。三个弱参数对标准化总 MSE 的合计变化贡献为 "
        f"{contribution.loc[('D4','CTLE-Path','weak'),'delta_contribution']:+.5f}，"
        f"其中 ws_finger_m 的 R² 变化 {params.loc['ws_finger_m','delta_r2']:+.4f}，"
        f"ls_m 的 R² 仍为负，rmul_ohm 的 R² 变化 {params.loc['rmul_ohm','delta_r2']:+.4f}。"
        f"RC 的 clf_f 有改善，rlf_ohm 的 R² 降到约 {params.loc['rlf_ohm','r2']:.3f}。这些参数仍有明显恢复误差。",
        table(["配置","拓扑","逐样本乘积（秒）","R²","ΔR²","相对误差中位数"],
            [[r.trial,r.topology,r.product,f"{r.r2:.4f}",f"{r.delta_r2:+.4f}",f"{r.median_re:.2%}"]
             for r in tables["products"].itertuples() if r.trial in selected]),
        "每个乘积来自同一条 UID 的两个预测值，相对误差分母为该 UID 的真实乘积。"
        f"Path 在 D4 下的乘积 R² 达 {products.loc[('D4','CTLE-Path'),'r2']:.4f}，"
        f"但相对误差中位数由 {products.loc[('B0','CTLE-Path'),'median_re']:.2%} 升至 {products.loc[('D4','CTLE-Path'),'median_re']:.2%}。"
        f"RC 的乘积指标虽有改善，相对误差中位数仍达 {products.loc[('D4','CTLE-RC'),'median_re']:.2%}。该诊断只衡量组合参数恢复。"
        "频响符合率与实际电路成功率需要单独验证。",
        "[32 个参数的 R²、SI 误差与变化](parameters.csv) · [分组误差贡献](contribution.csv) · [全部乘积诊断](products.csv)",
        "## 固定验证子组",
        "按冻结阶段和 Numeric OP 标记分组。核心窗取原始幅频内部峰，峰频在 [10,40) GHz，Peaking 在 [3,10) dB。"
        "各行列出两组最优新增配置相对 B0 的 ΔRMSE。n 小于 30 的组只作描述。",
    ]
    groups = tables["groups"].set_index(["trial","topology","group"])
    lines.append(table(["拓扑","组","n","B0 RMSE",*arms], [
        [t,g,int(r.n),f"{r.rmse:.5f}",*[f"{groups.loc[(k,t,g),'delta_rmse']:+.5f}" for k in arms]]
        for (t,g),r in groups.loc["B0"].iterrows()]))
    lines += [
        "D4 在四种拓扑的核心窗均降低 RMSE。Numeric OP Pass 子组中，IND 和 RC 的变化分别为 "
        f"{groups.loc[('D4','CTLE-IND','OP pass'),'delta_rmse']:+.5f} 和 {groups.loc[('D4','CTLE-RC','OP pass'),'delta_rmse']:+.5f}。"
        "在新增 4C 验证样本中，SD 和 IND 的误差也略有上升。若后续优先要求 OP 通过，应对这些子组单独复核。",
        "[全部配置的分组指标](groups.csv)",
        "## 复核与恢复",
        "从 demo-UniSize 执行下列命令。第一条执行训练前核验，第二条按冻结顺序运行或恢复，最后一条重载所有权重并重算表、图和报告。",
        r"~~~powershell" + "\n" + r"$py = '..\demo\.venv\Scripts\python.exe'" +
        "\n& $py -u step3_reg.py --device cuda --check-only\n& $py -u step3_reg.py --device cuda"
        "\n& $py -m evaluation.regularization --device cuda\n~~~",
        "完成的任务会通过索引对应目录、配置、历史、参数顺序、Scaler、数据与源码身份复核。"
        "中断恢复核对同一目录 last.pt 与最佳历史，加载 Adam、余弦进度及 Python、NumPy、CPU 和 CUDA 随机状态。"
        "保存的最佳和末轮权重仍可用原 train.checkpoints.load 严格加载。"
        "本轮仅验证两个独立单因素，未试验 Dropout 与衰减的联合设置。"
    ]
    (DEST/"report.md").write_text("\n\n".join(lines)+"\n", encoding="utf8")


def diagnosis(k, v, base):
    if k == "B0":
        return "基线"
    if v.delta_rmse < 0:
        return "最佳误差与反弹均降" if v.delta_rebound_pp < 0 else "最佳误差下降"
    if v.best_train_mse > base.best_train_mse:
        return "仅反弹降，欠拟合风险" if v.delta_rebound_pp < 0 else "误差升，欠拟合风险"
    return "仅反弹降" if v.delta_rebound_pp < 0 else "整体退化"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda"], required=True)
    args = parser.parse_args()
    tables, histories, index = study_tables(device_for(args.device))
    decisions = select(tables, index)
    for key, table in tables.items():
        table.to_csv(DEST / f"{key}.csv", index=False)
    figures(tables, histories, decisions)
    dump(DEST / "selection.json", dict(study=STUDY, bootstrap_seed=BOOT_SEED, repeats=REPEATS,
          plan_sha256=sha(DEST/"plan.json"), run_index_sha256=sha(DEST/"run_index.csv"), decisions=decisions))
    report(tables, decisions, index)
    print(tables["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
