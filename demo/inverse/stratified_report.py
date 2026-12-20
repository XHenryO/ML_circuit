"""Research notes for the fixed 116-AC snapshot only. Requires the verified tables."""

import argparse
import json
from pathlib import Path

import pandas as pd

from inverse.stratified_analysis import DEFAULT, G, R


def table(df, cols=None, labels=None):
    if cols is not None:
        df = df[cols.split()]
    header = list(df.columns) if labels is None else labels.split()
    assert len(header) == len(df.columns)

    def fmt(v):
        if pd.isna(v):
            return "—"
        return f"{v:.4f}" if isinstance(v, float) else str(v).replace("|", "\\|")

    def line(values):
        return "| " + " | ".join(map(fmt, values)) + " |"

    return "\n".join(
        [line(header), line(["---"] * len(header)), *[line(r) for r in df.itertuples(index=False, name=None)]]
    )


def write(out):
    check = json.loads((out / "verification.json").read_text(encoding="utf8"))
    assert (
        check["verified_rows"] == 116
        and check["common_targets"] == 38
        and all(v["within_rounding"] for v in check["checks"])
    )

    def read(k):
        return pd.read_csv(out / "tables" / (k + ".csv"))

    x = read("candidate_metrics")
    c = read("method_comparison")

    def summary(k):
        a = c[c.scope == k]
        return (
            table(
                a,
                "method n surrogate200_full_pooled surrogate200_full_mean surrogate200_full_median surrogate200_full_p90 surrogate200_full_p95 surrogate200_full_maximum surrogate200_core surrogate200_lf",
                "方法 n 代理池化 均值 中位 P90 P95 最大 核心 低频",
            )
            + "\n\n"
            + table(
                a,
                "method true1201_full_pooled true1201_full_mean true1201_full_median true1201_weighted true1201_core true1201_lf actual_mae true1201_full_p95 true1201_full_maximum",
                "方法 实际池化 均值 中位 加权 核心 低频 MAE P95 最大",
            )
            + "\n\n"
            + table(
                a,
                "method pred200_full_pooled true200_full_pooled true1201_full_pooled surrogate200_full_pooled mean_gap median_gap positive negative",
                "方法 预测 真实200 真实1201 代理 Gap均值 Gap中位 正占比 负占比",
            )
        )

    def ok(keys):
        a = c[c.scope.isin(keys)].copy()
        for col in ["op", "ok_0.1", "ok_0.25", "ok_0.5", "ok_1", "ok_2"]:
            a[col] = [f"{v}/{n} ({v / n:.1%})" for v, n in zip(a[col], a.requested)]
        return table(
            a,
            "scope method op ok_0.1 ok_0.25 ok_0.5 ok_1 ok_2",
            "范围 方法 OP通过 双0.1 双0.25 双0.5 双1 双2",
        )

    def put(file, text):
        file.write_text(text.strip() + "\n", encoding="utf8")

    bounds = read("parameter_boundary_comparison")
    density = read("training_density")
    for cid in ["S4A_117", "S4A_120"]:
        folder = out / "abnormal_cases" / cid

        def local(k, folder=folder):
            return pd.read_csv(folder / (k + ".csv"))

        l = local("low_frequency")
        p = local("parameter_comparison")
        op = local("op_comparison")
        u = x[x.candidate_uid == cid].iloc[0]
        g = x[x.target_uid == u.target_uid]
        spec = bounds[bounds.short == u.short].iloc[0]
        d = density[density.candidate_uid == cid].iloc[0]
        param = p[p.method == G].copy()
        for key in ["initial", "final"]:
            param["random_" + key] = p[p.method == R][key].values
        for key in ["target_si", "nn_si", "random_initial", "random_final", "initial", "final"]:
            param[key] = param[key].map(lambda v: f"{v:.7g}")
        desc = (
            "第 3 近邻起点胜出。其真实低频幅度接近目标，核心仍有 1.519 dB 误差。预测全带 3.070 dB，高于实测，模型在该目标上偏保守。"
            if cid == "S4A_117"
            else "第 2 近邻起点胜出。其预测全带 1.641 dB，实际 9.582 dB。相比初始实测加权 1.367 dB，最终达到 6.818 dB。模型低估了低频衰减风险。"
        )
        op["gm_mS"] = op.gm_s * 1e3
        op["gds_uS"] = op.gds_s * 1e6
        op["id_uA"] = op.id_a * 1e6
        op["power_mW"] = op.p_vdd_w * 1e3
        put(
            folder / "case_report.md",
            f"""
# {cid} · {u.short}

{u.target_uid}

{desc} 三个最终候选按冻结方法原样对照。目标真实 SI 仅用于事后诊断。

{table(g, "candidate_uid method pred200_full true1201_full true1201_core true1201_lf surrogate200_full gap200 op power_mw", "编号 方法 预测全带 真实全带 核心 低频 代理 Gap OP mW")}

## 幅度、极性与复数传输

![六组幅频对照](figures/01_bode.png)

[逐频数据](frequency_response.csv) 保留 1,201 点原始 H。预测和残差只写入正式 200 点位置，其余为空。低频与核心图使用标明的局部窗口。

{table(l, "curve real imag amplitude db phase delta_init_deg real_sign_changes_lf", "曲线 实部 虚部 线性模 增益dB 相位° 对起点圆周差° 低频实部变号数")}

表中复数和相位在 100 kHz 读取。包裹相位取主值，展开相位沿频率递增按 2π 解包，差值取复数商的辐角。实部过零时可能仍有显著虚部，不等价于复传输为零。GNN 只有幅度输出。

![复传输和逐点预测残差](figures/02_complex.png)

## 11 个器件参数

按 SI 单位，字段后缀分别指 m、Ω、F、A。宽度为单指宽度。Random 和 NN_GNN 均列实际获胜起点。

{table(param, "field target_si nn_si random_initial random_final initial final", "器件字段 目标 NN 随机初始 随机最终 近邻初始 近邻最终")}

{table(p, "method field relative local_delta global_delta at_bound inside_train", "方法 字段 相对变化 组内归一化变化 全域归一化变化 触边 位于训练逐维范围")}

[精确 SI、绝对变化及全部边界](parameter_comparison.csv)。局部位移使用原始同组 OP Pass Train 实测范围与配置交集，线性或自然对数变换后归一。训练逐维范围不保证联合覆盖。随机组来自 {spec.random_stage} / {spec.random_group}，最近邻组来自 {spec.opt_stage} / {spec.opt_group}，实际上下界有 {spec.disjoint_dims} 维不相交，涉及 {spec.disjoint_fields}。不同盒子可能限制可达范围，不能从选中结果推断交换盒子的效果。

## 六条轨迹

{table(local("optimization_summary"), "method start initial_pred_loss_db2 step200_loss best_iteration continuous_loss_db2 loss_db2 first_bound boundary_count selected", "方法 起点 初始损失 第200步 最优步 连续最优 量化后 首次触边 最终触边数 已入选")}

损失为 dB²。每条轨迹保留 0–200 步。粗线标记原档案胜者，未根据新结果重新选择。轨迹中仅有预测目标，不含中间步物理结果。量化前后参数、初始参数及所属组在[六起点记录](optimization_summary.csv)，坐标、梯度和触边时刻在[全部状态](trajectory.csv)。

![损失与触边](figures/04_trajectory.png)

![入选轨迹的参数和梯度](figures/05_coordinates.png)

## 工作点与训练支持

{table(op[op.device_name.isin(["M2", "M6"])], "curve device_name op id_uA gm_mS gds_uS vgs_v vds_v vth_v vdsat_v saturation_margin_v region_raw power_mW", "曲线 MOS OP Id/μA gm/mS gds/μS Vgs Vds Vth Vdsat 余量/V 区域码 mW")}

电压单位 V。M2 和 M6 分别代表主、辅侧单管。完整[四管与电路 OP](op_comparison.csv)含两个起点、原目标和三个终点。区域原码保留，未映射的字段留空。两支管有非零电流和跨导，Vgs 低于提取 Vth 提示弱反型可能，不能直接判为截止。静态 gm 也不能代替包含退化网络的支路传递函数。

![器件变化与 OP](figures/03_op.png)

第 1、20 训练邻居的参数 RMS 距离为 {d.d1:.4f}、{d.d20:.4f}。半径 0.15 内有 {int(d.n_015)} 条。参数最近 20 条均为正低频实部。候选真实低频幅度与整个可检索 Train 库的最小 RMSE 为 {d.lf_min:.3f} dB，最近 20 条内为 {d.lf_nearest20_min:.3f} dB。后一组误差使用最终真实 H，只作事后解释。输出符号变化、接近抵消和训练稀疏可以同时存在，仍需受控扫描。
""",
        )
    put(
        out / "cases/comparisons.md",
        "\n\n".join(
            [
                "# 各评价范围的三张核心表",
                "单位 dB，分位数以样本为单位。请求范围的误差仅使用本方法已验证子集。",
            ]
            + [
                "## " + k + "\n\n" + summary(k) + "\n\n" + ok([k])
                for k in [
                    "A1",
                    "A2",
                    "A3",
                    "B",
                    "B_requests",
                    "C",
                    "C_requests",
                    "D0",
                    "D1",
                    "D2",
                    "D3",
                    "D4",
                    "A3_posthoc",
                ]
            ]
        ),
    )
    primary = c[c.scope.isin(["A3", "B", "C"])]
    diff = x[x.category == "difficult"].copy()
    diff["result"] = [
        "缺失" if not v else "通过" if success else "未过"
        for v, success in zip(diff.ac_valid, diff.success_1)
    ]
    flags = read("outlier_detection")
    abnormal = flags.query(
        "scope=='C' and metric in ['true1201_full','surrogate200_full'] and (extreme or high_influence==1)"
    ).copy()
    abnormal["high_influence"] = abnormal.high_influence.astype(bool)
    sen = c[c.scope.isin(["D0", "D1", "D2", "D3", "D4"])]
    pairs = read("paired_bootstrap")
    fall = read("fallback_strategy_analysis")
    put(
        out / "report.md",
        f"""
# Stage 4ABC Step 4A｜分层性能与 CTLE-Path 极端误差复核

**常规目标支持用 NN_GNN 做局部精修。** 32 个预定义常规目标中，全带池化 RMSE 从 NN 的 0.3693 降至 0.2462 dB，双 0.25 dB 物理成功从 9/32 增至 18/32。若验收要求仅为双 1 dB，直接查库已经 32/32，优化组因 OP 损失一个。应保留原检索解，并依据设计精度决定是否承担优化和验证成本。

[一页摘要](executive_summary.md) · [各范围完整三表](cases/comparisons.md) · [逐候选](tables/candidate_metrics.csv) · [核验](verification.json) · [117 专题](abnormal_cases/S4A_117/case_report.md) · [120 专题](abnormal_cases/S4A_120/case_report.md)

## 1　为何需要重新解释总体统计

[第一版](../inverse_step4a_physical_analysis/report.md)的全带池化数值衡量平方损失风险，混合了常规任务、特意选出的历史难例和方法间不同的缺失情况。对 NN_GNN 来说，少数失真足以改变池化排名。用它回答普通查询会有多准，容易低估常规能力。只报中位数又会漏掉真实工程风险。

本轮先看预定义常规组，再看困难组和完整共同集。D1–D3 只解释影响度。三法调用同一冻结 Forward GNN，代理误差差异体现参数分布、起点和原预测筛选共同作用。模型权重从未改变。

![概览](figures/01_strata.png)

## 2　回传证据与评价集合

运行 run_20261219T145748Z，复用 [原始目标表](../../results/inverse/STEP4A/run_20261219T145748Z/targets.csv)、冻结量化预测和 [曲线归档](../inverse_step4a_physical_analysis/curves.npz)。本轮重新调用 [物理验收函数](../../inverse/physical_analysis.py)，将其输出只定向到新目录。复核 manifest、候选 SI、网表、执行记录、原始端口 H 和频率映射。新核验的目标、预测、响应、UID、OP、来源与旧归档一致。

120 个槽位中正式发布 90 条，SD 检查点 25 条，S4A_026 由同次 PSF 离线复核 1 条，共 116 条有效 AC。114 条 Numeric OP Pass，S4A_039 和 S4A_118 未过。S4A_027–030 在最新目录仍无记录，均为 SD 困难组。未知没有填成历史结果，亦未归类为技术或物理失败。S4A_026 的 PSF 证据未进入三法共同集。

| 原始范围 | 请求目标 | NN / Random / NN_GNN 可用 | NN∩Random | NN∩NN_GNN | Random∩NN_GNN | 三法共同 |
|---|---:|---|---:|---:|---:|---:|
|A1 Core|24|24 / 24 / 24|24|24|24|24|
|A2 Ordinary|8|8 / 8 / 8|8|8|8|8|
|A3 Regular|32|32 / 32 / 32|32|32|32|32|
|B Difficult|8|7 / 7 / 6|7|6|6|6|
|C Full|40|39 / 39 / 38|39|38|38|38|

每拓扑常规 6+2 个，困难 2 个。B 的共同集缺少 SD，不能据此评价 SD 难例。C_requests 保留 40 个原目标，C 表示 38 个共同目标。全部比较使用 target_uid。误差保留 OP Fail；成功分母按范围明确区分。记录见[集合明细](tables/dataset_scope_summary.csv)、[身份核对](tables/candidate_identity_validation.csv)、[运行元数据](run_metadata.json)。

## 3　评价、稳健统计与异常标记

- T 为 Validation 实测目标，P 为量化参数冻结预测，H 为新 Spectre。20 log₁₀|H| 以 dB 计。预测为 P 对 T₂₀₀，真实主指标为 H 对 T 的 1,201 点 RMSE；另算真实 200 点。代理为 P 对 H₂₀₀。Gap 为逐目标真实 200 减预测匹配误差，正数表示高估设计质量。
- 原生 100 kHz–100 GHz，直接按已保存 indices 取 200 点。互斥频段以 GHz 表示为 [0.0001,0.1]、(0.1,5)、[5,10)、[10,40]、(40,60]、(60,100]，对应原生 601/339/60/121/35/45 点，预测网格 100/56/10/20/6/8 点。加权误差为 √[(全带 MSE + 核心 MSE)/2]。成功要求技术成功、AC 有效、Numeric OP Pass 及全带和 10–40 GHz 同时不超阈值，主阈值 1 dB。
- 池化为 √mean(r²)，均值为 mean(r)，中位数为 P50。标准差用 n−1，分位为 NumPy linear，MAD 取未缩放中位绝对偏差。MAE 对频率残差取绝对值后平均；表中 mean_abs 单独描述逐样本指标绝对值。加权 MAE 两频带各占一半。Gap 的 pooled 为 Gap 均方根。双侧各截取或缩尾 floor(0.1n) 条，n=32/36/38 时每端 3 条，n=24 时 2 条，n<10 时 0 条。仅在副本上计算。小组 P95、P99 易受最大值影响。
- 在每个集合、方法、指标内独立估界。高于 Q3+1.5IQR 或修正 Z=0.67448975(r−中位数)/MAD 大于 3.5 标为统计异常。高于 Q3+3IQR 且得到原始 MAD 或 log10 空间异常支持标为极端。仅对正数取 log，零值留标记。MAD 为零时停用该 Z 规则。未假设正态分布。
- 贡献为 r²/Σr²。留一影响为 1−R去除/R全部，三法同步去掉同一目标。贡献≥10% 或绝对影响≥10% 标为高影响，贡献≥50% 为主导。这两个比例是本项目诊断约定。n≤10 不自动贴影响标签，另列相对 1/n 倍数。Top 10% 向上取整。工程失败只在有物理证据且未过双 1 dB 或 OP 时定义。
- 收益为对照误差减比较方法误差，正值改善，并列容差 10⁻⁹ dB，分母≤10⁻⁶ dB 不算相对收益。按拓扑 × 原分类对 UID 分层配对重采样 10,000 次，种子 20261220；百分位 95% 区间。符号、McNemar 均为双侧精确检验。小于 4 对或全为单点层不报改善区间。单点层无重采样变异，事后排除区间尤其要谨慎。没有多重性校正，也不代表多随机种子或独立盲测。

[全指标](tables/statistical_metrics.csv) · [判据与分位界限](tables/outlier_thresholds.csv) · [逐项标记](tables/outlier_detection.csv) · [同目标留一及排名](tables/leave_one_out_influence.csv)

## 4　体系 A｜常规设计能力

### 4.1　A3 的 32 个常规目标

下列三表分别为代理误差、真实设计误差和预测偏差。各项误差单位 dB，核心为 10–40 GHz，低频为 100 kHz–100 MHz。占比采用 0 至 1。

{summary("A3")}

同一模型对常规候选的全带代理误差均在 0.26–0.39 dB，合并 96 个候选池化 0.3311 dB。NN_GNN 相对 Random_GNN 低 0.1247 dB，配对池化差区间 [−0.2182,−0.0275]。但逐目标只赢 17/32，代理中位数之差仅约 0.018 dB。总体差异更多体现误差上尾，不能说每个候选都更好。核心代理误差反而是随机组最低。见[代理配对分析](tables/proxy_paired.csv)。

真实全带 NN_GNN 相对 NN 的池化降幅 33.3%，逐目标平均下降 0.1277 dB，区间 [0.0733,0.1863]，中位下降 0.1330。全带 24 胜 8 负，符号检验 p=0.0070。加权 23 胜 9 负，平均下降 0.0910，区间 [0.0324,0.1553]。核心 22 胜 10 负，平均下降 0.0625，区间 [−0.0030,0.1315]。不能据全带优势推断核心收益一样稳定。

### 4.2　核心与普通目标分开看

{ok(["A1", "A2", "A3"])}

双 0.25 dB 时，NN_GNN 相比 NN 新增 12 个成功并丢失 3 个，净增 28.1 个百分点，McNemar p=0.0352。双 0.5 dB 新增 6 个、丢失 3 个，p=0.5078。双 1 dB 没有新增，S4A_039 因节点电压和偏置裕量失去资格。Random_GNN 在双 0.25/0.5/1 dB 分别通过 0/3/7 个，明显落后 NN_GNN。

在常规组 NN_GNN 预测 30 个通过双 0.25 dB，其中只有 18 个物理通过，兑现率 60%。双 0.5 为 26/31，双 1 为 31/32。即使排除所有困难组，仍不能仅凭模型排序确认严格验收。普通组 NN_GNN 全带 0.2415 低于 NN 的 0.3918，核心却从 0.3536 升至 0.4101。详见[按范围转化和混淆计数](tables/physical_success_rates.csv)。

### 4.3　常规组四拓扑

{table(read("regular_topology_comparison"), "scope method n surrogate200_full_pooled true1201_full_pooled true1201_core true1201_weighted ok_1", "组别 方法 n 代理全带 真实全带 核心 加权 双1通过数")}

四个拓扑的常规全带池化均由 NN_GNN 最低。RC 和 Path 在核心频段仍有退化，RC 的 S4A_066、075 尤其值得追查。按常规组真实全带的原始或对数异常规则，S4A_049、091、112 触发标记。同步排除其三个目标后仅用于敏感性检查，三法全带为 0.3642、1.5988、0.2323 dB，排序未变。A3 主表全部保留。

![常规四拓扑和困难目标](figures/03_topology.png)

## 5　体系 B｜困难目标专项

共同可比 6 个。按 [预先冻结的类别](../../results/inverse/STEP4A/run_20261219T145748Z/targets.csv) 列全部 8 个，补充请求分母下界。下列三表仍为共同集。

{summary("B")}

{ok(["B", "B_requests"])}

{table(diff, "short candidate_uid method pred200_full true1201_full true1201_core surrogate200_full boundary_count op result", "目标 编号 方法 预测 真实 核心 代理 触边数 OP 双1")}

- SD 的 S4A_026 可复核到 0.352 dB，随机 S4A_025 的代理仅 0.136 dB，实际匹配高达 4.883 dB。该目标的近邻优化缺失和另一目标的整组缺失阻碍 SD 困难配对。
- IND 的 S4A_057 把第一近邻真实全带 1.334 降至 0.307。S4A_058 从随机起点也能达到 0.903 dB 且物理通过。RC 的 S4A_088 也通过。它们证明有其他可行起点，无法单凭一个终点证明属于独立解域。
- RC 的 S4A_085 代理仅 0.215 dB，预测与真实都远离目标，且 6 维触边。此类错误更符合初始化和可达性受限。RC 两个近邻优化结果分别 0.221 和 0.199 dB。
- Path 的两个 NN_GNN 虽通过 OP，均未达到主精度。困难组 NN_GNN 全带 5 胜 1 负，中位收益 0.1434 dB，平均收益却为 −1.0114 dB。直接检索承担的平方损失更低。NN 的 8 个请求中双 1 成功率范围 50–62.5%，Random_GNN 为 25–37.5%，NN_GNN 为 50–75%。不比较这些区间的中点。

[困难逐候选全量表](tables/difficult_target_comparison.csv) · [固定范围对照](cases/comparisons.md)

## 6　体系 C｜完整共同集与请求风险

{summary("C")}

{ok(["C", "C_requests"])}

共同集 38 个，NN_GNN 的典型值最低，真实全带 29 胜 9 负，平均收益 −0.0522 dB，区间 [−0.3086,0.2071]。双 1 dB 两者 35/38，主精度无净增益。40 个原请求中，已确认数 NN 36、随机 9、近邻优化 35，上限依次 37、10、37。额外两条已见 SD 记录进入各自全请求分析，不能用于缺失第三法的配对。

{table(read("statistical_metrics").query("scope=='C' and metric=='true1201_full'"), "method pooled mean median p75 p90 p95 p99 maximum mad trimmed winsorized", "方法 池化 均值 中位 P75 P90 P95 P99 最大 MAD 截尾均值 缩尾均值")}

NN_GNN 的 P95 仍低于 NN，最大却达 9.582 dB。依赖 P95 也可能漏掉不到 5% 的极端尾部。完整数据应同时报告工程失败、最坏值和集中程度。

![分布与经验累积概率](figures/02_distribution.png)

![所有可用样本的排序](figures/13_all_ranks.png)

## 7　极端值检测与体系 D

D0 全部共同目标，D1 仅排除 PATH_4C_D_001218，D2 仅排除 MP_4A_000767，D3 排除两者。D4 采用预定义常规组。三种方法同步移除同一目标。D1–D3 属于看过结果后的影响分析。

{table(sen, "scope method n surrogate200_full_pooled surrogate200_full_mean surrogate200_full_median true1201_full_pooled true1201_full_mean true1201_full_median", "范围 方法 n 代理池化 代理均值 代理中位 真实池化 真实均值 真实中位")}

D0→D3 时 NN_GNN 真实池化从 1.5915 降至 0.2438，均值从 0.4957 降至 0.2149，中位只从 0.1988 变至 0.1966。代理池化从 1.7073 降至 0.2644，均值从 0.5611 降至 0.2402，中位从 0.2165 变到 0.2095。两类池化排名都变为 NN_GNN 第一。Random_GNN 在 D0 上代理最小，D3 上却最高。它在全组的相对领先主要来自另两组的高误差尾部。

![剔除影响和排名](figures/07_sensitivity.png)

### 7.1　两个候选是否都算高影响

NN_GNN 的真实全带 3 IQR 上界 0.8909 dB，代理上界 0.8234。两点均超过，且原始 MAD 与 log 空间都支持。下表 share 与 influence 以 0 至 1 计。

{table(flags.query("scope=='C' and candidate_uid in ['S4A_117','S4A_120'] and metric in ['true1201_full','surrogate200_full','pred200_full','true1201_core']"), "candidate_uid metric value raw_z log_z share influence high_influence", "编号 指标 数值 原尺度Z 对数Z 平方份额 留一影响 高影响")}

两点合计代理平方份额 97.73%，真实全带平方份额 97.78%。S4A_120 在二者均为主导。S4A_117 在这两项都未过 10% 影响门槛，但在核心真实误差上占 30.41%，在预测匹配上占 70.94%。去掉 117 后全带池化微升，因为它低于已经被 120 拉高的池化水平。高误差、支配总量和工程失效必须分开标记。

![影响度和平方贡献](figures/06_influence.png)

### 7.2　其他异常

以下为完整共同集三种方法中真实或代理全带触发极端或高影响的条目，数值异常不自动改变分组。

{table(abnormal, "candidate_uid method metric value extreme share high_influence engineering_failure", "编号 方法 指标 dB 极端 平方份额 高影响 工程失败")}

另有核心误差明显的 S4A_066、075，真实核心分别 0.884、0.923 dB，双 1 可以通过，但严格精度会落空。S4A_091、092 同属 MP_4B_001379，代理在常规区内也有较重尾部。完整共同集按代理原尺度标记 NN / Random / NN_GNN 各 8 / 5 / 3 个，log 空间各 2 个。分布偏斜时标记集合会改变。

[全部标记清单](tables/flagged_candidates.csv) · [贡献排序及累计值](tables/squared_error_contribution.csv) · [Top 1/2/3/5 与前 10%](tables/contribution_summary.csv) · [三法排名](tables/method_ranking_changes.csv)

![全部误差贡献](figures/05_pareto.png)

![异常界限和误差相关性](figures/08_detection.png)


## 8　S4A_117｜幅度接近，极性反转

目标 MP_4A_000767。真实全带 NN 1.913、随机 8.406、近邻优化 1.519 dB。虽然 NN_GNN 最接近目标，低频和核心仍分别为 1.020、1.519 dB。预测全带 3.070，Gap −1.547 dB，代理低频 3.617 dB。这个例子体现代理偏悲观，同时设计未过验收。

- **起点与路径**　4B global_lhs 第三近邻胜出，第 4 步首次触边，第 187 步达到最低连续损失。初始化、最优、量化后损失依次 19.1392、5.6480、5.6602 dB²。5 维最终触边。随机胜者来自 4C moderate_peaking 第一条，两个局部区间有 8/11 维不相交。
- **传输**　100 kHz 处 H 从 0.04702+j0.00198 到 −0.03331+j0.00189，相位从 2.406° 到 176.760°，圆周差 +174.354°。最终 −29.53 dB，目标 −29.12 dB，两者幅度相差仅约 0.42 dB，极性却相反。最终沿频率的实部过零在约 5.96–6.03 MHz 之间。
- **器件**　相对真实起点，Rs 增加 43.22%，Rmul 增加 10.69%，主偏置下降 8.28%。M2 的 gm 从 1.961 降至约 1.790 mS，M6 从 1.088 升至约 1.102 mS，终点 Vds−Vdsat 约 0.663 和 0.574 V。两个端点的区域码均为 3。幅度对传输方向不敏感，只用幅度损失无法发现全部问题。

[独立案例与六起点表](abnormal_cases/S4A_117/case_report.md) · [原生频点](abnormal_cases/S4A_117/frequency_response.csv)

![117 低频与核心对照](abnormal_cases/S4A_117/figures/01_bode.png)

## 9　S4A_120｜低频衰减被严重低估

目标 PATH_4C_D_001218。真实全带 NN 1.695、随机 4.780、近邻优化 9.582 dB。NN_GNN 真实低频 13.454，核心 1.076 dB，代理低频 14.230。预测全带 1.641 dB，Gap +7.979 dB。模型已预测达不到双 1，仍严重低估失败幅度。这里是大误差风险，不能把它计成双 1 的假阳性。

- **起点与路径**　4C global_lhs 第二近邻胜出，第 1 步即有触边，第 200 步最优。损失从 6.9833 降至 1.5844，量化后 1.5864 dB²，最终 4 维触边。随机胜者来自 4B global_lhs 第二条，6/11 维不相交。两例连续与量化预测损失都接近，暂无量化主导的证据。中间步没有物理曲线，无法确定失真在哪一步出现。
- **传输**　100 kHz 处从 0.11720+j0.00097 到 −0.00649+j0.00117，0.472° 到 169.782°，圆周差 +169.309°。终点模仅 0.006594，实际 −43.62 dB，目标 −20.80 dB，预测约 −20.18 dB。实部过零在约 4.62–4.68 MHz。过零定位是终点的扫频结果，不代表优化轨迹跨越了精确传输零点。
- **器件**　Rs 增加 43.08%，Rmul 增加 10.69%，主偏置下降 16.23%。M2 的 gm 从 2.438 降至约 2.040 mS，M6 从 0.996 升至约 1.045 mS。终点饱和裕量约 0.632 和 0.598 V，区域码仍为 3，OP 通过。静态验收不能保证动态精度。

[独立案例与六起点表](abnormal_cases/S4A_120/case_report.md) · [原生频点](abnormal_cases/S4A_120/frequency_response.csv)

![120 复数和相位](abnormal_cases/S4A_120/figures/02_complex.png)

## 10　正向精度与优化收益需分开判断

常规候选的代理误差支持局部引导。随机组即使预测自身电路很准，也常常到不了目标。最清楚的例子是 S4A_085 真实全带 12.317 dB。反之，117 有很高的代理误差，却比直接检索更接近目标。不能从 P−H 单独推断 H−T。

### 10.1　配对证据

A 为 NN_GNN 对 NN，B 为 NN_GNN 对 Random_GNN，C 为 Random_GNN 对 NN，D 为 NN_GNN 对其实际入选的近邻起点，E 仅限第一近邻胜出且起点完全相同，F 为 Random_GNN 对实际随机起点。起点比较利用历史 Train 响应，终点用本次 Spectre。此处按优化所针对的加权误差列出。收益为正表示前者更准，兑现与反向均限预测改善的样本。

{table(pairs.query("scope in ['A3','B','C'] and metric=='weighted'"), "scope comparison valid unavailable improved worsened tied mean_gain median_gain ci_low ci_high converted reversal op_gained op_lost", "范围 对比 有效 缺失 改善 恶化 持平 均值 中位 下限 上限 兑现 反向 OP增 OP失")}

A3 中，从本身起点看，随机优化 32/32 改善，平均改善 2.143 dB，但最终加权仍为 2.109 dB。近邻优化 25/32 改善，第一近邻严格同起点子集 14/17 改善。起点选择和梯度更新都有贡献。E 条件受哪条轨迹胜出影响，不能外推为所有第一近邻的因果效应。A3 相对检索全带 32 个均预测改善，8 个真实反向。该模型可用于辅助精修，尚不足以脱离物理验证直接验收。

[逐目标收益](tables/paired_improvement.csv) · [A–F 与 D0–D4 全部区间](tables/paired_bootstrap.csv) · [精确 McNemar](tables/paired_success.csv) · [起点核对](tables/initialization_gain_analysis.csv)

![逐目标配对](figures/09_paired.png)

![成功率及预测兑现](figures/04_success.png)

### 10.2　搜索约束核对

[冻结配置](../../results/inverse/STEP4A/run_20261219T145748Z/optimization_config.yaml) 与 [原优化器](../../inverse/optimizer.py) 定义同一 Adam、学习率 0.01、三起点各 200 次更新、相同权重和量化。每条轨迹含第 0 步，从连续最优点量化，再按量化损失和起点顺序确定原档案胜者。本轮只核对原记录。

同拓扑共用基础参数定义和线性/对数处理。由起点所属 Stage 与采样组确定范围，与同组 OP 通过 Train 极值取交，再在归一化空间限制起点 ±0.12。40 对获胜轨迹中，有 {int((bounds.disjoint_dims > 0).sum())} 对至少一维 SI 无交集。真实比较涵盖了初始化和实际可达区域差别，无法单独归因于同一区域内的优化能力。详见[逐目标](tables/parameter_boundary_comparison.csv)及[逐维复核](tables/effective_bounds.csv)。


## 11　异常成因与降低风险的顺序

### 11.1　物理现象与证据边界

两例共同点是 Rs、Rmul 上调到归一化局部上界，主偏置下降，主侧 gm 下降而辅侧略升，低频实部由正转负。I14 的网表直流值对应 ibiass，回传 i_ibiass1_a 与量化 ibiass_a 一致。两例六起点各 201 个状态中，归档的 ibiass_a 预测梯度均为零，入选前后该量几乎未动。应优先核查该输入对网络的可辨识性，不能据此认定真实电路对辅助偏置不敏感。

主辅支路都存在电流、跨导和正的饱和裕量。未看到区域码跳变或明显关断证据，仍有低过驱动因素。极性反转与两条通路净传输接近抵消的解释相容。dB 幅度对线性模的导数为 20/(ln(10)·|H|)，故小模时绝对增益小变化会放大到 dB。117 又显示幅度相近可掩盖反号。归档没有独立支路传递函数、真实中间轨迹或受控器件偏导，无法证明抵消或锁定单一器件。当前证据优先支持特殊物理区域叠加幅度代理失真，未发现能解释这一现象的身份、参数或网格错配。

### 11.2　哪些信号在仿真前可用

{table(read("risk_indicators").query("method=='NN_GNN' and topology=='CTLE-Path'"), "candidate_uid d1 d20 n_015 init_peaking_db pred200_lf boundaries actual surrogate lf_min", "编号 最近 第20近 0.15内 起点峰化 预测低频匹配 触边 真实全带 代理全带 实测低频库距")}

- **候选生成后可用**　到同拓扑 OP 通过 Train 的全域归一化 RMS 距离、近邻数、起点历史峰化、P 对 T 的低频残差、触边组合和梯度。两例在 10 个 Path 近邻优化候选中第 20 近邻距离最大，0.15 内各仅 1 条，起点峰化分别 22.40 和 15.51 dB，预测低频匹配误差分别 3.714、1.388 dB。可对多项同时偏高者优先复核。单独最近距会误报或漏报，例如 114 最近距更大，实际全带仅 0.363 dB。093 触边 7 项也没有同量级失真。
- **仅用于解释**　两终点的最近 20 条 Train 低频实部全正，而两个终点实测为负。库中仅 7/6013 条为负。实测低频与库的最小幅度 RMSE 分别 1.166、2.435 dB。该距离、真实符号和表中后三列依赖 H。历史目标低频代理误差分别 10.159、8.510 dB，来自已知目标档案，不能作为新查询的先验。未取得逐条 Train 的历史预测残差，邻居实测与候选预测之差不能当成邻居预测误差。未做新推理。
- **下一步校准**　在独立开发样本分层确定距离、低频残差和触边组合的预警阈值，冻结后报告召回、误报、额外验证量及漏检最大误差。两个已知案例只用于提出假设。

[训练覆盖](tables/training_density.csv) · [近邻](tables/path_neighbours.csv) · [风险变量](tables/risk_indicators.csv)

![参数变化与覆盖](figures/10_support.png)

![普通与极端 Path](figures/12_path_reference.png)

### 11.3　先保留已知可行解

{table(fall.query("scope in ['A3','B','C'] and tol in [0.25,0.5,1]"), "scope tol n nn nn_gnn union rate nn_only_verified added_verified extra_checks_if_nn_known_fail", "范围 双阈值 n NN 优化 联合 联合率 仅NN 仅优化 追加验证")}

NN 的历史响应在相同工况且证据可复用时，达标即保留。未达标才尝试局部优化，量化后核对真实 AC 和 OP，恶化时保留较可靠的检索解。若两者均未达标就报告未达标。常规双 0.5 可从 24/32 提高到最多 30/32，需要对 8 个检索未达标目标各验证一个优化候选。双 0.25 需验证 23 个，联合最多 21/32。若历史条件需重新签核，还要加上 NN 验证成本。完整共同集双 1 最多 36/38，两例 Path 仍无法救回。联合为事后覆盖上限，不代表代理免仿真命中率。本轮未执行回退或重选。

[所有阈值与缺失界限](tables/fallback_strategy_analysis.csv)

![稳健性对照](figures/11_robustness.png)

### 11.4　建议实验优先级

1. **先确认 Path 的器件灵敏度和可辨识性。** 将正常 Path、117、120 作为分层研究案例。后续经批准后固定其他量，分别对 Rs、Rmul、主辅偏置、主辅宽长做对称扰动，记录 H 的实虚部、圆周相位、支路 AC 和 OP。比较真实差分与代理方向，特别关注辅助偏置梯度和对消附近的符号。再检查双参数交互与局部雅可比的相关列，区分对幅度近似等效、对相位有别的参数方向。
2. **再比较自适应信赖域。** 固定起点、预算及量化，对照现有 ±0.12、较小半径、按邻域支持收缩的半径和位移正则。对数参数的 0.12 可能对应 Rs 超过 43% 的变化。约束过强也会妨碍常规精修。应同时比较严格成功率、退化率、最大损失、OP 与验证成本，不据两个案例统一缩小半径。
3. **优先测试低频极性辅助分类，再试复数实虚联合预测。** 低模区可配合幅度损失，必要时加入相对相位的正余弦表示，仅在目标信息确实可得时使用相位输入。无相位查询必须保留幅度独立基线。用独立开发样本做低频符号召回和校准。
4. **补充可靠性与架构消融。** 将局部距离和梯度一致性作为低成本基线，对照多种子集成分歧与分布外预警。集成可能共享训练盲区。OP 辅助任务主要针对 039、118，难以单独捕获 OP 通过的反号。分拓扑模型留在后续等样本、等预算对照，先判断稀疏性与表示问题。所有方案均未在本轮实测。

## 12　Model A 和 Model B 的公平比较

Model A 为 MLP + FALCON CircuitGNN，Model B 为 MLP + UniSize-Net。建议在看到 B 的物理结果之前冻结以下协议。

1. 以同一份 40 行 target_uid、拓扑、原分类和频率索引为主表，常规主分析固定 32 行。困难组由历史模型误差筛出，可能对 A 不利。保留这个挑战集，另行预注册模型无关的代表性样本，不能用 B 的结果重划难度。
2. 已知拓扑比较独立于 MLP 分类。共享 Train 检索库、起点、随机种子、边界生成规则、量化与停止预算，记录实际区域和更新数。单列端到端分类和设计流程。比较共同固定候选上的正向预测，同时单列各自优化候选上的代理误差。后者含搜索分布效应。
3. 统一物理工况、OP 规则、1201/200 网格、频段、五档阈值和失败定义，保留请求分母、缺失上下界和模型方法共同有效集合。按 UID 分层配对，预注册主指标与等成本物理验证策略。多训练种子时单列跨种子不确定性。
4. 同报池化、均值、中位、P95、最大、OP、严重退化、平方份额和配对区间。共同集应用相同标记规则。若任一模型出现新异常，保留主表，另表对所有模型同步排除相同目标，并使用相同案例模板。不得只排除单模型失败值。


## 13　结论和下一阶段计划

**统一对照**　同一冻结 Forward GNN，在预分类常规区的 96 个候选上池化代理 0.3311 dB。近邻优化在常规、困难和完整共同集的真实全带中位数都最低。平方损失则仅在常规组领先。由此建议保留“检索、按需精修、物理验收、必要时回退”的研究路线，优先查明 Path 低频极性和辅助偏置的可辨识性。

{table(primary, "scope method n surrogate200_full_pooled true1201_full_pooled true1201_full_median true1201_full_p95 true1201_full_maximum ok_0.25 ok_0.5 ok_1", "范围 方法 n 代理池化 真实池化 中位 P95 最大 双0.25 双0.5 双1")}

- 先确认 SD-CTLE 四份缺失回传能否恢复。若未来补回，另建版本保留原 38 个共同目标，核验身份后再做增量比较。
- 现有目标是开发阶段的 Validation 子集。[冻结逻辑](../../inverse/step4a.py)先取历史误差最大的两个合格难例，Path 使用低频，其余使用全带。剩余目标中以峰频 10–40 GHz 且峰化 3–10 dB 定义 Core，其余为 Ordinary，按 6 和 2 抽取。人为分层比例不代表部署频率，当前区间仅刻画固定训练条件下的目标变动。
- 优先预注册第 11 章的器件与风险实验，再冻结第 12 章双方协议。本轮只分析现有结果，未训练、优化、重选候选、追加仿真、读取独立盲测或启动 Step 4B。未更改源数据、权重、Scaler 或第一版归档。

### 复核与复现

[独立验证](verification.json)从复数计算 10 log₁₀(Re²+Im²)，用高精度求和重新得到 {check["pooled_checks"]} 项池化值，最大绝对差 {check["max_abs_error"]:.3g} dB。附件提供的 {len(check["checks"])} 项参考值全部在对应舍入区间内。第一版目录内容摘要保持一致。原始分母、频率网格和 AC 有效口径均得到复现。结论变化来自评价范围和风险指标的区分。

在仓库根目录下用 PowerShell 进入 demo，使用本地虚拟环境。本次交付使用默认输出目录，以下复现另建同级目录。后两步只适用于本次固定快照，验证还检查 Markdown 链接、CSV 行数、图像分辨率和 PDF 配对。

    Set-Location demo
    $env:PYTHONUTF8 = '1'
    $out = 'reports/inverse_step4a_replay_' + (Get-Date -Format yyyyMMddHHmmss)
    & .venv/Scripts/python.exe -B -m inverse.stratified_analysis --out $out
    & .venv/Scripts/python.exe -B -m inverse.stratified_verify --out $out
    & .venv/Scripts/python.exe -B -m inverse.stratified_report --out $out
    & .venv/Scripts/python.exe -B -m inverse.stratified_verify --out $out

[分析入口](../../inverse/stratified_analysis.py) · [案例与边界](../../inverse/stratified_path.py) · [作图](../../inverse/stratified_figures.py) · [交叉验证](../../inverse/stratified_verify.py) · [报告生成](../../inverse/stratified_report.py) · [机器摘要](analysis_summary.json)
""",
    )
    put(
        out / "executive_summary.md",
        f"""
# Step 4A｜哪些设计适合近邻精修

**常规目标若需要双 0.25 dB，近邻优化的物理通过数比检索多 9 个。若只需双 1 dB，直接检索已全部通过。** 因此建议先验收检索解，严格目标再做有物理验证的精修。预测通过双 0.25 的 30 个常规近邻优化结果中，仅 18 个物理通过。

{table(primary, "scope method n surrogate200_full_pooled true1201_full_pooled true1201_full_median true1201_core ok_0.25 ok_0.5 ok_1", "范围 方法 n 代理池化 真实池化 真实中位 真实核心 双0.25 双0.5 双1")}

A3 为预定义常规组，B 为共同困难组，C 为全部共同目标。单位 dB，最后三列为通过数。120 个槽位确认 116 个 AC，114 个 OP 通过。SD 困难组 S4A_027–030 缺失，不计作失败。

- **常规**　近邻优化比检索真实全带池化下降 33.3%，24/32 个目标改善，平均改善 0.1277 dB，分层配对区间 0.0733–0.1863。核心平均改善区间跨零。随机优化虽能改善起点，常规实际全带仍达 2.494 dB。
- **风险**　近邻优化在困难组真实全带 5 胜 1 负，但平方损失高于检索。S4A_120 占全部共同目标中该方法真实全带平方误差 95.38%。同步排除两个 Path 难例后中位仅从 0.1988 变为 0.1966，池化却从 1.5915 变为 0.2438。事后去除不能用作主结论。
- **物理解释**　两例低频实部反号且 OP 通过，117 幅度接近目标，120 低频信号明显衰减。建议优先研究器件灵敏度和低频极性。尚无支路分解证据证明抵消。
- **覆盖**　双 0.5 dB 下常规检索或精修至少一个成功为 30/32，前提是可复用检索实测，另验 8 个优化候选。完整共同集为 34/38。该上限依赖物理结果。

[中文报告](report.md) · [各范围三张对照表](cases/comparisons.md) · [117](abnormal_cases/S4A_117/case_report.md) · [120](abnormal_cases/S4A_120/case_report.md) · [独立核验](verification.json)
""",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT)
    write(ap.parse_args().out)
