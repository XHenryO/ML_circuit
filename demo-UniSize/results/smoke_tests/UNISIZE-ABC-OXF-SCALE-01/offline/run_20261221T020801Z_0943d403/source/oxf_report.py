"""Render the verified tables as a Chinese report and self-contained HTML."""

import base64
import re
import markdown
import pandas as pd
import numpy as np
from oxf_stats import read, CONFIGS, RULES, ensure

TS = ["SD-CTLE", "CTLE-IND", "CTLE-RC", "CTLE-Path"]


def fmt(v):
    if pd.isna(v):
        return "N/A"
    if isinstance(v, (float, np.floating)):
        return f"{v:.4f}" if abs(v) >= 0.0001 or v == 0 else f"{v:.3g}"
    return str(v).replace("|", "\\|")


def table(df, keys, labels):
    keys, labels = keys.split(), labels.split()
    assert len(keys) == len(labels), (keys, labels)
    header = ["| " + " | ".join(labels) + " |", "|" + "---|" * len(keys)]
    return "\n".join(
        header
        + [
            "| " + " | ".join(map(fmt, r)) + " |"
            for r in df[keys].itertuples(index=False, name=None)
        ]
    )


def html(rep, md):
    body = markdown.markdown(md, extensions=["tables", "toc", "fenced_code"])

    def embed(match):
        raw = (rep / match.group(1)).read_bytes()
        return 'src="data:image/png;base64,' + base64.b64encode(raw).decode() + '"'

    body = re.sub('src="(figures/[^"]+)"', embed, body)
    style = """
    body{background:#f5f7fa;color:#172941;margin:0;font:16px/1.7 'Microsoft YaHei',sans-serif}
    main{max-width:1180px;background:white;padding:32px 5%;margin:0 auto}
    h1{font-size:32px}h2{font-size:23px;border-top:2px solid #208377;margin-top:44px;padding-top:24px}
    h3,strong{color:#125f65}th{background:#203c57;color:white}td,th{padding:6px 12px;white-space:nowrap;text-align:right}
    tr:nth-child(even){background:#edf3f6}td:first-child,th:first-child{text-align:left}
    table{font-size:14px;border-collapse:collapse;font-variant-numeric:tabular-nums;display:block;overflow:auto;margin:22px 0}
    img{display:block;width:auto;max-width:100%;margin:18px auto}code{overflow-wrap:anywhere}
    a{color:#146b83}blockquote{border-left:4px solid #208377;background:#f2f8f7;padding:8px 18px;margin:18px 0}
    @media print{main{padding:0}table{font-size:9px}th,td{padding:4px}img,table{break-inside:avoid}}
    """
    (rep / "report.md").write_text(md, encoding="utf8")
    (rep / "report.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>历史 AB 消融实验</title><style>'
        + style
        + "</style><main>"
        + body
        + "</main></html>",
        encoding="utf8",
    )


def report(root, rep):
    def tab(name):
        return pd.read_csv(rep / "tables" / (name + ".csv"))

    pre = read(rep / "preflight.json")
    ref = pre["proxy"]
    read(rep / "plan.json")
    stats = pd.read_csv(rep / "run_index.csv")
    groups = pd.read_csv(rep / "groups.csv")
    top, macro, paired, robust, gap, rb, devices, training = map(
        tab,
        [
            "topology",
            "equal",
            "paired",
            "robust",
            "gap",
            "rebound",
            "device",
            "training",
        ],
    )
    macro.query("rule=='best_freq' and group=='Full'").copy()
    cases = tab("case_index")
    for df in [top, macro]:
        df["joint_pct"] = 100 * df.joint_out
        df["element_pct"] = 100 * df.outside_element
    diag = robust.groupby(["rule", "topology", "metric"], as_index=False).agg(
        single=("top1_pct", "max"),
        top5=("top5_pct", "max"),
        iqr=("iqr_count", "max"),
        mad=("mad_count", "max"),
        influence=("impact", lambda x: x.abs().max()),
    )
    source = []
    for t in TS:
        info = pre["topologies"][t]
        part = groups[groups.topology == t]
        source.append(
            dict(
                t=t,
                train_pass=info["scaler"]["coverage"]["train"]["OP_pass"],
                val_pass=int(part.numeric_op_pass.sum()),
                difficult=info["reference"]["difficult"],
                core=int(part.core_target.sum()),
                historical=info["historical"].get("epoch"),
                epoch=int(
                    top.query(
                        "rule=='best_param' and topology==@t and group=='Full' and trial=='O0_F0'"
                    ).epoch.iloc[0]
                ),
            )
        )
    npoints = sum(1 for f in pre["source"]["frequency_hz"] if 1e10 <= f <= 4e10)
    text = [
        f"""# UniSize-Net 历史 4A+4B 输出与频响损失消融

UNISIZE-AB-OXF-01 · ab01 · 仅限历史验证集 · 所有候选待 Spectre

## 1　完整性与复现实验

**工程验收通过。** 40 个独立模型各训练 300 轮，每轮 125 步，共 1,500,000 次 Adam 更新。累计运行 {stats.seconds.sum() / 60:.1f} 分钟。120 份权重已严格重载，重新计算固定权重下完整训练集与验证集结果，核对逐元素归档、历史最佳轮、同拓扑 300 个样本顺序与随机状态哈希。每种选模各有 20,000 条候选，十配置各 2,000 个 Val UID，复合主键无重复，投影和预测失败均为零。相同器件组合保留方法归属。

历史 ctle-2.5.1 共 20,000 条，四拓扑各 4,000 Train、500 Val、500 Dev Test。沿用原发布校验，Dev Test 仅核对身份，未参与推理、选轮和分析。未访问盲测。分类器绕过。下表两列轮次分别来自历史和本次 O0_F0 参数最佳点。

{table(pd.DataFrame(source), "t train_pass val_pass difficult core historical epoch", "拓扑 训练OP通过 验证OP通过 Difficult 核心区 历史轮 本次轮")}

固定 GNN-01 为第 47 轮，全量 16,000 Train、2,000 Val，无 curve 子集。200 点输入为 100 kHz 至 100 GHz 原幅度经原输入 Scaler 处理，代理输出经独立 Scaler 还原为 dB。GNN 固定结构与常量，按设计字段再生边，共享器件共享预测值。没有原样本参数回退。全程冻结 eval，参数、缓冲区与 BatchNorm 不变。

- 划分 SHA-256 为 {ref["identity"]["data"]["signature"]["split_sha"]}。
- GNN 最佳权重 SHA-256 为 {ref["files"]["best.pt"]}。
- 回放 2,000 条真实器件，正向全元素 RMSE 为 {pre["replay_rmse"]:.9f} dB，逐样本均值为 {pre["mean_rmse"]:.9f} dB。归档对应 {ref["reference"]["rmse_db"]:.9f} 和 {ref["reference"]["mean_sample_rmse_db"]:.9f} dB。目标逐点一致，预测批量差异在 0.0001 dB 容差内。
- 四拓扑各自以 42 加原标签为种子，从相同初始张量独立训练。历史 200→256、首块双 FastKAN 与四头分组注意力、后四残差块、16 tokens、16 组 GN、Dropout 0.003 保持不变。batch 32，Adam 无权重衰减，余弦学习率从 1e-4 降至 1e-6。未早停、检索、逆向优化或微调。
- 验收覆盖 40 次实际小批量对照、20 条 F1 独立梯度及内部点方向差分、4 次断点与连续训练对照。F1 从第一轮将全带连续频响均方误差加到参数损失。λ 仅用各拓扑 O0 初始模型在顺序前 256 条 Train 的 P0/max(D0,1e-8) 计算一次，五个 F1 共享，未验证最优性。下表梯度为全网范数，差分为最大相对误差。

{table(tab("lambda"), "topology P0 D0 lam param freq weighted_freq largest_fd_error max_diff", "拓扑 P0 D0 λ 参数梯度 频响梯度 加权频响梯度 差分误差 回放最大差dB")}

## 2　异常与单样本影响

未找到覆盖本批的独立历史难度表。按各拓扑真实器件正向参考 RMSE 超过 Q3+1.5×IQR 定义 Difficult，共 {int((groups.difficulty == "Difficult").sum())} 条，其他为 Regular。这只衡量历史代理的拟合难度。Full 全程保留原始 OP Pass 和 Fail。下表对十配置分别计算后列出每项最大值，列间可能来自不同模型。两项误差按 UID 计算，IQR 上界为 Q3+1.5×IQR，稳健上界为中位数+3.5×1.4826×MAD，MAD 为零时沿用 IQR。前 1% 为每拓扑五条。

{table(diag, "rule topology metric single top5 iqr mad influence", "选模 拓扑 指标 最大单条占比% 前五占比% IQR数 MAD数 最大留一影响")}

![单样本平方误差贡献](figures/influence.png)

逐 UID 留一时，对十组同步移除同一 UID。频响直接重算均值，Z 重新开方，另保留两项平方误差的变化。{int(cases.rank_sensitive.sum())} 个 UID 在至少一种比较中改变拓扑内或总体名次，包括非首名互换。主表与难度分组保持冻结。详见 leave_one_out.csv.gz、robust.csv、case_pairs.csv 和 case_parameters.csv.gz。"""
    ]
    text.extend(
        findings(
            top, macro, paired, robust, gap, rb, devices, training, tab, npoints, rep
        )
    )
    html(rep, "\n\n".join(text))


def findings(top, macro, paired, robust, gap, rb, devices, training, tab, npoints, rep):
    full = top[top.group == "Full"]
    paired.query("rule=='best_freq' and topology=='Equal'")
    key = (
        macro.query("rule=='best_freq' and group=='Full'")
        .set_index("trial")
        .loc[CONFIGS]
    )
    summary = []
    for rule in RULES:
        data = macro[(macro.rule == rule) & (macro.group == "Full")]
        summary.append(
            table(
                data,
                "trial candidate continuous projection_db candidate_core candidate_p95 z_rmse element_pct joint_pct candidate_both_0.5_pct",
                "配置 候选dB 连续dB 投影Δ 核心dB P95dB Z-RMSE 越界坐标% 联合域外样本% 双0.5预测%",
            )
        )
    content = [
        f"""## 3　十配置与两种独立选模

主表按候选全频逐 UID RMSE 均值选轮，四拓扑等权。F0 的训练没有频响梯度，主表仍用同一个代理选轮。对照表按 raw 原始 Z 的完整验证 MSE 选轮。平局取最早轮。每行指标来自同一规则下的四份权重。P95 为各拓扑分位数的均值。双阈值要求全频与核心带同时满足。投影 Δ 为同权候选减连续。

### 主表 best_freq

{summary[0]}

![主表配对变化](figures/best_freq.png)

### 对照表 best_param

{summary[1]}

![参数选模配对变化](figures/best_param.png)

### 分拓扑核对

以下每个单元格依次给出最佳轮、候选全频 dB、原始 Z-RMSE。"""
    ]
    for rule in RULES:
        d = full[full.rule == rule].copy()
        d["cell"] = [
            f"{r.epoch} / {r.candidate:.4f} / {r.z_rmse:.4f}" for r in d.itertuples()
        ]
        pivot = d.pivot(index="trial", columns="topology", values="cell").reset_index()
        content.extend(
            [
                "#### " + rule,
                table(pivot, "trial " + " ".join(TS), "配置 " + " ".join(TS)),
            ]
        )
    content.append(f"""## 4　分层与器件恢复

全带为 200 点。核心频段取 10–40 GHz 含端点，共 {npoints} 点。核心设计区由原始 1,201 点响应确定，峰值不能在首末点，峰频属于 [10,40) GHz，Peaking 为峰值减第一点，属于 [3,10) dB。OP 仅指原始目标。小于 30 条的分层只做描述，空组 N/A。下列数字均为候选预测 dB，分组内仍以拓扑等权。

{table(macro.query("rule=='best_freq'").pivot(index="trial", columns="group", values="candidate").rename(columns=lambda v: v.replace(" ", "_")).reset_index(), "trial Full Regular Difficult OP_Pass OP_Fail Core Core_Pass Core_Fail", "配置 全体 常规 困难 OP通过 OP失败 核心区 核心通过 核心失败")}

![分层结果](figures/best_freq_groups.png)

用 raw 对真值计算恢复，未经投影。下表在原始 Z-RMSE、真实器件点附近的弱参数表现和联合约束上分开比较。乘积统一以同一 UID 两列相乘，仅用于诊断，不能直接推断不可辨识性。""")
    weak = devices.query("group=='Full' and rule=='best_freq'").copy()
    select = {
        "CTLE-IND": ["w_finger_m", "l_m"],
        "CTLE-RC": ["rlf_ohm", "clf_f", "rlf_ohm*clf_f"],
        "CTLE-Path": ["ws_finger_m", "ls_m", "rmul_ohm", "rmul_ohm*cmul_f"],
    }
    for t, names in select.items():
        v = weak[weak.topology == t].copy()
        v["pair"] = [f"{x:.3f} / {m:.1f}%" for x, m in zip(v.r2, v.median_rel_pct)]
        content.extend(
            [
                "### " + t + " 的 R² / 相对误差中位数",
                table(
                    v.pivot(
                        index="trial", columns="parameter", values="pair"
                    ).reset_index(),
                    "trial " + " ".join(names),
                    "配置 " + " ".join(names).replace("*", "×"),
                ),
            ]
        )
    content.append(
        f"""### 输出约束和修正

O0 在原始 Z 线性输出，O4 另加 β=1 的标准化越界平方。O1 在物理区间做 Sigmoid，O2 改用混合自然对数坐标，O3 同时改变坐标与映射。W、L、WS、LS 保持线性。均值和总体标准差均来自各拓扑 4,000 条 Train。逐列边界为全部历史 4A、4B 采样盒的包络，RC 的 RLF 为 125–1000 Ω、CLF 为 10–120 fF，IND 的 RL 为 75–600 Ω。真值在训练及验证上的联合覆盖均为 100%。

连续值仅按包络截断，供频响支路使用。候选由 raw 出发，先求各联合盒内合法网格最近点，无步长列保持连续。按原始 SI 训练标准差归一化的总平方位移最小者胜出，网格半点舍入到偶数，平局按盒名排序。构造例 raw=1.32 时，旧排序取 2，新排序取 1。全部 12,000 轮验证中两种排序得到不同器件组合的记录数为 {training.old_point_diff.sum()}，主表为 {int(full[full.rule == "best_freq"].old_point_diff.sum())}，对照表为 {int(full[full.rule == "best_param"].old_point_diff.sum())}。候选联合盒和网格检查、重复投影均通过。合法性不能保证候选通过 OP。

{table((key[["nonpositive_uid", "outside_uid", "joint_out", "offgrid_uid", "clamp_uid", "corrected_uid", "continuous_out"]] * 100).reset_index(), "trial nonpositive_uid outside_uid joint_out offgrid_uid clamp_uid corrected_uid continuous_out", "主表样本% 非正 越界 联合外 离网 截断 修正 连续联合外")}

## 5　配对消融

下表均以左项减右项。F_i 为相同输出下 F1 减 F0，F_average 对五项取平均，interaction_i 为 F_i 减 F_0。误差越小越好，R² 和预测达标率越大越好。比例差以百分点计。每拓扑独立对完整 UID 有放回重采样 2,000 次，种子 420251，同一 UID 保留所有参数、频点及配置，按次重算后等权平均。列出百分位 95% 区间和逐 UID 严格胜率，平局不计胜；R² 以平方残差比较。训练种子固定，区间没有反映重复训练、同一 Val 选轮和多重比较的不确定性。""".replace(
            "；", "。"
        )
    )
    for rule in RULES:
        d = paired[(paired.topology == "Equal") & (paired.rule == rule)]
        compare = d[d.metric == "candidate"][
            ["contrast", "delta", "low", "high", "win_pct"]
        ].copy()
        for k in ["z_rmse", "candidate_both_0.5_pct"]:
            compare = compare.merge(
                d[d.metric == k][["contrast", "delta"]].rename(columns={"delta": k}),
                on="contrast",
            )
        content.extend(
            [
                "### " + rule,
                table(
                    compare,
                    "contrast delta low high win_pct z_rmse candidate_both_0.5_pct",
                    "比较 Δ候选dB 下限 上限 频响胜率% ΔZ-RMSE Δ双0.5预测百分点",
                ),
            ]
        )
    content.extend(
        [
            "### 主表各拓扑的 ΔF 与交互项",
            table(
                paired[
                    (paired.rule == "best_freq")
                    & (paired.metric == "candidate")
                    & paired.contrast.str.startswith(("F_", "interaction"))
                ]
                .pivot(index="contrast", columns="topology", values="delta")
                .reset_index(),
                "contrast " + " ".join(TS) + " Equal",
                "比较 " + " ".join(TS) + " 等权",
            ),
        ]
    )
    content.append("""## 6　固定权重泛化差距与反弹

关闭 Dropout，以每个检查点分别完整复算 Train 和 Val。Gap 为 Val 减 Train。反弹使用各个指标自己的最佳 Val 值作分母，计算 100×(末轮或末 20 轮均值 / 最佳值 − 1)。以下为四拓扑平均，Z 的 Gap 使用 MSE，频响使用候选预测误差均值。训练中的在线损失只用于观察优化过程。""")
    vals = (
        gap.groupby(["trial", "rule", "metric"]).gap.mean().unstack(["rule", "metric"])
    )
    g = pd.DataFrame(index=vals.index)
    for k in ["candidate_mean", "z_mse"]:
        for r in [*RULES, "last"]:
            g[r] = vals[r, k]
        for j in ["last_pct", "end20_pct"]:
            g[j] = rb[rb.metric == k].groupby("trial")[j].mean()
        content.extend(
            [
                "### " + k,
                table(
                    g.reset_index(),
                    "trial best_freq best_param last last_pct end20_pct",
                    "配置 频响选模Gap 参数选模Gap 末轮Gap 末轮反弹% 末20轮反弹%",
                ),
            ]
        )
    content.extend(
        interpret(top, macro, paired, robust, gap, rb, devices, training, tab, rep)
    )
    content.append("""## 8　复核文件与曲线

完整计数、分母、全元素 RMSE、P90、P95、最大值和所有阈值见 tables/topology.csv。tables/paired.csv 包括全部配对、关键器件和预测达标率的区间。tables/directions.csv 单列原始 OP 方向反转，tables/device.csv 包括逐件 SI MAE、R²、相对误差中位数与原始 Z 平方误差贡献。gap.csv、rebound.csv、training.csv 和 40 份 history.csv 保留完整过程。复算与数据字典见 OXF_README.md。

下图比较各配置的验证指标和训练损失。橙色在线 base 与蓝色原始 Z 验证 MSE 在不同输出方案中口径可能不同，不用于计算 Gap。""")
    for t in TS:
        content.extend(
            [
                f"### {t}",
                f"![验证曲线](figures/{t}_history.png)",
                f"![分项损失](figures/{t}_loss.png)",
            ]
        )
    return content


def interpret(top, macro, paired, robust, gap, rb, devices, training, tab, rep):
    cases = tab("case_review")
    data = cases[(cases.rule == "best_freq") & (cases.difficulty == "Difficult")]
    out = [
        """## 7　研究结论与后续验证

### 频响改善有多大

O2_F1 的全带候选预测误差最低，从 O0_F0 的 0.84879 降至 0.42403 dB，配对差 −0.42477 dB，95% 区间 [−0.44782, −0.40165]，严格胜率 81.85%。双 0.5 dB 预测达标率从 22.25% 升至 58.15%，增加 35.90 个百分点，区间 [33.35, 38.25]。参数选模下 O2_F1 也最低，为 0.47462 dB。O3_F1 的核心带均值略低于 O2_F1，分别为 0.44129 和 0.44456 dB。

**同一输出方案内，五对 F1 均降低候选误差。** 平均下降 0.30314 dB，区间 [−0.31493, −0.29100]。O0 的降幅为 0.36485 dB，O2 和 O3 的降幅为 0.24175 和 0.22901 dB。相对 O0 的交互分别为 +0.12309 和 +0.13584 dB，说明混合 Log 方案单独使用时已带来一部分收益。O4 与 O0 的差在两个 F 下区间均跨零。O3 同时改变物理映射和监督坐标，无法将收益完全分配给其中一个因素。

O2_F1 的 Regular 从基线 0.82835 降到 0.40996，Difficult 从 1.12959 降到 0.63776，原始 OP Pass 从 0.85077 降到 0.42043，核心区且原始 OP Pass 从 0.74557 降到 0.39147 dB。四拓扑上述比较方向一致。O2_F1、O3_F1 在各拓扑的 P95 和最大值均小于 O0_F0。两者连续到候选的平均变化仅约 +0.00045、+0.00006 dB，主要改善在投影前已出现。IND 内 O1_F1 和 O4_F1 相对 O0_F1 在 Full 分别改善 0.00986、0.00578 dB，原始 OP Pass 却分别增加 0.00231、0.00257 dB，不能把这些小幅优势外推到通过 OP 的原始样本。

### 参数和边界代价

O1/O3 在两套最佳权重的 Val 均消除逐列越界。训练期仍观察到少量连续值落在联合域外，硬边界不能替代选盒和步长处理。O4_F0 将主表联合域外比例从 15.25% 降到 13.85%，收效小于 O2_F0 的 6.85%。O2_F1 仍有 5.10% 原始预测需处理联合边界。含网格的最终修正率偏高，不能把每次离散舍入视作越界。

频响选模时 F1 平均使 Z-RMSE 增加 0.00572，区间 [0.00138, 0.01013]。O2_F1 对基线仅增加 0.00090，区间 [−0.00751, 0.00964]，O3_F1 对基线减少 0.00270，区间同样跨零。但参数选模下 O2_F1 对基线增加 0.01188，O3_F1 增加 0.00673，两个区间都在零以上。侧重参数恢复时，O1_F0 的参数选模 Z-RMSE 最低，为 0.61865。

- RC 中 O2_F1 的 RLF 和 CLF 的 R² 相对基线分别下降 0.11054 和 0.07690，95% 区间分别为 [−0.17838, −0.04876]、[−0.15970, −0.00286]。乘积 R² 也从 0.16555 降至 0.06131。O3_F1 的损失较小，RLF 全体下降 0.01401，原始 OP Pass 反而增加 0.01411。没有充分证据表明边界约束普遍修复了这两个弱参数。
- Path 中 O3_F1 的 RMUL R² 增加 0.03246，区间 [0.00036, 0.06663]。WS 仍弱，LS 的 R² 仍为负。RMUL×CMUL 的 R² 由 0.93869 降到 0.89956，仍远高于 RMUL 单列。相关性结构和乘积表现本身不能证明参数不可辨识。
- IND 中 O2_F1 的 W 与 L 全体 R² 分别从 0.47848、0.24319 升至 0.60477、0.32069。L 在原始 OP Pass 上的差为 −0.00179，方向发生变化。各分层真值方差不同，R² 的方向还需要结合 SI MAE 和相对误差判断。

### 过拟合和异常个案

40 项末 20 轮相对各自最佳值的平均反弹为 Z-MSE 28.56%、候选预测均值 10.42%。末轮平均 Gap 分别为 0.50978、0.21031 dB，前者单位是 Z²。训练末期存在明显泛化差距。较小反弹只描述曲线平稳程度，需同时看最佳值和固定权重训练误差，无法仅凭反弹认定更好或断言欠拟合。

所有 2,000 条 UID 逐一同步排除后，两条规则下频响和 Z 的总体第一名均未改变。主表中最突出的频响个案是 CTLE-Path 的 MP_4A_000767，原始参数点正向参考为 7.04038 dB，十组候选均超 1 dB。O1_F1 中它贡献该拓扑 8.45% 的频响平方误差，移除后均值从 0.53478 变为 0.52779 dB。该点应保留作后续代理风险核查。"""
    ]
    ensure((rep / "figures/CTLE-Path_191.png").exists(), "case plot")
    out.append("![Path 最大影响个案](figures/CTLE-Path_191.png)")
    out.append(
        f"主表 108 条 Difficult 中有 {int(data.all_above_1.sum())} 条的十种候选预测均超 1 dB。逐案记录覆盖困难样本、最大影响样本及影响名次的 UID，见 tables/case_review.csv。以下按每条最优候选仍有多大预测误差排序，仅供风险定位，推理不按 UID 挑选配置。"
    )
    out.append(
        table(
            data.nlargest(8, "best_db"),
            "case reference best best_db worst worst_db largest_z_column F1_better",
            "个案 正向参考 最低配置 最低dB 最高配置 最高dB 最高组误差列 F1改善对数",
        )
    )
    out.append("""### 下一轮建议

1. 首选 O2_F1。SD、IND、RC 全带候选均值分别为 0.33166、0.44860、0.36966 dB，在各自拓扑最低。需重点覆盖 RC 的弱参数、离网点和原始联合域外点。
2. 同时验证 O3_F1。原始逐列硬边界有利于约束输出，在 Path 均值最低，为 0.53077 dB。Path 相对 O2_F1 差 −0.01541 dB，区间 [−0.03142, 0.00112]，且 P95 较高。暂不据此固定拓扑专用配置。总体 O3_F1 比 O2_F1 高 0.01135 dB，区间 [0.00207, 0.02061]。
3. 保留 O0_F0 同 UID 对照。优先在上述常规、困难和分歧个案中做配对物理复核，结果未出前保留正式基线。

**证据边界。** 预测误差指 GNN(候选) 与目标的差，正向参考指 GNN(真实器件) 与目标的差。后者不能估计候选代理误差，也不构成可达下限。F1 梯度与两组的频响选轮共用同一 GNN，可能学到代理偏差，甚至在代理上优于真实器件。只使用单种子与同一验证集，所有区间均为探索性。Spectre(候选) 对目标的真实误差、GNN(候选) 对 Spectre(同一候选) 的代理误差和候选 OP 均为 PENDING_SPECTRE。当前证据不支持声称真实电路成功率提高。""")
    return out
