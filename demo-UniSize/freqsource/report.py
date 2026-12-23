"""Chinese report, from validated tables only."""

from pathlib import Path

from oxf_report import html, table

from .core import B, csv, read, require
from .recompute import K


def report():
    note = read(Path(__file__).with_name("findings.json"))

    def t(n):
        return csv(B / "tables" / (n + ".csv"))

    idx = csv(B / "run_index.csv")
    lines = [
        "# 频响监督来源如何影响逆向设计？",
        "UniSize Model B · CTLE-RC · Phase 2A · UNISIZE-AB-FREQSOURCE-01",
    ]
    add = lines.append

    def tab(data, cols, labels):
        add(table(data, cols, labels))

    def chart(n):
        (p,) = (B / "figures").glob(n + "_*.png")
        require(p.with_suffix(".svg").exists(), n)
        add(f"![图 {n}](figures/{p.name})")

    def full(df):
        return df[df.group == "Full"]

    def primary(df):
        return df[df.checkpoint.isin(K[:2])]

    def at(df, k=K[1]):
        return df[df.checkpoint == k]

    cross = t("cross_summary")
    rates = t("success_summary")
    allfull = full(cross)
    prim = primary(allfull)
    add("> " + note["lead"])
    add(
        "报告中的候选误差均为正向模型预测与原目标的差异。三种评价器的数值不能替代真实电路误差，表中频响单位为 dB。四组均从头独立训练，F0 为纯参数监督，F1 为 GNN-01，F2 为 GNN-ABC-01，F3 为物理拟合 Model C。"
    )
    add("## 1　实验与输入核查")
    add(
        f"12 项训练各 300 轮，每轮 125 次更新，合计 450,000 次更新。各轮训练和固定权重重评合计 {idx.seconds.sum() / 60:.2f} 分钟，另计存盘、预检与独立复核。60 个检查点按正式接口重载并逐一核对全部训练和验证指标。不同规则有时选中相同轮次。"
    )
    tab(
        idx,
        "variant seed epochs steps best_param best_freq_gnn01 best_freq_gnnabc best_freq_modelc seconds",
        "方案 种子 轮数 更新 参数最佳 GNN-01选轮 ABC选轮 C6选轮 耗时秒",
    )
    add(
        "只使用冻结 Stage 4A+4B 的 4,000 个训练与 500 个验证 UID。另 500 个测试 UID 只核对划分身份。200 点沿用原始 index_1201，覆盖 100 kHz–100 GHz。核心 10–40 GHz 含 20 点。输入标准化、8 个 SI 参数的顺序与统计量继承 R2。宽长用线性值，其余六个参数用自然对数，再按训练集标准化。"
    )
    add(
        "网络维度 200→256→8，五个残差块、原始 FastKAN、四头分组注意力、16 tokens、16 组 GroupNorm，原位置 Dropout 0.20。优化器只包含 UniSize，Adam 无权重衰减，批量 32，余弦学习率从 1e−4 到 1e−6。种子 44、45、46 的初始权重、首批含 Dropout 输出、每轮 UID 顺序、随机流与学习率均配对。"
    )
    add(
        "F0 只优化混合空间参数 MSE，在线频响项记 0。其余方案加上 0.026030223914314376 倍的全频 dB MSE。此项通过连续截断后的 SI 参数反传。评价候选时按 R2 规则从原始 SI 输出计算离散网格及联合盒内最近点，距离按训练标准差归一。三套代理对每个目标共用同一个候选。"
    )
    add(
        "上游依赖齐全。GNN-01 取第 47 轮。GNN-ABC-01 取第 51 轮，权重 SHA-256 与指定值一致，使用自己的模板、边特征与 scaler。ABC 配置的 auto 在运行档案中解析为 CUDA。Model C 的独立 forward_rc.py 已迁入 models/__init__.py。通过独立包名调用正式接口及同一底层 three.evaluate，91 个 C6 系数固定为 float64。CUDA Graph 对照 eager 前向和梯度，三套代理状态在训练前后均一致。"
    )
    add(
        "F1 三种子共 900 轮与历史 R2 逐轮比对训练损失、参数误差和全频预测。9 份对应历史权重张量哈希一致。Phase 1C 的 S2 复现第 203 轮，原 40 个目标和历史器件参数均已核对。详细依据见 integrity.json、historical_replay.json、dataset_audit.json、smoke.json、recheck.json。"
    )
    add("## 2　代理重建与监督强度")
    add(
        "这里使用原始真实器件作为输入，与归档 Spectre 目标比较。GNN-01、GNN-ABC 和 C6 各自拟合的 CTLE-RC 训练样本为 4,000、7,600、4,000 条。ABC 额外见过 3,600 条训练数据，UniSize 没有新增训练样本。500 个验证 UID 与三套训练集的交集均为零，共同无训练重叠集合为全部 500 条。它们也都曾用于历史验证或模型选择，因此不能视为全新测试。"
    )
    fwd = full(t("forward"))
    tab(
        fwd,
        "proxy full_mean full_pooled full_median full_sd full_p90 full_p95 full_max full_mae core_mean core_pooled",
        "代理 全频均值 Pooled 中位 SD P90 P95 最大 MAE 核心均值 核心Pooled",
    )
    add(
        "与历史正式预测的最大绝对差依次为 1.51×10⁻⁵、6.73×10⁻⁶、1.25×10⁻¹⁴ dB。完整重建阈值和逐频点误差见 success.csv、frequency.csv.gz 的 reference 行。"
    )
    grad = csv(B / "gradients.csv")
    grad["variant"] = grad.name.str[3:5]
    tab(
        grad.groupby("variant").mean(numeric_only=True).reset_index(),
        "variant parameter frequency weighted param_norm freq_norm cosine ratio weighted_over_total clamp",
        "方案 参数损失 频响损失 加权项 参数梯度 频响梯度 余弦 加权比 相对总梯度 截断占比",
    )
    add(
        "上表取每个种子的初始首个洗牌批次，再求均值。加权比为加权频响梯度范数除以参数梯度范数。F0 无频响反传，余弦未定义。其他三组在 2.12 左右，初期尺度接近，频响与参数梯度只有弱正相关。首批约 9% 坐标被截断，频响梯度在这些坐标受阻。诊断只代表初始化时刻。"
    )
    add(
        "在四个内部和四个边界附近的验证参数点上，按坐标相对步长做中心差分。对加权 dB 探针求导，三套代理的梯度相对向量误差最大分别为 0.806%、0.430%、约 10⁻¹⁰。两两平均方向余弦均超过 0.99。此探针只检查局部可微性。损失梯度另按真实等权 MSE 核对至主干和输出层。"
    )
    chart("13")
    add("## 3　异常值、边界与影响检查")
    add(
        "先对各模型、种子、检查点和分组检查分布。全频与核心 RMSE 分别应用 Q3 + 1.5 IQR、Q3 + 3 IQR 和中位数 + 3.5 × 1.4826 MAD 的单侧上界。下表给出统一 GNN-01 选轮的全频结果。计数、最大值、前 k 个样本的平方误差占比和留一均值范围均先逐种子计算，再平均。"
    )
    rob = (
        at(full(t("outliers")))
        .query('metric=="full"')
        .groupby(["variant", "proxy"])
        .mean(numeric_only=True)
        .reset_index()
    )
    tab(
        rob,
        "variant proxy iqr extreme mad top1_pct top3_pct top5_pct top10_pct loo_low loo_high",
        "方案 评价器 IQR 极端 MAD 前1占比% 前3占比% 前5占比% 前10占比% 留一低 留一高",
    )
    add(
        "同一规则、评价器和频段下，先合并四方案与三个种子的 Full 异常 UID，再同步排除用于敏感性检查。异常仍保留在所有主表。训练异常按前 25 轮、中间 225 轮、末 50 轮独立统计，避免将初始梯度与收敛段直接比较。"
    )
    add(note["tail"])
    chart("08")
    chart("12")
    add("## 4　两种主口径下的交叉评价")
    add(
        "主口径一使用所有模型第 300 轮。主口径二统一选择验证集 GNN-01 候选逐样本全频 RMSE 均值最低的轮次。所有规则并列取最早。以下每个单元汇总 500 条原始验证样本，再报告三个独立种子的平均值与样本标准差。Pooled 先合并样本与频点再开方。"
    )
    chart("05")
    for k, label in zip(K[:2], ["末轮", "统一 GNN-01 选轮"]):
        add("### " + label)
        tab(
            at(prim, k),
            "variant proxy full_mean_mean full_mean_std full_rank full_pooled_mean full_median_mean full_p95_mean full_max_mean core_mean_mean core_mean_std",
            "方案 评价器 全频均值 种子SD 名次 Pooled 中位 P95 最大 核心均值 核心SD",
        )
    add(note["main"])
    chart("05c")
    chart("11")
    add("### 补充选轮")
    add(
        "以下三种选轮分别依据原始参数 Z-MSE、GNN-ABC 与 Model C 的全频候选 RMSE，均以同样规则应用于四种训练方案。完整排名见 cross_summary.csv。"
    )
    chart("05b")
    add(note["rank"])
    add("### 达标与固定难度")
    add(
        "达标率以百分数计，双达标要求全频与核心同时过线。下表均用 GNN-01 选轮，保留 REG-01 的 480 条常规和 20 条困难样本。其余阈值与检查点见 success_summary.csv。"
    )
    dg = (
        at(cross)
        .pivot(index=["variant", "proxy"], columns="group", values="full_mean_mean")
        .reset_index()
    )
    dg = dg.merge(at(full(rates)).query("threshold==0.5"), on=["variant", "proxy"])
    tab(
        dg,
        "variant proxy Regular Difficult Full full_pct_mean core_pct_mean both_pct_mean",
        "方案 评价器 常规 困难 全部 全频0.5 核心0.5 双0.5",
    )
    add(note["hard"])
    chart("09")
    chart("10")
    add("## 5　配对证据与跨代理迁移")
    add(
        "差值为实验减对照，负数代表改善。对同一 UID 的三个种子先取均值，再将 UID 整体重采样 2,000 次。列出均值差、逐 UID 差值中位数、严格获胜比例、95% 百分位区间、三个种子中的胜出次数与同步筛后差。区间反映 UID 波动，未计入选轮偏差、训练随机性和多重比较。分组及核心带详见 paired.csv。"
    )
    pairs = full(t("paired")).query('metric=="full"')
    for k, label in zip(K[:2], ["末轮", "统一 GNN-01 选轮"]):
        add("### " + label)
        tab(
            at(pairs, k),
            "variant baseline proxy delta median win_pct low high seed_wins trim_delta",
            "实验 对照 评价器 均值差 中位差 胜率% 下限 上限 种子胜数 筛后差",
        )
    add(note["pairs"])
    add("### 代理偏好与候选一致性")
    add(
        "相对 F0 的收益为误差降低量。本代理收益减去另外两个评价器的平均收益，得到本代理优势。该值也会受代理本身误差和选轮偏好影响，不能单独证明模型利用了代理偏差。另看同一候选在三个代理输出之间的最大两两曲线 RMSE，越小表示预测越接近。"
    )
    tr = primary(full(t("transfer"))).query("seed==0").copy()
    tr["checkpoint"] = tr.checkpoint.map({K[0]: "末轮", K[1]: "统一选轮"})
    tab(
        tr,
        "checkpoint variant own_gain transfer_gain own_advantage all_improve_pct own_only_pct average_rmse mean_worst_uid",
        "规则 方案 本代理收益 其他平均收益 本代理优势 全改善% 仅本代理改善% 三代理均值 逐UID最差均值",
    )
    spread = (
        prim.groupby(["checkpoint", "variant"])
        .disagreement_mean.mean()
        .unstack()
        .loc[K[:2]]
        .reset_index()
    )
    tab(spread, "checkpoint F0 F1 F2 F3", "规则 F0 F1 F2 F3")
    add(note["transfer"])
    chart("07")
    add("## 6　参数过拟合与频响泛化")
    add(
        "同一权重关闭 Dropout，对全部训练集与验证集重新评价。差距为验证减训练。反弹为末轮相对最低值的百分比。首入轮次表示首次达到各自最低值的 105% 以内。频响三列由各自评价器的最低点计算，不能视为同一个检查点。"
    )
    learn = t("learning_summary")
    tab(
        learn[learn.metric.isin(["z", "gnn01_full", "gnnabc_full", "modelc_full"])],
        "variant metric epoch_mean first105_mean best_mean last_mean gap_final_mean rebound_pct_mean z_increase_mean",
        "方案 指标 最佳轮 首入轮 最佳 末轮 末轮差距 反弹% 同轮参数增量",
    )
    aux = prim[prim.proxy == "gnn01"].copy()
    tab(
        aux,
        "checkpoint variant z_mean outside_mean clamp_mean joint_mean projection_mean distance_mean boundary_mean",
        "规则 方案 Z-MSE 原始越界 截断坐标 联合域外 投影样本 距离 边界接触",
    )
    add(
        "表中比例为 0–1。投影包括网格取整，最终边界接触以至少一个器件接触全局上下界计。"
    )
    add(note["overfit"])
    for n in ["01", "02", "03", "04", "06"]:
        chart(n)
    add("## 7　频段与案例")
    add(
        "以 F1、种子 44、第 203 轮为固定锚点。按 GNN-01 全频误差取最佳、中位附近、最差。第四项最大化参数误差百分位减频响误差百分位。第五项最大化三套预测的两两曲线距离。最后从冻结困难组取接近整体中位误差的目标。依次排除前面已展示的 UID。每个目标展示四种训练方案在同一选轮规则下的预测。"
    )
    case = csv(B / "cases.csv")
    tab(
        case[case.variant == "F1"]
        .pivot(index=["case", "sample_id"], columns="proxy", values="rmse")
        .reset_index(),
        "case sample_id gnn01 gnnabc modelc",
        "案例 目标 GNN-01 GNN-ABC ModelC",
    )
    add(note["case"])
    chart("14")
    chart("15a")
    chart("15b")
    add("## 8　结论与下一阶段")
    for i, (q, a) in enumerate(note["qa"], 1):
        add(f"**{i}. {q}**　{a}")
    add(
        "Phase 1C 的 40 个目标由 32 个常规与 8 个困难样本组成。phase1c_candidates.csv 含 40 × 4 × 3 × 5 条候选身份，保留原目标与候选 SI、检查点、训练种子和曲线引用。抽样结构与整体不同，未来估计总体表现时需保留原抽样权重。未运行 Spectre、OCEAN 或新增仿真任务，未读取测试性能，未提交或推送。复算和文件说明见 README.md。"
    )
    html(B, "\n\n".join(lines))
    hp = B / "report.html"
    raw = hp.read_text(encoding="utf8").replace(
        "历史 AB 消融实验", "UniSize Phase 2A · 频响监督来源"
    )
    require(raw.count("data:image/png") == 18, "figure count")
    hp.write_text(raw, encoding="utf8")
