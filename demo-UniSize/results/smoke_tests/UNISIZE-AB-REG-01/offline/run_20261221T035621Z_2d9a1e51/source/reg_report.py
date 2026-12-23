"""Chinese report, tables, and an independently checked review ZIP."""

import shutil
import subprocess
import sys
import zipfile

import pandas as pd

from oxf import atomic, now
from oxf_report import html, table
from reg_engine import BASE, PLAN, ROOT, C, csv, read, require, sha
from reg_figures import render
from reg_stats import VAR, rebuild


def findings():
    base = BASE
    s = csv(base / "summary.csv")
    seed = csv(base / "summary_by_seed.csv")

    def t(name):
        return csv(base / "tables" / (name + ".csv"))

    note = read(ROOT / "reg_findings.json")
    ab = read(base / "baseline.json")
    arch = csv(base / "model_architecture.csv")
    groups = csv(base / "groups.csv")
    plan = read(PLAN)["plan"]
    audit = read(base / "dataset_audit.json")
    pred = t("best_frequency")
    p = t("paired_comparison")
    b = p.query("group=='Full' and checkpoint=='best_freq' and metric=='candidate'")
    device = t("parameter_metrics").query("checkpoint=='best_param' and group=='Full'")

    def avg(frame, keys=["variant"]):
        return frame.groupby(keys, as_index=False).mean(numeric_only=True)

    lines = ["# CTLE-RC 正则化与容量消融 · Phase 1", note["lead"]]
    add = lines.append

    def chart(file):
        add(f"![{file}](figures/{file}.png)")

    def tab(df, fields, headers):
        add(table(df, fields, headers))

    add("## 1　研究目的")
    add(
        "固定 CTLE-RC、O2_F1 和 4A+4B，在同一训练流程下检验残差分支 Dropout、AdamW 和网络宽度。首要指标为各随机种子按候选全频验证 RMSE 均值选出的最低值，再对三个种子取平均。参数恢复另按原始 Z-MSE 最低值选轮。两者并列时均取最早轮次。"
    )
    tab(
        s,
        "variant freq_best freq_seed_std param_best param_seed_std candidate_core freq_last freq_pct_rebound",
        "组 最佳全频dB 种子SD 最佳Z-MSE 种子SD 核心带dB 末轮dB 频响反弹%",
    )
    add("## 2　数据集及划分核查")
    add(
        f"数据版本 ctle-2.5.1。4,000 条训练、500 条验证、500 条开发测试。开发测试仅核对划分身份。只评价训练与验证，不使用 4C 和盲测。历史 200 个输入频点的逐点标准化器和冻结 GNN-01 第 47 轮的逐频输出变换均通过哈希检查。变换统计和网格复用 Run 26。验证集中保留原始 Numeric OP Fail 共 {int((~groups.numeric_op_pass).sum())} 条。每个种子的 300 轮 UID 顺序在 7 组间逐轮一致。"
    )
    add(
        "划分 SHA-256 为 `"
        + audit["source"]["signature"]["split_sha"]
        + "`。GNN 权重 SHA-256 为 `"
        + C["gnn"]
        + "`。训练和验证 UID、变换统计及来源详见 dataset_audit.json。"
    )
    add("## 3　R0 基准复现")
    add(
        f"种子 44 从头训练。初始权重、全部 300 轮历史非计时字段及三份检查点的模型、优化器、调度器和随机状态均与历史一致。首轮在线总损失 {ab['first_loss']:.8f}。第 44 轮频响最低 {ab['best_freq']:.8f} dB，第 30 轮参数最低 {ab['best_param']:.8f}，历史记录与任务估计的 0.440 有差别。末轮分别为 {ab['last_freq']:.8f} dB 和 {ab['last_param']:.8f}。"
    )
    add("## 4　七组网络与训练配置")
    cfg = pd.DataFrame(
        [
            dict(variant=v, **dict(zip(C["fields"], fields)))
            for v, fields in plan["config"]["variants"].items()
        ]
    )
    tab(
        cfg,
        "variant hidden_dim dropout optimizer weight_decay",
        "组 宽度 Dropout 优化器 衰减",
    )
    add(
        "200 点 dB 输入经线性层和 ReLU 进入五个残差块，首块为双 FastKAN 和 grouped attention，16 tokens、4 heads。保留 FastKAN 内部原有 LayerNorm、8 个高斯中心及基底分支。各块在 16 组 GroupNorm 后使用同一 Dropout，注意力内部为零。8 维线性输出中，W、L 保持线性，其余 6 个器件使用自然对数，按历史训练统计标准化。"
    )
    add(
        "每轮 125 个 32 条批次，训练 300 轮、37,500 次更新，余弦学习率从 1e−4 到 1e−6，轮末调度。Adam 与 AdamW 共用 β=(0.9,0.999)、ε=1e−8。AdamW 统一衰减全部 UniSize 参数。每组用种子 44、45、46。同宽度同种子初始权重一致。CPU 采样器按历史 256 维初始化后的状态开始，CUDA Dropout 使用独立随机流。"
    )
    add(
        "在线损失为混合参数 MSE + 0.026030223914314376 × 连续频响 MSE。训练频响支路只对解码的 SI 值执行连续包络截断，允许输入梯度穿过冻结代理。评估再按联合采样盒和网格选标准化位移最小的合法点。训练不量化。"
    )
    add("## 5　实际参数量与成本")
    x = arch.merge(s[["variant", "seconds_total", "seconds", "peak_mib"]], on="variant")
    x["mb"] = x.model_bytes / 2**20
    tab(
        x,
        "variant parameters mb peak_mib seconds seconds_total",
        "组 可训练参数 模型MiB 平均峰值MiB 平均秒 合计秒",
    )
    add(
        f"实际设备为 {audit['proxy']['runtime']['hardware']}。21 项训练计时合计 {s.seconds_total.sum() / 60:.2f} 分钟，包含固定权重评价和存盘，不含独立复核。模型大小按权重和持久缓冲区的字节数计算，不含优化器。显存是运行内 PyTorch 最大分配量，含代理。"
    )
    chart("06_capacity")
    add("## 6　参数恢复能力")
    add(
        "使用原始 SI 参数残差除以历史 AB 训练标准差。每个样本对八维等权，之后对样本取均值。Mixed 指原训练坐标中的 MSE。下表在参数最佳权重上汇总，最后两列为同一权重的频响。"
    )
    tab(
        avg(t("best_parameter")),
        "variant z_mse z_rmse mixed_mse mixed_rmse candidate candidate_core",
        "组 Z-MSE Z-RMSE Mixed-MSE Mixed-RMSE 全频dB 核心dB",
    )
    add(note["params"])
    chart("01_train_validation")
    add("## 7　全频和核心频段预测")
    add(
        "每条样本分别在全部 200 点和 10–40 GHz 含端点的频点上计算 dB RMSE，再取均值。Pooled 先合并样本和频点。分位数与最大值先逐种子计算再平均。主结果使用合法候选。完整统计含原始、连续、合法点及真实器件点，详见 tables/Full.csv。"
    )
    tab(
        avg(pred),
        "variant raw continuous candidate candidate_median candidate_p90 candidate_p95 candidate_p99 candidate_max candidate_pooled candidate_core",
        "组 原始 连续 候选 P50 P90 P95 P99 最大 Pooled 核心",
    )
    add(
        "同种子配对，差值为实验组减对照组，负值代表改善。胜率按同一 UID 在三个种子上的平均误差严格更低计算。使用共同索引对 500 个 UID 重采样 2,000 次，取百分位区间，三种子始终随 UID 一起抽取。"
    )
    tab(
        b,
        "variant baseline delta improve_pct low high win_pct seed_wins",
        "实验 对照 差值dB 改善% 95%下限 95%上限 UID胜率% 胜出种子数",
    )
    add(note["freq"])
    for n in ["02_train_validation", "03_validation_300", "03_validation_100"]:
        chart(n)
    add("## 8　频响达标率")
    add(
        "同时达标要求全频与核心带都不超过给定阈值。图示为各种子达标率及均值。三种子达标次数相加仅用于计数，同一 UID 重复出现三次，独立验证目标仍为 500。全部阈值、分母、各组相对同种子 R0 的百分点变化见 tables/success_rates.csv。"
    )
    suc = t("success_rates").query("group=='Full' and checkpoint=='best_freq'")
    st = suc.groupby(["variant", "band", "threshold"], as_index=False).agg(
        hits=("count", "sum"),
        n=("n", "sum"),
        pct=("pct", "mean"),
        delta_pp=("delta_pp", "mean"),
    )
    for band, cn in [("full", "全频"), ("core", "核心带"), ("both", "同时达标")]:
        add("### " + cn + " · 成功次数 / 总次数、比例与百分点变化")
        rows = []
        for v in VAR:
            z = st[(st.band == band) & (st.variant == v)]
            rows.append(
                [v]
                + [
                    f"{r.hits}/{r.n} · {r.pct:.1f}% ({r.delta_pp:+.1f})"
                    for r in z.itertuples()
                ]
            )
        tab(
            pd.DataFrame(rows, columns=list("vabcde")),
            "v a b c d e",
            "组 0.1dB 0.25dB 0.5dB 1dB 2dB",
        )
    chart("07_success")
    add("## 9　训练与验证曲线")
    add(
        "训练曲线来自每轮更新后关闭 Dropout 的全部 4,000 条固定权重重评。在线训练损失另存于 histories。图 1、2 用三种子的均值与样本标准差绘制，星号标记均值曲线的最低点。不同种子的最低点通常不在同一轮，因此图中最低值可能高于逐种子最低值的均值。未做平滑。"
    )
    add(note["curves"])
    add("## 10　泛化差距")
    add(
        "差距为固定权重验证误差减训练误差。最佳轮按各指标独立确定，表中每行是三个种子结果的平均。"
    )
    for tag, title in [("freq", "全频 dB"), ("param", "参数 Z-MSE")]:
        add("### " + title)
        fields = " ".join(
            tag + "_" + k
            for k in [
                "gap_best",
                "gap50",
                "gap100",
                "gap200",
                "gap300",
                "gap_tail20",
                "gap_tail50",
            ]
        )
        tab(
            s, "variant " + fields, "组 最佳轮 50轮 100轮 200轮 300轮 末20均值 末50均值"
        )
    chart("04_gap")
    add("## 11　过拟合反弹")
    add(
        "绝对回升量为末轮值减最佳值。相对反弹为回升量除以各自最佳值的百分比。末 20、50 轮指标使用窗口均值代替末轮。"
    )
    for tag, title in [("freq", "全频 dB"), ("param", "参数 Z-MSE")]:
        add("### " + title)
        fields = " ".join(
            tag + "_" + k
            for k in [
                "best",
                "train_last",
                "last",
                "abs_rebound",
                "pct_rebound",
                "pct_tail20",
                "pct_tail50",
                "within105",
            ]
        )
        tab(
            s,
            "variant " + fields,
            "组 最佳 末轮训练 末轮验证 回升量 反弹% 末20反弹% 末50反弹% 105%内轮数",
        )
    add(note["rebound"])
    chart("05_tail")
    add("## 12　多随机种子稳定性")
    tab(
        seed,
        "variant seed freq_best freq_epoch param_best param_epoch freq_std_tail20 freq_std_tail50 freq_within105 seconds",
        "组 种子 最佳dB 轮次 最佳Z-MSE 轮次 末20轮SD 末50轮SD 105%内轮数 秒",
    )
    add(
        "summary_by_variant.csv 对各项给出均值、样本标准差、最小值、最大值和中位数。tables/stability.csv 的最佳轮后斜率按每 100 轮最小二乘变化量计。配对区间衡量验证 UID 波动，不涵盖重新训练、选轮或七组筛选的不确定性。"
    )
    add(note["stability"])

    add("## 13　常规、困难与完整样本")
    add(
        f"严格复用历史 UID 和 GNN 真实器件点参考误差阈值 {groups.fence.iloc[0]:.6f} dB。Regular 有 480 条，Difficult 有 20 条。该分组反映代理拟合真值的难度。各子组按同一批 Full 选轮权重评价。"
    )
    tab(
        s,
        "variant freq_best Regular Difficult candidate_p95 candidate_max",
        "组 全部dB 常规dB 困难dB P95dB 最大dB",
    )
    add(note["hard"])
    chart("08_distribution")
    add("## 14　极端样本与影响分析")
    add(
        "分别对逐样本候选全频 RMSE 和原始 Z-RMSE 计算 Q3 + 1.5 IQR 以及中位数 + 3.5 × 1.4826 MAD 两个上界。敏感性表在同一检查点类型和指标下取所有组、所有种子的异常 UID 并集，同步排除。主表不删除样本。贡献按平方误差计算，Top 5 和 Top 10 均指样本个数。"
    )
    sensitivity = avg(
        t("sensitivity").query("checkpoint=='best_freq' and metric=='candidate'")
    )
    robust = avg(
        t("outlier_analysis").query("checkpoint=='best_freq' and metric=='candidate'")
    )
    tab(
        sensitivity.merge(
            robust[["variant", "top1_pct", "top5_pct", "top10_pct"]], on="variant"
        ),
        "variant retained full trimmed full_delta trimmed_delta top1_pct top5_pct top10_pct",
        "组 保留数 全部dB 筛后dB 完整差值 筛后差值 Top1% Top5% Top10%",
    )
    add(note["outliers"])
    add(
        "代表样本以三种子平均、最佳非基准组相对 R0 的频响变化选择。依次为最大改善、最大恶化、任一方误差最大、困难组内改善最多、最接近常规组基准中位数。多个标准可能命中同一 UID。"
    )
    tab(
        t("representative_cases"),
        "case sample_id difficulty variant control candidate delta reference",
        "类别 样本 难度 实验组 R0dB 实验dB 差值dB 真值点参考dB",
    )
    chart("10_cases")
    add("## 15　参数合法性")
    add(
        "下表为频响最佳轮。按至少一个坐标违规的样本比例计，0 至 1。越界为原始包络外，联合域外按所有合法采样盒判断。投影包含步长修正，距离用 AB 训练标准差换算后的欧氏距离。最后一列为投影后减连续频响误差。"
    )
    tab(
        avg(pred),
        "variant outside_uid joint_out nonpositive_uid clamp_uid offgrid_uid corrected_uid distance_z projection_db",
        "组 越界 联合域外 非正 截断 离网格 投影 距离 变化dB",
    )
    add(note["bounds"])
    add("## 16　RLF 与 CLF 恢复")
    add(
        "参数最佳轮，按未投影 SI 值相对真值计算。相对误差为绝对残差除以绝对真值。仅严格为零的真值不参与相对误差统计，物理量虽小但非零时仍按 SI 双精度使用原值。每个器件 Full 均有 500 条有效真值。"
    )
    z = avg(
        device[device.parameter.isin(["rlf_ohm", "clf_f"])], ["parameter", "variant"]
    )
    tab(
        z,
        "parameter variant r2 mae rmse median_rel_pct p90_rel_pct p95_rel_pct contribution_pct",
        "器件 组 R² MAE_SI RMSE_SI 中位相对% P90% P95% 贡献%",
    )
    add(note["weak"])
    chart("09_devices")
    add("## 17　限制与不确定性")
    add(
        "预测 RMSE 比较 GNN(候选) 与目标。真实器件点参考 RMSE 比较 GNN(真值) 与目标。候选真实 RMSE、候选位置的代理误差、候选 OP 均为 PENDING_SPECTRE。未对真实电路作验证。GNN 同时参与训练和模型选择，存在代理偏差。结果仅覆盖 CTLE-RC、三个种子、一份验证集。未验证开发测试和盲测泛化。"
    )
    add(
        "R3、R4 同时改变了优化器与衰减配置。AdamW 以 1 − lr × weight_decay 缩放。R3 最大单步衰减为 1e−8，FP32 系数舍入为 1。R4 首步系数实际为 0.9999998807907104，学习率降低后也可能舍入为 1。实测细节见 smoke.json 与 recheck.json。"
    )
    add("## 18　结论与下一阶段建议")
    for i, (q, ans) in enumerate(note["qa"], 1):
        add(f"**Q{i}　{q}**　{ans}")
    add("### 按目标推荐")
    for k, v in note["recommendations"].items():
        add("**" + k + "**　" + v)
    add("以上为验证集上的探索性建议。本阶段至此停止。")
    html(base, "\n\n".join(lines))
    f = base / "report.html"
    f.write_text(
        f.read_text(encoding="utf8").replace(
            "历史 AB 消融实验", "CTLE-RC · 正则化与容量消融"
        ),
        encoding="utf8",
    )


def deliver():
    from utils.io_tools import new_run

    for name in ["reg_stats.py", "oxf_stats.py", "reg_figures.py"]:
        shutil.copyfile(ROOT / name, BASE / name)
    shutil.copyfile(ROOT / "REG_README.md", BASE / "README.md")
    plan = read(PLAN)["plan"]
    for name in set(
        [
            *plan["code"],
            *plan["history_code"],
            "reg_report.py",
            "reg_check.py",
            "reg_findings.json",
            "oxf_report.py",
            "reg_stats.py",
            "oxf_stats.py",
            "reg_figures.py",
            "REG_README.md",
        ]
    ):
        f = BASE / "source" / name
        f.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / name, f)
    expected = {
        "Full": 63,
        "Difficult": 63,
        "Regular": 63,
        "success_rates": 2835,
        "parameter_metrics": 1512,
        "best_parameter": 21,
        "best_frequency": 21,
        "last_epoch": 21,
        "representative_cases": 5,
        "bootstrap": 3 * 3 * 4 * 10 * 4,
    }
    for name, n in expected.items():
        require(len(csv(BASE / "tables" / (name + ".csv"))) == n, name)
    frame = csv(BASE / "tables/per_uid_metrics.csv.gz")
    require(
        len(frame) == 31500
        and not frame.duplicated(["uid", "variant", "seed", "checkpoint"]).any(),
        "per-UID records",
    )
    require(
        len(list((BASE / "figures").glob("*.png"))) == 11
        and (BASE / "report.html").read_text(encoding="utf8").count("data:image/png")
        == 11,
        "plots",
    )
    files = sorted(
        f
        for f in BASE.rglob("*")
        if f.is_file()
        and f.name not in ["study.lock", "SHA256SUMS.txt"]
        and "__pycache__" not in f.parts
        and f.suffix not in [".tmp", ".pt"]
    )
    manifest = BASE / "SHA256SUMS.txt"
    manifest.write_text(
        "".join(f"{sha(p)}  {p.relative_to(BASE).as_posix()}\n" for p in files),
        encoding="utf8",
    )
    zipfile_path = BASE.parent / "reg01_review.zip"
    with zipfile.ZipFile(
        zipfile_path.with_suffix(".tmp"),
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=5,
    ) as z:
        for f in files + [manifest]:
            z.write(f, f.relative_to(BASE).as_posix())
    zipfile_path.with_suffix(".tmp").replace(zipfile_path)
    zipfile_path.with_suffix(".sha256").write_text(
        sha(zipfile_path) + "  " + zipfile_path.name + "\n"
    )
    check = new_run(ROOT / "results/smoke_tests" / C["task"] / "offline")
    with zipfile.ZipFile(zipfile_path) as z:
        require(z.testzip() is None, "ZIP")
        z.extractall(check)
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys,runpy;sys.path.insert(0,'.');runpy.run_path('reg_stats.py',run_name='__main__')",
        ],
        cwd=check,
        check=True,
    )
    atomic(
        BASE.parent / "delivery.json",
        dict(
            verified=now(),
            path=str(zipfile_path),
            files=len(files) + 1,
            check=str(check),
            bytes=zipfile_path.stat().st_size,
            sha=sha(zipfile_path),
        ),
    )
    print("Verified", zipfile_path, flush=True)


def export():
    rebuild(BASE, BASE)
    render(BASE)
    findings()
    deliver()
