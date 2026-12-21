"""Phase 1B: reproducible tables, research figures and review package."""

import shutil
import subprocess
import sys
import zipfile
from itertools import product

import pandas as pd

from dropout01 import (
    BASE,
    PREV,
    ROOT,
    C,
    atomic,
    csv,
    now,
    read,
    require,
    sha,
)
from dropout_figures import render
from dropout_stats import PAIRS, VAR, rebuild
from oxf_report import html, table
from utils.io_tools import new_run


def report():
    s = csv(BASE / "summary.csv")
    data = csv(BASE / "summary_by_seed.csv")

    def t(name):
        return csv(BASE / "tables" / (name + ".csv"))

    def avg(frame):
        return (
            frame.groupby("variant", as_index=False)
            .mean(numeric_only=True)
            .set_index("variant")
            .loc[VAR]
            .reset_index()
        )

    note = read(ROOT / "dropout_findings.json")
    check = read(BASE / "recheck.json")
    runs = csv(BASE / "run_index.csv")
    audit = read(BASE / "dataset_audit.json")
    lines = [
        "# CTLE-RC 的 Dropout 强度与双目标选轮",
        "UniSize Model B · Phase 1B · UNISIZE-AB-DROPOUT-01",
        note["lead"],
    ]
    add = lines.append

    def tab(frame, cols, names):
        add(table(frame, cols, names))

    def chart(n):
        (path,) = (BASE / "figures").glob(f"{n:02}_*.png")
        add(f"![图 {n}](figures/{path.name})")

    add("## 1　主要结果")
    add(
        "每组按各自种子在 500 条固定验证样本上选轮，再汇总三个种子。参数使用未投影原始器件 Z-MSE，频响使用合法候选对目标的逐样本全频 RMSE 均值（dB）。两个最佳值可以来自不同轮次，均取最早并列最低轮。核心带结果随频响最佳权重评价。"
    )
    tab(
        s,
        "variant dropout freq_best freq_seed_std param_best param_seed_std candidate_core freq_last freq_pct_rebound",
        "组 Dropout 最佳全频 频响SD 最佳参数 参数SD 核心带 末轮全频 反弹%",
    )
    add(note["main"])
    chart(1)
    chart(2)
    add("## 2　实验范围与可复现性")
    add(
        "R0、R1、D0 分别取 REG-01 的 R0、R1、R2 原始运行。D0 只计一次。复用前对照计划、输入、历史汇总、逐轮日志、逐 UID 预测和权重，严格重放 27 份主权重。D1 至 D4 使用相同种子 44、45、46 和相同初始化规则分别从头训练。只修改五个残差分支 GroupNorm 之后已有的 Dropout。注意力 Dropout 保持 0。预检验证实际丢弃率、CUDA Graph 随机掩码变化、梯度、优化器、冻结与恢复一致性。"
    )
    add(
        "CTLE-RC 只使用 Stage 4A+4B。4,000 条训练和 500 条验证，另 500 条开发测试只检查划分身份。不使用 4C、不访问盲测。原始输入变换、混合 Log 统计、器件顺序与步长、联合域、初始权重和 GNN-01 第 47 轮均按原实验验证。原始 Z-MSE 按 AB 训练标准差换算。W、L 保持线性，其余 6 个器件取自然对数。"
    )
    add(
        "模型为 200→256、5 个残差块、首块双 FastKAN、16 tokens、4 heads、16 组 GroupNorm 和 8 维线性输出。Adam，零衰减，批量 32，300 轮，每轮 125 次更新，余弦学习率 1e−4 到 1e−6。训练损失为混合参数 MSE + 0.026030223914314376 × 连续全频 MSE。训练中只做连续截断，候选评价再用联合盒和网格投影。同种子的初始权重、每轮采样顺序、随机状态和学习率均一致。"
    )
    add(
        f"新增 12 项共 450,000 次更新，训练合计 {runs.loc[runs.origin == 'NEW', 'seconds'].sum() / 60:.2f} 分钟，含评价与保存。设备为 {audit['proxy']['runtime']['hardware']}。一共复核 63 份主检查点，其中 36 份为新增。原始文件和 SHA-256 记录见 plan.json、dataset_audit.json、run_index.csv、recheck.json。"
    )
    tab(
        data,
        "variant seed seconds freq_best freq_epoch param_best param_epoch freq_gap300 param_gap300",
        "组 种子 耗时秒 最佳dB 频响轮 最佳Z-MSE 参数轮 末轮频响差距 末轮参数差距",
    )
    add("## 3　频响、阈值与越界风险")
    add(
        "全频覆盖历史 200 点，核心带含 10–40 GHz 两个端点。Pooled 是先合并样本和频点计算的 RMSE。分位数与最大值分别逐种子计算后平均。raw、continuous、candidate 对应未投影、连续截断和合法候选，单列且不混用。"
    )
    tab(
        avg(t("best_frequency")),
        "variant raw continuous candidate candidate_median candidate_p90 candidate_p95 candidate_p99 candidate_max candidate_pooled",
        "组 原始 连续 候选 P50 P90 P95 P99 最大 Pooled",
    )
    add(
        "按同一权重逐样本判断达标。下表为三个种子的平均百分率，双达标要求两个频段同时通过。完整结果包括 0.1、0.25、0.5、1、2 dB、每次分子与分母、相对 R0 及 D0 的百分点差，见 tables/success_rates.csv。"
    )
    tab(
        avg(t("best_frequency")),
        "variant full_0.25_pct full_0.5_pct core_0.25_pct core_0.5_pct both_0.25_pct both_0.5_pct",
        "组 全频0.25 全频0.5 核心0.25 核心0.5 双0.25 双0.5",
    )
    chart(6)
    add(
        "下表在频响最佳权重上按样本统计比例（0–1）。至少一个坐标违规即计入分子。距离为原始训练标准差归一化后的欧氏位移，变化为候选减连续的预测误差。原始输出越界时直接送入代理仅作诊断。"
    )
    tab(
        avg(t("best_frequency")),
        "variant outside_uid joint_out nonpositive_uid clamp_uid offgrid_uid corrected_uid distance_z projection_db",
        "组 包络外 联合域外 非正 截断 离网格 投影 距离 变化dB",
    )
    add(note["bounds"])
    chart(7)
    add("## 4　过拟合、稳定性与收敛")
    add(
        "差距等于验证误差减轮末同一权重的全训练集误差。两边均关闭 Dropout，在线损失单独保留。相对反弹为（末轮 ÷ 最佳 − 1）× 100%。末 20 和 50 轮另用窗口均值。图中曲线没有平滑，星号为均值曲线最低点，区别于逐种子最低值的平均。"
    )
    for key, label in [("freq", "全频 dB"), ("param", "参数 Z-MSE")]:
        add("### " + label)
        tab(
            s,
            "variant "
            + " ".join(
                key + "_" + k
                for k in [
                    "epoch",
                    "train_last",
                    "last",
                    "gap_best",
                    "gap300",
                    "gap_tail50",
                    "abs_rebound",
                    "pct_rebound",
                    "pct_tail50",
                    "std_tail50",
                    "within105",
                ]
            ),
            "组 最佳轮 末轮训练 末轮验证 最佳差距 末轮差距 末50差距 回升量 反弹% 末50反弹% 末50SD 105%内轮数",
        )
    add(note["fit"])
    cv = t("convergence")
    add(
        "若最佳轮 ≥250，末 50 轮最小二乘斜率为负且最后 10 轮均值低于该窗口前 10 轮，标记为可能仍未收敛。该标记只作诊断。下表的斜率按每 50 轮折算，差值为末 10 轮减第 251–260 轮。"
    )
    sub = cv[
        (cv.metric == "freq")
        & (cv.variant.isin(["D3", "D4"]) | cv.possible_unconverged)
    ].copy()
    sub["slope"] = 50 * sub.slope50
    tab(
        sub,
        "variant seed epoch first105 slope delta10 possible_unconverged",
        "组 种子 最佳轮 首入105% 斜率dB 差值dB 可能未收敛",
    )
    add(note["convergence"])
    for i in [3, 4, 5, 8, 9, 10]:
        chart(i)
    add("## 5　参数与频响的分化")
    add(
        "固定从 best_param 到 best_freq 做差。若频响最佳轮更早，差值方向仍然不变。下表中 P 指参数最佳，F 指频响最佳。每个 UID 按原始 Z-MSE 和候选全频误差的变化分类，任一指标完全相等时另记平局。"
    )
    div = avg(t("parameter_frequency_divergence"))
    tab(
        div,
        "variant distance z_at_param z_at_freq z_delta freq_at_param freq_at_freq freq_delta oob_change_pp",
        "组 轮次距离 P参数 F参数 参数变化 P频响 F频响 频响变化 越界变化百分点",
    )
    tab(
        div,
        "variant both_better param_worse_freq_better param_better_freq_worse both_worse tie",
        "组 双改善 参数恶化频响改善 参数改善频响恶化 双恶化 平局",
    )
    add(
        "各列为每个种子平均样本数，合计 500。逐样本变化和分类见 divergence_by_uid.csv.gz。下表在每组内先平均三个种子的器件标准化平方误差增量，再除以全器件净增量。允许负贡献。"
    )
    dd = t("divergence_by_device")
    pivot = dd.groupby(["variant", "parameter"]).z2_delta.mean().unstack().loc[VAR]
    pc = pivot.div(pivot.sum(axis=1), axis=0) * 100
    pc["weak"] = pc.rlf_ohm + pc.clf_f
    tab(
        pc.reset_index(),
        "variant w_finger_m l_m rl_ohm rs_ohm cs_f ibias_a rlf_ohm clf_f weak",
        "组 W L RL RS CS Ibias RLF CLF 后两项合计%",
    )
    add(note["split"])
    chart(11)
    chart(14)
    add("## 6　Pareto 前沿与折中检查点")
    add(
        "每次训练独立计算 300 轮的双目标非支配集。若另一轮两项均不差且至少一项更优，则当前轮被支配。A、B 在参数误差不超过最低值的 105%、110% 下最小化频响。C、D 对频响加相同上限再最小化参数。并列时先按另一目标，再选较早轮。规则不改变训练或主指标。"
    )
    trade = t("tradeoff_checkpoints")
    a = trade.pivot_table(
        index="variant", columns="rule", values=["z_mse", "frequency"]
    ).loc[VAR]
    a.columns = [v + "_" + k for v, k in a.columns]
    tab(
        a.reset_index(),
        "variant "
        + " ".join(v + "_" + k for k in "ABCD" for v in ["z_mse", "frequency"]),
        "组 A参数 A频响 B参数 B频响 C参数 C频响 D参数 D频响",
    )
    add(
        f"新增 12 项的 48 个折中选择全部有已验证权重。多条规则可对应同一文件。历史 36 个选择中有 {check['historical_tradeoff_log_only']} 个仅有日志，明确标记 LOG_ONLY。完整轮次、两项代价和相对权重路径见 tables/tradeoff_checkpoints.csv。"
    )
    add(note["pareto"])
    chart(12)
    chart(15)

    add("## 7　困难组、异常值及稳健性")
    add(
        "沿用 REG-01 的冻结分组，真实器件点的 GNN 参考误差用于衡量代理拟合难度。480 条 Regular 与 20 条 Difficult 共同构成 500 条 Full。困难样本没有参与任何单独选轮。"
    )
    hard = avg(t("Difficult").query("checkpoint=='best_freq'"))
    comp = s.merge(
        hard[["variant", "candidate_p95", "candidate_max", "full_0.5_pct"]].rename(
            columns={
                "candidate_p95": "hard95",
                "candidate_max": "hardmax",
                "full_0.5_pct": "hardhit",
            }
        ),
        on="variant",
    )
    tab(
        comp,
        "variant freq_best Regular Difficult hard95 hardmax hardhit",
        "组 全部 常规 困难 困难P95 困难最大 困难0.5达标%",
    )
    robust = avg(
        t("outlier_analysis").query("checkpoint=='best_freq' and metric=='candidate'")
    )
    sens = avg(
        t("sensitivity").query("checkpoint=='best_freq' and metric=='candidate'")
    )
    add(
        "对候选全频 RMSE 和参数 Z-RMSE 分别计算 Q3 + 1.5 IQR 及中位数 + 3.5 × 1.4826 MAD 上界。在同一检查点类型和误差指标内，对全部方案和种子取异常 UID 并集进行同步剔除。筛后只用于敏感性分析。Top 1、5、10 为相应数量样本的平方误差占比。"
    )
    tab(
        robust.merge(
            sens[["variant", "retained", "trimmed", "loo_min", "loo_max"]], on="variant"
        ),
        "variant iqr_count mad_count top1_pct top5_pct top10_pct retained trimmed loo_min loo_max",
        "组 IQR数 MAD数 Top1% Top5% Top10% 保留数 筛后均值 对R0留一最小 对R0留一最大",
    )
    add(note["hard"])
    chart(13)
    add("## 8　配对比较与证据边界")
    add(
        "以同一验证 UID 的三个种子为一组，按 UID 有放回重采样 2,000 次。差值为实验减对照。改善百分比按对照均值作分母。逐 UID 胜率以三个种子平均误差严格更低为准。分组内共享抽样索引。下表为频响最佳的合法候选全频均值。各组、三个检查点及单个种子的结果见 bootstrap.csv。"
    )
    paired = t("paired_comparison").query(
        "checkpoint=='best_freq' and group=='Full' and metric=='candidate'"
    )
    tab(
        paired,
        "variant baseline delta improve_pct low high win_pct seed_wins seed_delta_std",
        "实验 对照 差值dB 改善% 95%下限 95%上限 UID胜率% 胜出种子数 差值种子SD",
    )
    add(
        "区间只反映验证 UID 波动。训练种子差异另列样本标准差，未计选轮与多方案筛选偏差。三种子和同一验证集只支持本设置内的探索性结论。频响预测 RMSE 是 GNN(候选器件) 对目标。真实器件点参考 RMSE 是 GNN(真实器件) 对目标。未运行 Spectre，候选真实 RMSE、候选位置代理误差以及候选 OP 均标为 PENDING_SPECTRE。"
    )
    add("## 9　研究问题与建议")
    for i, (q, a) in enumerate(note["qa"], 1):
        add(f"**{i}. {q}**　{a}")
    add(
        "本阶段仅评估 CTLE-RC，未扩展拓扑、修改注册表或上传文件。复核与上传说明见 README.md 和 upload_manifest.txt。"
    )
    html(BASE, "\n\n".join(lines))
    f = BASE / "report.html"
    f.write_text(
        f.read_text(encoding="utf8").replace(
            "历史 AB 消融实验", "CTLE-RC · Dropout 强度探索"
        ),
        encoding="utf8",
    )


def audit_git():
    paths = sorted((BASE / "histories").glob("*.csv"))
    require(len(paths) == 21, "histories")

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=ROOT, text=True, capture_output=True, encoding="utf8"
        )

    def rel(p):
        return p.relative_to(ROOT).as_posix()

    audit = []
    for path in paths:
        check = git("check-ignore", "--no-index", "-v", "--", rel(path))
        tracked = git("ls-files", "--error-unmatch", "--", rel(path))
        status = git("status", "--porcelain", "--untracked-files=all", "--", rel(path))
        require(
            check.returncode == 1
            and tracked.returncode in [0, 1]
            and status.returncode == 0,
            "git audit " + str(path),
        )
        audit.append(
            dict(
                file=rel(path),
                check_ignore=check.returncode,
                ignored=False,
                tracked=tracked.returncode == 0,
                git_status=status.stdout.strip(),
                rows=len(csv(path)),
                sha256=sha(path),
            )
        )
    atomic(BASE / "git_audit.csv", pd.DataFrame(audit))


def deliver():
    from reg_stats import RULES, SEEDS

    code = [
        "dropout01.py",
        "dropout_select.py",
        "dropout_check.py",
        "dropout_stats.py",
        "dropout_figures.py",
        "dropout_report.py",
        "dropout_findings.json",
        "DROPOUT_README.md",
        "configs/dropout01.json",
        "reg_stats.py",
        "oxf_stats.py",
        "oxf_report.py",
    ]
    prior = read(PREV / "plan.json")["plan"]
    for name in set([*code, *prior["code"], *prior["history_code"]]):
        target = BASE / "source" / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / name, target)
    for name in [
        "dropout_stats.py",
        "dropout_select.py",
        "dropout_figures.py",
        "reg_stats.py",
        "oxf_stats.py",
    ]:
        shutil.copyfile(ROOT / name, BASE / name)
    shutil.copyfile(ROOT / "DROPOUT_README.md", BASE / "README.md")
    checks = read(BASE / "recheck.json")
    for path, h in checks["files"].items():
        require(sha(BASE / path) == h, path)
    t = BASE / "tables"
    boot = csv(t / "bootstrap.csv")
    keys = set(
        product(
            ["Full", "Regular", "Difficult"],
            RULES,
            ["candidate", "candidate_core", "z_mse", "mixed_mse"],
            PAIRS,
            [*map(str, SEEDS), "Mean"],
        )
    )
    require(
        len(boot) == len(keys)
        and keys
        == {
            (r.group, r.checkpoint, r.metric, (r.variant, r.baseline), str(r.seed))
            for r in boot.itertuples()
        },
        "comparisons",
    )
    for f, n in [
        ("success_rates.csv", 2835),
        ("parameter_metrics.csv", 1512),
        ("tradeoff_checkpoints.csv", 147),
        ("divergence_by_uid.csv.gz", 10500),
        ("per_uid_metrics.csv.gz", 31500),
    ]:
        require(len(csv(t / f)) == n, f)
    plots = list((BASE / "figures").glob("*.png"))
    require(
        len(plots) == 15
        and all((BASE / "figures/data" / (p.stem + ".csv")).exists() for p in plots)
        and (BASE / "report.html").read_text(encoding="utf8").count("data:image/png")
        == 15,
        "plots",
    )
    audit_git()
    manifest = BASE / "upload_manifest.txt"
    sums = BASE / "SHA256SUMS.txt"
    files = sorted(
        f
        for f in BASE.rglob("*")
        if f.is_file()
        and "__pycache__" not in f.parts
        and f not in [manifest, sums]
        and f.name != "study.lock"
        and f.suffix not in [".tmp", ".pt", ".pyc"]
    )
    rel = lambda p: p.relative_to(BASE).as_posix()
    manifest.write_text(
        "".join(rel(p) + "\n" for p in files + [manifest, sums]), encoding="utf8"
    )
    files.append(manifest)
    sums.write_text(
        "".join(sha(p) + "  " + rel(p) + "\n" for p in files), encoding="utf8"
    )
    files.append(sums)
    bundle = BASE.parent / "dropout01_review.zip"
    with zipfile.ZipFile(
        bundle.with_suffix(".tmp"),
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=5,
    ) as z:
        for f in files:
            z.write(f, rel(f))
    bundle.with_suffix(".tmp").replace(bundle)
    bundle.with_suffix(".sha256").write_text(sha(bundle) + "  " + bundle.name + "\n")
    check = new_run(ROOT / "results/smoke_tests" / C["task"] / "offline")
    with zipfile.ZipFile(bundle) as z:
        require(z.testzip() is None, "ZIP")
        z.extractall(check)
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            "import sys,runpy;sys.path.insert(0,'.');runpy.run_path('dropout_stats.py',run_name='__main__')",
        ],
        cwd=check,
        check=True,
    )
    atomic(
        BASE.parent / "delivery.json",
        dict(
            verified=now(),
            check=str(check),
            sha=sha(bundle),
            bytes=bundle.stat().st_size,
            files=len(files),
        ),
    )
    print("Verified", bundle, flush=True)


def export():
    rebuild(BASE, BASE)
    render(BASE)
    report()
    deliver()
