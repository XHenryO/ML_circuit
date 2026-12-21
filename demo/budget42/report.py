"""Generate study report from the reviewed run. Interpretations are run-specific."""
import sys
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from budget42.run import ROOT,REPORT,REF,DIR,B,METHODS,T,csv,jread,write,sha,ensure
from budget42.analysis import TAB,CASES,ORDER,KEY
from budget42.plots import FIG,PAIRS


def txt(v):
    if pd.isna(v):
        return "—"
    if isinstance(v,(float,np.floating)):
        return f"{v:.5f}" if not v or abs(v)>=.0001 else f"{v:.3g}"
    return str(v).replace("|","\\|")


def md(d,cols,names):
    if isinstance(cols,str):
        cols=cols.split()
    names=names.split()
    ensure(len(names)==len(cols),str(cols))
    return "\n".join(["| "+" | ".join(names)+" |","|"+"---|"*len(names)]+
          ["| "+" | ".join(map(txt,row))+" |" for row in d[cols].itertuples(index=False,name=None)])


def matrix(x,key):
    p=x.pivot(index=["method","boundary"],columns="budget",values=key).loc[PAIRS].reset_index()
    return md(p,["method","boundary",*T],"方法 边界 200步 500步 1000步 2000步")


def plot(k):
    p=next(FIG.glob(k+"_*.png"))
    return f"![{p.stem}](figures/{p.name})\n\n[矢量 PDF](figures/{p.stem}.pdf)"


def overview():
    return """## 决策摘要与十四项回答

以下数量以 Regular 32 个目标为主。所有精度与达标率仅指冻结 GNN 对候选的预测。推荐保留两种用途不同的预算。

1. **随机起点的收益。** 200→2000 步，B1 从 0.26841 降至 0.13855 dB，减少 0.12985 dB（48.38%）。B2 从 0.24403 降至 0.12848，减少 0.11555 dB（47.35%）。两种边界各 32/32 条均改善超过 0.001 dB。
2. **近邻起点的收益。** NN_GNN B1 减少 0.00409 dB（3.19%），B2 减少 0.00514 dB（4.01%）。二者都有部分目标在增加预算后变差。
3. **随机 2000 对近邻 200。** B2 的均值为 0.12848 对 0.12838 dB，随机高 0.00010，配对 95% 区间 [−0.00256, 0.00274]，可称接近，未作等效性检验。B1 仍高 0.01035 dB，区间 [0.00079, 0.02342]。
4. **同为 2000。** 随机在 B1 高 0.01444 dB，B2 高 0.00524 dB，区间分别为 [0.00462, 0.02771] 和 [0.00224, 0.00862]。在 B2 近邻胜 24、随机胜 5、近似平 3。
5. **近邻价值。** B2 双 0.25 dB 连续首次达标的起点中，近邻中位 13 步，随机 298.5 步。2000 步三起点量化 RMSE 的目标内标准差均值为 0.0066 对 0.0315 dB。近邻更快、跨起点更稳定，也保留小幅精度优势。它并不保证更少触边或更好训练支持。
6. **随机优选 B2。** 2000 步 B2 比 B1 低 0.01008 dB，配对区间 [0.00090, 0.02319]。但风险标记由 B1 的 1/32 增到 B2 的 6/32。对低支持候选须单独核验。
7. **近邻默认 B1。** 2000 步 B2 比 B1 仅低 0.00088 dB，差值区间跨零，风险从 1/32 增至 7/32。追求严格预测阈值可另看 B2 的 1000 步。
8. **边际收益。** 200 步是首个正式预算。随后三段随机 B1 依次减少 0.09294、0.02296、0.01396 dB，B2 减少 0.08474、0.01841、0.01241。近邻 B1 减少 0.00282、0.00103、0.00024，B2 减少 0.00362、0.00137、0.00015。
9. **拓扑稳定性。** 随机 B2 最后一段 SD 仍降 0.00439，IND、RC、Path 仍降 0.01399、0.01398、0.01727 dB。SD 可把 1000 步作为较宽松稳定点，另三者优先 2000 步，尚不能确认充分收敛。近邻在 SD 约 500、其余三者约 1000 步后均值变化小于 0.001 dB。
10. **可改善的异常。** RC_4C_D_001651 的随机 B2 从 2.8114 降至 0.2458 dB，核心 0.1168 dB。两条重点 IND 随机 B2 分别从 0.5421、0.5546 降至 0.1376、0.1700 dB。
11. **仍需追查。** 同一 RC 目标在随机 B1 保持 9.3043 dB，Adam 累计位移阻断 92.91%。MP_4A_000767 与 PATH_4C_D_001218 的随机 B2 到 2000 步仍为 2.5589、1.4799 dB。应检查边界、低频代理误差、训练支持及辅路偏置梯度。
12. **外推风险因条件而异。** Full 随机 B2 标记数从 10/40 变为 9/40，近邻 B2 从 3/40 升到 11/40。Regular 随机 B2 新增双 0.25 dB 达标 9 条，其中 2 条有风险。不能仅凭均值下降断言更可靠。
13. **预算选择。** 随机默认 B2 2000 步，单目标三起点平均约 2.86 秒。预算紧张可选 1000 步，约 1.47 秒，双 0.25 dB 同为 31/32，但双 0.1 dB 从 9/32 降至 6/32。近邻默认 B1 500 步，约 0.78 秒，双 0.1 dB 为 10/32。提高到 1000 步约 1.51 秒，有 11/32 达标。若仅要求双 0.25 dB，200 步已有 31/32 且约 0.34 秒。
14. **建议后续 Spectre 配对验证。** 第一优先 NN_GNN B1 500 与 Random_GNN B2 2000，分别代表低支持风险和随机长预算。加 NN_GNN B2 1000 作严格阈值对照（双 0.1 dB 12/32，风险 7/32）。异常层另保留 RC 随机 B1 与 B2、两例 Path 的 200 和 2000 步。按同 UID 比较，保留风险与无风险两层。未在本轮执行仿真。

所有新候选的实际电路误差、代理对同候选的误差、OP 与功耗统一为 PENDING_SPECTRE。单次初始化清单、冻结代理和有限预算无法确定全局最优能力或真实物理收敛。"""


def cases(run,focus):
    notes={
        "RC_4C_D_001651":"随机 B1 的低频误差在 2000 步仍为 11.49 dB。持续触壁且 92.91% 提议位移被阻断。随机 B2 在 500、1000、2000 步依次降至 0.5796、0.3047、0.2458 dB，K20 从 0.2208 降至 0.1943。近邻 B2 后期改选槽 1，支持风险需要复核。增加预算仅在放宽边界后有效。",
        "MP_4A_000767":"随机 B2 的增益主要在 500 步前，低频末值 3.0140 dB。最近距离 0.1895→0.1912，但 K20 由 0.2724 降到 0.2628，两项支持指标方向不同，仍在稀疏区。近邻 B2 约 2.578 dB，后期位移阻断约 96%。",
        "PATH_4C_D_001218":"随机 B2 从 1.7015 降至 1.4799 dB，低频从 1.4373 降至 1.1730 dB，最近距离从 0.1990 升至 0.2060，K20 从 0.2416 升至 0.2673。最后切换至槽 3，仍处于稀疏区。近邻 B2 的 500 步优于 2000 步。",
        "IND_4C_D_001279":"随机 B2 在 500 步已经低于 0.25 dB，2000 步接近近邻的 0.1339 dB。原高误差随预算改善。",
        "IND_4C_D_001463":"随机 B2 在后半段仍下降。近邻 B2 却由 0.1519 增至 0.1551 dB，更多迭代未带来单调的量化全带收益。",
        "IND_4C_D_003195":"本轮额外筛出，Regular 核心频段平方误差最高占比约 27.17%。随机 B2 的 500 步全带为 0.1815，2000 步为 0.1850 dB。单项核心带高占比不足以判定物理失败。",
        "MP_4B_001379":"随机 B2 由 0.5040 降至 0.2849 dB，与近邻 B2 的 0.2835 dB 接近，两者仍未满足全带 0.25 dB。"}
    links=[]
    for name in focus:
        path=CASES/name
        d=csv(path/"candidates.csv")
        d["blocked_pct"]=100*d.blocked_ratio
        d["label"]=d.method.str.split("_").str[0]+" "+d.boundary
        lines=[f"# {name}",d.target_uid.iloc[0],notes[name],
               "全带、核心、低频与量化变化均为 dB。量化变化为量化后减连续最佳。触壁为量化终值，向外为末 20 步同一维持续向外。阻断按累计绝对位移，训练距离为归一化 RMS。风险只在选优后标记。",
               md(d,"label budget start best_iteration rmse core lf quantization_db quant_hit persistent blocked_pct nearest k20 risk",
                  "条件 步数 槽 最优步 全带 核心 低频 量化Δ 触壁 向外 阻断% 最近 K20 风险"),
               "[三起点](starts.csv) · [逐器件上下界、梯度、截断与位移](devices.csv) · [候选](candidates.csv)"]
        for stem,title in [("response","量化预测及目标"),("loss","连续损失"),("parameters","逐器件 SI 参数轨迹")]:
            lines.extend([f"## {title}",f"![{title}]({stem}.png)",f"[PDF]({stem}.pdf)"])
        lines.append("器件图中起点 1、2、3 分别为砖红、金黄、深蓝。新候选全部为 PENDING_SPECTRE。")
        (path/"report.md").write_text("\n\n".join(lines),encoding="utf8")
        links.append(f"- [{name}](cases/{name}/report.md)　"+notes[name])
    return "\n".join(links)

def report(run):
    check=jread(run/"verification.json")
    info=jread(REPORT/"analysis_summary.json")
    ensure(info["run_id"]==run.name=="run_20261220T160139Z","Interpretations require review for a different run")
    summary=csv(TAB/"summary.csv")
    win=summary[summary.level=="winner"]
    s=win[win.topology=="All"].copy()
    a=s[s.scope=="Regular"].copy()
    paired=csv(TAB/"paired.csv")
    pairs=paired[(paired.level=="winner")&(paired.scope=="Regular")&(paired.metric=="rmse")&(paired.topology=="All")]
    gains=pairs[pairs.kind=="budget"].copy()
    gains["stage"]=gains.left.astype(str)+"→"+gains.right.astype(str)
    cross=pairs[pairs.kind.isin(["method","cross"])].copy()
    cross["core_gap"]=paired.loc[paired.index.isin(cross.index+1),"gain"].to_numpy()
    ensure((paired.loc[cross.index+1,"metric"]=="core").all(),"core comparison")
    rates=csv(TAB/"predicted_pass_rates.csv")
    dual=rates[(rates.level=="winner")&(rates.topology=="All")&(rates.band=="both")]
    focus=info["cases"]
    links=cases(run,focus)
    header=f"""# Step 4A.2　增加逆向优化迭代能否弥补随机初始化的差距

运行 {run.name}　·　GNN-ABC-01 第 51 轮　·　640 个量化候选全部待物理验证

**先看完整性与异常。** 480 条轨迹共 960,000 次更新和 960,480 个状态，全部通过 Adam 递推、投影、前缀最优与量化复算。200 步的 160 个胜出槽全部与历史相同，1 个候选出现超容差数值偏差，未替换。Full 中 RC_4C_D_001651 的单目标平方误差贡献最高 85.31%，MP_4A_000767 最高 69.75%。以下主要判断采用预先固定的 32 个常规目标，Full 用于保留风险。仅指 GNN 预测误差。

## Regular 32 个目标的平均全频预测 RMSE（dB）

{matrix(a,'rmse')}

**建议。** 低成本默认 NN_GNN B1 500 步。允许充分搜索时用 Random_GNN B2 2000 步作对照。两者达成双 0.25 dB 的目标均为 31/32，风险标记分别为 1/32 与 6/32。"""
    short=header+"\n\n"+overview()+"\n\n[完整报告](report.md) · [明细](tables/summary.csv) · [异常个案](cases/)\n"
    (REPORT/"executive_summary.md").write_text(short,encoding="utf8")
    text=[header,"[决策摘要](executive_summary.md) · [核验](verification.json) · [预测达标表](tables/predicted_pass_rates.csv) · [候选清单](../../results/inverse/STEP4A_2/"+run.name+"/candidate_manifest.json)",
          plot("01"),overview(),"""## 一　实验身份与复现边界

仅改变迭代预算。Step 4A 原始 40 个 Validation 目标及曲线、两种方法各三起点的 UID、SI 值和顺序逐一匹配。每拓扑 6 Core、2 Ordinary、2 Difficult，前两类为 Regular。未重新抽样、检索、训练或访问开发测试、盲测。B0 仅作历史参照，Regular 的随机和近邻均值分别为 1.8350、0.1601 dB。没有运行 B0 或 Spectre。

模型 SHA-256 为 a94700888289f2f940653f04fcef0778f1f6becb62a8d879f8bb9fc9a929cadc。沿用 200 点原始幅频、同一组 Train Scaler、同一图与共享器件映射。冻结 GNN，只有 z 参与 Adam 更新，seed 42、固定学习率 0.01，其余默认。三起点由原 predict 的 vmap 并行。仅捕获固定拓扑前后向计算图，Adam 步和截断保持原语义。各目标仅用原始目标幅度参与损失。

B1 为 Stage 和组配置与同组合格训练极值的交集。B2 使用拓扑设计范围，并对 RC 统一放宽 RLF 到 125–1000 Ω、CLF 到 10–120 fF。两者均取消局部半径。保持原组内线性或自然对数坐标 c=offset+span×z。B2 边界反算至原 z，可在 [0,1] 外。即使 B2 物理边界相同，起点间 span 仍不同，0.01 坐标步对应的物理变化也不同。结果包含起点及其坐标尺度的共同作用。

每条轨迹从 0 连续更新到 2000，保留完整历史。每个 T 只取 0 至 T 的最早连续最低 L，其中 L=0.5×全频 MSE+0.5×核心 MSE。对三个连续最优点分别以 10 nm 宽、1 nm 长的原格点规则和连续量 15 位有效数字量化后重新前向。选取量化 L 最低者，平局优先原槽号。各预算可以换槽，未回写离散值。加权 RMSE 为 √L，全带 100 kHz–100 GHz，核心为 10–40 GHz 含端点的 20 个频点，低频为 100 kHz–100 MHz。先逐目标开方再取算术均值。池化为单目标 RMSE 的平方均值开根。

### 200 步的复现例外

16 个小批次对照通过。初次启动的图常量在测试后被释放，首个正式批次前发生 CUDA 索引错误。保留常量引用并增加回收后检查，失败运行 run_20261220T160025Z 没有提交任何批次。正式运行独立新建。下表为正式批次相对 Step 4A.1 的绝对偏差，量化参数为相对偏差。"""]
    diagnostics=[]
    for k,v in check["starts"].items():
        w=check["winners"].get(k,{})
        diagnostics.append(dict(metric=k,tol=v["tol"],maximum=v["max"],over=v["count"],win=w.get("max"),n=w.get("count")))
    text.extend([md(pd.DataFrame(diagnostics),"metric tol maximum over win n","指标 容差 起点最大差 超差/480 胜者最大差 超差/160"),
       f"""所有起点、槽位和上下界完全匹配。3 条起点轨迹的最优步发生变化，最大偏移 22 步。唯一跨容差候选为 RC_4C_D_001651 的 NN_GNN B2 槽 3，最优步同为 200。历史与本次连续宽度为 2.066477 和 2.063563 µm，长度为 66.475 和 66.611 nm，恰好跨过两个舍入分界，量化由 2.07 µm、66 nm 变成 2.06 µm、67 nm。其全频误差从历史 0.181450 变为 0.179824 dB，逐点最大差 0.020640 dB。保留本次 200 步真实输出。

对超差批次用原未捕获路径复核，原路径与旧归档该起点量化曲线最大差约 0.000005 dB。对超差及步号变化的 4 批次，逐一固定历史与当前的 201 个坐标，复算频响和梯度，最大差为 1.10×10⁻⁵ dB、3.86×10⁻⁵。与 CUDA 微小数值差经迭代累积、再跨量化分界的解释一致。不能声称逐位复现。此例属于 Difficult，不影响 Regular。Full 的 NN B2 第 200 步均值与历史差 −0.000041 dB。C37 与 D_clean 均同步排除此例。所有原始核验见结果目录的 reproduction_starts、reproduction_winners、fixed_input_replay、prefix_replay 四份 CSV。

由每步梯度重算 Adam 的一阶与二阶动量和提议 z，最大差 {check["max_adam_error"]:.3g}，投影后一致。所有状态按两频段重算的最大损失差 {check["max_loss_error"]:.3g} dB²。每个起点连续历史最优均单调不增。""",
       "## 二　冻结分层与预测精度"])
    for g in ORDER:
        d=s[s.scope==g]
        u=dual[dual.scope==g].copy()
        u["pass"]=u.apply(lambda r:f"{int(r.passed)}/{int(r.n)} ({r.pct:.1f}%)",axis=1)
        pp=u.pivot(index=KEY,columns="threshold_db",values="pass").reset_index()
        text.extend([f"### {g}　n={int(d.n.iloc[0])}，平均全带 RMSE（dB）",matrix(d,"rmse"),
                     "平均核心 RMSE（dB）",matrix(d,"core"),
                     md(d,"method boundary budget weighted rmse_median rmse_p90 rmse_p95 rmse_max mae peak_abs pooled",
                          "方法 边界 步 加权 中位 P90 P95 最差RMSE MAE 最大点差 池化"),
                     "GNN Predicted Pass Rate，要求全频和核心同时达标。全频单独、核心单独、各拓扑和全起点计数见 predicted_pass_rates.csv。",
                     md(pp,[*KEY,.1,.25,.5,1.,2.],"方法 边界 步 0.1dB 0.25dB 0.5dB 1dB 2dB")])
    text.extend([plot("03"),plot("04"),"""## 三　异常筛查与同步排除

在每个方法、边界、预算及分层内，分别对全带、核心、加权 RMSE 和其 log10 值计算上界 Q3+1.5 IQR、修正 Z=0.67449×(x−中位数)/MAD，Z>3.5 标记，MAD 为零不启用 Z。统计原始平方误差份额，10%、25%、50% 分别标为关注、严重、支配。仅用于影响力筛查。所有目标同步留一，重新计算均值、池化与 16 条件排名。Regular 与 Full 的全频第一名都没有因单条移除而改变。Difficult 中 3/8 条移除会改变第一名。Regular 的最大全带份额约 20.10%，Full 的极端值须单看。

A 是原 40 条。B38 排除 MP_4A_000767 和 PATH_4C_D_001218。C37 再排除 RC_4C_D_001651。D_clean 依预设规则同步排除 Full 全带份额至少 25% 的并集，即 MP_4A_000767、RC_4C_D_001651，保留 38 条。AnyMetricClean 另将所有分层与核心、加权筛查纳入并集，排除 C37 已排除的三条及 IND_4C_D_003195，保留 36 条。RegularAnyClean 仅在 Regular 中再去掉此 IND，保留 31 条。各集合成员与完整 UID 见 [membership.csv](tables/membership.csv)。"""])
    for g in ["Full","B38","C37","D_clean","AnyMetricClean","RegularAnyClean"]:
        text.extend(["**"+g+" 全频均值（dB）**",matrix(s[s.scope==g],"rmse")])
    text.extend(["Full 的随机 B2 从 200 到 2000 步的均值改善中，RC_4C_D_001651 单独贡献 37.61%。同步删除该 UID 后的平均改善仍为 0.10914 dB。D_clean 下随机 B2 2000 与近邻 B2 200 分别为 0.16510 与 0.16631 dB，差距仍小。C37 的随机 B1 和 B2 在 2000 步分别为 0.13885 和 0.12956，极端 RC 放大了原始 Full 中的边界差距。",
       plot("10"),plot("07"),"""## 四　逐预算收益与收敛性

正改善为左侧误差减右侧误差。降幅以左侧均值为分母，配对差以 dB 表示，非绝对值取平均。平均绝对变化另列 mean_abs_change。改善、持平、恶化按 ±0.001 dB 区分。按完整目标 UID 有放回抽样 10,000 次，种子 42，计算均值差百分位 95% 区间。三起点按每目标先取均值，再应用同一抽样计数。每拓扑常规仅 8 条、困难仅 2 条，区间只作描述，无法覆盖新起点或新模型变异。""",
       md(gains,"left_method left_boundary stage gain relative_drop_pct median_gain improved tied worse switches ci_low ci_high db_per_second",
          "方法 边界 步段 均值改善 降幅% 中位改善 改 平 差 换槽 下限 上限 dB/秒"),plot("02"),
       md(a,"method boundary budget best_iteration_median end_n last20 last50 last100 last200 end_gap last200_up quantization_db",
          "方法 边界 步 最优步中位 末步数 Δ20 Δ50 Δ100 Δ200 终点差 上升占比 量化ΔdB"),
       """Δ 为末窗口连续历史最优损失下降量（dB²），终点差是即时损失减前缀最佳。上升占比为最后 200 个连续状态间损失上升的比例。量化 Δ 为量化后全频减量化前全频。连续曲线每步先按最优连续损失选起点，正式四预算曲线另按量化后结果选优。阈值首次达成、达成后是否一直保持、末次稳定起点见 threshold_times.csv 与 all_starts.csv，只描述连续参数。

Full 的随机 B1/B2 末 20 步改善超过 0.001 dB² 的目标数分别从 27/27 降至 500 步的 8/7，1000 和 2000 步均为 0。但 Regular 随机 B2 到 2000 步仍有 31/32 个胜出起点在最后一步取得连续最佳，反映缓慢改善。近邻 B1/B2 各只有 3/32，末 200 状态约一半步出现小幅反向波动。1000→2000 步按 0.001、0.005、0.01 dB 三个门槛，随机 B2 改善数分别 27、20、15，近邻 B2 为 2、0、0。

同一批 Regular 最终胜者从 1000 到 2000 步，近邻 B2 有 12 条量化损失升高、17 条全带升高、11 条核心升高。随机 B2 对应 1、1、7 条。此处按严格大于零，不用持平带。全体 120 条同起点配对，近邻 B2 有 39 条量化损失增大，随机 B2 有 4 条。存在量化与频段权衡引起的局部退步，不能由此断言整体过度优化，更不能推断物理电路收敛。"""])

    text.extend(["## 五　Random_GNN 与 NN_GNN 的直接对照",
       "每行均为相同边界下随机减近邻。倍数为随机除以近邻，差距百分比以近邻为分母。近邻胜指误差至少低 0.001 dB 以上。",
       md(cross,"left_boundary left right gain core_gap ratio relative_gap_pct improved tied worse ci_low ci_high",
          "边界 随机步 近邻步 全带差 核心差 倍数 差距% 近邻胜 平 随机胜 下限 上限"),
       plot("05"),md(a,"method boundary budget rmse_std rmse_range pair_param pair_response quant_hit risk_n",
                         "方法 边界 步 槽间标准差 槽间极差 参数离散 曲线离散 触边比例 风险数"),
       """离散程度按每个目标三槽量化结果计算，再跨目标平均。参数离散为三对设计归一化向量的均方根距离均值，曲线离散为三对 200 点预测曲线之间的 RMSE 均值。B2 在 2000 步近邻与随机的曲线离散分别为 0.0595、0.1316 dB。近邻初始优势随步数缩小，随机 2000 对近邻 200 在 B2 上各胜 13 条、6 条近似平。同预算 2000 步，近邻 B2 常规量化触边比例为 28.13%，高于随机的 15.63%。有限预算下的优势不能等同于更高的全局寻优上限。

同预算边界比较、不同预算同方法比较与跨预算初始化比较见 [paired.csv](tables/paired.csv)。其中 gain 是左减右，非误差指标应结合字段方向解读。[paired_pass.csv](tables/paired_pass.csv) 按右减左给出三类达标率变化、配对区间、新增与失去达标数及新增中的风险数。""",
       "## 六　分拓扑与计算成本"])
    topo=win[(win.scope=="Regular")&(win.topology!="All")]
    for name,g in topo.groupby("topology"):
        text.extend([f"### {name}　Regular 8 条，全带预测 dB",matrix(g,"rmse")])
    text.extend([plot("06"),"""以随后所有已测预算的均值变化在约 0.005 dB 内作为较宽松的描述标准。SD 随机的 1000→2000 步两种边界均在此范围内，其余三个拓扑均超过。近邻四拓扑 1000→2000 的均值变化均小于 0.001 dB。SD 在 500 步后两种边界变化也均小于 0.001 dB。IND 与 RC 的随机 B1、B2 后期均有继续下降的证据，Path 随机最后一段约 0.017 dB 改善。单独困难目标与均值不一定同步。

**计时例外。** 全部批次原始累计耗时 33,738.18 秒，含验证、量化与压缩落盘。34_0_B1（PATH_4C_D_001659）在 500–750 步的记录跨越 33,186.32 秒，不能从日志判定原因。保留原始 seconds 向量、elapsed_raw 以及全部性能数据。仅在耗时统计中整批排除此异常计时。其余 159 批实测合计 548.18 秒，单纯优化段为 463.04 秒。以同拓扑批次中位数约 4.57 秒估计缺失的正常批次，总工作量约 553 秒，属于估计。计时不计初次构图、预检、分析或后续仿真。

分预算时间是一次处理三个起点到达预算步的累计同步实测，不重复计时、不按三倍折算。单位时间收益以平均预测改善除以平均新增优化时间。全体可比计时详见 timing_audit.csv。""",plot("12"),
       """## 七　边界、投影与训练支持

沿用 4A.1 规则。连续 z 距墙 10⁻⁹ 以内视作触边，量化终值按 SI 相对容差 10⁻⁹。某一维在末 20 个状态均触边、梯度指向界外且绝对值大于 10⁻⁶ 时标记持续向外。截断率为提议与截断后 z 差超过 10⁻¹² 的坐标更新比例。阻断率为累计阻断绝对位移除以累计提议绝对位移，表内按轨迹取平均，另存整体比。下表是各预算胜出起点的常规统计。""",
       md(a,"method boundary budget quant_hit best_hit ever persistent projection_rate blocked_ratio displacement nearest k5 k20 beyond_group beyond_train sparse risk_n",
          "方法 边界 步 量化触边 最佳触边 曾触边 持续向外 截断率 阻断率 位移 最近 K5 K20 超组 超训练 稀疏 风险数"),
       """训练支持复用 22,777 条有效 OP Pass Train。距离为默认 design.json 范围下的线性／对数归一化 RMS，RC 仍以原默认尺度衡量距离。K20 超过同拓扑训练点留一 K20 的 P95 即标稀疏。稀疏或超出任一同拓扑有效训练极值即标综合风险。超原组范围另列。该风险只用于事后检查。

随机 B2 从 200 到 2000 步，常规最近距离均值 0.0838→0.0875，K20 为 0.1316→0.1354，阻断率 4.17%→10.36%。最终触边从 28.13% 降为 15.63%，风险数从 6 经 6、7 回到 6。新增双 0.5 dB 达标 5 条中 2 条带风险。近邻 B2 的最近距离从 0.0729 升至 0.0859，风险从 1 升至 7。接近训练点、触边少、低误差是不同判据，不能彼此替代。全部起点逐器件上下边界频率、投影和梯度见 devices.csv 及运行目录 parameter_diagnostics.csv。""",
       plot("08"),plot("09"),
       """## 八　异常专项

点击各目标可查两种方法、两种边界和四个预算的全部记录。图中损失为连续 L，频响为量化胜者。CTLE-Path 的 ibiass_a 在 240,120 个状态上梯度绝对值最大为 0，只表明本次冻结代理没有提供相应梯度信号。应结合后续物理扰动验证与图映射、代理训练覆盖重新检查。""",links,
       """## 九　交付与复核

逐目标统计详见 [summary.csv](tables/summary.csv)。首达与保持见 [threshold_times.csv](tables/threshold_times.csv)，收敛曲线采样见 [convergence.csv](tables/convergence.csv)，20、50、100、200 步即时与最优损失变化见 [loss_tails.csv](tables/loss_tails.csv)。原始及对数分布、平方贡献与留一值见 [influence.csv](tables/influence.csv)，逐目标改善份额见 [gain_contribution.csv](tables/gain_contribution.csv)。逐起点配对和胜者配对共同保存在 paired.csv，分别用 level=start 和 winner 区分。分母 n 是轨迹或胜者数，置信区间的抽样单位始终是完整目标。

每个 NPZ 保存 2001 个状态的 z、si、grad、loss、db，以及 2000 个更新的 Adam 未截断提议 raw。第 i 次提议减 z[i+1] 即阻断向量，i 从零开始。best、quantized、pred、qloss、win 分预算排列。NPZ 槽位从零计数，CSV 从 1 计数。四套曲线和参数在运行目录 predictions.npz、all_starts.csv 和 candidate_results.csv 中按 prediction_row 对齐。后续仿真使用 candidate_manifest.json，它保留 UID、来源、拓扑、参数顺序、SI 单位及设计版本。未生成 Linux 仿真包。"""])
    (REPORT/"report.md").write_text("\n\n".join(text)+"\n",encoding="utf8")
    for f in ["run_metadata.json","experiment_config.yaml"]:
        shutil.copyfile(run/f,REPORT/f)
    info.update(summary=s[["scope","method","boundary","budget","n","rmse","core","weighted","pooled","rmse_p95","risk_n"]].to_dict("records"),
          recommendation=["NN_GNN B1 500","Random_GNN B2 2000","NN_GNN B2 1000"],
          reproduction=check["status"],timing_exclusion=check["interruption_batches"])
    write(REPORT/"analysis_summary.json",info)
    files=list(REPORT.rglob("*.png"))
    ensure(len(files)==11+3*len(focus) and all(p.stat().st_size>5000 and
           p.with_suffix(".pdf").read_bytes().startswith(b"%PDF") for p in files),"figures")
    check.update(figure_pairs=len(files),case_count=len(focus),analysis_sources={p.name:sha(p) for p in Path(__file__).parent.glob("*.py")},
                 report_hashes={p.relative_to(REPORT).as_posix():sha(p) for p in REPORT.rglob("*")
                                if p.is_file() and p.name!="verification.json"})
    write(REPORT/"verification.json",check)
    print("report verified",len(files),"figure pairs",len(focus),"cases")


if __name__=="__main__":
    report(ROOT/sys.argv[1])
