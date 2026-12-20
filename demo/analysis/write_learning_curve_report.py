"""Write the Step 3C Chinese interpretation from independently computed CSVs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'demo/reports/step3c_learning_curve_analysis'
def r(n):return pd.read_csv(OUT/(n+'.csv'))
def cell(d,query,col):return float(d.query(query).iloc[0][col])
def f(x,n=3):return f'{x:.{n}f}'
def md(d,cols,formats=None):
    d=d[cols].copy();formats=formats or {}
    for c,fmt in formats.items():d[c]=d[c].map(fmt)
    cols=d.columns.tolist(); lines=['| '+' | '.join(map(str,cols))+' |','| '+' | '.join(['---']*len(cols))+' |']
    lines.extend('| '+' | '.join(map(str,row))+' |' for row in d.itertuples(index=False,name=None))
    return '\n'.join(lines)

def main():
    meta=json.loads((OUT/'analysis_metadata.json').read_text());parents=r('parent_inventory');v=r('experimental_validation');ml=r('mlp_learning_curve');gn=r('gnn_learning_curve');mt=r('mlp_topology_curve');gt=r('gnn_topology_curve');mg=r('marginal_gain_runs');con=r('training_convergence');group=r('sampling_group_analysis');op=r('op_analysis');band=r('gnn_band_curve');circ=r('gnn_circuit_curve');strata=r('response_strata');stability=r('mlp_sample_stability');persist=r('path_persistence');hist=r('stage4c_group_evidence');cross=r('historical_cross_topology');grid=r('grid_comparison');base=meta['baseline'];check=r('parent_result_consistency');config=r('configuration_validation');dups=r('duplicate_runtime_sensitivity');pop=r('error_concentration')
    sizes=[500,1000,2000,3000,4000];top=['SD-CTLE','CTLE-IND','CTLE-RC','CTLE-Path']
    link=lambda n:f'[{n}]({n})'
    total=ml[['size','accuracy_mean','accuracy_std','top2_mean','macro_f1_mean']].merge(gn[['size','rmse_db_mean','rmse_db_std','mae_db_mean','p95_db_mean','rmse_core_db_mean']],on='size')
    total.columns=['每拓扑训练数','MLP准确率均值','MLP准确率SD','Top-2','Macro F1','GNN RMSE','GNN RMSE SD','GNN MAE','样本P95','核心RMSE']
    total_table=md(total,total.columns.tolist(),{c:(lambda x:f(x,4)) for c in total.columns if c!='每拓扑训练数'})
    tab=[]
    for t in top:
        m=cell(mt,f"size==4000 and topology=='{t}'",'recall_mean');g=cell(gt,f"size==4000 and topology=='{t}'",'rmse_db_mean');g0=cell(gt,f"size==3000 and topology=='{t}'",'rmse_db_mean');core=cell(gt,f"size==4000 and topology=='{t}'",'rmse_core_db_mean')
        tab.append(dict(拓扑=t,MLP最终Recall=f'{m*100:.2f}%',GNN最终RMSE=f'{g:.3f} dB',最近全带边际收益=f'{g0-g:.3f} dB',核心RMSE=f'{core:.3f} dB'))
    tab=md(pd.DataFrame(tab),['拓扑','MLP最终Recall','GNN最终RMSE','最近全带边际收益','核心RMSE'])
    gain=[]
    for model,metric in [('mlp','accuracy'),('mlp','top2'),('gnn','rmse_db'),('gnn','rmse_core_db')]:
        for a,b in zip(sizes[:-1],sizes[1:]):
            d=mg.query("model==@model and topology=='ALL' and metric==@metric and from_size==@a and to_size==@b")
            gain.append(dict(模型=model,指标=metric,区间=f'{a}→{b}',配对均值=d.gain.mean(),配对SD=d.gain.std(),每加1000=d.gain_per_1000.mean(),相对改进=d.relative_reduction.mean()))
    gain_table=md(pd.DataFrame(gain),['模型','指标','区间','配对均值','配对SD','每加1000','相对改进'],{c:(lambda x:f(x,4)) for c in ['配对均值','配对SD','每加1000','相对改进']})
    pathgroups=group.query("model=='gnn' and size==4000 and topology=='CTLE-Path'")
    pg_table=md(pathgroups,['sampling_group','train_n_mean','val_n_mean','val_op_pass_mean','rmse_db_mean','rmse_core_db_mean','p95_db_mean'],{c:(lambda x:f(x,3)) for c in ['val_op_pass_mean','rmse_db_mean','rmse_core_db_mean','p95_db_mean']})
    h=con.groupby(['model','size']).agg(epochs_min=('epochs','min'),epochs_max=('epochs','max'),updates_min=('updates','min'),updates_max=('updates','max'),best_min=('best_epoch','min'),best_max=('best_epoch','max')).reset_index()
    budget_table=md(h,['model','size','epochs_min','epochs_max','best_min','best_max','updates_min','updates_max'])
    baselines=[]
    for a in base:
        b=a['baseline_summary'];l=a['lc_same_seed_val'];kind=a['model'];metric='accuracy' if kind=='mlp' else 'rmse_db'
        baselines.append(dict(model=kind,baseline_val=b['val'][metric],learning_curve_val=l[metric],baseline_devtest=b['test'][metric],same_uids=a['train_uids_equal'] and a['validation_order_equal'],same_scaler=a['scaler_stats_equal'],same_config=a['training_config_equal'] and a['model_equal'] and a['representation_equal']))
    baseline_table=md(pd.DataFrame(baselines),['model','baseline_val','learning_curve_val','baseline_devtest','same_uids','same_scaler','same_config'])
    rec='''# Stage 4C 研究建议（本次分析，不执行仿真）

维持每拓扑新增 5,000、总计 20,000 组的研究计划。Stage 4A+B 联合分析的 `stage4c_decision_status.json` 明确为 `pending_research_review`，此前没有已批准的正式组别配额。本报告只提出组别优先级，不伪造可执行的最终整数配额。以下历史命中率、独特率来自 `Inverse-main/dataset/analysis/stage4ab/joint_analysis/sampling_group_evaluation.csv`，ML 数字来自固定 Validation；两套分析的对象与分母不同。

| 拓扑 | 内部 5,000 组优先方向 | 控制与理由 | 证据强度 |
|---|---|---|---|
| SD-CTLE | 保留全局 LHS 以探索尾部；针对 `high_peaking`、`high_frequency_long_channel` 做受 OP、目标峰值和绝对增益约束的补点 | `high_frequency_tradeoff` 的核心目标命中高但 OP 子集跨拓扑新颖率低；分类主要错在 SD/RC 的全局区，盲加易重叠点价值有限。高峰值区目标核心命中低，宜先核定应用价值 | 中等（组别收益实验仍缺） |
| CTLE-IND | 优先 `high_frequency_transition`、`midband_gain_tradeoff`，并保留全局及少量高峰值/扩展探索 | 10–40 GHz 误差继续下降；transition 在历史分析中具有跨拓扑新颖性，high_peaking 只有 13 个验证样本且核心命中很低，应先查目标约束 | 中等 |
| CTLE-RC | 针对 `global_lhs` 中与 SD 重叠的响应、`high_peaking` 和 `moderate_peaking` 的 OP 可行边界做分层；少量检验 `clf/rlf` 极端区 | 当前 `dual_objective`、`high_frequency` 命中较好但跨拓扑新颖率低；小组验证仅 7–10 个，不能据此大幅倾斜 | 中等偏弱 |
| CTLE-Path | 同时覆盖 `global_lhs` 与 `high_frequency_A` 的真实目标区域，核查极低低频增益/高 peaking 的 OP 与应用约束；保留 `moderate_peaking`、transition 和 mid-high 的探索 | Path 是最大 GNN 误差源，但 83% 平方误差来自 100 kHz–100 MHz；高误差本身不构成加样本理由。`high_frequency_A` 核心误差较低且 OP 通过率高、历史独特性高，应综合目标指标 | 中等（低频机制与独立路径物理原因未证） |

制定最终组配额前，需把目标峰值频率 5–60 GHz、核心 10–40 GHz、peaking 3–10 dB、绝对增益、numeric OP、频响独特性和已有组边界写成可审查的目标函数；提供各组候选数量与预计有效率。MLP/GNN 的统一四拓扑学习曲线不能识别“只增加某一拓扑某一组”的因果收益。对高误差、低目标命中组可少量诊断采样，不能按 RMSE 直接大规模倾斜。

在 Stage 4C 运行前冻结独立终测协议、目标阈值、每组测试配额、随机种子和 UID 生成规则。将用于模型导向/自适应采样的开发数据与预先指定的盲测样本严格区分；终测只在模型与采样策略冻结后打开一次。当前 Development Test 已被反复用于历史研究，不能声称它是最终独立测试。

当前最有信息量的下一步是小规模、预注册的训练预算/early stopping 对照，尤其 GNN 各规模在 38–128 epoch 即停、不同规模更新次数差异大；再做 Path 单拓扑与统一模型对照，测试低频残差能否降低。MLP raw/relative phase 消融可检验 SD/RC 混淆；补充子集种子则可估计抽样波动。最终 Stage 4C 设计可以并行准备，不能把这些对照视为仿真启动的绝对前置条件。

| 候选研究 | 优先级 | 依据及判别目标 | 重新训练 | 新 Spectre | 4C 前硬前置 |
|---|---|---|---|---|---|
| 冻结目标、OP、组边界与独立终测方案 | 最高 | 避免自适应设计污染终测，形成可审查配额依据 | 否 | 否 | 是，必须先于 4C 执行 |
| GNN patience、同更新预算、延长训练 | 高 | 区分数据效应与 7 轮早停、更新数变化 | 是 | 否 | 否 |
| Path 单拓扑 vs 统一 GNN | 高 | 检验 Path 低频尾部是否受共享训练限制 | 是 | 否 | 否 |
| MLP raw/relative phase 消融 | 高 | SD/RC 幅度形状重叠，测试相位可分性 | 是 | 否 | 否 |
| 新 subset seeds | 中高 | 当前只有一个子集 seed，估计选样波动 | 是 | 否 | 否 |
| 频响表示/频段加权对照 | 中 | Path 全带 SSE 偏低频，需按目标定义评价 | 是 | 否 | 否 |
| 容量、损失函数及复杂架构对照 | 中低 | 在预算和表示因素排除后测试 | 是 | 否 | 否 |
| 初步逆向候选优化 | 中 | 验证分类/正向误差如何转化为目标设计成功率 | 视方法而定 | 最终候选需仿真 | 否 |

若初步逆向优化沿用保存响应作离线候选筛选，可先无新 Spectre；真正成功率仍须验证候选电路。没有当前结果支持立即修改原始 FALCON 架构。
'''
    (OUT/'stage4c_recommendations.md').write_text(rec,encoding='utf8')
    report=f'''# Step 3C：MLP/GNN 数据量学习曲线独立分析

生成时间：2026-12-16（Asia/Hong_Kong）。**对象是每拓扑训练样本数与固定 Validation 性能的关系。**全部指标由保存的运行记录、UID、Scaler 和预测独立重算；未重新训练、推理或仿真。源代码：`demo/analysis/analyze_learning_curve.py`、`supplement_learning_curve.py`、`plot_learning_curve.py`、`write_learning_curve_report.py`。

## 1. 工程验收、数据身份与限制

自动发现 7 个父计划：MLP 三个、GNN 四个；累计计划 46 次，**完成 44 次训练**（MLP 22、GNN 22），另有 GNN CUDA 环境失败 2 条，报错 `Torch not compiled with CUDA enabled`，没有成功 checkpoint。主分析选各模型完整的三种子父计划：各 15 次，共 30 次；5 个规模 × subset seed 42 × training seed 42/43/44，**主计划 30/30 完整**。单种子父计划 5+5 个结果与种子 42 的主计划预测和 history 字节一致；MLP 额外 2 个结果也一致，因此不计独立重复。另有 GNN CUDA 2 个完整运行（仅 500/1000）用于环境敏感性检查，分别比相同种子 CPU 结果高 0.251/0.062 dB，不并入主曲线。详见 {link('parent_inventory.csv')}、{link('experimental_inventory.csv')}、{link('duplicate_runtime_sensitivity.csv')}。

每次实际训练数为每拓扑 500/1000/2000/3000/4000，总量 2k/4k/8k/12k/16k。每次固定 Validation=2,000（每拓扑 500），Development Test=2,000 只保留于原 split，曲线评价没有打开 test；训练/Validation/test UID 无重合。同 subset seed 的规模嵌套；三个训练 seed 使用完全相同子集；MLP/GNN 对应组合的训练 UID 一致。30 次每个 Scaler 的 200 列 n_samples_seen_ 恰为实际子集训练数；相对于原始物理 Magnitude 重算，mean 最大绝对差 {v.scaler_mean_max_diff.max():.2e} dB，var 最大差 {v.scaler_var_max_diff.max():.2e} dB²。保存的原始 200 点 truth 与源数据逐点一致；预测重算与运行汇总差异为数值舍入量级。best/last checkpoint、最佳 epoch、Adam step、架构张量形状、代码 SHA、配置、父 CSV 行全部核对通过；无 resume/warm start。详见 {link('experimental_validation.csv')}、{link('configuration_validation.csv')}、{link('parent_result_consistency.csv')}、{link('source_provenance.csv')}。

**环境混杂：**GNN seed 42 在 CPU PyTorch 2.11.0/NumPy 2.4.6，seed 43/44 在 CPU PyTorch 2.11.0+cu128/NumPy 2.5.4。相同模型与训练配置，软件版本不同；图上的 n=3 均值±样本 SD 是记录的描述统计，不能严格解释为纯训练 seed 方差。MLP 三 seed 环境一致。只有一个 subset seed，尚未估计子集抽样方差。不存在训练时间日志，不能从文件时间戳估计训练耗时。

## 2. 训练机制与公平性

固定模型结构：MLP 200 点 magnitude、hidden=256、dropout=0.2、Adam 1e-4、batch=256、最多 200 epoch、无 scheduler/early stop；GNN 4 层 hidden=256、200 点 magnitude、Adam 1e-3、batch=256、ReduceLROnPlateau(patience=3,factor=.5)、early stopping patience=7、最多 1000 epoch。各自实际配置、数据清单、源 SHA 在五规模内一致，主动变化为训练子集大小，但固定 epoch 与 batch 会改变更新次数。训练指标是训练过程中 best epoch 那一轮的 online 值（MLP dropout 仍开启），**不是 best checkpoint 对训练集的独立评估**。

{budget_table}

MLP 15/15 都跑满 200 epoch，最佳 epoch 178–199，若干 Validation loss 末段仍下降；无法证明 200 已充分。GNN 15/15 因 early stopping 在 38–128 epoch 结束，最佳 epoch 恰为停止前 7 轮；LR 多次下降。小规模 GNN 有明显初始化/停止波动，seed43 在 500 时 RMSE 1.970 dB；种子42 的 1000→2000 甚至由 0.884 回升到 0.896 dB。大规模 seed 43/44 的 train standardized MSE 高于 val，可能与在线训练模式/采样、BatchNorm 有关，不能简单称欠拟合。Adam step 已由 checkpoint 直接验证为 `ceil(N/256) × completed_epoch`，不是仅据代码推算，MLP 500→4000 由 1,600→12,600；GNN 各次由 304→4,284。固定数据量的纯因果效应仍需同更新预算对照。见 {link('training_convergence.csv')} 与图 {link('figures/training_budget.png')}、{link('figures/mlp_epoch_histories.png')}、{link('figures/gnn_epoch_histories.png')}。

## 3. 整体学习曲线与配对边际收益

以下 GNN 指标为恢复到 dB 后的物理误差；不同子集单独拟合 Scaler，因此 standardized MSE 不宜跨规模作为主比较。SD 按 3 个实际运行、`ddof=1`；频点/样本不作为训练重复。

{total_table}

MLP Top-3 在全部规模均为 100%；Top-2 约 95% 后进入高性能平台，3000→4000 仅 +0.067 百分点。Top-1 500→4000 提高 2.95 百分点，分类错误率相对下降约 12.85%，末区间仍 +0.55 百分点（相对错误率下降约 2.66%）。2000→3000 仅 +0.117 百分点，说明有非线性和噪声；末区间配对收益标准差 0.35 百分点，规模间 4000 处 SD 为 0.161 百分点。MLP 可判为 **B：改善趋缓**，不能判完全饱和。

GNN 整体 500→4000 RMSE 1.407→0.757 dB，降 46.2%；3000→4000 降 0.0447±0.0356 dB（配对，5.48%），核心 10–40 GHz 降 0.0935±0.0628 dB。P50 1.026→0.303 dB，P95 2.294→1.285 dB，尾部改善较慢。最末区间的整体收益超过最终规模三 seed 的离散 SD 0.0091 dB，但不足以排除环境、训练预算混杂。见 {link('mlp_learning_curve.csv')}、{link('gnn_learning_curve.csv')}、{link('marginal_gain.csv')}；完整配对数见 {link('marginal_gain_runs.csv')}。下表 `每加1000` 以每拓扑训练数归一化，MLP 数值为比例（乘 100 为百分点）：

{gain_table}

主图：{link('figures/mlp_overview.png')}、{link('figures/gnn_overview.png')}、{link('figures/gnn_tail_and_seed.png')}、{link('figures/gnn_error_distributions.png')}。所有 x 坐标按实际 500/1000/2000/3000/4000 的不等间距绘制。

## 4. 四拓扑：分类、正向预测与趋势

| 拓扑 | 最终 MLP Recall | GNN 全带 RMSE | 3000→4000 RMSE 降幅 | 10–40 GHz RMSE | 数据趋势与解释 |
|---|---:|---:|---:|---:|---|
| SD-CTLE | 64.87% | 0.415 dB | 0.052 dB | 0.363 dB | MLP B/E（慢改善但错分持久）；GNN A/B，核心仍改善 |
| CTLE-IND | 78.93% | 0.416 dB | 0.077 dB | 0.574 dB | MLP E（2000 后不稳定）；GNN A，末段收益最大 |
| CTLE-RC | 76.13% | 0.354 dB | 0.069 dB | 0.495 dB | MLP E；GNN A，继续下降 |
| CTLE-Path | 100.00% | 1.349 dB | 0.039 dB | 0.577 dB | MLP C（高准确率平台）；GNN B/D 候选，核心仍下降、全带尾部高 |

这个分类是在统一四分类/统一 GNN 同时增加四拓扑样本时的趋势，不能解释为单拓扑增量的独立因果效应。GNN 500→4000 的四拓扑 RMSE 分别 1.166→0.415、1.146→0.416、1.116→0.354、1.995→1.349 dB。Path 仅 25% 验证样本，最终贡献总平方误差 **79.4%**；其核心误差已与 IND 接近。其余三拓扑较低残差并不意味数据饱和，因为末区间仍下降 0.052–0.077 dB。{link('figures/mlp_topologies.png')}、{link('figures/gnn_topologies.png')}、{link('figures/gnn_core_bands.png')}。

## 5. SD/RC 混淆与响应相似性

SD→RC 均值 186.3→169.3（500→4000），RC→SD 107.0→117.3；双向合计 293.3→286.7，**没有稳定、对称的随数据减少趋势**。最终双向错误占所有 MLP 错误 71.60%，SD Top-2 达 99.93%，RC Top-2 95.27%。SD 的 500 验证样本中有 94 个在全部 15 次运行均错误；RC 为 44 个；最终不同训练 seed 的预测分歧分别 86/61 个。SD `global_lhs`（n=295）最终准确率 50.85%，RC `global_lhs`（n=255）65.75%，表明错误集中于宽参数组。见 {link('mlp_confusion_analysis.csv')}、{link('mlp_sample_stability.csv')}、{link('figures/mlp_confusion_matrices.png')}、{link('figures/mlp_confusion_composition.png')}。

轻量最近邻仅以相应规模的 **训练**电路为候选；到 4000 时 SD/RC 验证样本到异拓扑训练响应的 200 点幅度 RMSE 中位数分别约 0.328/0.380 dB，≤0.5 dB 比例 83.2%/75.0%，与频响重叠解释一致。历史 Step 2 对 OP-pass 且 10–40 GHz、1 dB 幅度阈值，SD→RC 匹配率 99.95%、RC→SD 100%；这是有限候选集和指定阈值下的相似性，不证明分类错误即逆向设计成功。真实设计还需目标误差、参数、OP 和 Spectre 验证。见 {link('train_only_cross_topology_neighbors.csv')}、{link('historical_cross_topology.csv')}。

## 6. CTLE-Path：频段、组别与持续高误差

最终 Path 全带 RMSE 1.349 dB，5–60 GHz 0.618、10–40 GHz 0.577、20–35 GHz 0.514 dB。100 kHz–100 MHz 的 100/200 对数采样点 RMSE 1.741 dB，贡献 Path 全带 SSE 83.35%；10–40 GHz 的 20 点仅 1.83%。该占比依赖等频点加权评价定义；若按应用频段重加权，瓶颈排序会变化。Path 核心 RMSE 500→4000 为 1.564→0.577（降 63.1%），最近 3000→4000 降 0.106±0.094 dB；全带仅降 0.039±0.035 dB。Path 的样本 RMSE P95 3000→4000 从 2.270 到 2.284 dB，尚未解决尾部。见 {link('gnn_band_curve.csv')}、{link('figures/path_frequency.png')}。

| Path sampling group | 最终训练数 | 固定验证数 | 验证 OP pass | 全带 RMSE dB | 核心 RMSE dB | 样本 P95 dB |
|---|---:|---:|---:|---:|---:|---:|
'''+ '\n'.join(f'| {x.sampling_group} | {x.train_n_mean:.0f} | {x.val_n_mean:.0f} | {x.val_op_pass_mean:.1%} | {x.rmse_db_mean:.3f} | {x.rmse_core_db_mean:.3f} | {x.p95_db_mean:.3f} |' for _,x in pathgroups.iterrows())+f'''

`global_lhs` 与 `high_frequency_A` 的全带残差较高，但两组的 10–40 GHz RMSE 分别仅 0.660/0.380 dB；`high_frequency_A` 样本 100% Numeric OP pass。低频绝对增益、峰值位置与高 peaking 等形状可解释一部分尾部：Path 真值 peaking <1 dB 的 20 个验证样本最终 RMSE 3.557 dB；>20 dB 的 2 个为 5.904 dB，后者样本过少，不能据此大规模采样。Path 500 个验证 UID 中 95 个在全部 15 次预测都 >1 dB，21 个都 >2 dB，11 个始终属于每次最差 25 个；最终最差样本 `MP_4B_001694` 三 seed 均值 10.22 dB，Numeric OP 未过，真峰值约 0.389 GHz、peaking 0.637 dB。参数空间最近训练邻居采用训练集 SI 参数对数尺度归一，距离与误差 Spearman 仅 0.097；不能归因为覆盖不足。也无独立分路径响应，主辅路径抵消只能列为待检假设。详见 {link('path_sample_analysis.csv')}、{link('path_persistence.csv')}、{link('response_strata.csv')} 和真实曲线 {link('figures/path_worst_responses.png')}。

## 7. 电路指标、OP 与评价网格

按原 Evaluation 的 200 点定义重算真/预测低频 gain、峰值 gain、peaking、首个 argmax 峰频、峰后首次下降 3 dB 交点（对数频率内插）、lower 3 dB 与带宽；与保存误差最大差 < 1e-13。全体 peaking MAE 500→4000 为 1.643→0.696 dB，峰频 MAE 3.868→1.979 GHz；3000→4000 仍分别改善 0.090 dB、0.142 GHz。真值内点峰值约 1729/2000，低端边界约 271/2000，interior peak frequency 仅对真/预测都为 interior 者定义；无有效 3 dB 交点的指标保持 NaN，带宽最终有效约 1060/2000。200 点恢复到 1201 点时，真值自身插值 RMSE 为 0.001576 dB（非模型误差），不能将内插指标和原网格指标混作一个序列。详见 {link('gnn_circuit_curve.csv')}、{link('gnn_peak_states.csv')}、{link('grid_comparison.csv')}、{link('figures/gnn_circuit_metrics.png')}。

最终 OP-pass 验证 n=1473、未过 n=527；MLP 准确率 81.06%/76.98%，GNN 全带 RMSE 0.659/0.979 dB。Path OP-pass n=386、未过 n=114，对应 RMSE 1.174/1.819 dB，核心 0.400/0.958 dB。数值 OP 是当前物理筛选条件，并非最终可靠性签核；未过 OP 样本也可用于界定模型和参数边界。见 {link('op_analysis.csv')}、{link('coverage_by_split_group_op.csv')}。

## 8. 与正式 baseline 和此前研究衔接

{baseline_table}

同 seed 42 最大规模与原 baseline 的 train/val UID、Scaler、配置、代码来源、best epoch 完全相同，Validation 指标一致：MLP 79.80%，GNN 0.75606 dB。历史 Development Test 分别为 80.10%、0.7814 dB，只列作独立列对照，**没有用于曲线拟合或模型选择**。

Stage 4A+B 工程验收记录正式 AC 有效 20,000、numeric OP pass 14,713；Step 2 联合分析同时纳入 4,704 历史有效响应，其 group novelty、目标覆盖和采样边界各自有不同分母。联合分析 `stage4c_decision_status.json` 仍为 `pending_research_review`，没有正式可继承的组配额。当前 Path `high_frequency_A` 具高 OP、较高跨拓扑独特率却仅 17.5% 核心目标命中，显示单一 RMSE 不能确定其采样权重；IND `high_peaking` 独特率高但核心命中约 1.25%，也需目标约束过滤。SD/RC 多个定向高频组核心目标命中高而新增频响独特率低，分配应优先考虑真实目标边界。参见 {link('stage4c_group_evidence.csv')}、{link('historical_target_coverage.csv')}、{link('historical_parameter_coverage.csv')}、{link('historical_coverage_selected.csv')}、{link('stage4c_recommendations.md')}。

## 9. Stage 4C 与下一研究阶段

维持每拓扑新增 5,000，共 20,000、最终正式 40,000 组的规划。当前证据支持**确定四拓扑内部优先级与最终终测规则**；由于历史联合报告尚待研究复核，且没有组别独立增量实验、模型预算对照或候选生成配额，**不宜现在宣布最终可执行组别整数配额**。建议见 {link('stage4c_recommendations.md')}。在执行 Stage 4C 前预先冻结最终独立测试的 UID/随机性、目标、分组与评估指标；自适应/模型导向采样与盲测分开。现有 Development Test 已被用于历史研究，不满足最终未触碰终测定义。

研究优先顺序：① 预注册 GNN 同更新预算、patience 与长预算对照，判断尾部平台/早停效应；② 在相同数据与预算下比较 Path 单拓扑和统一 GNN，并定位低频高误差（均需重训、不需新 Spectre）；③ MLP raw/relative phase 消融检验 SD/RC 混淆（需重训）；④ 增加 subset seed，分离采样与训练随机性；⑤ 基于真实目标先做初步逆向候选检索与 OP 验证协议。仅在这些证据仍显示表示限制时再考虑容量或架构变化。Stage 4C 的约束和独立测试规划可立即开始，上述额外模型实验不是启动采样的硬前置。

## 10. 限制与复核索引

五个规模、一个抽样种子、三个训练 seed 且 GNN 软件环境不完全一致；没有单独改变某拓扑/某组、频段权重或优化预算的因果对照。P95/小组统计来自固定 2,000 Validation，不可把同一频点当独立重复；`high_clf` 等组验证 n<30。没有长时训练、模型容量对照、独立路径分量和 Stage 4C 真正新样本，因此 D 类高误差平台只是候选描述，不是模型表达能力已证实瓶颈。主统计输入文件在分析后大小和修改时间未变，见 {link('input_provenance.csv')}。生成的 23 张 PNG 及对应 PDF 在 {link('figures/')}，可重绘；无已有 checkpoint 或正式数据副本写入本目录。
'''
    (OUT/'report.md').write_text(report,encoding='utf8')
    summary=dict(generated='2026-12-16',scope='saved Validation only',parents=len(parents),completed_all=meta['actual_complete_by_model'],selected=meta['selected_by_model'],failed_attempt_records=2,subset_seeds=[42],training_seeds=[42,43,44],sizes_per_topology=sizes,validation_n=2000,all_validation_checks_pass=bool(v.select_dtypes('bool').all().all()),gnn_environment_mixed=True,learning_curve={str(n):dict(mlp_accuracy=cell(ml,f'size=={n}','accuracy_mean'),mlp_accuracy_sd=cell(ml,f'size=={n}','accuracy_std'),mlp_top2=cell(ml,f'size=={n}','top2_mean'),gnn_rmse_db=cell(gn,f'size=={n}','rmse_db_mean'),gnn_rmse_sd_db=cell(gn,f'size=={n}','rmse_db_std'),gnn_p95_db=cell(gn,f'size=={n}','p95_db_mean')) for n in sizes},topology={t:dict(mlp_recall=cell(mt,f"size==4000 and topology=='{t}'",'recall_mean'),gnn_rmse_db=cell(gt,f"size==4000 and topology=='{t}'",'rmse_db_mean'),gnn_core_rmse_db=cell(gt,f"size==4000 and topology=='{t}'",'rmse_core_db_mean'),gnn_last_interval_gain_db=cell(gt,f"size==3000 and topology=='{t}'",'rmse_db_mean')-cell(gt,f"size==4000 and topology=='{t}'",'rmse_db_mean')) for t in top},sd_rc_confusion_share_final=cell(ml,'size==4000','confusion_error_share_mean'),path_sse_share_final=cell(gt,"size==4000 and topology=='CTLE-Path'",'sse_share_mean'),path_low_frequency_sse_share=cell(band,"size==4000 and topology=='CTLE-Path' and band=='0.0001-0.1'",'sse_share_of_topology_mean'),stage4c_new_per_topology={t:5000 for t in top},stage4c_status='group priorities proposed; integer quota decision pending research review',limitations=['one subset seed','GNN mixed software environment','unequal optimizer updates','GNN early stopping','no group-specific causal augmentation'])
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    print('Wrote report and summary',len(report))

if __name__=='__main__':main()
