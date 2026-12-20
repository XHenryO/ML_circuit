"""Build Chinese report from audited tables."""
from pathlib import Path
import pandas as pd,numpy as np,json,sys,shutil
D=Path(__file__).resolve().parents[1]
R=D/'results/inverse/STEP4A_1'/sys.argv[1]
A=D/'reports/inverse_step4a_1_boundary_analysis'
T=A/'tables'
def read(k):return pd.read_csv(T/(k+'.csv'))
def js(p):return json.loads(p.read_bytes())
def md(g,cols,names):
    def fmt(x):
        if isinstance(x,float):return f'{x:.4f}'
        return str(x)
    return '\n|'+'|'.join(names.split())+'|\n|'+'---|'*len(cols.split())+'\n'+'\n'.join(
        '|'+'|'.join(map(fmt,row))+'|' for row in g[cols.split()].itertuples(index=False,name=None))+'\n'
def fig(name):
    f=next((A/'figures').glob(name+'_*.png'))
    return f'\n![{f.stem}](figures/{f.name})\n\n[矢量版](figures/{f.stem}.pdf)\n'
def perf(k):
    return md(read(k+'_method_comparison'),'method boundary n mean median core weighted pooled p95 maximum','方法 边界 N 均值 中位数 核心 加权 池化 P95 最大')
def rates(scope):
    g=read('predicted_success_rates').query('scope==@scope').copy()
    for t in ['0.1','0.25','0.5','1','2']:
        g[t]=[f'{v}/{n} ({v/n:.1%})' for v,n in zip(g[t+'_n'],g.n)]
    return md(g,'method boundary 0.1 0.25 0.5 1 2','方法 边界 0.1 0.25 0.5 1 2')
x=read('candidates')
boot=read('paired_bootstrap')
def paired(level,scope):
    return md(boot.query('scope==@scope and level==@level'),'method comparison improved worsened tied gain median ci_low ci_high changed_slot',
              '方法 对照 改善 恶化 持平 平均改善 中位改善 下限 上限 换槽')
def pivot(g):
    v=g.pivot(index='short',columns=['method','boundary'],values='rmse')
    v.columns=[m.split('_')[0]+b for m,b in v.columns]
    return md(v.reset_index(),'short RandomB0 RandomB1 RandomB2 NNB0 NNB1 NNB2','目标 R0 R1 R2 N0 N1 N2')
meta=js(R/'run_metadata.json')

vtime={p.parent.name[:2]:js(p)['seconds'] for p in R.glob('B*/runtime.json')}
duration=js(R/'execution_complete.json')['end']-js(R/'formal_execution.json')['start']
intro=f"""# Step 4A.1　参数边界怎样改变 CTLE 逆向设计的预测表现

**主结论**　32 个常规目标中，取消局部半径使 Random_GNN 的逐目标平均预测 RMSE 从 1.8350 降到 0.2684 dB。统一拓扑边界后进一步降到 0.2440 dB，仍高于同边界 NN_GNN 的 0.1284 dB。NN_GNN 的最低常规均值出现在 B1，B2 与之仅差 0.0002 dB。后续应优先验证 NN_GNN B1 和两种 Random_GNN 放宽方案，并单列 Path 低频和 RC 困难样本。

本文只评价冻结 GNN 预测与真实目标幅频的匹配。新候选的真实匹配误差、代理误差均为 PENDING_SPECTRE，OP、功耗、相位、可靠性与实际可制造性未验证。所有表中误差用 dB，损失用 dB²。R 表示 Random_GNN，N 表示 NN_GNN，数字为边界编号。

[摘要](executive_summary.md) · [候选](tables/candidates.csv) · [全轨迹明细](tables/training_support_detail.csv) · [核验](verification.json) · [结果目录](../../results/inverse/STEP4A_1/{R.name}/)

## 一　为什么要重新检查边界

历史报告中，同一目标两种方法最后选中的局部盒在 40/40 个目标上至少有一维不相交。随机起点即使梯度指向更佳的区域，也可能因每步投影而无法接近那里。实验固定相同起点，先解除局部半径，再解除组别和训练极值限制。困难度标签在实验开始前已冻结，不根据新结果重新分组。

## 二　FALCON 与本项目的差别

原版 falcon_code/evaluation/gnn_backward_eval.py 由 config/clamp_bounds.json 按拓扑和符号查界。utils/backward_utils.py 使用器件范围初始化和截断，未列出的符号有宽泛的退回区间。原版还使用学习率调度。本实验沿用 Step 4A 的目标、dB 损失、学习率与参数映射，仅借鉴拓扑统一限界。没有套用 FALCON 其他电路的器件数值。

## 三　三层边界与坐标

令 c 为 MOS 宽长的 SI 线性值或其余变量的自然对数。a、s 为原始组内有效下界的变换值和变换跨度，z=(c−a)/s。组内有效域是该 Stage / Sampling Group 正式范围与同组 AC 有效、Numeric OP Pass Train 逐维极值的交集。

- B0 取 [0,1] 与 [z₀−0.12,z₀+0.12] 的交集。
- B1 仅保留 [0,1]。没有位移惩罚。
- B2 将拓扑设计两端分别代入 (c−a)/s。z 可越出 [0,1]。offset、span 和 decode 均沿用各起点的 B0 定义。线性量正向 0.01 坐标步对应 0.01s，对数量在初值 x 处对应 x·expm1(0.01s)。实际 Adam 步另存逐维 SI 差分。

**RC 的授权例外。** 正式 design.json 默认 RLF 250–1000 Ω、CLF 10–80 fF。4A、4B、4C 的 low_rlf、high_clf 组及 Inverse-main/script/README_ctle_rc_stage4a.md、stage4b 和 stage4c 的对应说明确认了扩展。目标 ARC_4B_003887 的随机第 3 起点来自 high_clf。只用默认上限将排除已冻结起点。因此 B2 对全部 RC 统一采用 RLF 125–1000 Ω、CLF 10–120 fF。允许扩展维度组合是本轮搜索假设，联合覆盖另查。其余 30 个拓扑变量保留设计默认值。Path 的 Rmul、Cmul、ibiass_a 来自暂定 ADE 范围。以上工程搜索盒均未做 PDK 签核。

[默认范围、训练极值与 B2](tables/boundary_definition.csv) · [采样组核对](tables/train_pool_audit.csv) · [逐维坐标与边界](tables/boundary_audit.csv) · [RC 扩展](tables/rc_extensions.csv)
{fig('13')}
## 四　控制变量验收

冻结模型 GNN-ABC-01，epoch 51，256 隐层，4 层。SHA-256 为 {meta['checkpoint_sha256']}。PyTorch 2.11.0+cu128，RTX 5070 Ti。核对 checkpoint、源代码、图、网表、模板、Train 拟合的 200 个 Scaler、频点索引及 Validation 数据身份。只使用 Train 支持库和 40 个原始 Validation 目标。未载入 Development Test 模型数据或独立盲测集。每拓扑 6 Core、2 Ordinary、2 Difficult。

22,777 个合格训练样本参与边界核对。240 个起点按完整 UID、拓扑、方法、槽号和 init_uid 逐一比对 SI 数值与顺序。全部通过嵌套、正值和格点检查。零跨度、额外坐标改动均为 0。固定 nf=8、multi=1、器件共享与 EdgeEncoder，model.eval() 冻结权重，只对 z 求梯度。原版三起点并行，seed 42，默认 Adam，学习率 0.01，200 次更新。L=0.5 MSE全带 + 0.5 MSE核心。每条轨迹选 0–200 步最低连续损失，宽长按 10 nm / 1 nm 格点量化，连续量保留 15 位有效数字。重新前向后按最低量化 L 选取，平局取靠前槽位。

B0 抽取四拓扑常规目标及两例 Path 困难目标，共 12 批 36 条轨迹。全部选中同一起点。历史胜出起点的初始频响最大差 6.27×10⁻⁶ dB，首梯度差 3.07×10⁻⁵，首步 z 差 1.42×10⁻¹¹，最佳连续损失差 8.70×10⁻⁶，量化参数最大相对差 0.051%，胜出频响最大差 0.00108 dB。原始 Search 重复也有浮点波动。平台区最优步可改变，无法保证逐位复现。复核容差按首损失、首梯度和最佳损失 10⁻⁴、首步坐标 10⁻⁷、终点相对差 0.2%、胜出频响 0.005 dB 记录，仅用于事后数值验收。统计使用原 B0。
"""
risk=read('training_support_analysis').query('scope=="Full" and bucket=="selected"')
conv=read('convergence_analysis').query('scope=="Full" and bucket=="selected"')
hits=read('boundary_hit_statistics').merge(read('projection_statistics'),on=['method','boundary'],suffixes=('','_total'))
sens=read('sensitivity_analysis').pivot(index='scope',columns=['method','boundary'],values='mean')
sens.columns=[m.split('_')[0]+b for m,b in sens.columns]
path=read('path_special_analysis').query('selected and field=="rs_ohm"').copy()
path['rmul']=read('path_special_analysis').query('selected and field=="rmul_ohm"').relative.to_numpy()
chapter=f"""
同起点两组在任一条实际轨迹首次产生不同投影前逐步比较。B1/B0 有 230 条、B2/B0 有 232 条出现不同投影。全部 480 对首步梯度最大差 6.30×10⁻⁵，用相同边界截断首步的坐标差低于 8.5×10⁻¹¹。前缀损失最大差 4.45×10⁻⁵，坐标最大差 0.001047（SD_4C_D_003165，NN 第 2 起点，201 个状态都没有投影分歧），梯度最大差 0.07093（SD_4B_001333，NN 第 1 起点）。这些小量漂移可在长期递推中放大，未宣称投影分歧前严格数值相等。B0 已归档全部坐标、损失和梯度，以原梯度重建 Adam，48,000 次投影后坐标最大偏差为 0。B0 中间 RMSE 和未胜出频响由原参数重新前向，历史损失与补算损失最大差低于 0.000035 dB²。

[回放偏差](tables/baseline_replay_validation.csv) · [逐轨迹前缀](tables/prefix_validation.csv) · [重建误差](tables/B0_reconstruction.csv) · [起点](tables/initialization_validation.csv) · [起点物理量](tables/boundary_audit.csv)

## 五　Regular 常规区域

在每个范围、方法、边界内先做高侧异常检查。对原始和 log10 RMSE 各用 Q3+1.5 IQR 及修正 Z>3.5，MAD 为零停用 Z。逐个计算平方误差占比、同步删除同 UID 后的均值及排名。所有主体表保留异常，统计标记不证明物理失败。首先计算每个候选在 200 个真实频点的全带 RMSE，再取算术平均。池化为这些 RMSE 的平方均值开根。核心为 10–40 GHz 内 20 点，加权误差为 √L。

{perf('regular')}
随机 B1 比 B0 少 1.5666 dB（85.37%，目标配对 95% 区间 1.0800–2.1664），32 个目标均有改善。B2 额外少 0.0244 dB（0.0048–0.0520），20 个改善、12 个变差。NN 的 B1 比 B0 少 0.0319 dB（0.0149–0.0536），B2 比 B1 的改善为 −0.000175 dB（−0.001008–0.000540），没有可靠的额外收益。

下表均为 GNN Predicted Threshold Pass Rate，要求全带和核心同时不超过给定 dB 阈值。
{rates('Regular')}
{fig('01')}
{fig('02')}
[各频段均值、P90、MAE、最大绝对误差](tables/regular_method_comparison.csv) 覆盖 100 kHz–100 MHz、100 MHz–5 GHz、5–10、10–40、40–60、60–100 GHz。区间按实际频率闭区间取点。

## 六　Difficult 困难区域

{perf('difficult')}
{rates('Difficult')}
{pivot(x[x.category=='difficult'])}
- SD_4C_D_001446 的随机法在 B1 约 0.2515，仍靠近 0.25 阈值。SD_4B_001333 在 B1 已低于 0.20。两例均有离线结果，未因旧仿真缺失而剔除。
- IND_4A_000731 的随机 B1 略高于 0.25，IND_4B_000637 已降到约 0.174。两例 NN 的 B1 全带均在 0.20 以内。
- RC_4C_D_001651 的随机法由 12.2676 降至 9.3048、2.8114。B2 的 CLF 抵达 120 fF，K20 达到 0.2208，最后 20 步 L 仍降低 1.0906。该例同时涉及扩展范围、低支持和预算。RC_4C_D_000078 的随机 B1 已降至 0.1032，不能把前者推广到整个拓扑。
- MP_4A_000767 在 B2 下两法接近，但均超过 2.5。PATH_4C_D_001218 在 B1 和 B2 下均超过 1。两者继续构成长尾，详见第十三章。

## 七　Full 全体与稳健性

{perf('full')}
{rates('Full')}
{md(sens.reset_index(),'scope RandomB0 RandomB1 RandomB2 NNB0 NNB1 NNB2','同步范围 R0 R1 R2 N0 N1 N2')}
omit_both 只删除两个指定 Path UID，保留 SD 困难目标，与此前受物理回传限制的 38 个共同目标不同。omit_any_full_flag 同时去掉任一方案在 Full 触发统计规则的目标，仅作探索。

Random B1 的 RC_4C_D_001651 独占平方误差 82.46%，去掉后均值下降 0.2232 dB。B2 的 RC 和两例 Path 分别占 38.95%、33.40%、14.27%。同步去掉该 RC 后，随机 B2 相对 B1 的平均改善从 0.2040 降到 0.0427 dB，再去掉两例 Path 为 0.0211。NN B2 的 MP_4A_000767 单独占 69.27%。IND_4A_000942、ARC_4B_002294、MP_4B_001379、MP_4A_000372 的逐一删除会改变部分方案排名，尤其应谨慎解释 NN 的 B1 与 B2 微差。32 个常规目标中也有异常，例如 MP_4B_001379。小样本的尾部分位数和 Bootstrap 区间不能外推成总体保证。

[异常标记、10% / 25% / 50% 分级与逐一删除](tables/outlier_detection.csv) · [RC 敏感性](tables/rc_sensitivity.csv) · [分层完整表](tables/sensitivity_analysis.csv)
{fig('04')}
{fig('10')}
## 八　同起点与候选配对

改善量为旧方案减新方案，正数有利。B1-B0 表示从 B0 改为 B1，NN vs Random 表示从随机改为近邻。轨迹级匹配 target_uid、method、start、init_uid，候选级在每组独立选优后按同一目标比较。绝对差不超过 10⁻⁹ dB 计平。第 2.5 和 97.5 百分位来自固定种子下 10,000 次按目标有放回重采样。轨迹先在目标内平均，三起点共同重采。区间反映冻结目标集的样本变化，未纳入训练或 CUDA 重复波动。

**全部起点**
{paired('trajectory','Full')}
**全体最终候选**
{paired('candidate','Full')}
换槽指优胜编号变化，跨方法槽号只表示顺序。实际 UID 变化另列。按 0.001 dB 实用容差，B2 对 B1 的 120 条随机轨迹有 55 条基本不变，近邻有 90 条。最终候选中随机 B2 相对 B1 最大恶化为 IND_4C_D_001279，增加 0.01589 dB。可行域扩大允许走向不同局部解，量化、有限步以及全带评价与加权选优的差别都可能导致非单调。

[轨迹配对](tables/trajectory_paired_comparison.csv) · [候选配对](tables/candidate_paired_comparison.csv) · [百分位、换槽和各阈值得失](tables/paired_bootstrap.csv)。McNemar 精确检验只解释目标级列，轨迹内相关使单轨迹检验不适合作推断。
{fig('08')}
{fig('12')}
## 九　触边、向外梯度和 Adam 截断

轨迹触边按 z 绝对容差 10⁻⁹，量化值按 SI 相对容差 10⁻⁹。持续指同一维在 181–200 步每步都处于下界且梯度为正，或上界且梯度为负，绝对值超过 10⁻⁶。各率以 0–1 记录。投影率为所有实际坐标更新中截断量超过 10⁻¹² 的比例，每方法 192,000 个维度更新。阻断比是截断绝对量总和除以 Adam 拟更新绝对量总和。动量可使瞬时梯度方向与实际更新不同。

{md(hits,'method boundary initial_hit ever best_hit final_hit quant_hit persistent rate blocked_ratio_total','方法 边界 初始 曾经 最优 终步 量化 持续 投影率 阻断比')}
B0 在任意边界持续向外的轨迹为 R 120、N 107，限定为 ±0.12 局部墙后是 120、106。只看 NN 最终量化会低估持续限制。阈值提高到 0.01 后，R 的三组持续比例为 100%、54.2%、44.2%，N 为 78.3%、15.8%、10.8%。组配置、同组极值和设计界可能重合，来源标签允许重叠。

B0 持续受限的随机轨迹参数共 797 个，B1 有 703 个沿原方向越过原界，其中 702 个越界后 L 还能刷新相对穿越点的低值，B2 对应 767、766 个。近邻共 387 个，B1 为 314、313 个，B2 为 341、341 个。这里同一轨迹可贡献多个参数，不能将联合改善归功于某一维。NN 的 113 条曾触边轨迹中 B1 改善超过 0.001 dB 的 99 条、恶化 1 条，其余 13 条近似持平，7 条未触边全部近似持平。

[触边来源](tables/persistent_source.csv) · [10/20/50 步与四种门槛](tables/persistent_boundary_gradients.csv) · [实际截断](tables/projection_statistics.csv) · [逐维穿越与新异常](tables/release_diagnostics.csv)
{fig('05')}
## 十　哪些器件更受限

固定到局部半径墙再统计同维持续向外，每拓扑每方法 30 条。随机 Path 的 RS 为 29/30，RL 为 28/30，IND 的 W、RS 各 27/30，SD 的 W 为 26/30，RC 的 RL 为 25/30。近邻以 Path 的 Rmul 25/30、辅路长度 20/30、RC 的 RLF 17/30 较突出。Path 的 ibiass_a 在三种边界的全部 36,180 个梯度记录仍精确为零。历史符号探针验证过映射，当前结果只说明此处模型梯度缺乏信号。

[全部 32 个独立变量的单位、上下界频率、位移、梯度与终点分位](tables/parameter_level_analysis.csv)。覆盖比例同时提供 SI 长度比及线性/对数坐标跨度比。热图使用后者，持续栏包含任意有效边界。
{fig('06')}
## 十一　同一物理范围下，初始化仍有多重要

B2 同拓扑逐维 SI 端点完全相同，四拓扑分别 6、7、8、11 维。原始 z 的跨度保留，每个拓扑变量跨起点仍有 4–15 种跨度。B2 控制了物理范围，但起点位置和实际步幅仍同时变化，不能给出纯初始化因果份额。

Regular 的两法平均差从 1.6749 缩到 0.1402、0.1157 dB，分别缩小 91.6%、93.1%。B2 的剩余差 95% 区间为 0.0778–0.1581。Full 有 17/40 个 B2 目标两法差不超过 0.05 dB，但全部 40 个仍是 NN 的全带误差更低。B2 三起点 RMSE 标准差的目标均值 R 0.3291、N 0.0150，参数两两距离 0.2855、0.1805，预测曲线两两 RMS 差 0.7487、0.1068 dB。B2 头三槽胜出次数 R 为 17/9/14，N 为 19/8/13。近邻的优势同时体现在初始匹配、结果离散性和达标速度。

常规组随机 B0→B2 的绝对改善以 Path 最大（1.9725），其次 IND（1.9296）。Full 仍为 Path 最大（2.3463），仅从 B1 到 B2 看则是 RC 最大（0.6692），受单个困难目标影响。
[按拓扑与范围](tables/topology_comparison.csv) · [坐标跨度审计](tables/coordinate_scale_audit.csv) · [多起点](tables/multistart.csv)
{fig('03')}
"""
tail=f"""
## 十二　训练支持与外推风险

沿用 Topology.global_coords 的原始 design.json 物理范围，所有边界、所有方法共享同一距离标尺。RC 探索点允许超出单位区间且不裁剪。距离为各维变换归一化差的 RMS。固定半径为 0.1。排除训练点自身后，取同拓扑 Train 的 K20 距离第 95 百分位为稀疏阈值。风险计数为至少一维超出同拓扑合格训练极值或 K20 稀疏的并集。它是事后筛查指标，没有参与选优，也没有校准成物理失败概率。

{md(risk,'method boundary nearest k5 k20 radius01 displacement beyond_group beyond_group_train beyond_train sparse risk','方法 边界 最近 K5 K20 邻域数 位移 越组 越组Train 越Train 稀疏 并集')}
240 个终点均无精确训练组合（距离阈值 10⁻¹²）。R 的 B2 有 10 个风险标记，其中 6 个在 Regular。N 的 B2 有 3 个，其中 1 个在 Regular。N 从 B0 到 B1 最近距离上升，但 K20 均值略降。不能用单个最近点距离代替局部密度判断，也不能从逐维内插推断 OP 合格。B2 随机候选的预测收益伴随更明显的外推风险。
[训练阈值](tables/support_reference.csv) · [逐组覆盖](tables/training_support_analysis.csv)
{fig('09')}
## 十三　Path 历史异常的再检查

表中 RS、Rmul 是相对于各自原始起点的有符号变化率，1 表示增加 100%。
{md(path,'short method boundary start relative rmul lf core rmse nearest k20','目标 方法 边界 槽 RS Rmul 低频 核心 全带 最近 K20')}
- MP_4A_000767 的历史 S4A_117 对应 N 第 3 槽。B2 仍选该槽，RS 从增加 43.22% 变到 61.77%，Rmul 从 10.69% 到 59.82%，两维终步梯度均为负，分别截断 178、124 次。NN 低频误差从 3.71 降到 3.08，K20 升至 0.254。R 的 B2 同样出现大位移，RS 增 159.3%、Cmul 增 188.2%，K20 达 0.272。
- PATH_4C_D_001218 的 S4A_120 对应 N 第 2 槽。固定该槽，B2 的 RS、Rmul 增幅达到 50.51%、71.13%，末步梯度仍均为负，截断 163、62 次。B1、B2 都改选第 1 槽，B2 增幅变为 34.17%、46.44%。因此最终候选并非两项都继续增加。低频误差从 1.39 降到 1.19，K20 从 0.216 增到 0.240。两种起点策略在这两例的 B1、B2 均超过 Path 稀疏阈值 0.2297。
- 历史 S4A_120 的实测全带误差约 9.58 dB，说明预测匹配改善不能消除真实低频风险。没有用历史回传筛选新候选。所有图只画目标和 GNN 预测。

[36 条轨迹、11 维参数和梯度](tables/path_special_analysis.csv) · [固定原胜出槽](tables/path_matched_original_winner.csv) · [逐步记录](tables/path_trajectories.csv) · [频响数据](cases/)
{fig('11')}
## 十四　200 次更新是否足够

按最终胜出起点追溯连续轨迹，末 20 / 50 步改善为历史最低损失下降超过 10⁻⁹ dB²。首次达标步只在达到双阈值的轨迹中取中位数，包含第 0 步，连续达标不保证量化后达标。
{md(conv,'method boundary mean_best late20 late50 late20_gain late20_over_001 first_0.25_median first_0.5_median first_1_median','方法 边界 平均最优步 末20改善数 末50改善率 末20均降 超0.001数 首达0.25 首达0.5 首达1')}
R 的 B1、B2 全部 40 个胜出点都在第 200 步，均有 27 个末段降幅超过 0.001。B2 末段平均降幅很受 RC 影响。N 的 B1、B2 虽有 39 个末段仍刷新纪录，但没有超过 0.001。对随机宽域搜索尚不能确认 200 步充分，对近邻的追加收益证据弱。建议另行冻结起点做优化预算对照，同时观察稀疏度和量化损失。本轮严格止于 200 步。
[指定八个步数](tables/budget_checkpoints.csv) · [完整均值与中位数](tables/mean_curves.csv) · [首次达标数及终点差](tables/convergence_analysis.csv)
{fig('07')}
## 十五　结论与下一轮验证

1. 对冻结代理下的随机逆向能力，应修正基于 B0 的悲观判断。随机法在解除半径后的全部 120 条配对轨迹上改善。统一边界后仍有稳定的 NN 优势，不能据此取消近邻初始化。
2. 不建议保留统一 ±0.12 作为唯一默认方案。常规主方案优先 NN B1。对于高频触边的 Path 支路、IND 和 RC 参数，可独立考察按拓扑和变量自适应边界，同时跟踪支持距离和真实 OP。本轮未证明任何自适应策略有效。
3. 首轮 Spectre 建议在同一批目标上配对 NN B1、Random B1、Random B2，分别检验近邻主方案、去半径收益与统一边界增益。资源受限时优先覆盖两例 Path、RC_4C_D_001651、IND_4C_D_001279、各拓扑常规代表及高低风险分层。NN B2 的额外预测收益很小，可优先抽查换槽或越界样本。验证时逐一核对 OP、实际匹配、代理误差、低频响应及功耗，不以本轮达标率代替物理验收。

### 运行与复核记录

运行 {R.name}。B1 {vtime['B1']:.2f} 秒，B2 {vtime['B2']:.2f} 秒，合计 {vtime['B1']+vtime['B2']:.2f} 秒。B0 补算 {vtime['B0']:.2f} 秒。正式执行阶段含写盘共 {duration:.2f} 秒，不含前期审计、兼容回放和事后报告。新增 480 条轨迹、96,000 次更新、96,480 条状态、160 个最终候选。合并冻结 B0 为 720 条轨迹、240 个最终候选。直接 NN 不计入。

[新增候选清单](tables/spectre_candidate_inventory.csv) · [B1 固定参数](../../results/inverse/STEP4A_1/{R.name}/B1_full_group/candidate_manifest.json) · [B2 固定参数](../../results/inverse/STEP4A_1/{R.name}/B2_unified_topology/candidate_manifest.json) · [代码](../../boundary41/)

每个 batches 下的 NPZ 文件按 targets.csv 的零基行号和方法编号（0 随机、1 近邻）索引，包含 201×3×200 预测、梯度、投影前坐标和选优结果。实际 SI 步长在 projection_history.csv 的 si_update 列。B0_reference 的历史物理列按未导入处理，原物理结果以历史报告为准。原始数据、模型、配置和 Step 4A 文件只读。未训练、未采样、未生成 Linux 包、未启动 Spectre。
"""
(A/'report.md').write_text(intro+chapter+tail,encoding='utf8')
(A/'executive_summary.md').write_text(intro.split('## 一')[0].replace('[摘要](executive_summary.md)','[全文](report.md)')+
    '## 常规目标预测误差与双阈值达标率\n'+perf('regular')+rates('Regular')+
    '\n常规两法差距在 B2 缩小 93.1%，40 个目标仍全部由 NN 获得更低的 B2 全带预测误差。随机 B2 有 10/40 个训练支持风险标记。两例 Path 和 RC_4C_D_001651 需要专项验证。RC 的统一范围含 125 Ω 和 120 fF 授权扩展。随机宽域的 40 个优胜点都在第 200 步，值得独立研究预算。\n'+fig('01'),encoding='utf8')
shutil.copyfile(R/'run_metadata.json',A/'run_metadata.json')
summary=dict(run_id=R.name,seconds=vtime,wall_execution=duration,actual='PENDING_SPECTRE',surrogate='PENDING_SPECTRE',
    optimization_count=480,new_candidates=160,rc_extension=dict(rlf_min=125,clf_max=1.2e-13))
for k in ['sensitivity_analysis','predicted_success_rates','projection_statistics','paired_bootstrap','training_support_analysis','convergence_analysis']:
    summary[k]=json.loads(read(k).to_json(orient='records'))
(A/'analysis_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
