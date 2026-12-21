from base import *
import markdown,base64,html,re
s=load('summary');p=load('paired');x=load('combined_results')
alltop=s[s.topology=='All'];full=alltop[alltop.scope=='Full'];end=full[full.budget==2000]
k=['method','boundary']
def fmt(v):
    if pd.isna(v):return '—'
    if isinstance(v,(float,np.floating)):return f'{v:.5f}'.rstrip('0').rstrip('.')
    if isinstance(v,(bool,np.bool_)):return '是' if v else '否'
    return str(v).replace('|',' / ')
def table(g,fields,headers):
    cols=fields.split()
    assert len(cols)==len(headers.split()),(fields,headers)
    return '\n|'+'|'.join(headers.split())+'|\n|'+'|'.join(['---']*len(cols))+'|\n'+'\n'.join('|'+'|'.join(map(fmt,row))+'|' for row in g[cols].itertuples(index=False,name=None))+'\n'
def grid(g,key='rmse',idx=k):
    a=g.pivot(index=idx,columns='budget',values=key).reset_index()
    a.columns=list(map(str,a.columns))
    return table(a,' '.join(idx)+' 200 500 1000 2000','方法 边界 200 500 1000 2000')
def pic(n):return f'![{n}](figures/{n}.png)'
def put(file,data):(REPORT/file).write_text(data,'utf8')
intro="""# 四拓扑逆向优化的精度、边界与代理分歧

FITTING-C3A-01　｜　2026 年 12 月 21 日　｜　40 个固定目标 · 480 条轨迹 · 640 条正式候选

**建议将 NN_C + B2 的 500 步作为首轮筛选预算，保留 2000 步用于精细搜索。** 500 步时 Model C 自评的全带及核心 RMSE 都不超过 0.05 dB 的目标为 40/40，200 步为 38/40。2000 步的全带均值最低，为 0.01248 dB，核心为 0.01019 dB。按代理自评，这一组合在 40 个目标上逐一优于同条件 GNN。

**真实电路表现仍待验证。** 2000 步 NN_C + B2 中，没有一个候选同时获得两套代理双频段 0.1 dB 以内的评价。26/40 在 GNN 下至少一项超过 0.25 dB。Path 的低频抵消、RC 的边界扩展和跨代理分歧应进入下一轮验证。两套代理都可能出错。

## 全部 40 个目标的自评全带 RMSE

各单元格单位为 dB。按每目标的 RMSE 算术平均，量化后胜者计入。图中 R 代表 Random，NN 代表历史近邻。
"""+grid(full)+"""
Random_C 增加步数有明显收益。B2 从 0.26586 降到 0.02355 dB，仍比同预算 NN_C 高 0.01107 dB。B1 的 0.26852 dB 主要由单个 RC 困难目标拉高。NN_C 的 B2 量化撞边为 10/40，少于 GNN 的 13/40。Random_C 的 B2 则为 13/40，多于 GNN 的 7/40。

本轮只改变器件变量。四个模型为 AB 各 4000 个训练设计拟合的冻结版本，GNN-ABC-01 使用 ABC 共 30400 个训练设计。模型、训练集与执行方式均有差异。本比较只能评价现有系统的预测结果。
"""
put('executive_summary.md',intro+'\n[完整研究报告](report.md) · [独立离线版](report.html)\n')
parts=[intro,pic('02'),"""## 1　如何保证对照一致

迁移前后分别启动隔离进程。四拓扑每个 500 条历史开发测试设计，1201 点与正式 200 点逐点一致，同设备新旧梯度差为零。模型按 SD / IND / RC / Path 注册为 C8、C6、C6、C6，共享系数数目分别为 68、91、91、168。注册、迁移清单和历史复算结果随包保留。

历史对照来自 STEP4A_2 的 run_20261220T160139Z。只读追溯到 4A.1 的 run_20261220T112704Z 和 4A 的 run_20261219T145748Z。恢复 GNN 验证最佳轮次 51，校验数据、模型、源码与历史输出摘要，未重复训练或优化 GNN。原来在 4A.1 对 4A.2 的复现中，RC_4C_D_001651 的 NN_GNN B2 第三起点在 200 步跨过舍入分界，逐点差 0.020640 dB。保留 4A.2 正式数据及其复现例外。

- 目标从冻结的验证集读取。每拓扑 6 条核心型、2 条普通型、2 条困难型，前两类构成 Regular。困难样本沿用历史 GNN 误差筛选，可能对 GNN 不利。4A、4B、4C 分别为 5、15、20 条。与各拓扑 AB Train 的 UID、duplicate_group、逐项相等设计及相对容差 10⁻¹² 的近等设计四项重叠均为 0。真实器件参数只用于重叠审计。
- 历史 240 个槽位、UID、组别和 SI 原值全部复用。B1 是配置采样盒与同组 OP-pass Train 极值的交集。B2 在同一组内 z 坐标扩大边界，RC 可达 125 Ω 与 120 fF。log 字段先在对数域映射再取指数。无零跨度槽位或额外缩放。不运行 B0。4C 只用于历史对照、初始化、支持分析与目标评价，未用于拟合或校准。
- 用 CPU float64 eager 每拓扑并行 120 起点，Adam 默认参数，学习率 0.01，种子 42，无重置、早停、裁剪或附加约束。每次更新存 raw 再投影。损失等于全部 200 点 MSE 与 10–40 GHz 内 20 点 MSE 各半，核心点同时参与全带项。加权 RMSE 为损失平方根。低频为 100 kHz–100 MHz，高频为大于 40 GHz 至 100 GHz。
- 每个预算从同一条连续轨迹的 0 至 T 步取各起点最小损失。按历史网格就近取整并夹到盒内可行网格，无步长项用 15 位有效数字。重新前向评价三个量化候选，按加权损失最小值取胜，相等取首个。初值误差对应胜出槽位，绝对及相对改善见 all_starts 与 summary。16 个检查步另存 snapshots。

**数值复核。** 冒烟覆盖全部 480 个槽位的前十步，各拓扑抽 4 条单独复核。中心差分步长 10⁻⁶，绝对差除以 max(1, |自动微分|) 后最大 6.56×10⁻⁸。首轮量化时一次计算 120 行的点积，复核发现 28_0_B1 在 500 步两起点近乎并列，换回历史三行点积时胜者改变。已归档初版并重跑。640 个胜者仅该例从槽 1 改为 2，最大全带 RMSE 变化 5.99×10⁻⁹ dB 以内。正式数据全部采用三行量化损失复评。

独立复核 960480 个状态，重新计算全部 Model C 预测和梯度，逐步重建 Adam 一二阶矩及 960000 个原始提议，并检查投影、历史最优、网格和输出映射。损失、Adam 提议、逐点响应、梯度的最大绝对差分别为 1.43×10⁻¹³、4.45×10⁻¹⁶、2.49×10⁻¹⁴、6.81×10⁻¹³ 以内。没有 NaN、Inf、低于 −40 dB 或 |∂L/∂z| 大于 1000 的状态。另存 Path 每条轨迹抵消最强、低频最低和梯度最大处，不将监测阈值加入优化。

## 2　误差分布与双频段达标

下表为 2000 步 Full。中位数至最大值均按逐目标全带 RMSE 计算。池化值先合并平方误差再开方。双达表示两项均不超过 0.1 dB。全部预算与分层的六个阈值、数量和百分比见 thresholds.csv。
""",table(end.assign(passed=(end.both01*40).round().astype(int)),'method boundary core weighted lf high rmse_median rmse_p90 rmse_p95 rmse_max pooled passed','方法 边界 核心 加权 低频 高频 中位 P90 P95 最大 池化 双达/40'),pic('03'),"""### 历史分层及目标来源

下列为 2000 步全带均值。困难组共 8 条，每拓扑 2 条，仅作描述。AB 与 4C 各 20 条，阶段间目标构成不匹配。NN_C B2 的两个来源均值接近，Random_C B1 的来源差异主要来自单个 4C 的 RC 目标。不能据此推断全体 4C 分布的泛化能力。
""",table(alltop[alltop.budget==2000].pivot(index=k,columns='scope',values='rmse').reset_index(),'method boundary Regular Difficult Full AB 4C JointClean History_D_clean','方法 边界 常规32 困难8 全40 AB20 4C20 共同排除后37 历史排除后38'),pic('09')]
pairs=p.query("scope=='Full' and topology=='All' and kind=='budget' and left.str.endswith('_C')")
parts.extend(["""## 3　增加迭代次数的收益

曲线取每个目标三起点之中的连续历史最低加权 RMSE，再取均值。它与表中的量化全带误差不同。胜者可因量化而切换。
""",pic('01'),"""配对收益为早期减后期的全带均值。按目标 UID 整体有放回抽样 10000 次，种子 42，报告百分位 95% 区间。改善与恶化按 ±0.001 dB 区分。反转指同一胜出槽位的连续损失下降、量化损失却上升。区间反映这批目标的变异，未校正多重比较，不涵盖换模型、换起点或实测的不确定性。
""",table(pairs,'left boundary budget right_budget rmse_delta ci_low ci_high improved worse switches quant_reversal','方法 边界 从 到 收益 下限 上限 改善数 恶化数 换胜者 反转数'),"""两个 Random 组从 200 到 2000 步的改善区间均高于零。B2 的 2000 步仍略逊于 NN_C B2 的 200 步，差约 0.00106 dB。NN_C 已在 200 步达到双频段 0.1 dB 目标，但不能视为收敛。B2 在 1000 至 2000 步仍有 18 个目标改善超过 0.001 dB，17 个换了胜者。全带收益均值只有 0.00170 dB。

量化把邻近连续解映射到不同的网格点，且优化的是全带与核心合成的损失。例如 MP_4A_000372 的 NN B1 槽 1 从 1000 走到 2000 步，连续损失约从 0.00440 降到 0.00436 dB²，量化损失从 0.00441 增为 0.00442 dB²，全带从 0.06944 增为 0.07218 dB，核心却改善 0.00294 dB。正式流程没有用较早的量化结果替换它。
""",pic('10'),"""### 拓扑与耗时

B2 下，SD 的 NN_C 从 500 到 1000 步仅降 0.00012 dB，可先停在 500。IND、Path、RC 的同期降幅约 0.00303、0.00380、0.00322 dB，在乎毫分贝差距可用 1000 步。随机初始化的 IND、Path 从 1000 到 2000 仍分别改善约 0.02729、0.02341 dB，优先给足预算。各拓扑样本少，这些是筛选建议。
""",pic('04'),"""正式 160 批共 24.63 秒，含优化、量化、校验与写盘，不含预检和分析。早期预算计时取同一次运行的累计时钟，未另跑四遍。CPU 按拓扑并行、同拓扑的 40 批等分优化耗时，不能当作单批独占延迟。历史 GNN 用 GPU CUDA Graph，34_0_B1 在 500–750 步计时跨越约 33186 秒，原总耗时 33738.18 秒。沿用历史仅在耗时均值排除该批，其余 159 批合计 548.18 秒，纯优化 463.04 秒。不能从此计算纯模型加速比。

以下为三起点一批的平均累计优化秒数。
""",grid(full,'seconds'),pic('11'),"""## 4　撞边、条件约束与外推风险

历史定义为 z 距单侧界不超过 10⁻⁹，量化判定用 SI 相对容差 10⁻⁹。raw 与投影结果相差超过 10⁻¹² 计一次越界提议，距离取绝对差累计。持续受阻指最后 20 个状态至少一个相同变量都在边界且负梯度向外、梯度模超过 10⁻⁶。零跨度不计。表中为 2000 步胜者的比例或均值，首次步为曾撞边者的中位数，阻断比为阻断距离除以提议位移后取均值。
""",table(load('boundary_analysis').query("scope=='Full' and topology=='All' and budget==2000 and level=='winner'"),'method boundary ever any_projection median_first_hit instant_hit best_hit quant_hit blocked_ratio projection_rate max_simultaneous','方法 边界 曾撞 提议越界 首次步 端点 连续最优 量化 阻断比 变量步投影率 同撞峰值'),pic('06'),"""NN_C B2 在所有 120 个起点中有 47.5% 曾撞边，量化后 27.5%，对应 GNN 为 50% 与 32.5%。只看正式候选，NN_C B2 的量化撞边组全带均值为 0.01511，未撞组 0.01160。B1 两组为 0.01893 与 0.01246。目标难度也会影响撞边，不能作因果解释。随机组出现反例，B2 虽减少了曾撞轨迹，量化胜者的撞边率反而为 GNN 的 32.5% 对 17.5%（前者为 Model C）。逐变量上下界、最长连续停留、越界次数、方向和阻断距离见 parameter_diagnostics、gnn_diagnostics、device_stats。
""".replace('反而为 GNN 的 32.5% 对 17.5%（前者为 Model C）','为 32.5%，高于 GNN 的 17.5%'),pic('05'),pic('07'),"""### 两种支持域独立评估

两项均沿用 design.json 线性或对数全局坐标，以欧氏距离除以维度平方根。历史池仅含 ABC 中 AC 有效且 OP 通过的训练样本，AB 池用各拓扑实际拟合的 4000 条训练设计。各自统计最近、第五、第二十邻居距离。超过自身训练池留一第 20 邻距 P95 判为稀疏。原 AB 采样盒取 4A 和 4B 所有正式采样组的并集，另列实测训练逐维极值。外推标记与模型可信度需结合使用。

下表是 2000 步时的比例。跨起点离散为三个量化全带 RMSE 的总体标准差再对目标平均。最后一列是胜者轨迹最大绝对梯度。
""",table(end,'method boundary sparse ab_sparse outside_ab_box outside_ab_train rmse_std grad_max','方法 边界 历史稀疏 AB稀疏 AB盒外 AB极值外 起点离散 梯度峰值'),pic('12'),"""B2 降低了随机初值的敏感性，也让 NN_C 的 AB 极值外候选从 0 增到 5 条，AB 稀疏从 2 增到 3 条。约束放宽有代价，不能用是否在盒内代替邻域密度。全体起点最大 |∂L/∂z| 为 798.05，出现在 IND 随机起点。NN_C B2 胜者最后 200 个状态平均约 15.1% 的相邻步损失反升，NN_GNN B2 约 49.4%。微小反升不等于发散。

### 物理诊断与可检验假设

以 0.9 V 电源、40 fF 固定负载为参照，压降用 RL × Ibias，Path 增加半个辅助偏置电流再乘 RL。余量为电源减压降，仅是负载直流估算。高压降、峰化取 AB P95，弱阻尼与抵消比取 P05，低频增益与 RC 时间常数取双尾。阈值在 ab_reference.csv，物理分项在 support_distance 与 physical_summary。各项均未进入损失。

- **SD** 的 NN_C B2 候选 SD_4C_D_001446 压降约 0.576 V，超过 AB P95 的 0.380 V，余量约 0.324 V，且 AB 稀疏。建议核对偏置与饱和裕量。
- **IND** 的串联负载近似阻尼为 RL × √(CL/L) / 2，忽略有源器件与寄生。IND_4B_003779 的阻尼约 0.313，L/RL 为 10.32 ps，峰化 11.01 dB。2000 步八组胜者均未进入阻尼 P05 以下或峰化 P95 以上。IND_4A_000731 的 NN_C B2 压降 0.368 V 高于 0.331 V 阈值，需另查压降。
- **RC** 的 NN_C B2 有 3 条 RLF 低于 250 Ω、1 条 CLF 高于 80 fF。RC_4C_D_001651 同时取约 164 Ω 与 120 fF，超出 AB 采样盒并集。RC_4C_D_002141 的时间常数仅 1.84 ps，低于 AB P05 的 4.11 ps。建议复核极点位置与量化误差。
- **Path** 的抵消比取解析式低频两项之差的绝对值除以两项幅值之和。MP_4A_000767 的 NN_C B2 值 0.0426，100 kHz 增益约 −29.16 dB。全轨迹最低抵消比 0.0294 出现在此目标 NN B1 槽 3 第 2 步，增益 −32.20 dB，梯度峰值 76.44。NN_C B2 十条辅助参数均未量化撞边，B1 有两条。B2 最大估算压降约 0.224 V，低于 0.391 V 的高压降线。历史 GNN 全部 Path 状态的 ibiass_a 梯度为 0，Model C 该量有非零梯度。这是需要验证的分歧来源，不能据此断定哪个代理真实。
"""])
parts.extend(["""## 5　GNN 配对与双向交叉评价

下表逐目标比较 GNN 自评减 Model C 自评，正数说明 Model C 对自己的候选预测误差更小。改善或恶化以 0.001 dB 为界。方法列为历史侧，与同名初始化的 C 配对。完整分层见 model_comparison.csv。
""",table(p.query("kind=='model' and scope=='Full' and topology=='All'"),'left boundary budget rmse_delta core_delta weighted_delta improved worse ci_low ci_high','历史侧 边界 步数 全带差 核心差 加权差 改善数 恶化数 下限 上限'),"""固定原胜者与器件向量，两套冻结模型分别预测，未参与排序。对历史 GNN 原候选仍用归档曲线作正式自评，同一权重独立回放逐点最大差约 8.67×10⁻⁶ dB。两曲线之差的全带 RMSE 为分歧，交叉误差则是另一模型预测相对目标的 RMSE。

以下均为 2000 步的 40 条候选。共同达标要求两套模型的全带与核心四个误差都不超过 0.1 dB。明显分歧要求自身双达 0.1 dB，而另一模型至少一项超过 0.25 dB。
""",table(end.assign(agree=(end.both_good*40).round().astype(int),reject=(end.disputed*40).round().astype(int)),'method boundary rmse cross_full gap_full gap_core agree reject','方法 边界 自评 交叉 分歧全带 分歧核心 共同达标数 明显分歧数'),pic('08'),"""合计 640 个 Model C 候选中，共同达标 6 条、明显分歧 338 条。GNN 的 640 条分别为 30、36 条。各预算多次使用同一目标，不能当作 640 次独立试验。NN_C B2 在 2000 步的 Path 全带分歧均值 2.15648 dB，其他三拓扑在约 0.25–0.28 dB。MP_4B_001379 抵消比并不极低，仍有 2.55 dB 分歧，可能还涉及辅助电流敏感度。低自评误差、高分歧或低密度只提示代理误差可能被利用，不能证明模型偏差方向。

## 6　异常、影响与共同排除

按历史定义在每个分层、条件、指标内同时检测原值与 log10 值。阈值取 Q3 + 1.5 IQR 与单侧 0.67449 × (x − 中位数) / MAD > 3.5，MAD 为零禁用后者。平方份额达到 10%、25%、50% 分别为关注、严重和支配。outliers.csv 保存逐条留一均值、池化值及排名，rank_sensitivity 保存第一名变化。分层内困难样本少，须谨慎解读。

Full 全带至少一次达到 25% 的历史 GNN 名单为 RC_4C_D_001651 与 MP_4A_000767。Model C 为 RC_4C_D_001651 与 MP_4A_000372。跨系统共同排除并集后保留 37 条，仅作敏感性分析。这个 37 条集合与历史 C37 不同，后者排除的是 PATH_4C_D_001218 而非 MP_4A_000372。membership 保留完整成员。每个组合单独移除最大误差的非配对敏感性如下。
""",table(load('sensitivity').query("scope=='Full' and budget==2000").assign(short=lambda g:g.removed.str.split('|').str[-1]),'method boundary short original remaining','方法 边界 单独移除 原始均值 余39均值'),"""RC_4C_D_001651 的 Random_C B1 在 moderate_peaking 组有 7 个参数量化撞边，2000 步全带 9.20321 dB，单目标平方份额最高达 99.75%。相同目标用 Random_C B2 为 0.13472 dB，用 NN_C B1 已达 0.01421 dB。初始化与边界的交互比单纯增步重要。MP_4A_000372 在 NN_C B1 最高贡献 37.26%，在 NN_C B2 的 2000 步降至 0.01120 dB，仍需注意交叉误差 0.97 dB。

## 7　下一阶段验证优先级

1. **一致性对照**。先保留表内 SD 样本作为小分歧参考，涵盖 GNN 和 Model C。表内先要求双方双达 0.1 dB、没有量化撞边、历史与 AB 均非稀疏、在 AB 采样盒内、物理分项未落入指定尾部，再按每个目标与方法挑最大误差最小者。此筛查只用于建议，不回写正式候选。
2. **主力与预算对照**。选 NN_C B2 的 500 和 2000 步同目标配对，加入 NN_GNN B2 的 2000 步。SD_4C_D_001446、IND_4A_000731 分别检查高压降和电感负载，RC_4C_D_001651 加入 NN_C B1 以分离边界效应。Random_C B2 可作初始化对照。
3. **分歧压力样本**。优先检查 MP_4A_000767、PATH_4C_D_001218、MP_4B_001379 与新增的 MP_4A_000372，覆盖抵消、辅助偏置与量化。应同时记录真实 AC、数值 OP、功耗及两套代理对同一实测曲线的偏差。

所有真实候选指标 actual_rmse、surrogate_rmse、numeric_op、power 均为 PENDING_SPECTRE。本轮未创建仿真任务。
""",table(load('recommended_review').query('screen'),'short candidate_uid dual_max','目标 候选编号 四项最大误差'),"""## 8　异常样本图册

覆盖历史关注名单及任一分层和指标的严重贡献目标。每图的误差曲线用四预算各自的胜者，梯度、累计投影和参数轨迹追踪 2000 步胜出槽位。左上图的颜色同时适用于各预算与梯度投影图。cases 目录以短 ID 命名，每份表含 32 条记录、完整 UID、初值、连续和量化 SI 向量及分歧。曲线分片可按 candidate_uid 还原。"""])
for uid in jread(R/'analysis.json')['focus']:
    h=x[(x.short==uid)&(x.budget==2000)&(x.method=='NN_C')&(x.boundary=='B2')].iloc[0]
    desc={'SD-CTLE':'优先检查负载压降及低频增益','CTLE-IND':'优先检查 L/RL 与负载峰化','CTLE-RC':'优先检查 RC 时间常数和组内边界','CTLE-Path':'优先检查低频抵消与辅助电流敏感度'}[h.topology]
    parts.extend(['### '+uid,f'NN_C B2 在 2000 步的全带自评 {h.rmse:.5f} dB，GNN 复评 {h.cross_full:.5f} dB，量化撞边 {h.quant_count} 项，估算压降 {h["drop"]:.3f} V。{desc}。',pic(uid)])
md='\n\n'.join(parts)
put('report.md',md)
body=markdown.markdown(md,extensions=['tables','toc','sane_lists'])
def inline(m):
    data=base64.b64encode((REPORT/m[1]).read_bytes()).decode()
    return 'src="data:image/png;base64,'+data+'" loading="lazy"'
body=re.sub('src="(figures/[^"]+)"',inline,body)
body=body.replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>')
nav=''.join(f'<a href="#{link}">{txt}</a>' for link,txt in re.findall('<h2 id="([^"]+)">([^<]+)</h2>',body))
put('report.html','''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>C3A · 四拓扑逆向优化</title><style>
body{background:#f4f7f9;color:#183447;font:16px/1.85 "Microsoft YaHei",sans-serif;margin:0}
main{max-width:1100px;margin:auto;padding:3vw 5vw;background:white}h1{font-size:clamp(25px,3vw,40px);border-top:6px solid #05877b;padding-top:18px}
h2{border-bottom:1px solid #bdcfd7;margin-top:48px;color:#12685f;scroll-margin-top:64px}h3{margin-top:36px}li{margin-bottom:10px}
.scroll{overflow:auto;margin:18px 0}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:7px 12px;border-bottom:1px solid #d7e3e8;text-align:right}th{background:#1b435c;color:white}tr:nth-child(even){background:#f0f6f8}tr:hover{background:#dff4ef}
img{max-width:100%;display:block;margin:26px auto}nav{position:sticky;top:0;z-index:1;display:flex;overflow:auto;background:#10344c}
a{padding:10px 15px;color:white;white-space:nowrap;text-decoration:none;font-size:14px}a:hover{background:#087f78}
@media print{nav{display:none}table{font-size:9px}td,th{padding:2px}.scroll{overflow:visible}img{break-inside:avoid;max-height:80vh}}
</style><nav>'''+nav+'</nav><main>'+body+'</main></html>')
print('report',len(md),len(body))
