# Stage 4ABC 四拓扑联合研究

**研究判断：`PASS_WITH_WARNINGS`。建议进入 Step 2.5 开发侧整合审查。**

对 38,000 条正式开发响应复核了来源、频率轴和身份锚。OP Pass 为 28,477，其中核心命中 7,195（AB 为 3,426）。固定历史 OP 核心目标在全带 1 dB 下平均可找到 3.26 个拓扑的真实可行候选。等规模历史查询表明，增加候选数量和改变采样分布的效果并不相同。

## A · 性能分布与联合覆盖

|拓扑|AB → ABC OP 核心数|ABC OP 40–60 GHz ≥3 dB|ABC OP 峰值增益中位 dB|ABC OP 功耗中位 mW|OP 峰频×峰化新增格|
|---|---:|---:|---:|---:|---:|
|SD-CTLE|1,151 → 2,213|86|-3.48|0.804|1|
|CTLE-IND|1,177 → 2,609|408|-3.50|0.493|1|
|CTLE-RC|664 → 1,413|46|-3.89|0.577|1|
|CTLE-Path|434 → 960|440|-6.95|0.465|0|

OP 峰频×峰化的四拓扑交集采用共同的 77 格。下表按每拓扑在该格的最少样本数判定占格。频率目标只计算内点峰。核心为 [10,40) GHz × [3,10) dB，扩展为 [5,60) 或 [40,60) GHz 且 Peaking ≥3 dB。

|最少设计数|有覆盖 AB → ABC|仅一个拓扑 AB → ABC|至少两个拓扑 AB → ABC|无覆盖 AB → ABC|
|---:|---:|---:|---:|---:|
|1|70 → 70|18 → 17|52 → 53|7 → 7|
|5|57 → 63|17 → 18|40 → 45|20 → 14|
|10|50 → 57|18 → 18|32 → 39|27 → 20|

完整分位数含 10/25/40/50 GHz 增益、LF 增益、功耗以及有值的 post-peak 3 dB。峰频和交点缺失单独保留。另有五种联合网格及交集计数。

[性能分布](figures/01_performance_distributions.png) · [频响覆盖](figures/02_peak_peaking_coverage.png) · [交集](figures/03_coverage_intersections.png) · [联合网格表](tables/coverage_comparison.csv) · [交集表](tables/coverage_intersection.csv)

## B/C · 有向最近邻与等样本量对照

六种欧氏表示在全部 38,000 条上按阶段和拓扑穷举。圆周相位在固定的 3,000 条查询上穷举候选，用弦距下界排除不可能优于当前值的候选，再用原始角度复核。相对相位减去 100 kHz 相位；原始相位保留极性。MLP200 直接调用正式 response_matrix 的频点选择，匹配以共同物理 dB 计量，不使用按拓扑拟合的尺度。复数距离为 √mean(|Hq−Hr|²)。联合幅相条件在同一条候选记录上校验。

固定历史 OP 查询，1 dB 全带幅度，12 个异拓扑方向等权平均；完整 AB→ABC 为 **69.0% → 72.3%**。等容量 AB→ABC 为 **68.5% → 68.8%**；等容量 4B→4C 为 **67.9% → 67.4%**。等规模参考重抽 10 次，所有查询从参考库全局排除，等规模参考在四拓扑间与 OP 条件内采用共同容量。历史 Validation 与独立抽取的 4C 开发查询分别统计。

[有向热图](figures/04_directional_matching.png) · [累计分布](figures/05_nearest_distance_ecdf.png) · [等规模图](figures/06_equal_size_controls.png) · [全量匹配](tables/cross_topology_full.csv) · [固定查询匹配](tables/cross_topology_fixed.csv) · [抽样波动](tables/equal_size_comparison.csv) · [全带最大误差/P95/关键频点差](tables/fixed_nearest_point_differences.csv)

## D/E · 逆向可实现性、同目标功耗与绝对增益

核心 OP 历史目标共 354 条。1 dB 下 K=0/1/2/3/4 的实际计数为 0/40/15/112/187，平均 K=3.26。这些目标本身来自观测电路，K 衡量当前样本库有多少可替代拓扑。

|约束（历史核心 OP 目标）|存在可行候选比例|
|---|---:|
|全带幅度 ≤1 dB|100.0%|
|核心幅度 ≤1 dB|100.0%|
|全带和核心均 ≤1 dB|99.2%|
|全带 ≤1 dB 且峰值 ≥−5 dB|75.7%|
|全带 ≤1 dB 且原始圆周相位 ≤10°|100.0%|
|全带 ≤1 dB 且相对圆周相位 ≤10°|100.0%|
|复数 RMS ≤0.05|95.8%|
|全带 ≤1 dB、峰值 ≥−5 dB、功耗 ≤1 mW|74.3%|
|全带 ≤1 dB、峰值 ≥0 dB、功耗 ≤0.5 mW|9.9%|

在至少一个候选的目标×拓扑组合中，独立参数组合数中位为 **52.0**；最远候选到最近幅度候选的同拓扑归一化参数 RMS 中位为 0.394。这些候选的功耗跨度中位为 1.540 mW。参数差按各自拓扑的固定物理尺度计算。离散 Pareto 最小化幅度误差和功耗、最大化峰值增益，所有前沿点均有真实 UID；相同目标向量保留一个代表。这是已模拟样本库的前沿。

历史核心目标按来源拓扑平衡后的最低功耗胜出比例为 CTLE-IND 66.5%、CTLE-Path 17.6%、CTLE-RC 6.8%、SD-CTLE 9.1%、none 0.0%。

[K 分布](figures/07_feasible_topology_count.png) · [增益/功耗与 Pareto](figures/08_gain_power_and_pareto.png) · [各目标可行性](tables/feasible_topology_count.csv) · [参数多解](tables/inverse_parameter_diversity.csv) · [约束敏感性](tables/gain_power_sensitivity.csv) · [全库前沿](tables/pareto_global_candidates.csv) · [最低功耗胜出](tables/pareto_topology_comparison.csv)

## F · SD-CTLE 与 CTLE-RC

|固定历史 OP 有向匹配|全带 1 dB|LF 归一化 1 dB|核心 1 dB|原始相位 10°|相对相位 10°|复数 0.05|
|---|---:|---:|---:|---:|---:|---:|
|SD-CTLE → CTLE-RC|99.5%|100.0%|100.0%|100.0%|100.0%|91.6%|
|CTLE-RC → SD-CTLE|100.0%|100.0%|100.0%|100.0%|100.0%|89.6%|

同一个历史 SD/RC 来源目标、两拓扑各有 1 dB 候选时（995 条），RC 的最低功耗较低比例为 48.8%，RC−SD 功耗差中位 0.001 mW。固定参考下，只在本拓扑可匹配且自身等容量匹配率至少 80% 的历史 OP 目标数，SD 为 1，RC 为 0。边界支路组有更多参数备选，4C Step 1 显示归一化形状新增比例偏低。两拓扑高度重叠与历史 MLP 混淆相符，数据未隔离 RC 支路的独立效应。

[SD/RC Bode](figures/09_sd_rc_representative_bode.png) · [有向专项统计](tables/sd_rc_overlap.csv) · [同目标功耗差](tables/sd_rc_same_goal_power.csv) · [专项组分布](tables/physical_group_focus.csv)

## G · IND 的核心候选与 Path 的高频、极性和低频误差

- **CTLE-IND / core**。历史查询 125 条，异拓扑最小幅度 RMS 的中位数 0.597 dB。约束内仅本拓扑可匹配且自身等规模成功率 ≥80% 为 8 条。目标峰值增益中位 -4.91 dB，功耗中位 0.462 mW。
- **CTLE-IND / high**。历史查询 21 条，异拓扑最小幅度 RMS 的中位数 0.554 dB。约束内仅本拓扑可匹配且自身等规模成功率 ≥80% 为 0 条。目标峰值增益中位 -9.38 dB，功耗中位 0.293 mW。
- **CTLE-IND / small_ind_H_AB_P20**。历史查询 67 条，异拓扑最小幅度 RMS 的中位数 0.358 dB。约束内仅本拓扑可匹配且自身等规模成功率 ≥80% 为 0 条。目标峰值增益中位 -7.28 dB，功耗中位 0.493 mW。
- **CTLE-Path / core**。历史查询 47 条，异拓扑最小幅度 RMS 的中位数 1.216 dB。约束内仅本拓扑可匹配且自身等规模成功率 ≥80% 为 32 条。目标峰值增益中位 -10.06 dB，功耗中位 0.480 mW。
- **CTLE-Path / high**。历史查询 14 条，异拓扑最小幅度 RMS 的中位数 1.203 dB。约束内仅本拓扑可匹配且自身等规模成功率 ≥80% 为 11 条。目标峰值增益中位 -11.39 dB，功耗中位 0.315 mW。

四拓扑历史 OP 查询的 100 kHz 相位绝对值 >90° 的计数为 SD-CTLE 381/381、CTLE-IND 340/340、CTLE-RC 366/366、CTLE-Path 0/386。减去低频相位可检验形状重叠，原极性仍影响目标复数传递函数。IND 核心目标数量领先，可优先纳入候选，小电感优势应在共享增益与功耗阈值下判断。

以 Path 的历史 OP 目标为查询，10° 容差内，指向 SD、IND、RC 的原始相位匹配率分别为 0.0%、0.0%、0.0%。改按相对低频相位，对应比例为 92.7%、92.2%、93.3%。这些是单独的相位距离，幅相联合约束另见候选表。

Path 低频高误差历史目标对同拓扑全量参考的中位 RMS，AB→ABC 为 0.2378 → 0.1771 dB；等容量 B→C 为 0.2438 → 0.2794 dB。高误差标记复用 Step 1 已对齐的 Step 3D 验证结果。候选距离衡量空间支持，实际 GNN 误差尚待重新训练验证。

[IND/Path 实例 Bode](figures/09_ind_path_representative_bode.png) · [高误差图](figures/11_path_historical_high_error.png) · [专项分层](tables/ind_path_special_analysis.csv) · [目标与候选 UID](tables/representative_cases.csv) · [高误差近邻](tables/historical_high_error_coverage.csv)

## H · 特征可分性及后续输入实验

|表示|固定历史 OP 查询五近邻平均同拓扑比例|
|---|---:|
|B02_mlp200_db|67.5%|
|B01_full_db|67.4%|
|relative_phase_chord_deg|71.4%|
|mlp_db_plus_relative_phase_w0.25|69.2%|
|mlp_db_plus_relative_phase_w1|68.9%|
|mlp_db_plus_relative_phase_w4|69.1%|
|B06_complex|71.2%|
|B07_core_db|46.9%|

参考库以四拓扑等容量、固定抽样比较。幅相组合以 1 dB 为幅度尺度、10° 为相位弦距折算尺度，相位平方项权重为 0.25、1、4。圆周相位匹配和特征纯度的弦距使用不同统计定义。PCA 和 t-SNE 复用同一均衡样本清单，图只辅助观察。纯度是描述性近邻比例。

保留 200 点幅度基线。后续建议在相同 UID 和训练预算下验证相对相位、复数和核心频段特征，同时考察 Top-K 候选拓扑选择及最终增益／功耗门槛。

[特征图](figures/10_feature_separability.png) · [纯度与同/异拓扑距离](tables/feature_representation_comparison.csv) · [PCA/t-SNE 输入 UID](tables/embedding_coordinates.csv)

## 研究边界与 Step 2.5

- 4C 扩充了高密度可用候选。固定等容量对照和鲁棒占格用于判断扩张程度，超出已观测候选的设计能力仍待验证。
- 当前证据不支持按总量继续均匀加采样。若通信系统目标和约束冻结后仍出现高频稀疏格、低增益或 Path 低频覆盖缺口，可再设计目标导向试验。
- Step 2.5 可检查开发侧 schema、采样计划和 4,500 条/拓扑门槛。历史 UID 划分保持不动，按固定规则为新增开发样本分配用途，盲测保持隔离。训练集预处理和模型输入消融属于后续阶段。
- 现有 OP 属数值可行性。本轮的功耗和增益上限是研究敏感性条件。连续参数解、系统性能和实际拓扑筛选收益需要代理模型、Spectre 与通信链路验证。
- CTLE-IND 4A 曾有一条近并列峰频的历史工程警告，沿用后续复核及发布派生指标。没有使用外部系统目标或独立盲测结果。相位精确搜索限于 3,000 条固定查询。等样本量表报告参考重抽样波动，未计算目标查询 bootstrap 区间。

入口锚和运行参数见 [run_metadata.json](run_metadata.json)。独立抽样重算 140 项，通过 140 项。重现命令及模块范围见 [README](README.md)。
