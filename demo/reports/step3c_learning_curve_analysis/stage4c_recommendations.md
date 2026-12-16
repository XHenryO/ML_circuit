# Stage 4C 研究建议（本次分析，不执行仿真）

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
