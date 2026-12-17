# Step 3D 训练预算诊断与 Stage 4C 准备建议

## 实验范围与状态

复用 `demo/train/baseline.py::execute`、现有 GNN、loader、固定 4k/topology subset、Scaler 与 `evaluation.metrics.evaluate_gnn`；正式模型代码、正式配置、split、权重和结果未修改。训练只做 Validation 选优与评价。
运行状态：**COMPLETE**。本轮计划 6 次训练（3 个配对 seed），已汇总 6 次。
设备环境：Python 3.13.13，NumPy 2.5.4，PyTorch 2.11.0+cu128，CUDA runtime 12.8，PyG 2.8.1，device=cuda；GPU=NVIDIA GeForce RTX 5070 Ti。
静态预检：PASS；训练 n=16000、固定 val n=2000，每拓扑训练数 {'CTLE-RC': 4000, 'SD-CTLE': 4000, 'CTLE-Path': 4000, 'CTLE-IND': 4000}，Scaler n_samples_seen_=[16000]。同 subset seed=42，配对 Training Seed=42/43/44。

## 配置与可恢复性

Baseline 逐项继承 `demo/configs/gnn_01.yaml`：hidden=256、4 层、Adam 1e-3、batch=256、weight decay=0、scheduler patience=3、early stopping=7、最大 1000 epoch。Step 3C 的 15 次 GNN 在 38–128 epoch 早停，最佳点均在结束前 7 轮，且学习率多次下降。Extended 保持其余内容，只将 scheduler patience=6（原值 2 倍）、early stopping=28（原值 4 倍）、最大 2000 epoch（2 倍），给多次降学习率留下恢复窗口。每 epoch 保存 `last.pt`、`training_history.csv`，验证改善时保存 `best.pt`；异常逐项写入 failures.jsonl。
逐次配置、身份、UID、Scaler、runtime、历史、checkpoint 均在每个新 run 子目录；配对 config 和 UID 清单位于诊断父目录。复用加载器会将完整数据 bundle（含 Test 的原始数组及 UID 元数据）载入内存；没有生成 Development Test 预测或指标，Test 未参与训练、选模或指标汇总。
训练使用生产入口的 Python、NumPy、PyTorch 种子设置。CUDA/PyG 的并行运算未强制确定性算法；同 seed 仍可能有数值差异。六次训练环境记录在每个 run 的 runtime.json，固定子集只反映训练随机性。
因前台 GPU 负载及内存压力，seed 43、44 扩展组分别在已保存的第 62、85 轮后中断，随后通过 `resume_budget.py` 串行恢复。恢复保留优化器、scheduler、早停计数和随机状态；中断时尚未保存的轮次不计入更新。原目录保留中断标记，新目录保存恢复来源。
本对照同时调整 scheduler 与 early stopping，因此差值表示整套预算设置的效果，不能单独归因于更新次数或某一个 patience。
生产早停以验证 loss 严格小于历史 best 为改善，没有最小改善阈值。低学习率阶段很小的下降也会重置 28 轮窗口，实际更新成本应与 dB 收益一起判断。后续可预注册 min_delta 或更新数上限做独立对照。
Step 3C 的 GNN 学习曲线还存在环境差异：seed 42 为 CPU PyTorch 2.11.0 / NumPy 2.4.6，seed 43/44 为 CPU PyTorch 2.11.0+cu128 / NumPy 2.5.4。Step 3D 的配对均在相同 CUDA 环境中运行。

## 训练结果

逐次训练与最佳/末轮验证损失：

| seed | variant | best_epoch | completed_epochs | optimizer_updates | best_val_loss | last_val_loss | last_lr |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | baseline | 23 | 30 | 1890 | 0.0208 | 0.0236 | 0.0003 |
| 42 | extended | 153 | 181 | 11403 | 0.0142 | 0.0148 | 1e-06 |
| 43 | baseline | 43 | 50 | 3150 | 0.0149 | 0.0149 | 3.13e-05 |
| 43 | extended | 90 | 118 | 7434 | 0.0129 | 0.0137 | 1.95e-06 |
| 44 | baseline | 19 | 26 | 1638 | 0.0222 | 0.0230 | 0.0003 |
| 44 | extended | 127 | 155 | 9765 | 0.0130 | 0.0140 | 1e-06 |

同 seed 两组的第 1 轮验证损失（scheduler 尚未调整）：

| seed | baseline | extended |
| --- | --- | --- |
| 42 | 0.9934 | 0.9776 |
| 43 | 0.9692 | 1.0301 |
| 44 | 1.0038 | 1.0082 |

首轮已出现差异，说明固定 seed 未保证两臂逐位一致；可能涉及 GPU 并行数值行为或其他非确定性，原因未单独验证。配对差含此不确定性，不能全部归因于预算。

各 seed 的 RMSE 均值与配对差（dB；差值为 Extended−Baseline，标准差为样本标准差）：

| 拓扑 | 频段 | Baseline均值 | Extended均值 | 配对差均值 | 配对差标准差 |
| --- | --- | --- | --- | --- | --- |
| ALL | all | 0.8433 | 0.7225 | -0.1207 | 0.0719 |
| ALL | 10-40GHz | 0.6159 | 0.4373 | -0.1786 | 0.1054 |
| SD-CTLE | all | 0.4899 | 0.3422 | -0.1477 | 0.0833 |
| SD-CTLE | 10-40GHz | 0.4627 | 0.2962 | -0.1665 | 0.0961 |
| CTLE-IND | all | 0.4942 | 0.3644 | -0.1298 | 0.0926 |
| CTLE-IND | 10-40GHz | 0.6813 | 0.4718 | -0.2095 | 0.1355 |
| CTLE-RC | all | 0.4464 | 0.3041 | -0.1423 | 0.0886 |
| CTLE-RC | 10-40GHz | 0.5433 | 0.4652 | -0.0781 | 0.0398 |
| CTLE-Path | all | 1.4681 | 1.3212 | -0.1469 | 0.0851 |
| CTLE-Path | path_100k-100m | 1.8509 | 1.7350 | -0.1159 | 0.0760 |
| CTLE-Path | 5-60GHz | 0.7846 | 0.5292 | -0.2554 | 0.1406 |
| CTLE-Path | 10-40GHz | 0.7349 | 0.4877 | -0.2472 | 0.1380 |

全频段各拓扑 Validation 指标（3 个 seed 的指标均值，dB；P95 为样本 RMSE 的分位数）：

| topology | variant | rmse_db | mae_db | p95_sample_rmse_db |
| --- | --- | --- | --- | --- |
| ALL | baseline | 0.8433 | 0.4477 | 1.3853 |
| ALL | extended | 0.7225 | 0.3214 | 1.2085 |
| CTLE-IND | baseline | 0.4942 | 0.3203 | 0.6667 |
| CTLE-IND | extended | 0.3644 | 0.2071 | 0.4214 |
| CTLE-Path | baseline | 1.4681 | 0.8394 | 2.3163 |
| CTLE-Path | extended | 1.3212 | 0.6873 | 2.2616 |
| CTLE-RC | baseline | 0.4464 | 0.3314 | 0.6927 |
| CTLE-RC | extended | 0.3041 | 0.2084 | 0.4846 |
| SD-CTLE | baseline | 0.4899 | 0.2999 | 0.6140 |
| SD-CTLE | extended | 0.3422 | 0.1828 | 0.3614 |

关键频段逐 seed 差值：

| seed | topology | band | rmse_db_extended_minus_baseline | mae_db_extended_minus_baseline | p95_sample_rmse_db_extended_minus_baseline |
| --- | --- | --- | --- | --- | --- |
| 42 | ALL | 10-40GHz | -0.2535 | -0.2087 | -0.5078 |
| 42 | ALL | all | -0.1255 | -0.1487 | -0.2722 |
| 42 | CTLE-Path | 10-40GHz | -0.3497 | -0.2807 | -0.6587 |
| 42 | CTLE-Path | 5-60GHz | -0.3452 | -0.2955 | -0.6093 |
| 42 | CTLE-Path | all | -0.1378 | -0.1715 | 0.0287 |
| 42 | CTLE-Path | path_100k-100m | -0.1042 | -0.1152 | 0.1544 |
| 43 | ALL | 10-40GHz | -0.0581 | -0.0408 | -0.1079 |
| 43 | ALL | all | -0.0466 | -0.0401 | 0.0440 |
| 43 | CTLE-Path | 10-40GHz | -0.0903 | -0.0539 | -0.1068 |
| 43 | CTLE-Path | 5-60GHz | -0.0934 | -0.0513 | -0.0849 |
| 43 | CTLE-Path | all | -0.0667 | -0.0411 | -0.0510 |
| 43 | CTLE-Path | path_100k-100m | -0.0464 | -0.0292 | -0.0732 |
| 44 | ALL | 10-40GHz | -0.2241 | -0.1805 | -0.3972 |
| 44 | ALL | all | -0.1901 | -0.1903 | -0.3020 |
| 44 | CTLE-Path | 10-40GHz | -0.3016 | -0.2396 | -0.5944 |
| 44 | CTLE-Path | 5-60GHz | -0.3276 | -0.2653 | -0.5426 |
| 44 | CTLE-Path | all | -0.2362 | -0.2437 | -0.1417 |
| 44 | CTLE-Path | path_100k-100m | -0.1970 | -0.1543 | -0.1739 |

ALL all：3/3 个 seed 的 RMSE 下降，平均差 -0.1207 dB，标准差 0.0719 dB。
ALL 10-40GHz：3/3 个 seed 的 RMSE 下降，平均差 -0.1786 dB，标准差 0.1054 dB。
CTLE-Path path_100k-100m：3/3 个 seed 的 RMSE 下降，平均差 -0.1159 dB，标准差 0.0760 dB。
CTLE-Path 10-40GHz：3/3 个 seed 的 RMSE 下降，平均差 -0.2472 dB，标准差 0.1380 dB。

判断：全带平均 RMSE 下降 0.1207 dB；Path 低频平均 下降 0.1159 dB。扩展组平均完成 9534 次更新，基线 2226 次。结合逐 seed 差异与首轮差异判断收益；本实验无法单独识别训练轮次和 scheduler 设置的贡献。
ALL all 样本 RMSE P95：平均差 -0.1767 dB，1/3 个 seed 上升。
CTLE-Path all 样本 RMSE P95：平均差 -0.0547 dB，1/3 个 seed 上升。
CTLE-Path path_100k-100m 样本 RMSE P95：平均差 -0.0309 dB，1/3 个 seed 上升。

完整 RMSE、MAE、样本 RMSE 的 P95 及各拓扑/频段逐次结果见汇总目录的 metrics.csv；配对差与均值/标准差见 paired_differences.csv、paired_summary.csv。仅 3 个配对 seed、固定数据子集，不能据此推断跨数据划分的收益或统计显著性。

## Path 低频专项

Path 的 100 kHz–100 MHz、5–60 GHz 和 10–40 GHz 使用保存的验证响应矩阵重新按频率 mask 计算；所有误差以 dB 计。配对差按 seed 计算。无开发测试集结果。

## Stage 4C 方案建议（未批准、未执行）

总量建议维持每拓扑新增 5,000、四拓扑 20,000，最终各 10,000。学习曲线显示 GNN 500→4000 有持续收益，尤其核心 10–40 GHz；末区间全体 RMSE 仍改善约 0.045 dB、核心改善约 0.094 dB。原学习曲线更新次数不同，Step 3D 只在固定 4k 子集比较预算，不能完全分离原曲线的数据效应。总量计划作为研究目标仍合理，但当前结果不支持把更多样本自动倾斜至 Path 高频。
Step 2 历史联合分析的决策状态仍为 `pending_research_review`：临时组别统计并未成为批准配额。本报告不能把任何组比例写成正式决策。现有 Stage 4A+B OP pass 为 14,713/20,000；各 sampling group 的 pass、coverage/target hit 和 cross-topology novelty 的分母与用途不同，应联合研判。
目标命中按原联合分析定义：内点峰值，main 为 5≤峰频<60 GHz、3≤peaking<10 dB，core 为 10≤峰频<40 GHz、同一 peaking 窗。组内参数覆盖、收敛和跨拓扑匹配见原目录 `Inverse-main/dataset/analysis/stage4ab/joint_analysis/` 的 `parameter_coverage_by_group.csv`、`coverage_convergence_by_group.csv`、`cross_topology_matching.csv`；本报告旁的 `stage4c_group_evidence.csv` 摘录组别 OP、目标命中、同拓扑 A 及跨拓扑 OP 子集的幅度新颖率。新颖性为相对参考集超过原分析阈值（幅度 RMSE 1 dB）的比例，不能等同于预测误差。
联合分析独立的 500 样本参考集上，随机覆盖的全带 1 dB 邻近命中率在 4,000→4,500 时：SD 99.56→99.60%、IND 98.30→98.40%、RC 99.96→100%、Path 96.41→96.60%。这些为原生网格最近邻覆盖，表明该阈值下边际收益已小；不能替代模型误差、目标窗或稀有 OP 区的评估。

| 拓扑 | Step 3C 模型问题与目标联系 | 已有采样证据 | 建议方向 / 未证假设 |
|---|---|---|---|
| SD-CTLE | MLP Recall 64.9%，主要与 RC 混淆；GNN 4k 全带 RMSE 0.415 dB、10–40 GHz 0.363 dB | `global_lhs` 在 Stage 4B 样本量大、OP pass 约 67.5%，但目标核心命中约 7.3%；`high_frequency_tradeoff` 核心命中高约 88.4%，而跨拓扑新增幅度响应价值低 | 保留全局覆盖，针对 OP-pass 且符合目标峰值/peaking 的边缘区；查证 SD/RC 相似响应对应的逆向候选是否满足完整电路要求 |
| CTLE-IND | GNN 全带 0.416 dB、核心 0.574 dB；最近区间改善最大约 0.077 dB | `high_frequency_transition` 样本约 400、OP pass 67%；核心命中约 73.5%。`high_peaking` 仅约 80、OP pass 67.5%，目标命中极低 | 保留 transition/midband 目标相关区；高 peaking 组先按 5–60 GHz 目标与应用门槛过滤 |
| CTLE-RC | GNN 全带 0.354 dB、核心 0.495 dB；仍有 SD↔RC 分类混淆 | `moderate_peaking` 样本约 700、OP pass 91.6%，核心命中约 22%；`high_frequency` OP pass 67%、核心命中 51%。两者跨拓扑独特性有限 | 全局覆盖与 RC 独特的 OP-pass 区并行，分层检查低/高 CLF、RLF 小组；小组验证数少，不按点估计大幅配额 |
| CTLE-Path | 全带 1.349 dB，10–40 GHz 0.577 dB；误差以低频及尾部为主 | `high_frequency_A` OP pass 100%、核心命中 17.5%、跨拓扑 OP 子集幅度新颖约 67.8%；`global_lhs` OP pass 67.4%、核心命中 6.6%。这些是组别覆盖统计，不是模型误差因果 | 不因全带 RMSE 大就盲目加高频；审查低频 response/目标可行边界和高 peaking OP-pass 区，并保留高频 A 的频响多样性价值；极低增益/路径抵消机制尚待验证 |

最终配额前由研究负责人确认：每拓扑目标频率与 peaking 可行窗、绝对 gain/OP 判据、组边界版本、组候选总量及预期有效率、跨拓扑 novelty 阈值、模型导向采样与盲测隔离方式。

## 采样证据摘录

| 拓扑 | 组 | n | OP通过率 | 核心命中 | 参数新颖率 | 跨拓扑幅度新颖率 |
| --- | --- | --- | --- | --- | --- | --- |
| SD-CTLE | global_lhs | 2400 | 67.5% | 7.2% | 63.7% | 0.6% |
| SD-CTLE | high_frequency_tradeoff | 950 | 85.2% | 88.4% | 0.0% | 0.0% |
| SD-CTLE | high_peaking | 400 | 95.8% | 0.8% | 10.8% | 4.7% |
| CTLE-IND | global_lhs | 2400 | 65.9% | 23.8% | 81.4% | 16.1% |
| CTLE-IND | high_frequency_transition | 400 | 67.0% | 73.5% | 51.2% | 14.6% |
| CTLE-IND | midband_gain_tradeoff | 240 | 90.8% | 55.8% | 68.3% | 12.8% |
| CTLE-RC | dual_objective | 300 | 93.3% | 82.0% | 34.0% | 0.0% |
| CTLE-RC | global_lhs | 2100 | 66.0% | 5.5% | 92.0% | 0.1% |
| CTLE-RC | moderate_peaking | 700 | 91.6% | 22.0% | 46.3% | 0.2% |
| CTLE-Path | global_lhs | 2650 | 67.4% | 6.6% | 99.5% | 50.3% |
| CTLE-Path | high_frequency_A | 650 | 100.0% | 17.5% | 95.7% | 67.8% |
| CTLE-Path | moderate_peaking | 500 | 90.6% | 18.4% | 98.6% | 54.5% |

参数新颖率为同拓扑 Stage 4B 组相对 4A 的归一化参数最近邻距离 >0.1 的比例；跨拓扑幅度新颖率为 OP 子集相对其他拓扑 A+B 的全带幅度最近邻距离 >1 dB 的比例。两者分母不同。完整组别见旁边的 CSV；覆盖收敛曲线另见原分析。

## 最终盲测冻结规则

建议冻结规则（待批准）：在生成或模型导向采样前，每拓扑从拟新增的 5,000 个中预留 500 个盲测候选。研究负责人先冻结组配额与候选生成器版本；按组比例分配 500 个，余数按最大余数法、同分按组名排序。用独立 seed 20261216 为每组生成有固定 candidate_id 的参数候选，按 SHA256(`stage4c-blind-v1|seed|topology|group|candidate_id`) 升序取前述数量。先与已有参数和重复组去重并锁定候选、UID 映射和哈希，再生成盲测批次；失败时只按同一预排顺序补位，记录原因、失败数及 OP 通过率。开发候选也须排除锁定的盲测参数和重复组。盲测 UID/响应不得进入训练、Scaler、validation、early stopping 或主动采样 acquisition。此方案下最终每拓扑 10,000 为含盲测的总量；如要求 10,000 全用于开发，需另批盲测预算。
冻结物理评价频段（全带、100 kHz–100 MHz、5–60 GHz、10–40 GHz）、误差度量（RMSE/MAE/样本 RMSE P95、频响与电路指标）、拓扑/采样组/OP 子组。OP 以 Stage 4B 各拓扑脚本的 numeric_op_pass 规则为准，冻结脚本哈希、各项检查与容差；unknown region 仅按原数值规则处理，不等于器件可靠性认证。模型、阈值和采样配额先用开发数据确定。盲测只在一切冻结后运行一次；不得依据其结果回调采样比例或模型。现有 Development Test 已参与 Step 3A/B/C 及历史研究，不能当作未触碰终测。
具体 OP 数值规则：run_status=completed，parameter_valid、dc_success、op_data_pass、saturation_pass、voltage_pass、bias_pass、node_pass、symmetry_pass、power_pass、body_junction_pass 全为 pass，region_pass 为 pass 或 unknown，failure_reason 不含 MODEL_RANGE。冻结四个 `Inverse-main/script/*stage4b.py` 的规则与容差版本，并单列 region=unknown。

## 末轮 Validation 补充

使用 CUDA 对六个 `last.pt` 仅做 Validation 推理；选模仍使用 best checkpoint。首轮补充因误用 PyTorch DataLoader 而失败，改用现有 PyG DataLoader 后完成。完整逐次结果见 `run_20261216T_step3d_last_validation_v2/metrics.csv`。

| seed | variant | epoch | topology | band | rmse_db | mae_db | p95_sample_rmse_db |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | baseline | 30 | ALL | all | 0.9298 | 0.5455 | 1.7665 |
| 42 | baseline | 30 | ALL | 10-40GHz | 0.6623 | 0.4574 | 1.0560 |
| 42 | baseline | 30 | CTLE-Path | all | 1.6588 | 1.1964 | 2.6163 |
| 42 | baseline | 30 | CTLE-Path | 10-40GHz | 0.8207 | 0.5631 | 1.2304 |
| 42 | baseline | 30 | CTLE-Path | 5-60GHz | 0.9128 | 0.6453 | 1.2247 |
| 42 | baseline | 30 | CTLE-Path | path_100k-100m | 1.9754 | 1.4368 | 3.3967 |
| 42 | extended | 181 | ALL | all | 0.7577 | 0.3539 | 1.1791 |
| 42 | extended | 181 | ALL | 10-40GHz | 0.4571 | 0.2830 | 0.7436 |
| 42 | extended | 181 | CTLE-Path | all | 1.3734 | 0.7170 | 2.2669 |
| 42 | extended | 181 | CTLE-Path | 10-40GHz | 0.5309 | 0.3105 | 0.7113 |
| 42 | extended | 181 | CTLE-Path | 5-60GHz | 0.5779 | 0.3049 | 0.6919 |
| 42 | extended | 181 | CTLE-Path | path_100k-100m | 1.7824 | 1.1070 | 3.1994 |
| 43 | baseline | 50 | ALL | all | 0.7562 | 0.3740 | 1.3201 |
| 43 | baseline | 50 | ALL | 10-40GHz | 0.4834 | 0.3144 | 0.7922 |
| 43 | baseline | 50 | CTLE-Path | all | 1.3557 | 0.7537 | 2.3204 |
| 43 | baseline | 50 | CTLE-Path | 10-40GHz | 0.5484 | 0.3381 | 0.7704 |
| 43 | baseline | 50 | CTLE-Path | 5-60GHz | 0.5991 | 0.3451 | 0.7463 |
| 43 | baseline | 50 | CTLE-Path | path_100k-100m | 1.7495 | 1.1276 | 3.2621 |
| 43 | extended | 118 | ALL | all | 0.7331 | 0.3523 | 1.2105 |
| 43 | extended | 118 | ALL | 10-40GHz | 0.4232 | 0.2644 | 0.6710 |
| 43 | extended | 118 | CTLE-Path | all | 1.3166 | 0.6808 | 2.2574 |
| 43 | extended | 118 | CTLE-Path | 10-40GHz | 0.4638 | 0.2728 | 0.6282 |
| 43 | extended | 118 | CTLE-Path | 5-60GHz | 0.5090 | 0.2714 | 0.5467 |
| 43 | extended | 118 | CTLE-Path | path_100k-100m | 1.7400 | 1.0789 | 3.1679 |
| 44 | baseline | 26 | ALL | all | 0.9318 | 0.5482 | 1.7972 |
| 44 | baseline | 26 | ALL | 10-40GHz | 0.5989 | 0.4107 | 0.9812 |
| 44 | baseline | 26 | CTLE-Path | all | 1.6293 | 1.0817 | 2.7727 |
| 44 | baseline | 26 | CTLE-Path | 10-40GHz | 0.6506 | 0.3973 | 0.8984 |
| 44 | baseline | 26 | CTLE-Path | 5-60GHz | 0.7088 | 0.4258 | 0.9048 |
| 44 | baseline | 26 | CTLE-Path | path_100k-100m | 2.0899 | 1.5565 | 3.8410 |
| 44 | extended | 155 | ALL | all | 0.7403 | 0.3428 | 1.1928 |
| 44 | extended | 155 | ALL | 10-40GHz | 0.4350 | 0.2680 | 0.6995 |
| 44 | extended | 155 | CTLE-Path | all | 1.3535 | 0.7207 | 2.3823 |
| 44 | extended | 155 | CTLE-Path | 10-40GHz | 0.4910 | 0.2891 | 0.6434 |
| 44 | extended | 155 | CTLE-Path | 5-60GHz | 0.5322 | 0.2909 | 0.6131 |
| 44 | extended | 155 | CTLE-Path | path_100k-100m | 1.7749 | 1.0975 | 3.2583 |

## Path 单拓扑模型

本次未执行。现有 `curve_inputs` 按四拓扑取样；可以在独立适配层筛选 Path 的 train/val 图与 UID，按 Path 训练集拟合新 Scaler，再复用 `fit`、GNN 和 `run_epoch`。需核对图映射、Scaler 及同 seed 的预算，故建议作为后续独立探索。该比较改变训练任务组成，不能直接断言联合训练导致负迁移。

## 命令与文件边界

训练命令（省略日志重定向）：`demo/.venv/Scripts/python.exe -u -X utf8 demo/diagnostics/step3d/paired_budget.py --run-id run_20261216T_step3d`；另外两次加 `--seeds 43 --run-id run_20261216T_step3d_seed43` 和 `--seeds 44 --run-id run_20261216T_step3d_seed44`。原驱动在 seed 42 两次结果保存后停止，避免重复运行；其已创建但未保存完整 epoch 的 seed 43 基线目录标为 `ABORTED_DUPLICATE`，不计入六次结果。恢复命令含 `--checkpoint <原 run>/last.pt --run-id resume_20261216_seed{44,43}_extended --append-record-to-source`，实际输出见 `resume_seed44.log`、`resume_seed43.log`。汇总命令见 `summary_command.txt`。没有运行 Development Test 评价、Spectre、电路仿真或 Stage 4C。
新增代码：`demo/diagnostics/step3d/paired_budget.py`、`paired_gnn_budget.yaml`、`summarize_pairs.py`、`write_report.py`、`resume_budget.py`、`last_validation.py`。运行结果：`demo/results/gnn/GNN-01/diagnostics/step3d/` 下本轮三个 run 目录、`run_20261216T_step3d_summary/` 及末轮验证目录。报告及日志：`demo/reports/step3d_stage4c_preparation/`。
若训练中断，可用 `demo/.venv/Scripts/python.exe -X utf8 demo/diagnostics/step3d/resume_budget.py --checkpoint <诊断运行目录>/last.pt` 恢复至新的目录；要求原 best.pt 和 UID 清单存在。恢复后需将该目录纳入汇总并核对配对记录。

## 未完成和下一步


训练状态：COMPLETE，已汇总 6/6。逐次 checkpoint/history 保留在各 run。原始驱动启动时的 UID 摘要及 Path 分段字段有误，脚本已修正；最终汇总从实际 UID 和验证矩阵重算，未使用这些字段。
人工确认事项：Stage 2/4A+B 实际分析与采样组配额；Stage 4C 各拓扑内部分配目标；盲测候选规模与仿真批次；预算诊断是否足以冻结 GNN patience。Stage 4C 总量建议不变，最终整数配额仍待研究审查。
