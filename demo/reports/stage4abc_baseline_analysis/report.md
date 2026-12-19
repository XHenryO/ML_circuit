# Stage 4ABC 正式 MLP / Forward GNN 基线研究报告

**验收 PASS_WITH_WARNINGS。** 两个 CUDA 正式训练和自动评估均完成。完整 3,800 条 Validation 的 MLP Accuracy 为 82.39%，GNN 全带 RMSE 为 0.6431 dB，10–40 GHz RMSE 为 0.3820 dB。

在固定的 2,000 条历史 Validation 上，MLP Accuracy 变化 +0.45 个百分点（区间跨零），GNN RMSE 下降 0.1045 dB（区间与零分离）。训练仅使用 seed 42。新旧设备与更新预算不同，结论对应这两次正式运行。

- [MLP-ABC-01 run_20261219T043918Z_a7a52e65](../../results/mlp/MLP-ABC-01/run_20261219T043918Z_a7a52e65/summary.json)，Best Epoch **184**。
- [GNN-ABC-01 run_20261219T044024Z_abb38f93](../../results/gnn/GNN-ABC-01/run_20261219T044024Z_abb38f93/summary.json)，Best Epoch **51**。
- [Checkpoint、Scaler、数据与 UID 指纹](run_metadata.json) · [机器可读汇总](analysis_summary.json)

## 数据与评价口径

使用冻结的 30,400 / 3,800 / 3,800 样本划分。旧数据 20,000 个 UID 的三集归属与来源标签逐条一致。两个固定历史比较集分别包含 2,000 条，逐 UID 对齐后两模型看到同一个真实标签和同一条真实频响，200 与 1,201 点真值均逐值一致。旧模型使用各自旧 Scaler，新模型使用各自新 Scaler。历史评估直接复用核对通过的正式归档。

GNN 全带和分频段用保存的实测预测频率轴及逆标准化 dB 输出。RMSE 对样本与频点统一求均方再开根，P95 等先按样本求整条曲线 RMSE。分频段按频率上下界选点，并列报告可重叠的研究频段。MLP 表中 Cross Entropy 逐样本等权，使用保存的真实类概率。运行原有 Loss 是逐批等权的 Cross Entropy，末批大小使两数略有差别。

## 完整 4ABC 与新增 Stage 4C

| 集合 | 范围 | n | Accuracy | Macro-F1 | Macro P / R | Top-2 / Top-3 | CE | GNN RMSE / MAE (dB) | 中位绝对误差 (dB) | 样本 P95 (dB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Validation | 历史固定 UID | 2000 | 80.25% | 80.75% | 82.14% / 80.25% | 94.85% / 100.00% | 0.3942 | 0.6516 / 0.3028 | 0.1605 | 1.2303 |
| Validation | 新增 Stage 4C | 1800 | 84.78% | 85.07% | 85.63% / 84.78% | 96.33% / 100.00% | 0.3235 | 0.6334 / 0.2916 | 0.1599 | 1.1600 |
| Validation | 完整 4ABC | 3800 | 82.39% | 82.80% | 83.76% / 82.39% | 95.55% / 100.00% | 0.3607 | 0.6431 / 0.2975 | 0.1602 | 1.1954 |
| Development Test | 历史固定 UID | 2000 | 80.85% | 81.34% | 82.74% / 80.85% | 95.65% / 100.00% | 0.3763 | 0.7280 / 0.2985 | 0.1610 | 1.1482 |
| Development Test | 新增 Stage 4C | 1800 | 83.28% | 83.61% | 84.25% / 83.28% | 96.50% / 100.00% | 0.3432 | 0.6390 / 0.2864 | 0.1554 | 1.1423 |
| Development Test | 完整 4ABC | 3800 | 82.00% | 82.43% | 83.43% / 82.00% | 96.05% / 100.00% | 0.3606 | 0.6873 / 0.2928 | 0.1583 | 1.1427 |

Stage 4C 行只评价新模型在 1,800 条新增样本上的表现。完整 4ABC 与历史固定 UID 的点估计采用各自样本分布，性能改善以配对结果衡量。

## 历史 UID 配对对比

| 集合 | 指标 | Stage 4A+B | Stage 4ABC | 变化 (ABC−AB) |
| --- | --- | --- | --- | --- |
| Validation | Accuracy | 79.80% | 80.25% | +0.45 pp |
| Validation | Macro-F1 | 80.26% | 80.75% | +0.49 pp |
| Validation | Top-2 | 95.20% | 94.85% | -0.35 pp |
| Validation | Top-3 | 100.00% | 100.00% | +0.00 pp |
| Validation | RMSE | 0.7561 dB | 0.6516 dB | -0.1045 dB（改善 +13.8%） |
| Validation | MAE | 0.3666 dB | 0.3028 dB | -0.0638 dB（改善 +17.4%） |
| Validation | 样本 RMSE P95 | 1.2861 dB | 1.2303 dB | -0.0558 dB（改善 +4.3%） |
| Development Test | Accuracy | 80.10% | 80.85% | +0.75 pp |
| Development Test | Macro-F1 | 80.56% | 81.34% | +0.79 pp |
| Development Test | Top-2 | 95.45% | 95.65% | +0.20 pp |
| Development Test | Top-3 | 100.00% | 100.00% | +0.00 pp |
| Development Test | RMSE | 0.7814 dB | 0.7280 dB | -0.0534 dB（改善 +6.8%） |
| Development Test | MAE | 0.3606 dB | 0.2985 dB | -0.0621 dB（改善 +17.2%） |
| Development Test | 样本 RMSE P95 | 1.2608 dB | 1.1482 dB | -0.1126 dB（改善 +8.9%） |

固定 Validation 的 95% 区间使用 2,000 次配对 bootstrap。每次以 UID 重采样，GNN 保留样本的全部 200 点。区间衡量查询样本层面的不确定性。

| 指标 | 95% 区间 (ABC−AB) |
| --- | --- |
| Accuracy | [-0.6000, +1.5000] pp |
| Top-2 | [-0.9500, +0.2012] pp |
| Top-3 | [+0.0000, +0.0000] pp |
| Macro-F1 | [-0.5229, +1.4988] pp |
| RMSE | [-0.1720, -0.0443] dB |
| MAE | [-0.0734, -0.0550] dB |

## 四拓扑与 SD-CTLE / CTLE-RC

| 拓扑 | 4ABC Validation n | P / R / F1 | 历史 ΔF1 (pp) | 4ABC GNN RMSE / MAE (dB) | 4ABC 样本 P95 (dB) | 历史 ΔRMSE (dB) |
| --- | --- | --- | --- | --- | --- | --- |
| SD-CTLE | 950 | 67.72% / 70.21% / 68.94% | +1.24 | 0.2514 / 0.1633 | 0.3376 | -0.1394 |
| CTLE-IND | 950 | 99.75% / 82.84% / 90.51% | -0.10 | 0.2963 / 0.1848 | 0.3797 | -0.0788 |
| CTLE-RC | 950 | 67.57% / 76.53% / 71.77% | +0.83 | 0.3154 / 0.2110 | 0.4865 | -0.0507 |
| CTLE-Path | 950 | 100.00% / 100.00% / 100.00% | +0.00 | 1.1847 / 0.6309 | 2.1424 | -0.1576 |

MLP 在历史 Validation 上 F1 改善最大的是 SD-CTLE（+1.24 个百分点）。完整 Validation 的 Recall 最低的是 SD-CTLE（70.21%）。

完整 Validation 中 GNN 全带 RMSE 最高的是 CTLE-Path，数值为 1.1847 dB。固定历史 Validation 中 GNN RMSE 变化最有利的是 CTLE-Path（-0.1576 dB）。

| 集合 | 方向 | 模型 | 混淆数 / 来源 n | 混淆中 Top-2 含真值 | 预测置信度均值 / P50 / P95 |
| --- | --- | --- | --- | --- | --- |
| Validation | SD-CTLE → CTLE-RC | MLP-01 | 161/500 (32.2%) | 161/161 (100.0%) | 58.30% / 56.14% / 84.92% |
| Validation | CTLE-RC → SD-CTLE | MLP-01 | 130/500 (26.0%) | 104/130 (80.0%) | 52.68% / 52.20% / 74.29% |
| Validation | SD-CTLE → CTLE-RC | MLP-ABC-01 | 162/500 (32.4%) | 162/162 (100.0%) | 61.05% / 60.92% / 88.82% |
| Validation | CTLE-RC → SD-CTLE | MLP-ABC-01 | 121/500 (24.2%) | 110/121 (90.9%) | 53.76% / 53.62% / 71.98% |
| Development Test | SD-CTLE → CTLE-RC | MLP-01 | 137/500 (27.4%) | 136/137 (99.3%) | 56.32% / 54.78% / 77.42% |
| Development Test | CTLE-RC → SD-CTLE | MLP-01 | 139/500 (27.8%) | 127/139 (91.4%) | 52.01% / 51.24% / 70.23% |
| Development Test | SD-CTLE → CTLE-RC | MLP-ABC-01 | 149/500 (29.8%) | 149/149 (100.0%) | 57.40% / 56.61% / 83.34% |
| Development Test | CTLE-RC → SD-CTLE | MLP-ABC-01 | 121/500 (24.2%) | 116/121 (95.9%) | 55.46% / 54.72% / 71.33% |

联合 Step 2 在固定历史 OP 查询上记录 SD→RC 全带幅度 RMSE ≤1 dB 的匹配率 99.5%，RC→SD 为 100.0%。单用幅度会使来源拓扑标签的辨识含有固有歧义。Top-2 和 Top-3 衡量真来源进入候选列表的比例，支持筛选候选。候选达成规格和可行拓扑召回仍需逆向试验核实。 [联合 Step 2](../../../Inverse-main/reports/stage4abc_joint_analysis/report.md)

[混淆矩阵](figures/mlp_confusion.png) · [Top-K 与拓扑 F1](figures/mlp_top_k_and_topology.png) · [混淆样本的原始幅频](figures/mlp_sd_rc_confusion_responses.png)

## 分频段、数值 OP 与目标窗

| 频段 (GHz) | 预测点数 | 旧历史 n=2,000 | 新历史 n=2,000 | 历史 ΔRMSE (dB) | 新完整 n=3,800 |
| --- | --- | --- | --- | --- | --- |
| all | 200 | 0.7561 | 0.6516 | -0.1045 | 0.6431 |
| 0.0001-0.1 | 100 | 0.9302 | 0.8397 | -0.0905 | 0.8303 |
| 0.1-5 | 56 | 0.5672 | 0.3894 | -0.1778 | 0.3763 |
| 5-10 | 10 | 0.5656 | 0.4331 | -0.1325 | 0.4107 |
| 10-40 | 20 | 0.4965 | 0.3798 | -0.1168 | 0.3820 |
| 40-60 | 6 | 0.3689 | 0.2996 | -0.0694 | 0.3101 |
| 60-100 | 8 | 0.3226 | 0.2795 | -0.0432 | 0.2849 |
| 1-60 | 59 | 0.5308 | 0.3960 | -0.1348 | 0.3855 |
| 5-60 | 36 | 0.4985 | 0.3836 | -0.1149 | 0.3794 |
| 20-35 | 8 | 0.4636 | 0.3529 | -0.1107 | 0.3647 |
| 35-60 | 8 | 0.3848 | 0.3074 | -0.0774 | 0.3184 |

表内误差均为 RMSE (dB)。核心目标分组用原始真值内点峰、10≤峰频<40 GHz、3≤Peaking<10 dB。扩展高频目标用内点峰、40≤峰频<60 GHz、Peaking≥3 dB。Numeric OP 采用冻结标记。组内 n<30 标为描述性结果。

| 历史集合 | 分组 | n | Accuracy | 全带 RMSE (dB) | 10–40 GHz RMSE (dB) |
| --- | --- | --- | --- | --- | --- |
| Validation | numeric_op_pass=True | 1473 | 80.99% → 80.86% | 0.6556 → 0.6284 | 0.4064 → 0.3146 |
| Validation | numeric_op_pass=False | 527 | 76.47% → 78.56% | 0.9838 → 0.7125 | 0.6886 → 0.5203 |
| Validation | core_target=True | 457 | 93.44% → 93.22% | 0.4244 → 0.3788 | 0.4459 → 0.3522 |
| Validation | extended_target=True | 51 | 96.08% → 94.12% | 0.6402 → 0.5874 | 0.3747 → 0.2713 |
| Development Test | numeric_op_pass=True | 1472 | 79.89% → 81.05% | 0.6701 → 0.6408 | 0.4044 → 0.3196 |
| Development Test | numeric_op_pass=False | 528 | 80.68% → 80.30% | 1.0302 → 0.9288 | 0.7008 → 0.5776 |
| Development Test | core_target=True | 449 | 92.20% → 93.32% | 0.4021 → 0.3514 | 0.4480 → 0.3429 |
| Development Test | extended_target=True | 62 | 93.55% → 96.77% | 2.6295 → 2.4077 | 1.4635 → 1.2893 |

历史 Validation 的 MLP Accuracy 在 Numeric OP Pass 中变化 -0.14 个百分点，在 OP Fail 中变化 +2.09 个百分点。核心目标窗变化 -0.22 个百分点。

[分带逐拓扑](tables/gnn_bands.csv) · [MLP 阶段、采样组及 OP](tables/mlp_groups.csv) · [GNN 阶段、采样组及 OP](tables/gnn_groups.csv) · [200 点误差与样本 CDF](figures/gnn_frequency_and_ecdf.png) · [拓扑与分带对照](figures/gnn_topology_and_bands.png)

## 尾部与 CTLE-Path 历史专项

| 完整 4ABC | n | 样本 RMSE P50/90/95/99 (dB) | 样本最大绝对误差 P50/90/95/99 (dB) | 全组最大绝对误差 (dB) |
| --- | --- | --- | --- | --- |
| Validation | 3800 | 0.230 / 0.764 / 1.195 / 2.556 | 0.629 / 1.696 / 2.435 / 4.818 | 17.884 |
| Development Test | 3800 | 0.224 / 0.764 / 1.143 / 2.527 | 0.616 / 1.702 / 2.297 / 4.476 | 28.668 |

全部拓扑合并的旧模型全带 RMSE 前 10%（200 条历史 Validation UID）中，129 条样本 RMSE 下降，71 条上升。完整 4ABC 中最差单点案例为 MP_4A_000653（CTLE-Path，development_test），误差 28.668 dB，频率 0.0001 GHz。

复用 Stage 4C Step 1 对齐的 Step 3D 历史标记。Path 前 10% 来自三个 extended seed 的 100 kHz–100 MHz 样本 RMSE 均值，按既存标记固定 50 条。该组正式模型低频 RMSE 为 4.4310 → 3.9980 dB。该实测对照涵盖新增数据、训练更新数和设备差异，单独的高频覆盖或参数覆盖贡献仍待验证。

| Path 历史范围 | 频段 (GHz) | n | 点数 | 旧 RMSE (dB) | 新 RMSE (dB) | Δ (dB) | 样本改善数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | all | 500 | 200 | 1.3515 | 1.1939 | -0.1576 | 311 |
| all | 0.0001-0.1 | 500 | 100 | 1.7508 | 1.6145 | -0.1363 | 283 |
| all | 5-60 | 500 | 36 | 0.5924 | 0.4017 | -0.1907 | 387 |
| all | 10-40 | 500 | 20 | 0.5458 | 0.3676 | -0.1782 | 354 |
| step3d_top_decile | all | 50 | 200 | 3.4698 | 2.9503 | -0.5195 | 26 |
| step3d_top_decile | 0.0001-0.1 | 50 | 100 | 4.4310 | 3.9980 | -0.4331 | 26 |
| step3d_top_decile | 5-60 | 50 | 36 | 1.4340 | 0.8113 | -0.6227 | 41 |
| step3d_top_decile | 10-40 | 50 | 20 | 1.2323 | 0.6546 | -0.5777 | 39 |
| other | all | 450 | 200 | 0.8318 | 0.7853 | -0.0465 | 285 |
| other | 0.0001-0.1 | 450 | 100 | 1.1065 | 1.0585 | -0.0480 | 257 |
| other | 5-60 | 450 | 36 | 0.4018 | 0.3258 | -0.0760 | 346 |
| other | 10-40 | 450 | 20 | 0.4028 | 0.3202 | -0.0825 | 315 |

[Path 逐 UID](tables/path_paired_uid_errors.csv) · [历史高误差案例](figures/gnn_path_and_max_error_cases.png) · [四拓扑中位误差频响](figures/gnn_topology_representative_responses.png) · [全部历史 UID 误差变化](tables/gnn_paired_uid_errors.csv) · [完整 Validation 最差点](figures/gnn_max_error_validation.png) · [完整 Development Test 最差点](figures/gnn_max_error_development_test.png)

## 电路派生指标

真值与预测均用 200 点计算，可用性按各自曲线判定。低频增益取 100 kHz，峰值取离散最大值，Peaking 取其与低频增益之差，内部峰频同时要求峰值位于频带内部。10/25/40/50 GHz 增益及首个峰后 −3 dB 交点使用 dB 对 log₁₀(频率) 线性插值。缺失交点计入可用性统计。网格 MAE 比较 200 点真值与 1,201 点真值的派生指标，用于估计离散表示误差。

| 完整 Validation 指标 | 单位 | 真值有效 | 预测有效 | 共同有效 | MAE | Bias | 绝对误差 P95 | 网格 MAE | 固定历史 MAE 旧 → 新 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lf_gain_db | dB | 3800 | 3800 | 3800 | 0.4547 | -0.0367 | 2.0042 | 0.0000 | 0.5209 → 0.4654 (n=2000) |
| peak_gain_db | dB | 3800 | 3800 | 3800 | 0.3021 | +0.1144 | 0.7789 | 0.0019 | 0.4118 → 0.3095 (n=2000) |
| peaking_db | dB | 3800 | 3800 | 3800 | 0.5697 | +0.1510 | 2.0764 | 0.0019 | 0.7043 → 0.5760 (n=2000) |
| peak_frequency_ghz | GHz | 3800 | 3800 | 3800 | 1.6080 | -0.1599 | 5.5950 | 0.2062 | 2.0111 → 1.5393 (n=2000) |
| interior_peak_frequency_ghz | GHz | 3308 | 3780 | 3305 | 1.8113 | -0.2133 | 5.8206 | 0.2369 | 2.1697 → 1.6870 (n=1724) |
| post_3db_ghz | GHz | 3459 | 3495 | 3457 | 1.9942 | -1.1502 | 6.7049 | 0.0117 | 2.6930 → 2.0168 (n=1833) |
| gain_10ghz_db | dB | 3800 | 3800 | 3800 | 0.2404 | -0.0554 | 0.6592 | 0.0011 | 0.3256 → 0.2396 (n=2000) |
| gain_25ghz_db | dB | 3800 | 3800 | 3800 | 0.2300 | -0.0356 | 0.6624 | 0.0008 | 0.3146 → 0.2219 (n=2000) |
| gain_40ghz_db | dB | 3800 | 3800 | 3800 | 0.2191 | -0.0525 | 0.6445 | 0.0018 | 0.2802 → 0.2163 (n=2000) |
| gain_50ghz_db | dB | 3800 | 3800 | 3800 | 0.1973 | -0.0581 | 0.5648 | 0.0002 | 0.2540 → 0.1976 (n=2000) |

| 条件 | 状态 | 真实 n | 预测 n |
| --- | --- | --- | --- |
| crossing_status | crossed | 3459 | 3495 |
| crossing_status | not_reached | 341 | 304 |
| crossing_status | peak_at_upper_boundary | 0 | 1 |
| peak_location | interior | 3308 | 3780 |
| peak_location | lower_boundary | 492 | 19 |
| peak_location | upper_boundary | 0 | 1 |

完整 Validation 的峰值增益 MAE 为 0.302 dB，Peaking MAE 为 0.570 dB。内部峰频 MAE 为 1.81 GHz，模型给出内部峰的次数多于真值。对峰频或峰后交点约束较紧的目标，应按误差尾部保留候选裕量。历史 MAE 对比仅使用真值和两模型均有该指标的相同 UID。

[指标图](figures/gnn_circuit_errors.png) · [全部集合和拓扑的有效数及误差](tables/gnn_circuit.csv) · [旧新共有效 UID 对照](tables/gnn_circuit_paired_comparison.csv) · [边界及交点状态联合分布](tables/gnn_metric_status.csv)

## 训练预算与收敛

| 模型 | 设备 | Train n | 步 / Epoch | 实际 Epoch | Optimizer 更新 | Best | 训练约分钟 | 训练 + 评估约分钟 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MLP-ABC-01 | cuda | 30400 | 119 | 200 | 23800 | 184 | 0.91 | 0.93 |
| GNN-ABC-01 | cuda | 30400 | 119 | 58 | 6902 | 51 | 168.57 | 169.57 |
| MLP-01 | cpu | 16000 | 63 | 200 | 12600 | 182 | 1.09 | 1.11 |
| GNN-01 | cpu | 16000 | 63 | 54 | 3402 | 47 | 37.34 | 37.88 |

时间用运行目录 identity 写入至 last.pt / summary.json 的时间戳估算，包含相应写盘开销，启动和加载阶段另计。每 Epoch 从 63 增至 119 步（+88.9%）。GNN 触发 patience=7 提前停止，实际使用的学习率为 第 1 轮 0.001，第 21 轮 0.0005，第 26 轮 0.00025，第 32 轮 0.000125，第 37 轮 6.25e-05，第 50 轮 3.125e-05，第 56 轮 1.5625e-05。Best Epoch 的标准化训练 / 验证 MSE 为 0.015371 / 0.010907，最后一轮为 0.014443 / 0.011064。MLP 第 200 轮的训练 / 验证 Cross Entropy 为 0.371697 / 0.364474，最低验证值 0.360548 出现在第 184 轮。

这些曲线支持按计划选取验证最优权重。MLP 训练 Loss 含 Dropout，GNN 新旧 Loss 各在其标准化空间内。优先用固定 UID 的物理残差和误差尾部判断当前适用范围。要独立判定训练预算不足或区分容量、覆盖和优化，需要后续受控证据。 [MLP 曲线](figures/mlp_training_curves.png) · [GNN 曲线](figures/gnn_training_curves.png)

## 逆向研究边界与后续优先级

两个模型提供了初步逆向实验的可用工具。MLP 可为来源相似频响保留多个拓扑候选。Forward GNN 可在训练覆盖内、以真实核心窗和 Numeric OP Pass 为优先做候选初筛。进入小规模逆向实验前按用途设定增益、Peaking、峰频和峰后交点的误差容限，重点覆盖上表中残差尾部和规格边界。实际逆向搜索、Spectre 验证与盲测通过率仍待独立实验。

补仿真数据应以残差尾部在拓扑、采样组、参数边界以及 OP 状态上的可重复集中为依据。先检查 Path 低频和核心窗的对照结果及样本量，再决定是否局部补采。SD/RC 的幅度近匹配为后续输入表示消融提供了具体假设。结构消融可优先检验高维 Path 的物理误差和尾部改善，并控制训练预算。

本轮只执行既有正式入口和离线分析。冻结数据及 Scaler 复核通过，历史结果保留原样。独立盲测组未读取，逆向优化、Spectre、消融和新增学习曲线均未运行。
