# Stage 4C 四拓扑独立研究汇总

此次分析覆盖 4 个拓扑，每套正式开发数据 9,500 条。以下比较来自各拓扑自己的历史和新增数据。

| 拓扑 | 4B→4C OP 通过率 | 4C OP 样本 | OP 核心命中 4B→4C | 累计 OP 核心命中 AB→ABC | OP 占格 AB→ABC | 核心贡献最多的组 |
|---|---:|---:|---:|---:|---:|---|
| [SD-CTLE](SD-CTLE/report.md) | 75.8%→77.5% | 3,486 | 892→1062 | 1151→2213 | 49→50 | high_frequency_tradeoff |
| [CTLE-IND](CTLE-IND/report.md) | 67.8%→72.8% | 3,277 | 978→1432 | 1177→2609 | 44→45 | midband_gain_tradeoff |
| [CTLE-RC](CTLE-RC/report.md) | 73.1%→74.3% | 3,343 | 535→749 | 664→1413 | 45→46 | dual_objective |
| [CTLE-Path](CTLE-Path/report.md) | 77.0%→81.3% | 3,658 | 343→526 | 434→960 | 59→59 | high_frequency_A |

## 采样收益和样本量

- **SD-CTLE**。历史 OP 留出集按 1 dB 匹配，完整 AB→ABC 为 99.3%→99.8%，等规模 ABC 为 99.4%。等规模 4B→4C 为 99.0%→98.9%。核心贡献最多的是 high_frequency_tradeoff，幅度新颖率最高的是 high_frequency_long_channel。
- **CTLE-IND**。历史 OP 留出集按 1 dB 匹配，完整 AB→ABC 为 98.5%→99.0%，等规模 ABC 为 98.2%。等规模 4B→4C 为 97.8%→97.4%。核心贡献最多的是 midband_gain_tradeoff，幅度新颖率最高的是 high_peaking。
- **CTLE-RC**。历史 OP 留出集按 1 dB 匹配，完整 AB→ABC 为 98.9%→99.7%，等规模 ABC 为 99.1%。等规模 4B→4C 为 98.5%→98.5%。核心贡献最多的是 dual_objective，幅度新颖率最高的是 high_peaking。
- **CTLE-Path**。历史 OP 留出集按 1 dB 匹配，完整 AB→ABC 为 96.5%→97.8%，等规模 ABC 为 96.6%。等规模 4B→4C 为 96.1%→95.3%。核心贡献最多的是 high_frequency_A，幅度新颖率最高的是 global_lhs。

## 进入联合分析前应验证

- 在固定目标、绝对增益、功耗和 Numeric OP 条件下评估候选多样性，并分别保留宽带幅度、相位和复数匹配的结果。
- 在多个等规模参考集下复核稀疏格与高误差区域的覆盖收益。将新增设计分布证据与模型实际误差分开解释。
- 历史 MLP 的 SD/RC 混淆和 Path 的低频误差属于前序实验。当前研究不重新估计跨拓扑可分性或预测误差。

## 来源与限制

口径沿用 Stage 4A 联合分析的频率与 Peaking 分箱、Stage 4A+B Step 1 验收与 Step 2 的距离和尺度。组评价读取 Stage 4C 早期 proposal 及最终冻结配置，计数按真实 Development 发布数据。历史 Step 3A MLP 验证 Top-1 为 79.8%，Step 3B GNN 验证全带 RMSE 为 0.756 dB。误差联系来自 Step 3C 学习曲线及 Step 3D 验证输出。旧分析的跨拓扑结果仅用于背景解释。

本轮只读取 Stage 4A、4B、4C Development 与历史验证数据。冻结盲测的具体参数及频响没有参与。未运行仿真、训练、正式数据整合或逆向优化。各拓扑运行记录列明输入和重抽样种子。

- [Stage 4C 工程验收](../stage4c_acceptance/audit_report.md)
- [Stage 4A/B Step 1 初版验收](../../dataset/analysis/stage4ab/validation/validation_report.md)及[CTLE-IND 4A 峰频近并列复核](../../../demo/reports/dataset_preparation_report.md)
- [Stage 4A/B Step 2 统计](../../dataset/analysis/stage4ab/joint_analysis/analysis_report.md)
- [采样提案](../../../demo/reports/stage4c_sampling_proposal/stage4c_sampling_proposal.md)
- [Step 3C](../../../demo/reports/step3c_learning_curve_analysis/report.md)及[Step 3D](../../../demo/reports/step3d_stage4c_preparation/report.md)

在仓库根目录使用现有 Python 环境重跑。

```powershell
demo/.venv/Scripts/python.exe -B Inverse-main/script/analyze_stage4c.py --topology all
```
