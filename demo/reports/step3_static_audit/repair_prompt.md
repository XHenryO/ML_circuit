# 后续实现会话的最小改进任务

先阅读本目录 audit_report.md、issue_list.csv。本轮为静态审查，没有运行任何测试或实验，也没有确认 P0/P1。以下两项 P2 不阻塞当前默认基线的 Runtime Smoke Test。

仅在后续获准的实现任务中修改 demo，保留 falcon_code、Inverse-main、正式数据、模型主体和本审查存档。不要重写框架，不要把原版未用 lin_msg 接入 forward，不要因高维输入改隐藏层，不进行正式训练或仿真。

S3-01 对应 train/epochs.py 的 run_epoch、train/baseline.py 的 fit 和 learning_curve.py 的结果记录。新增 train_batches、每轮 optimizer_steps、累计 optimizer_steps、实际完成轮次以及清楚的预算标签。继续保持默认固定 epoch 上限和原 GNN 早停。val/evaluate 不增加更新计数，续训从已保存累计值继续。曲线摘要区分 best_epoch、completed_epochs、total_updates。保留旧 checkpoint 的明确兼容处理，避免将缺失计数默认为已验证的真实值。

后续获准运行时，用小样本与不整除 batch、早停、续训、仅评价分别检查计数，并验证计数加入不改变梯度、采样顺序、最佳模型和历史数值。固定 batch 的现有纯 epoch 循环应满足 updates=各训练批数之和。

S3-02 对应 evaluation/metrics.py 的 circuit_metrics 和 evaluate_gnn。评估局部频带时，不再把频带首点写为全局低频增益。保存 reference_hz、频带范围和指标适用状态，可使用明确的局部字段或将不可估计的全频值置空。局部曲线不得外推低频值或完整带宽。使用完整真值定义的 Stage 4C 分组保持独立。

后续获准运行时，对包含低频参考点的全带、10–40 GHz 局部带、边界峰、无 −3 dB 交点和双侧交点进行测试。默认 200 点全带评价数值保持一致。这里只规定未来验证标准，本静态审查没有执行这些测试。

提交简短修改说明与验证证据。默认配置、原模型结构、固定训练/验证/开发测试成员、子集重拟合 Scaler 和两套产物的只读加载行为全部保留。
