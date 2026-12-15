# Step 3 训练机制静态对照

原始配置依据为 falcon_code/scripts/train_mlp.py 第 35–40、79–104 行，以及 scripts/train_gnn.py 第 31–35、62–108 行。当前依据为 demo/configs/mlp_01.yaml、gnn_01.yaml 与 train/baseline.py 第 161–232 行。

| 参数 | 原 MLP | CTLE MLP | 原 GNN | CTLE GNN | 评价 |
|---|---|---|---|---|---|
| Optimizer | Adam | Adam | Adam | Adam | 相同 |
| LR | 1e−4 | 1e−4 | 1e−3 | 1e−3 | 相同 |
| Weight decay | 未传，默认 0 | 显式 0 | 未传，默认 0 | 显式 0 | 相同 |
| Batch size | 256 | 256 | 256 | 256 | 相同 |
| Epochs | 200 | 200 | 最多 1000 | 最多 1000 | 相同 |
| Scheduler | 无 | 无 | ReduceLROnPlateau | 同类 | 相同 |
| Scheduler 参数 | — | — | mode=min，factor=.5，patience=3，min_lr=1e−6 | 相同 | 由 validation loss 驱动 |
| Early stopping | 无 | 无 | 连续 7 轮未严格降低 | 相同 | 相同 |
| 训练 Seed | 42 | 42 | 42 | 42 | 与划分 cfg.seed 分开 |
| 单批 Loss | Cross entropy | 相同 | masked MSE，额外排除零目标 | Step 2.5 masked MSE，保留真零 | 必要适配 |
| Epoch Loss | 各批均值再平均 | 相同 | 各批均值再平均 | 按有效元素数加权 | 有意的汇总修正 |
| 最佳模型 | 最低验证 Loss | 相同 | 最低验证 Loss | 相同 | 不读 test 选模 |
| 梯度裁剪 / AMP | 无有效调用 | 无 | 裁剪代码被注释，无 AMP | 无 | 未加入新机制 |
| 保存 | 最优 state_dict | best 与 last 完整状态 | 最优 state_dict | best 与 last 完整状态 | 为恢复和版本追溯扩展 |

GNN 现在按完整有效元素计权。在所有目标有效且维度相同时，等价于按样本加权，尾批贡献合理。它可能改变最佳轮次或调度时点，故论文应说明此口径差异。没有额外高频、Peaking、物理或 OP 惩罚项。

MLP 继承原来的批均值平均，16000 行、batch 256 时为 62 个完整批加 128 行尾批，尾批和完整批对 epoch loss 权重相等。它不等于全体样本交叉熵均值，但与原版模型选择口径一致。Accuracy 按正确样本总数累计。无需为本次基线强制改动，如后续新增样本加权 CE，应另列字段并保留原版选模指标。

run_epoch 第 9–52 行通过 optimizer 是否存在控制 train 模式和梯度开关，每批 zero_grad→forward→loss→backward→step。评价关闭梯度，缓存结果先 detach 再转 CPU。GNN 检查 out、y_normalized、mask 形状一致且 mask 全 1，按有效数累计。最后一批不丢弃，训练前拒绝 GNN 只有一图的批次以保护 BatchNorm。

fit 每轮只读 train、val，先 scheduler.step(val loss)，再更新最佳记录与早停计数，与原版顺序一致。保存结束后重新载入 best.pt 才进入最终评价。普通运行报告 val 与 development_test，学习曲线只报告 val。读取 test 包用于完整性检查不等于用 test 更新或选模，未发现 test 泄漏调用链。

默认值没有擅自调参，不需要用户再次确认才能进行后续小规模运行验收。1000 是 GNN 上限，不保证一定跑满。LR、早停耐心、总预算、batch size 可在实际观察收敛后作为另一个实验调整。默认学习曲线每类规模为 500/1000/2000/3000/4000，子集种子和训练种子各为 [42]，支持多个值的笛卡尔积。

同样 epoch 数对应的每轮更新数由静态整数计算得到 8、16、32、47、63。MLP 若跑满 200 轮，预计为 1600、3200、6400、9400、12600 次更新。GNN 按各自早停轮数变化。这是固定 epoch 规则，不能描述为固定更新预算。源码尚未显式写每轮及累计 optimizer step，列入 S3-01。上述数字不是实测。

Checkpoint 静态设计覆盖 state_dict、optimizer、scheduler、epoch、best_epoch、best_loss、stale、history、Python/NumPy/CPU/CUDA RNG、config、identity、runtime 与 Scaler/样本表哈希。resume 载入相应状态，恢复随机状态后继续下一完整 epoch，并携带原最佳文件，避免续训无改善时丢失 best。是否数值连续、跨设备恢复及各库版本实际兼容，仍为 NOT_VERIFIED。
