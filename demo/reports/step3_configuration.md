# Step 3 架构与训练配置速查

默认值根据 falcon_code/scripts/train_mlp.py、train_gnn.py、config/data_config.yaml、models、utils/encoders.py 与 demo/configs 的 01 配置静态核对。训练与指标均为 **NOT_RUN**。

## MLP

| Configuration | Original FALCON | CTLE MLP-01 |
|---|---|---|
| Input dimension | 16 个性能指标 | 200 点幅度 dB，逐列标准化 |
| Output dimension | 20 个拓扑 | 4 个拓扑 |
| Number of Linear layers | 5 | 5 |
| Hidden dimensions | 256 × 4 | 256 × 4 |
| Activation | 隐藏层 ReLU，输出 logits | 相同 |
| Dropout | 每个隐藏层 0.2 | 0.2 |
| Initialization | PyTorch Linear 默认初始化 | 相同 |
| Loss | cross_entropy，按批均值汇总 | 相同 |
| Optimizer | Adam，weight_decay 默认 0 | Adam，显式 0 |
| Learning rate | 0.0001 | 0.0001 |
| Batch size | 256 | 256 |
| Epochs | 200 | 200 |
| Scheduler / Early stopping | 均无 | 均无 |
| Seed | 42 | 42 |
| Best | 最小验证交叉熵 | 相同 |

## Forward GNN

| Configuration | Original FALCON | CTLE GNN-01 |
|---|---|---|
| Node features | 1 维网络编号 | 相同 |
| Edge features | 类型、源类型、按器件分槽，原 nmos 为 m、w | 沿用 Step 2.5 的模板，nmos 为 l、m、nf、w |
| Edge Encoder | 类型及源嵌入、分类型参数 MLP、拼接投影 | 同一类实现，现有 l、nf 量纲适配 |
| Node encoder | Linear(1,256) | 相同 |
| GNN layers | 4 | 4 |
| Hidden channels | 256 | 256 |
| Message passing | x_j + edge_attr，add，ReLU(lin_upd(m)+x) | 相同，保留未调用的 lin_msg |
| Aggregation | global_mean_pool | 相同 |
| Output MLP | Linear(256,256) → BatchNorm1d → ReLU → Linear(256,16) | 末层改为 Linear(256,200) |
| Output dimension | 16 | 200 |
| Dropout | 无 | 无 |
| Initialization | 入口 apply(init_weights)，Linear 用 Xavier uniform，bias 清零 | 相同 |
| Loss | masked MSE，另排除零目标，按批均值汇总 | 使用 Step 2.5 masked MSE，保留零，按有效元素数汇总 |
| Optimizer | Adam，weight_decay 默认 0 | Adam，显式 0 |
| Learning rate | 0.001 | 0.001 |
| Batch size | 256 | 256 |
| Epochs | 上限 1000 | 上限 1000 |
| Scheduler | ReduceLROnPlateau，min，factor 0.5，patience 3，min_lr 0.000001 | 相同 |
| Early stopping | 连续 7 轮验证损失未严格降低 | 相同 |
| Seed | 42 | 42 |
| Best | 最小验证 masked MSE | 相同选择规则，按有效目标计权 |

## 实验配置索引

| 配置 | 表示 | 点数 | 维度 | 数据包 |
|---|---|---:|---:|---|
| [MLP-01](../configs/mlp_01.yaml) | 幅度 | 200 | 200 | 已验收 |
| [MLP-02](../configs/mlp_02.yaml) | 幅度、原始相位 | 200 | 400 | 待生成 |
| [MLP-03](../configs/mlp_03.yaml) | 幅度、相对相位 | 200 | 400 | 待生成 |
| [MLP-04](../configs/mlp_04.yaml) | 幅度 | 1201 | 1201 | 待生成 |
| [MLP-05](../configs/mlp_05.yaml) | 幅度、相对相位 | 1201 | 2402 | 待生成 |
| [MLP-06](../configs/mlp_06.yaml) | 10–40 GHz 幅度，暂定 | 121 | 121 | 待生成 |
| [GNN-01](../configs/gnn_01.yaml) | 幅度 | 200 | 200 | 已验收 |
| [GNN-02](../configs/gnn_02.yaml) | 幅度 | 1201 | 1201 | 待生成 |
| [GNN-03](../configs/gnn_03.yaml) | 幅度、原始相位，暂定 | 200 | 400 | 待生成 |
| [GNN-04](../configs/gnn_04.yaml) | 实部、虚部 | 200 | 400 | 待生成 |
| [GNN-05](../configs/gnn_05.yaml) | 实部、虚部 | 1201 | 2402 | 待生成 |

所有实验共用两个模型构造函数。相位模式按 Step 2.5 全轴展开和参考规则处理。表内“已验收”仅指 Step 2.5 数据，未执行 Step 3。
