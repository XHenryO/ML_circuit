# Step 3 模型架构静态对照

审查日期为 2026-12-15。原版路径以 falcon_code/ 为根，CTLE 路径以 demo/ 为根。没有实例化模型或执行前向、反向。下述尺寸为代码推导值。

| 项目 | 原始 FALCON | 当前 CTLE | 是否变化 | 评价 |
|---|---|---|---|---|
| MLP Input | 16 个 Performance | 默认 200 | 是 | 配置与构造参数适配 |
| MLP Output | 20 类 | 4 类 | 是 | 与固定类别映射一致 |
| MLP Linear | 5 个 | 5 个 | 否 | 原样 |
| MLP Hidden | 256、256、256、256 | 相同 | 否 | 不需提前扩容 |
| Activation | 四次 ReLU，输出 logits | 相同 | 否 | 训练直接交叉熵 |
| Dropout | 每个隐藏层后 0.2 | 0.2 | 否 | train/eval 控制 |
| Forward | fc1→ReLU→Dropout，重复至 fc4，最后 fc5 | 相同 | 否 | 无额外 Softmax |
| MLP 初始化 | Linear 默认初始化 | 相同 | 否 | make_model 未另 apply |

证据为两侧 models/mlp_classifier.py 第 5–24 行，原 scripts/train_mlp.py 第 26–28、35–40、75–80 行及 config/data_config.yaml 第 1–38 行，demo/train/baseline.py 第 71–75 行、configs/mlp_01.yaml 第 5–13 行。Get-FileHash 实际读取两侧文件，SHA-256 均为 cb9be1e8ec8c8892393b26a9e9c751cc968d7b83dc825fd211e0c551f2d02290。

| GNN 项目 | 原始 FALCON | 当前 CTLE | 是否变化 | 评价 |
|---|---|---|---|---|
| 节点输入 | 一维网络编号 | 相同 | 否 | Linear(1,256) |
| 器件表示 | 类型、源类型、按类型参数槽位 | 已验收 CTLE 槽位 | 数据适配 | 沿用 Step 2.5 |
| EdgeEncoder | 两类 embedding、逐类型 Linear→ReLU→Linear、拼接 768→256→ReLU | 相同计算 | 否 | 无新注意力机制 |
| MOS 槽位 | m、w | l、m、nf、w | 是，既有适配 | l 用 1e−9，nf 用 1，w 用 1e−6 |
| Hidden / 层数 | 256 / 4 | 256 / 4 | 否 | 构造参数一致 |
| 消息与聚合 | x_j+edge_attr，add | 相同 | 否 | 保留原模型 |
| 节点更新 | ReLU(lin_upd(m)+x) | 相同 | 否 | 残差逻辑原样 |
| lin_msg | 声明但未调用 | 原样保留 | 否 | 已知 P2，本次不要求修改 |
| 图汇聚 | global_mean_pool | 相同 | 否 | 统一四拓扑模型 |
| 输出 | Linear(256,256)→BatchNorm1d→ReLU→Linear(256,16) | 最后输出 200 | 是 | 仅构造维度改变 |
| Dropout | 无 | 无 | 否 | 无新正则层 |
| 初始化 | 构造器末层 normal(0,1e−3)，训练入口再对所有 Linear Xavier uniform、偏置清零 | 相同顺序 | 否 | 最终生效的是入口重初始化 |

证据为两侧 models/circuit_gnn.py 第 9–99 行，utils/encoders.py 第 17–26、31–170 行，原 scripts/train_gnn.py 第 31–35、53–62 行与 utils/model_utils.py 第 15–23 行，demo/train/baseline.py 第 36–45、76–83 行。两侧 CircuitGNN 文件 SHA-256 均为 de18f31f00fe514a9be06c36356d3467ccc2e5559bb02fff4471197d1daa0dc4。git diff --no-index 对 encoders 仅显示已验收的 nmos l、nf 缩放项和末尾空行差异，退出码 1 表示存在差异。

输出维度由 cfg.dimension 传入，模型类始终不变。MLP-01…06 分别为 200、400、400、1201、2402、121。GNN-01…05 分别为 200、1201、400、400、2402。对应原始相位、相对相位及复数配置见 configs。MLP 输入大于隐藏层在数学上可运行，容量是否充分应由后续训练结果决定。

两种模型均可认定为 FALCON 原主体的 CTLE 适配基线。未发现未经要求的层数、隐藏维度、激活或消息传递修改。保留了原版单方向导出边、网络编号特征等表示特性。训练质量、任意等价重编号的鲁棒性和新拓扑泛化均为 NOT_VERIFIED。
