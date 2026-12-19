# Stage 4ABC Step 2.5 数据工程验收

**结论为 PASS_WITH_WARNINGS。** `demo/dataset_4abc/` 已发布，共 38,000 条正式有效 AC 样本。MLP-ABC-01 和 GNN-ABC-01 可进入正式训练。两个模型的 CPU 接口检查及 RTX 5070 Ti 小批次前向、反向均通过。本轮执行的是数据准备与接口验收，正式训练、正式 Evaluation、学习曲线、逆向优化及追加仿真均未执行。

| 拓扑 | 4A | 4B | 4C Development | Numeric OP Pass | 保留未通过 | 图节点/边/独立变量 |
|---|---:|---:|---:|---:|---:|---:|
| SD-CTLE | 1,000 | 4,000 | 4,500 | 7,290 | 2,210 | 8/17/6 |
| CTLE-IND | 1,000 | 4,000 | 4,500 | 6,670 | 2,830 | 10/19/7 |
| CTLE-RC | 1,000 | 4,000 | 4,500 | 7,002 | 2,498 | 9/19/8 |
| CTLE-Path | 1,000 | 4,000 | 4,500 | 7,515 | 1,985 | 11/27/11 |
| **总计** | **4,000** | **16,000** | **18,000** | **28,477** | **9,523** | |

## 来源、频响与参数

- 历史合并层使用 `demo/dataset` 的已验收产物，按 UID 对照全部历史记录的参数、元数据与完整物理频响。保留 SD-CTLE 4A 两个历史 checkpoint 的原始行定位。
- 4C 只读取四拓扑 `stage4c/data` 的正式 Development 发布。每拓扑 4,500 条与工程验收及正式联合分析一致。用发布 `summary.json` 核验八个数据文件和发布元数据 SHA-256。联合分析记录用于交叉核对其引用的七个文件，MOS OP 另按发布哈希和原始表核对。采样组来自正式计划和经哈希核验的公共冻结配置，盲测、备用和失败候选记录均未导入。
- 保留 UID、原始样本名、拓扑、阶段、采样组、批号、源文件路径、源 NPZ 行号及新合并行号。38,000 个 UID 唯一，源文件与源行号组合无重复。OP、质量标识和缺失的 3 dB 指标按来源保存。
- 全量逐源核对参数、OP、MOS OP、验证标签、峰值指标、H_real 和 H_imag。幅度与相位分别通过复数模及角度重算验证。各拓扑保留 1,201 点 100 kHz–100 GHz 网格，四个频响矩阵各为 9,500 × 1,201。CTLE-Path 极性保持原值。
- `design.json` 保留历史参数定义，新增 4C 全局采样范围、定向分组边界及量化信息，并按真实样本验证。观察到的范围可从带采样组标识的实际 SI 参数计算。器件引脚、共享变量、单位、固定条件和图转换沿用原有定义。四拓扑生成的 `graph.json` 和 `netlist` 与历史包逐文件哈希相同。采样边界不构成逆向优化或 PDK 签核边界。

## 划分与预处理

| 集合 | 历史继承 | 新增 4C | 每拓扑最终样本数 | 四拓扑最终样本数 |
|---|---:|---:|---:|---:|
| Train | 16,000 | 14,400 | 7,600 | 30,400 |
| Validation | 2,000 | 1,800 | 950 | 3,800 |
| Development Test | 2,000 | 1,800 | 950 | 3,800 |

保留原 20,000 个 UID 的划分及各划分内原有顺序，重新映射全局行号。固定 seed 42，仅对 4C 在拓扑内按采样组和 Numeric OP Pass 分层，按最大余数法分配名额。每拓扑新增 3,600/450/450 条。若未来出现相同设计，先继承历史组的归属，再以整组分配未被固定的重复设计。无法同时满足时会报告配额冲突。此次精确设计重复数和精确响应重复数均为零。

在独立临时目录重建整合层和划分后，manifest、sample_index.csv、data_splits.npz 和 splits.csv 的 SHA-256 与发布目录逐项一致。

`split_distribution.csv` 统计拓扑、阶段、采样组、划分的 OP 和目标覆盖数量。`stage4c_target_rates.csv` 给出 4C 总体比例。按原研究口径，核心目标使用内部峰、10–40 GHz 和 3–10 dB Peaking，高频目标使用内部峰、40–60 GHz 和至少 3 dB Peaking。各拓扑的三集 OP Pass 比例最大差异低于 0.3 个百分点。核心目标存在取样波动，例如 CTLE-RC 三集约为 19.3%–25.6%。SD-CTLE 与 CTLE-RC 的高频目标在验证和开发测试中每集仅 2–3 条，分组误差应结合样本数解读。Development Test 已参与开发数据分析，仍按开发测试口径使用。

MLP 与 GNN 共用同一划分和有序 UID。两包沿用旧 200 点 Magnitude dB 索引，无插值，输入特征与目标宽度均为 200。三集形状为 30,400 × 200、3,800 × 200、3,800 × 200。MLP 全量向量及四类整数标签核对通过。GNN 全量样本的器件参数、边、掩码、UID、原幅度和标准化目标核对通过。

每种模型各保存 200 个逐列 StandardScaler，均只用 30,400 条训练样本拟合。已核对 `n_samples_seen_`、均值、总体方差、`scale_`、零值、全部标准化向量及逆变换。两种模型的最大逆变换绝对误差均约为 2.37 × 10⁻⁶ dB。模型元数据、Scaler、划分及物理数据都有版本或内容校验。

## 接口与版本验收

- CPU 实测 MLP 的 DataLoader、Forward、Cross Entropy 和临时 backward，输出 `[32, 4]`。GNN 四种单拓扑批次和混合批次通过 Forward、Masked MSE 和 backward，输出分别为 `[2, 200]` 和 `[8, 200]`。四拓扑的 6/7/8/11 个独立设计参数均通过梯度链路检查。历史定义中未参与消息传递的 Linear 保留。单拓扑批次未出现的元件类型不会给对应 EdgeEncoder 子模块产生梯度。
- 使用新训练入口的划分策略及原 `read_data` 加载两份新配置，再在 PyTorch 2.11.0+cu128 和 RTX 5070 Ti 上执行小批次前向及反向。MLP `[16, 4]`，GNN 混合四拓扑 `[4, 200]`。全流程没有优化器更新或模型权重写出。
- 旧配置分别加载到 20,000 条，新配置分别加载到 38,000 条。两个方向的配置交叉加载和将旧 Scaler 放入新包均被原签名校验拒绝。旧正式 MLP 和 GNN 的 `best.pt` 以真实数据、源码和 Scaler 重新计算身份后完全匹配，关联的 `samples.csv` 与 `scaler.pkl` 哈希也匹配。原数据目录、配置、权重、正式结果和学习曲线均保持原样。
- 验收保留历史 CTLE-IND 4A 一条近并列峰记录，差约 2.66 × 10⁻¹⁵ dB。未到达 3 dB 的指标留空。原 4C 工程验收提到的发布暂存目录留在源工程，本流程只选定正式目录。旧整合器与新采样计划的格式差异由独立的 4ABC 入口处理。以上保留项无需阻塞正式开发训练。

## 文件与运行方式

新增 `demo/prepare_4abc.py` 做 4C 发布数据校验、历史 UID 继承、合并及包生成，复用原 Step 1 加载器、`features`、`save_mlp_data`、`save_gnn_data`、Scaler 和图转换。新增 `demo/validate_4abc.py` 复用历史全量验收函数，增加继承、梯度及版本检查。两份 ABC YAML 仅改实验名、数据根目录和模型包的 `dataset_version`，后一个字段让原版 `load_bundle` 明确拒绝误配。

修改 `demo/train_mlp.py` 和 `demo/train_gnn.py` 的入口导入，新增 `demo/train/abc_entry.py`。它为 ABC 选择 `configs/dataset_4abc.lock.json` 中已验收的 manifest、NPZ 划分和 CSV 划分哈希，再使用原 baseline 全套加载、训练、恢复及 Evaluation 逻辑。历史源码身份检查仍使用实际源码哈希。原 `prepare_dataset.py --include-4c` 和 `preprocess.py --reserve-4c` 保留旧语义，ABC 用独立入口。

以下命令从 `demo/` 执行。现有 `dataset_4abc` 已发布。重建命令可用于没有该目录的新 checkout，也可用第二条命令重建到新的同级目录。临时阶段需要约 2 GiB 可用空间，最终包约 1.64 GiB。若同时保留两份包，预留相应空间。

```powershell
# 全量重建，包含验收。已有同名目录时会拒绝覆盖
python prepare_4abc.py

# 保留现包并重建到新的目录，用于重复核对
python prepare_4abc.py --dataset-root dataset_4abc_rebuild

# 独立验收已发布数据
python validate_4abc.py --dataset-root dataset_4abc

# 后续正式训练，由用户择时执行
python train_mlp.py --config configs/mlp_abc_01.yaml --device cuda
python train_gnn.py --config configs/gnn_abc_01.yaml --device cuda

# 后续独立 Evaluation。替换为实际训练运行目录下的 best.pt
$mlpBest = Read-Host 'MLP-ABC-01 best.pt'
$gnnBest = Read-Host 'GNN-ABC-01 best.pt'
python train_mlp.py --config configs/mlp_abc_01.yaml --evaluate $mlpBest --split test --device cuda
python train_gnn.py --config configs/gnn_abc_01.yaml --evaluate $gnnBest --split test --device cuda
```

本次验收依据为本目录的 `summary.json`、`data_integrity.csv`、`split_validation.csv`、`split_distribution.csv`、`stage4c_target_rates.csv`、`scaler_validation.csv`、`model_interface_validation.json`、`training_entry_validation.json` 和 `compatibility_validation.json`。
