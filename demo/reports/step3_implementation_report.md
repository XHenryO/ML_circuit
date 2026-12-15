# Step 3A 与 Step 3B 实现报告

2026-12-15 · CTLE Stage 4A+B · 仅代码和静态审查

**当前状态**　MLP 分类与统一 Forward GNN 的入口、评价、绘图、检查点、恢复和学习曲线均为 IMPLEMENTED、STATIC_REVIEWED。所有新实验程序均为 NOT_RUN。没有执行入口、接口测试、前向、反向、学习曲线、超参数搜索、重新预处理或仿真，没有生成模型或结果文件。训练是否成功和误差水平尚无本轮证据。

## 1. 依据与改动范围

先读取 [独立审查报告](independent_audit/audit_report.md)、audit_summary.json、falcon_compatibility.md、issue_list.csv、mlp_validation.json、gnn_validation.json 与 mode_tests.json 中的记录。Step 2.5 已放行默认 200 点数据，四项 P2 不阻塞本轮开发。其随机初始化时的 Loss、梯度或形状检查不能作为基线效果。

原版代码以 falcon_code 为根。核查 scripts/generate_splits.py、save_mlp_data.py、save_gnn_data.py、train_mlp.py、train_gnn.py，config/data_config.yaml，data_modules/circuit_dataset.py，models/mlp_classifier.py、circuit_gnn.py，utils/encoders.py、io_tools.py、model_utils.py、data_utils.py、compute_metrics.py、visual_utils.py，train/train_eval_mlp.py、train_eval_gnn.py、loss.py，evaluation/mlp_eval.py 和 gnn_forward_eval.py。对照 demo 的 preprocess.py、prepare_dataset.py、两个模型、编码器、Dataset、损失函数、默认配置、索引表头及两个数据包元数据。峰值与交点定义参考 Inverse-main/stage4a_joint_analysis.py 的 metrics 和 script/ctle_ind_stage4a.py 的 response_metrics。训练运行时不导入两个参考项目。

| FALCON 原始文件或函数 | demo 对应实现 | 复用程度 | 修改内容 | 原因 |
|---|---|---|---|---|
| scripts/train_mlp.py、train_gnn.py | train_mlp.py、train_gnn.py、train/baseline.py | 训练流程适配 | 两个入口调用共享函数，读取 YAML、按验证损失选择、保存完整状态 | 共享可复现性与目录逻辑 |
| utils/io_tools.seed_everything、utils/model_utils.init_weights | train/baseline.py | 函数 AST 一致 | 本地保留原函数 | 不依赖外部路径 |
| models/mlp_classifier.py、circuit_gnn.py | models 下同名文件 | 原样直接调用 | 仅通过构造参数传入维度 | 保留 FALCON 主体 |
| utils/encoders.EdgeEncoder | utils/encoders.py | 沿用已验收版本 | 该类 AST 一致，外部量纲表原有差异不动 | 保留 MOS 长度与指数量纲 |
| scripts/generate_splits.py、两个 save 脚本 | train/inputs.read_data → preprocess.load_bundle | 复用 Step 2.5 文件与加载器 | 只读并联检 UID、位置、类别和哈希 | 避免重新划分与版本错配 |
| train/train_eval_mlp、train/train_eval_gnn 的 train/evaluate | train/epochs.run_epoch | 适配 | 共用模式切换和梯度开关，按任务分别调用原损失或已验收损失 | 复用同一训练和评价口径 |
| train/loss.masked_mse_loss | utils/data_utils.masked_mse_loss | 直接调用 Step 2.5 版本 | 真零参与损失，汇总按有效目标计权 | 频响全部有效，尾批大小不同 |
| evaluation/mlp_eval、utils/compute_metrics | evaluation/metrics.evaluate_mlp | 适配 | 分类摘要、分组、候选排序、混淆表与逐样本追溯 | 分析生成拓扑混淆 |
| evaluation/gnn_forward_eval、utils/model_utils | evaluation/metrics.evaluate_gnn、utils/data_utils.scale | 适配 | 对应列逆变换、物理量评估、重建对照 | 原百分比误差在接近 0 dB 时不稳定，当前无 heldout |
| utils/visual_utils | evaluation/plots.py | 适配 | 采用非交互 Matplotlib，图表配套数值文件 | 后续复核与复画 |
| 原训练脚本无严格子集学习曲线 | learning_curve.py、train/inputs.curve_inputs | 新增 | 嵌套子集、独立拟合、共用 execute | 防止较大训练池统计泄漏 |

新增 train/ 和 evaluation/ 的包初始化文件、configs 下 11 个 YAML、本报告与[精简参数表](step3_configuration.md)。README 增加调用说明，requirements 增加 Matplotlib 3.10.9。原模型、数据准备源码、Step 2.5 数据包、原审查材料未修改。

## 2. 模型保护

| 模块 | 原始 FALCON | CTLE | 是否改变 | 原因 |
|---|---|---|---|---|
| MLP 输入与输出 | 16 → 20 | 200 → 4 | 是 | 幅度向量和四拓扑标签 |
| MLP 主干 | 5 个 Linear，四个 256 维隐藏层，每层 ReLU 与 Dropout 0.2 | 相同 | 否 | 保留分类基线 |
| 节点与边 | 网络编号一列，类型、源类型和器件参数 | 节点相同，CTLE 数值槽位按类型为 1、3 或 4 维 | 数据适配已在 Step 2.5 完成 | 真实网表与共享参数 |
| EdgeEncoder | 两类 embedding，逐器件参数 MLP，拼接至 768 再投影至 256 | 相同 | 否 | 沿用原主体 |
| 消息传递 | 4 层 256 维，message=x_j+edge_attr，add，ReLU(lin_upd(m)+x) | 相同 | 否 | 保留未用 lin_msg |
| 图聚合 | global_mean_pool | 相同 | 否 | 一图一个输出 |
| 输出 MLP | Linear、BatchNorm1d、ReLU、Linear，隐藏宽度 256 | 末层 16 改为 200 | 仅最终输出 | 逐点预测 |

MLPClassifier 与 CircuitGNN 的 SHA-256 分别为 `cb9be1e8ec8c8892393b26a9e9c751cc968d7b83dc825fd211e0c551f2d02290`、`de18f31f00fe514a9be06c36356d3467ccc2e5559bb02fff4471197d1daa0dc4`，逐字节匹配原版。保留四层各一个不参与 forward 的 lin_msg，预期其八个参数张量无梯度。原版每条无向边按枚举方向导出一次、以节点编号为特征的行为也保持不变。

**默认超参数无调整。** 两者均为 Adam，weight decay 0，batch 256，训练种子 42。MLP 200 轮、学习率 0.0001，无调度与早停。GNN 1000 轮上限、学习率 0.001，在构造函数初始化后按原训练入口再次对 Linear 应用 Xavier uniform 并清零偏置。验证 MSE 驱动 ReduceLROnPlateau，mode=min、factor=0.5、patience=3、min_lr=0.000001。连续 7 轮验证损失未严格改善即停。模型细节与全部表示索引见[速查表](step3_configuration.md)。

## 3. 调用链与数据边界

1. train_mlp.py / train_gnn.py → main → settings → execute → read_data。读取固定 split seed 42 和打包数据。以已审查 data_splits.npz 的 SHA-256 锁定 4A+B 全局顺序与成员。三组为 16,000 / 2,000 / 2,000。逐行核对 sample_index 和 splits.csv，再按 NPZ 顺序核对 position、标签与图记录。检查实际索引及 Hz、表示宽度、Scaler 计数和文件摘要。配置错配直接报错，训练入口不调用任何数据 writer。
2. PyG DataLoader 仅打乱 train。MLP 输入 float32 [B,D]，标签 long [B]。只传响应给分类器，直接对 logits 交叉熵，保留原按批均值汇总损失的行为，准确率按样本数计。图数据已经按划分压紧，外部 indices 为全局行，局部 Dataset 不能重复套这些索引。
3. GNN 由一个 CircuitGNN 处理全部四拓扑。x 为 [总节点数,1]，edge_index 为 [2,总边数]，batch 给出归属。原 forward 展平按图保留的 edge_features。独立变量分别为 6/7/8/11，x_params 拼成变长一维向量，无需补齐。模型只消费图结构和器件特征。目标 y_normalized 和 performance_mask 均为 [B,D]，不按 [B×D] 重新拆分。完整 AC 包若出现非全 1 mask 则报错，OP 只参与事后分组。每批按有效目标求均方，epoch 汇总以有效目标总数计权。没有附加频带、峰值、OP 或相位损失。
4. fit → run_epoch(train) → run_epoch(val) → 调度与选模 → 保存 last.pt 和严格改善时的 best.pt。结束后重新加载最佳权重，再汇报 validation 与 development_test。load_bundle 会一并读取测试数据，索引联检不做测试推理。开发测试不驱动训练、调度、早停或模型选择。学习曲线只评价 validation。
5. 最终评价在关闭梯度的 eval 模式执行，按未打乱顺序将结果与 UID 关联，GNN 再核对批次 UID。所有状态仅在未来调用时生成。

## 4. 评价定义与图表

**MLP**　稳定排序 logits 得出 Top-1/2/3，Softmax 只用于导出四类概率。保存准确率、宏 Precision/Recall/F1、加权 F1、各类统计、真实类别为行的混淆表与行归一化表。分数为 0–1。分组按拓扑、阶段、采样组、Numeric OP，固定四类计算 Macro，零分母记 0。单拓扑请看该类 Recall 与 Top-k，勿将单类别组的四类宏平均当成该类 F1。生成拓扑识别率不能直接解释为逆向任意可行拓扑成功率。

**GNN**　归一化 MSE 与 dB 误差分别保存。对输出逐列 inverse_transform，原始 float64 真值通过 merged_row 与 UID 从合并 NPZ 读取，避免近并列时 float32 改变峰频。输出总体 RMSE、MAE、最大绝对误差，样本 RMSE 均值、P50/P90/P95/P99，≤0.1、0.25、0.5、1、2 dB 的样本比例，每点 RMSE/MAE/R²。频段为全部、1–60、5–60、10–40、20–35、35–60 GHz，按实际频点闭区间选择并记录点数。无覆盖则为空。0 dB 不排除，不做尾部误差裁剪。

- 原生比较采用同一组真实索引。对覆盖完整两端的稀疏网格，另外对预测和真实稀疏曲线各自在 log10(Hz) 上线性插值 dB，然后分别与完整 1,201 点真值对比。前者混合预测与重建误差，后者估计重建误差，不将两者的 RMSE 直接相减或宣称模型直接输出 1,201 点。局部频带不外推。
- 增益为首点、峰值为首个 argmax，Peaking 为峰值减首点。区分内部峰、下边界与上边界。峰值两侧最近 −3 dB 交点在对数频轴插值。保存峰后交点、峰到右交点宽度、双侧带宽。缺交点保留空值和状态，误差按各自有效样本计数。报告有符号预测减真实、MAE、RMSE 和内部峰配对误差。频率单位 GHz，幅度 dB。IND 近并列的 peak_tie_review 随行保留。
- 按拓扑、阶段、采样组、OP，以及完整真值的峰位置、峰频、Peaking、峰增益分组。峰频 GHz 分界为 0.1、1、5、10、20、30、35、40、48、60，Peaking dB 分界为 1、3、6、10、15、20，沿用历史分析的内部切点。峰增益暂按 −10 至 20 dB 每 5 dB 分隔。区间左闭右开。每组报告 n 和 small_group。组间误差差异不能单独证明参数维数导致了难度变化。
- 每个拓扑和采样组内按样本 RMSE、UID 升序，取最小、下中位和最大。representatives.csv 保存选择规则对应的 UID 和预测行，重叠样本只画一次。绘图还覆盖历史曲线、两类混淆矩阵、分类各类与 OP 及 Top-k 对比、误差分布、逐频与频段误差及三个峰值散点图。
- 其他 GNN 表示沿用统一标准化 MSE，幅相输出取幅度段，复数经 hypot 转 dB，保存全部物理输出。复数模精确为零时报错，避免伪造有限 dB。尚无专门的相位周期损失或复数工程判据。

## 5. 学习曲线与可复现性

learning_curve.py → subset_positions → curve_inputs → 同一 execute / fit。只在 train 中按拓扑独立抽取，每类 500、1000、2000、3000、4000 行。采样组内 seeded permutation，按组内带随机偏移的相对秩交织为固定序列，同种子下各规模取前缀，保留嵌套关系。子集种子与模型训练种子可独立取多个值并做笛卡尔积。验证与开发测试 UID 不变。

从合并 NPZ 以现有 features 提取原始物理特征，仅在本次训练 UID 上按列重新 fit 并用同一组 Scaler 变换。MLP 重新组装相同格式，GNN 复用已存图和局部 Subset，替换归一化目标。无写入 dataset 的路径。曲线使用最低验证损失对应轮次的验证指标，MLP 画准确率，GNN 画 dB RMSE。子集、完整训练及各划分行号见 samples.csv。恢复与单独评价曲线运行时读取对应已存子集 Scaler。

运行目录为 results/模型/编号/run_UTC时间_随机后缀，恢复与重评分别新建运行目录。每次训练记录 config.yaml、runtime.json、identity.json、samples.csv、scaler.pkl、training_history.csv、best.pt、last.pt、summary.json、figures/。validation 与 development_test 下保存 metrics.json、predictions.csv、groups.csv 和专项表图，GNN 另有 responses.npz、frequency.csv、bands.csv、grid_comparison.csv、circuit_errors.csv 等。学习曲线在 curves 下另存计划、分次明细、跨次摘要及曲线。

检查点是含 state_dict 的字典，加载时取该键。另存优化器、调度器、epoch、最佳轮次和损失、早停计数、历史、Python/NumPy/Torch 随机状态及适用设备的 CUDA RNG。恢复以完整 epoch 为界，校验标识、同行文件摘要和架构并保留此前最佳状态。相同种子不保证不同硬件或库版本逐位一致。只加载可信本地 PT 和 PKL。

A01 通过索引联检处理。A02 在本轮记录训练时可见的源码 SHA-256、包元数据、Scaler 文件与统计摘要、类别和 UID 指纹，恢复或重评时比较。旧包没有内嵌构建时源码证明，无法追溯证明其最初的代码版本。A03 未改 lin_msg。A04 未改辅助功率列，训练不使用该字段。

## 6. 后续调用与审查

以下为未来命令，均未执行。工作目录为 demo。RUN 代表实际运行目录。

```sh
python train_mlp.py --config configs/mlp_01.yaml
python train_gnn.py --config configs/gnn_01.yaml
python train_mlp.py --evaluate results/mlp/MLP-01/RUN/best.pt --split test
python train_gnn.py --evaluate results/gnn/GNN-01/RUN/best.pt --split test
python train_mlp.py --resume results/mlp/MLP-01/RUN/last.pt --epochs 200
python train_gnn.py --resume results/gnn/GNN-01/RUN/last.pt --epochs 1000
python learning_curve.py mlp --config configs/mlp_01.yaml
python learning_curve.py gnn --config configs/gnn_01.yaml
```

设备、批大小、替代包及多个种子的命令见 [README](../README.md)。

| 项目 | 状态 | 边界 |
|---|---|---|
| 源码和配置 | IMPLEMENTED / STATIC_REVIEWED | Ruff、Python AST、导入符号、配置宽度和默认数据签名静态核对 |
| 模型与产物保护 | STATIC_REVIEWED | 两个模型文件哈希、EdgeEncoder 与初始化和种子函数 AST 一致。49 个现有数据文件与独立审查快照哈希一致 |
| 训练、评价、绘图、学习曲线、恢复 | NOT_RUN | 未导入并执行新程序，无实测运行结果 |
| CPU、CUDA、Linux、混合批数值、实际资源与恢复连续性 | NOT_RUN | 仅沿用已有接口和审查记录 |
| 研究口径 | NEEDS_REVIEW | MLP-06 暂定 10–40 GHz 幅度 121 点，GNN-03 暂用原始相位，小组暂定 n<30，峰增益分箱、频响阈值与种子数量需在正式研究前确认 |

本轮未发现需要先改模型架构的阻塞项。已有测试集参与过研究分析，后续论文级独立测试方案仍需另行冻结。
