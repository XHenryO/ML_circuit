# Step 3A 与 Step 3B 独立静态审查

2026-12-15，项目 D:\git_ML_circuit。结论为两阶段均 STATIC_PASS_WITH_WARNINGS。默认基线可进入下一阶段 Runtime Smoke Test。未发现明确 P0/P1，发现两项 P2。不需要重新设计模型或工程。

本轮仅通过 PowerShell 阅读源码、配置与历史报告，搜索调用、查看 Git 状态和文本差异，以及读取模型文件 SHA-256。没有调用 Python 入口，没有导入训练模块，没有加载 PT/PKL 执行对象，没有执行 Smoke Test、Forward、Backward、学习曲线、预处理、绘图、仿真或训练。只新增本目录五份报告。Step 2.5 的既有数值验收为输入背景，不能替代新训练流程的实际运行证据。

**A．交付完成情况**

实际检查了 train_mlp.py、train_gnn.py、train/baseline.py、train/epochs.py、train/inputs.py、evaluation/metrics.py、evaluation/plots.py、learning_curve.py、configs 下全部 11 份 YAML、models、utils/data_utils.py、utils/encoders.py、data_modules/circuit_dataset.py 以及 preprocess.load_bundle。读取 README、step3_implementation_report.md 和 step3_configuration.md 作为声明线索，再以源代码逐项核对。

HEAD 为 d00665cd1c11bc5df1fa93ac65c30b7cf061362e。demo 当前整体未跟踪，Inverse-main 有既存暂存、修改与未跟踪文件，因此本报告针对当前磁盘内容，不能仅用 HEAD 代表 Step 3 版本。相关目录未找到 AGENTS.md。没有执行 commit/push。本次未重复全仓数据哈希和 20,000 行核查。

| 功能 | 代码完成情况 | 证据 |
|---|---|---|
| MLP/GNN 入口与训练循环 | 已实现，未运行 | 两个入口第 3–6 行；baseline.execute/fit；epochs.run_epoch |
| 原架构实例化 | 已实现，静态一致 | baseline.make_model 第 71–83 行，两份模型 SHA-256 |
| 固定数据包加载及联检 | 已实现，未运行 | inputs.read_data 第 15–101 行 |
| Adam、调度、早停与选模 | 已实现，未运行 | baseline.fit 第 161–232 行 |
| Checkpoint 保存、加载、续训、单独评价 | 已实现，未运行 | baseline 第 147–158、167–178、247–267、301–323 行 |
| MLP 指标、分组及图表 | 已实现，未运行 | metrics.evaluate_mlp 第 51–105 行；plots.classification_plots |
| GNN 物理指标、插值与图表 | 已实现，未运行，局部频带有语义缺口 | metrics 第 108–348 行；plots.regression_plots |
| 严格子集学习曲线 | 已实现，未运行，更新数未显式记录 | inputs 第 109–146 行；learning_curve 第 14–59 行 |
| 非默认表示 | 配置及共用接口已实现 | MLP-02…06、GNN-02…05；相应训练包尚待后续生成 |
| Stage 4C 统计支持 | 已有评价输出设计 | groups、predictions、bands、frequency、learning_curve 等写出逻辑 |
| 实际效果、收敛、运行兼容性 | NOT_VERIFIED | 本轮禁止执行实验 |

**B．FALCON 主体架构**

[架构对照](architecture_comparison.md) 给出逐项参数、文件和行号。实际 Get-FileHash 确认两个模型文件分别与原版一致。MLP 仍为五个 Linear、四个 256 维隐藏层、ReLU、0.2 Dropout，输出 logits。仅在构造函数将输入设为 200、输出设为 4。

GNN 仍为一维节点编码、原 EdgeEncoder、四层 256 维 add 消息传递、残差 ReLU、global_mean_pool 和带 BatchNorm 的输出 MLP。只有目标维度和既有 CTLE 器件槽位适配。没有引入 Attention、Transformer、四个独立 GNN 或额外模型包装。lin_msg 原样保留，未重复将它升级为阻塞问题。

原 GNN 构造器的末层小正态初始化随后会被训练脚本 apply(init_weights) 覆盖。demo 同样执行 Xavier uniform 和清零 Linear bias，属于忠实继承。上一轮随机初始化接口测试未覆盖本轮完整训练入口，不能将旧测试当成本次运行通过。

**C．训练机制与配置**

[训练配置对照](training_config_comparison.md) 独立列出原始与当前参数。默认无超参数调整。两者 Adam、batch 256、weight decay 0、训练 seed 42。MLP 为 lr=1e−4、200 epochs、无 Scheduler/早停。GNN 为 lr=1e−3、最多 1000 epochs，ReduceLROnPlateau 的 min/.5/3/1e−6 参数、连续 7 轮无严格改善停止，均与原版一致。

变化包括 GNN 保留真零的已验收 Loss、按有效元素加权汇总 epoch Loss，以及更完整的 checkpoint 与元数据。MLP 仍按批平均交叉熵、按样本计算准确率。批平均 CE 不等于样本平均 CE，已明确继承原基线口径。无需让用户重新确认默认训练超参数。容量、LR 和耐心值是否合适要由后续实际收敛结果决定。

epochs.run_epoch 第 10–45 行由 optimizer 控制 train/eval 和梯度开关。训练逐批清梯度、前向、算损失、反向、更新。参数集合来自 model.parameters()。输入和模型移到同一 device，采集结果 detach().cpu()，没有跨批缓存计算图。没有发现明显 dtype 或张量维度矛盾。最后一批保留，baseline 第 293–297 行预检 GNN 单图训练尾批。默认 16000 行的尾批为 128，各学习曲线规模也不会留下单图。CPU/CUDA、嵌套边张量搬运与实际资源消耗仍需运行确认。

**D．数据继承、划分和 Scaler**

调用链为入口 main→settings→execute→read_data→preprocess.load_bundle→DataLoader→make_model→fit/run_epoch→载入 best→evaluate/plots。

read_data 检查配置、metadata checksum、包文件哈希、固定 split SHA、manifest、seed=42、类别、维度、Scaler 数量和样本计数、真实频轴索引。NPZ 成员覆盖全部全局行，重复组不跨集。splits.csv 的索引列必须与 sample_index 完全一致，每组 split 和 position 与 NPZ 顺序联检。此处合理处理了 Step 2.5 的 A01。

普通训练读取原性能 PT 与 Scaler，没有重新划分、拟合或调用写入数据集的函数。MLP 使用 (响应向量,int 标签)，标签来自固定 SD-CTLE=0、CTLE-IND=1、CTLE-RC=2、CTLE-Path=3，不将 UID、OP、Sampling Group 输入分类器。Cross entropy 直接作用 logits，Softmax 仅在导出概率时出现。

GNN 使用两份正式 PT，包装层 indices 是全局索引，取样使用本地位置。read_data 第 94–99 行核对外部索引、normalized shape 和 base_dataset.records 的 UID。y_performance 与 y_normalized 在单图为 [1,D]，Batch 预期 [B,D]，训练直接比较与预测相同的 shape，不二次错误 reshape。统一 CircuitGNN 处理四拓扑，x_params 可为变长拼接，模型实际使用 edge_features。mask 全 1 并检查，OP 未作为 mask。损失没有新频带或电路性能权重。

替代配置通过 cfg.dimension 改构造维度，read_data 第 55–60 行要求与 meta.dimension 和表示列数一致。load_bundle 第 272–281 行比对配置与真实文件摘要，缺包、旧 Scaler 或错误配置会报错，无静默回退。MLP-06 暂定 10–40 GHz 121 点；GNN-03 暂用 Raw Phase，属于明确写入配置的研究选择。

baseline.provenance 第 110–144 行记录当前预处理、模型、训练、指标和图表源码哈希，以及 meta、版本、类别、频率、UID、Scaler 统计摘要。checkpoint 另绑实际 Scaler 和样本表文件摘要，恢复/重评比较 identity。A02 的训练时追溯已得到加强，但旧 Step 2.5 包没有内嵌其构建时源码证明，该历史缺口无法靠本轮追记消除。当前使用既有已验收包，因此不构成默认训练阻塞。provenance 源列表未包含三个薄入口及 learning_curve.py 主控，当前核心选择算法在已记录的 inputs.py 中，未来完整归档可一并保存所有入口。

**E．Validation、Development Test 与 Checkpoint**

fit 第 183–187 行只用 train 和 val，scheduler、best_epoch、stale 都基于 val。结尾第 225–230 行加载 best，普通执行再评价 val/test，学习曲线只 val。即使 load_bundle 预先读取 test 对象，也未见用其计算梯度、选轮次或调参的路径。人使用开发测试结果反复调方案的研究泄漏需由实验约定约束，代码无法保证最终独立性。

save_checkpoint 用临时文件替换，防止半写检查点。恢复读取上次 optimizer/scheduler/history/RNG，从下一 epoch 开始，保留旧最佳模型应对续训无改善。检查点 state_dict 与配置和数据 identity 联检，epoch/best_loss 验证。单独 evaluate 要求 checkpoint.epoch==best_epoch，默认使用 best.pt。总轮数和 device 可变，其余训练配置在 resume 中比对。

输出用时间和随机后缀创建新目录，resume/evaluate 也另建目录。原目录不会被当作新实验覆写。实际保存、CPU/CUDA 加载、优化器状态迁移、恢复随机顺序和中断连续性都为 NOT_VERIFIED，不能仅凭字段齐全认定运行通过。

**F．评价、绘图与 Stage 4C 支持**

MLP 的 Top-1/2/3 按每行 logits 降序，维度 axis=1，概率只 Softmax 一次。类别名按 CLASSES 的整数排序，与概率列和混淆矩阵顺序一致。已实现 macro precision/recall/F1、weighted F1、各类 precision/recall/F1、原始及按真类行归一化混淆矩阵。按拓扑、阶段、采样组、OP 分组。单拓扑组仍固定四类计算 macro，另有 per_topology 的逐类指标，报告已说明应看该类 Recall，不能把四类宏平均误读为单类 F1。分类识别生成拓扑不等于任意可行逆向拓扑成功率。

GNN 使用逐列 inverse_transform，从标准化输出恢复物理量，再与原 float64 幅度真值比较。normalized_mse 单独保留，rmse_db、mae_db、max_abs_db 在物理空间计算。已实现样本级、总体、分组 RMSE、P50/P90/P95/P99、≤0.1/.25/.5/1/2 dB 的样本 RMSE 比例和逐频 RMSE/MAE/R²。阈值比例对应“样本 RMSE 达标”，不是所有频点均达标比例。

BANDS 包含全部、1–60、5–60、10–40、20–35、35–60 GHz，用 metadata 中实际 Hz 做闭区间选取。无覆盖时记录 0 点，不自动外推。群组分数包含频段误差，可支持高频问题定位。

circuit_metrics 用首个 argmax，区分上下边界及内部峰。在 log10(Hz) 上插值最近两侧 −3 dB 交点，无交点为 NaN，输出 right crossing 状态、峰后宽度、双侧 bandwidth。compare_circuit 保存有符号误差，另有双方均内部峰的频率误差。circuit_errors 按每列有效数统计。双侧带宽不是简单把峰后交点频率当带宽，定义清楚。下交点缺失没有单独枚举字符串，但保留 NaN，双侧宽度也自然缺失。

默认 200 点直接误差、预测插值至 1201 点后的误差、真实稀疏曲线插值后的误差分别命名。只有覆盖原轴两端才计算全轴重建，插值在 log 频率上进行。truth_interpolated 可量化该重建算法下的采样损失，不能称为理论不可约误差。近并列峰值保留 peak_tie_review。局部频带首点仍命名 lf_gain_db 的问题见 S3-02，当前 GNN-01…05 全带配置不受影响。

幅相模式按前 N 列评价幅度，complex 模式用 hypot 转 dB，零复模会明确报错。保存 physical_output 和 target_from_pt，支持后续进一步分析，但专门的相位误差汇总、周期损失和复数工程判据尚未实现，不影响首轮幅度基线。complex 分支跳过幅度逆变换真值断言，依靠加载阶段文件身份保证，应在未来复数运行验收中专门核对实虚部。

groups 按完整真值的峰位置、峰频、Peaking、峰增益分箱，附样本数与 n<30 标记；predictions 保存 UID、源 sample_id、global/merged 行、原参数、逐样本和频带误差。representatives 按组内 RMSE 和 UID 排序选最小、中位、最大。足以为 Stage 4C 提供拓扑/组/OP/高频/高峰值区统计和高误差参数追溯。本轮没有制定采样方案。峰增益分箱、MLP-06 频带和多种子数量可在具体实验冻结时确定，不需阻塞默认 Smoke Test。

图表采用 Agg，保存 PNG、关闭 figure，并配套 CSV/NPZ。历史曲线、混淆、Top-k、OP 对比、误差箱线图、逐频/频带图、峰值散点、代表性曲线和学习曲线都已有调用。是否实际可绘制及排版质量均为 NOT_VERIFIED。

**G．学习曲线**

inputs.subset_positions 第 109–121 行仅在固定训练行中，逐拓扑对 sampling_group 做种子排列并按相对秩交织。size 不参与前面随机序列的构建，同一种子各规模取前缀，排序回原训练位置不改变集合嵌套性。每类 500/1000/2000/3000/4000，多个抽样种子和训练种子可独立组合，validation 与 test 行保持固定。

curve_inputs 第 126–145 行由子集 global_row 在物理特征上拟合专属 Scaler，然后统一 transform 该子集和固定 val/test。没有用 16000 行 Scaler 截取小样本。GNN 通过 Subset(base,pos) 与按同序计算的 normalized 配对，不重复使用全局索引取本地对象。训练只取子集，学习曲线默认不执行 test 推理。保存 samples.csv 的 train UID、scaler.pkl 和对应统计哈希。恢复使用该 run 的 Scaler 并核对 identity。

模型主体和训练规则不因样本规模变化。总训练量不同，固定 epoch 数下更新次数不同，GNN 早停还会改变完成轮数。当前能从 history 长度和 batch size 推导，但未显式报告实际 optimizer steps，见 S3-01。跨规模比较应以物理 dB RMSE 或分类准确率为主，各子集标准化空间 MSE 不宜直接互比。

**H．路径和组织**

数据及结果根以 ROOT/配置路径解析，ROOT 来自脚本所在 demo。命令行显式 config/checkpoint 相对调用目录，README 已说明。未在新增训练/evaluation/config 中发现硬编码 D 盘、用户名、虚拟环境路径或 os.chdir。运行依赖 demo 的模块和自身数据。prepare_dataset 被导入以复用常量和工具，其默认 SOURCE 指向相邻 Inverse-main，但正常训练不调用 assemble，未见读原始工程的隐性路径。falcon_code 名称仅出现在注释。迁移及 Linux/CUDA 仍未实测。

工程为两个薄入口、共享 fit/execute、数据检查和 epoch 各一模块、评价与绘图各一模块及学习曲线主控。有少量配置重复，结构仍可理解，没有按每个输入维度另造模型或增加大量抽象层。provenance 将两种模型源码一并锁定，因此另一模型文件变化也可能要求重开实验，属于偏保守的版本规则，无需为此重构。

**I．问题与静态验收状态**

[P2 问题清单](issue_list.csv) 有两项，[后续最小修复提示](repair_prompt.md) 仅规定未来修改目标和验收标准。未确认 P0/P1。已有 lin_msg 和原始功率冗余列问题保持前次结论，本轮不重复要求修复。

| 验收项目 | 静态审查状态 | 是否需要修改 |
|---|---|---|
| MLP 主体架构 | STATIC_PASS | 否 |
| GNN 主体架构 | STATIC_PASS | 否，保留 lin_msg |
| FALCON 训练机制继承 | STATIC_PASS_WITH_WARNINGS | 否，说明 GNN epoch 汇总差异 |
| MLP 数据加载 | STATIC_PASS | 未见必要修改 |
| GNN 数据加载 | STATIC_PASS | 未见必要修改 |
| 数据划分及泄漏防护 | STATIC_PASS | 未见重分或 Scaler 泄漏 |
| MLP Loss | STATIC_PASS_WITH_WARNINGS | 保留原批均值口径并披露 |
| GNN Loss 及 Mask | STATIC_PASS | 否 |
| Training Loop | STATIC_PASS | 未见必要修改 |
| Validation 及 Test | STATIC_PASS | test 只能称开发测试 |
| Checkpoint | STATIC_PASS | 运行连续性另验 |
| 训练超参数 | STATIC_PASS | 默认无需再确认 |
| MLP 评价指标 | STATIC_PASS | 单类组宏平均按说明解读 |
| GNN 评价指标 | STATIC_PASS_WITH_WARNINGS | 局部 GNN 启用前处理 S3-02 |
| 学习曲线 | STATIC_PASS_WITH_WARNINGS | 建议补 S3-01 |
| 相对路径 | STATIC_PASS | 实际迁移另验 |
| Step 3A 整体 | STATIC_PASS_WITH_WARNINGS | 非阻塞改进 |
| Step 3B 整体 | STATIC_PASS_WITH_WARNINGS | 非阻塞改进 |
| 所有新增程序实际运行 | NOT_VERIFIED | 后续小规模运行验收 |
| 非默认数据包生成 | NOT_VERIFIED | 本轮未生成，不阻塞默认 |
| 专门相位/复数物理误差汇总 | NOT_IMPLEMENTED | 不阻塞幅度基线 |

**J．后续最少运行验收**

以下均为后续建议，本轮没有执行。

1. 用现有包加载真实 MLP 批和四拓扑混合 GNN 批，检查 shape、dtype、UID 和设备。
2. 各做一个训练批和一个不整除的尾批，核查梯度、一次 optimizer 更新、无额外 Loss 项。GNN 单图训练批应被拒绝。
3. 验证 eval 无梯度且不更新权重/BN 统计，损失与独立汇总一致，test 不参与 best/调度。
4. 在独立临时结果目录保存、重载 best/last。比较短程连续运行与 epoch 中断续训，检查历史、学习率、随机采样、早停计数与最佳权重。显式覆盖“续训无更好模型”。
5. 跑完一次最小完整 execute，检查评价、CSV/JSON/图输出和 UID 顺序。GNN 核对标准化 MSE 与物理误差分离，测试边界峰、缺交点及 log 插值。
6. 对学习曲线用小规模真实嵌套子集检查 UID、单独 Scaler、固定 val/test 和恢复。无需启动完整学习曲线计划。
7. CPU 首先验收，计划用 CUDA 时再检设备及资源，不将 CPU 成功等同 GPU 成功。

最终十问的回答为，代码主体已实现且静态符合研究要求；MLP 与 GNN 主体均保持原版；适配集中在维度、既有数据接口及必要的训练/评价功能；默认超参数忠实；未见明显默认训练逻辑错误或数据泄漏；未发现 P0/P1；无需进一步讨论或更改模型架构；可以进入后续小规模实际运行验收。正式训练仍以该运行验收完成为前提。
