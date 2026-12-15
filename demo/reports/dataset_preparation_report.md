# Step 2.5 数据建设验收

2026-12-15 · Windows CPU · Python 3.13.13 · 数据版本 ctle-2.5.1

**结论**　Stage 4A+B 四拓扑数据已完成整合、划分与两套预处理。两个模型均已通过数据加载和前向检查，可以进入训练开发。未评测准确率或预测性能。当前 test 是开发测试集，已参与 Step 2 分析与采样决策。

| 任务 | 状态 | 验收证据 |
|---|---|---|
| 原始数据整合 | PASS_WITH_WARNINGS | 9 个源 NPZ，20,000 行全部回查，见下文峰值、相位及 OP 限制 |
| 数据划分 | PASS | 重放完全一致，精确重复组跨集数为 0 |
| MLP 数据准备 | PASS | 实际读取三组全部向量及标签，校验映射、归一化和逆变换 |
| MLP 接口测试 | PASS | 每个划分各做一次 32 样本 CPU 前向，得到 [32,4] |
| GNN 图结构准备 | PASS | 四套真实模板、端口、参数作用域和多重边核验 |
| GNN 数据准备 | PASS | 遍历 20,000 个实际 PyG Data，逐行检查参数、边、响应、掩码和归属 |
| GNN 接口测试 | PASS | 三个划分各混合四种拓扑前向，均得到 [4,200] |
| 参数逆向优化数据依赖 | PASS_WITH_WARNINGS | 测试集保留可微重建所需属性，已检验共享梯度。研究采样边界、可靠性与最终设计约束仍需区分 |

## 原始数据与图

| 编码及拓扑 | 4A | 4B | 独立变量 | Numeric OP 通过 | MOS OP 行 | 未达峰后 −3 dB | 网络节点 / 图边 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 SD-CTLE | 1,000 | 4,000 | 6 | 3,804 | 10,000 | 340 | 8 / 17 |
| 1 CTLE-IND | 1,000 | 4,000 | 7 | 3,393 | 10,000 | 157 | 10 / 19 |
| 2 CTLE-RC | 1,000 | 4,000 | 8 | 3,659 | 10,000 | 218 | 9 / 19 |
| 3 CTLE-Path | 1,000 | 4,000 | 11 | 3,857 | 20,000 | 942 | 11 / 27 |
| 合计 | 4,000 | 16,000 | 各自保留 | 14,713 | 50,000 | 1,657 | — |

1. **一致性**　SD-CTLE 4A 用两个 500 行 checkpoint，其他七块用正式合并包。源 NPZ 哈希对照 Step 2 input_audit，逐项对应 Step 1 UID、响应哈希、OP 和质量记录。全部 UID 唯一。参数通过原始字符串、manifest、采样范围和量化步长检查。按原表字段顺序构造参数向量，特别是 Path 的 Ws、Ls 在 W、L 之后。按 ID 对齐，不依赖原 CSV 行顺序。
2. **频响**　共 24,020,000 个复频点。100 kHz 到 100 GHz，对数扫描，每十倍频 200 点，包含两端共 1,201 点。H_real、H_imag 和频率轴与原文件逐元素相等。源无独立幅相数组，使用复数模与相角交叉核算，允许绝对差 1e−12。频响、设计变量、模型张量、必要 MOS 与电路 OP 数值无 NaN/Inf。未降采样原始矩阵。
3. **峰频异常**　Step 1 将 CTLE-IND 4A 整块 1,000 行标 FAIL，报告指向一条派生峰频不一致。重查 IND_4A_000513，原记录 100,000 Hz，按现存完整幅度 argmax 为 110,917.4815262401 Hz，增益仅差 2.665e−15 dB，按数值近并列保留。其余样本未发现同类差异。原 peak_frequency_hz 和 step1_quality 不改，另存 grid_peak_hz、peak_tie_review。data_quality 采用保守的 PASS_WITH_WARNINGS。训练不读该峰频。
4. **相位**　100 kHz 绝对相位中位数前三拓扑约 179.999°，Path 约 0.068°。与真实网表中主对输出接法差异一致，未认定设计意图或改动极性。原始相位可能让分类依赖绝对极性。建议基线后比较 raw 与 relative。
5. **OP 与缺项**　OP 提取全部通过，Numeric OP 未通过的 5,287 行全部保留。原 region_pass 为 unknown、region_label 为空，保留 region_raw。Path 单辅助偏置源，i_ibiass2_a 原本为空。1,657 行到 100 GHz 仍未达到峰后 −3 dB，按原状态保留空值。IND 双侧带宽受截断的字段、可选诊断与阶段特有元数据也保留原空值。没有以零填充、隐去读取异常或推断可靠性通过。
6. **边界**　RC 的 low_rlf 有 100 行低于全局 250 Ω，high_clf 有 70 行高于全局 80 fF，均满足正式分组计划（分别扩展到 125 Ω 和 120 fF）。design.json 保留全局及组内范围，组内未覆盖的字段继承全局。Path 辅助支路的 pilot_only 标注保留，实际线性/对数尺度取 lhs_scales。采样域不能代替 PDK 签核边界。

## 划分与标准化

- 固定 seed 42。精确重复按拓扑与原顺序 float64 参数向量分组，额外重复行 0，完全相同的复响应额外行 0。相似响应不参与判重。实际数据无重复，额外用复制行验证跨阶段重复不会拆分。
- 拓扑与阶段内按 sampling_group、numeric_op_pass 分组，87 个非空层，其中 9 层少于 10 行，最小 2 行。层内随机打乱，按累计 10% 和 20% 取整分配验证和测试，小层允许某一集合为零。未来重复组整组按首行层归属，优先不泄漏。详见 splits.csv。

| 范围 | Train | Validation | Development Test |
|---|---:|---:|---:|
| 每拓扑 4A | 800 | 100 | 100 |
| 每拓扑 4B | 3,200 | 400 | 400 |
| 全部 OP 通过 | 11,768 | 1,473 | 1,472 |
| 全部 OP 未通过 | 4,232 | 527 | 528 |
| 合计 | 16,000 | 2,000 | 2,000 |

MLP 输入与 GNN 目标分别默认选同样的 200 点 dB。两份 joblib 列表各含 200 个 StandardScaler，逐列核验训练样本数、均值、总体方差、所有标准化向量和 inverse_transform。每列仅拟合 16,000 个训练值。两模型 float32 保存后的最大绝对回算误差均为 1.597638e−6 dB。人工数值探针检查零参与拟合、变换和损失，未用合成图。

MLP 单样本为 [200] float32 和整数类别，批量标签 [B] int64。四图混批得到 [38,1] 节点、[2,82] 边索引、32 个分组拼接的独立参数和 [4,200] 目标及全有效 mask。边向量长度由类型决定，详见[源码对照](falcon_adaptation.md)。共享梯度检查对测试样本边属性求和并回传到各独立变量，验证导数与实际引用数一致。

## 执行记录与交付

运行时在 demo 下以 `python -m venv --system-site-packages .venv` 复用现有 CPU 环境，补装 scikit-learn、torch-geometric 和检查工具 Ruff。下列为实际执行命令的等价相对路径写法，python 指该环境。也从仓库根和 tests 子目录运行过。重建相同原始数据时已核对哈希且未追加。独立运行过各子命令及 all。

```sh
python prepare_dataset.py
python preprocess.py splits
python preprocess.py mlp
python preprocess.py gnn
python preprocess.py all
python tests/validate.py
python tests/rebuild.py
python tests/validate.py --models-only
```

- tests/validate.py 全量读取源和产物，验证各模式下 200、400、1,201 点及限定频带。全量验收写出[机器可读汇总](dataset_preparation_summary.json)，含实际 49 个数据文件列表、9 块源校验和、图类型统计与测试状态。
- tests/rebuild.py 复制原始整合层到 demo 临时目录，重放划分并实际生成 400 点 relative MLP（800 维）及 1–60 GHz 内 200 点 complex GNN（400 维）。对三划分各抽一行回算。不同 seed、未授权配置替换、旧配置和损坏 Scaler 均被拒绝。临时副本已清理。正式目录保留默认配置。
- dataset 约 924 MB。每拓扑 9 个文件，公共索引与清单 4 个，边模板 2 个，模型配置 2 个，Scaler 2 个，PT 3 个。代码、依赖、目录、切换命令见 [README](../README.md)。FALCON 两个模型与 graph_convertor、Step 1 Loader 原样复制，适配解析、编码、Dataset、损失和预处理。未修改两个来源项目。
- **NOT_TESTED**　Linux 实机、GPU、正式训练、最终独立测试、完整逆向优化、Spectre 复仿、PDK 可靠性和未来 4C。当前无需补交训练网表，后续物理核验见[资料清单](missing_inputs.md)。

下一阶段从 preprocess.load_bundle 和 tests/validate.py 的 check_model 接入。MLP 采用 200→256 隐藏层→4 分类和交叉熵。GNN 采用原 CircuitGNN 的 200 维输出与仅按有效标志计算的 masked_mse_loss。先看验证集，再按预定协议评估开发测试集。
