# Step 4A 已知拓扑的 CTLE 参数逆向设计与验证

运行编号 `run_20261219T145748Z`，对应 [Windows 结果目录](../../results/inverse/STEP4A/run_20261219T145748Z/) 和 [固定候选 Linux 包](../../results/inverse/STEP4A/run_20261219T145748Z/linux_step4a.zip)。

| 阶段 | 当前状态 | 已获得的证据 |
|---|---|---|
| GNN inverse optimization | COMPLETE | 40 个冻结目标、240 条独立优化轨迹、120 个主候选 |
| Spectre verification | PENDING_SPECTRE | 120 份网表已离线渲染，实际启动次数为 0 |
| Final physical evaluation | PENDING | 已校验评估入口的冻结输入和待验证状态 |

## 1. 研究结论

在已知拓扑、相同局部约束及优化预算下，最近邻初始化的加权预测误差在 **39/40** 个目标上小于随机初始化。其全带与核心频段预测 RMSE 同时不超过 1 dB 的目标有 **38/40** 个。两例超限均为 CTLE-Path 低频困难样本。

直接查库已有很强的实测基线。40 个最近邻的历史 Train 仿真中，**36/40** 个在 1,201 点上同时通过两个 1 dB 阈值。优化后的新参数尚无对应的物理响应。GNN 优化能否超越直接查询，需要比较同一目标的两次真实仿真，同时检查 Numeric OP。当前建议先完成 Step 4A 物理配对，再决定是否进入 Step 4B 多拓扑搜索。

## 2. 方法与实验边界

### 2.1 从 FALCON 继承的部分

原始入口为 [gnn_backward_eval.py](../../../falcon_code/evaluation/gnn_backward_eval.py)，配合 [model_utils.py](../../../falcon_code/utils/model_utils.py) 和 [backward_utils.py](../../../falcon_code/utils/backward_utils.py)。原代码加载已训练模型并切换到 eval，按拓扑上下限的中点生成带扰动的参数向量，只将该向量交给 Adam。每步复制图并通过 regenerate_edge_features 注入参数，调用 Forward GNN，将标准化性能的 masked MSE 和面积估计组合，反向传播后更新参数，调节学习率，再按拓扑边界截断。它记录历史最小损失，最后将预测反标准化，按相对误差和面积阈值评价解。

原入口用优化器参数列表限制更新对象。Step 4A 额外显式关闭所有模型参数的 requires_grad，保留从频响回到设计坐标的计算图。每次迭代同时保存更新前的参数和对应预测，终点再评一次，避免把不同步的参数和损失配在一起。CTLE 使用自己的可行域、频响损失和量化规则。

### 2.2 模型身份和样本

- 正式 [best.pt](../../results/gnn/GNN-ABC-01/run_20261219T044024Z_abb38f93/best.pt) 为第 51 轮 Validation-best。Checkpoint SHA-256 为 `a94700888289f2f940653f04fcef0778f1f6becb62a8d879f8bb9fc9a929cadc`。
- 对照 config、runtime、identity、samples、scaler、正式数据锁、Train/Validation 的 UID 顺序、频率索引及源码签名。CircuitGNN 隐层宽度 256、4 层消息传递、200 点幅度输出。每列 StandardScaler 均由 30,400 条训练样本拟合。GPU 为 RTX 5070 Ti，PyTorch 2.11.0+cu128。详细身份见 [run_metadata.json](../../results/inverse/STEP4A/run_20261219T145748Z/run_metadata.json)。
- 搜索只使用同拓扑、有效 AC 且 Numeric OP Pass 的 Train 样本。优化的目标只取正式 Validation。Development Test 没有参加选样、检索、初始化、优化或评价。独立盲测数据未读取。模型训练、MLP 推荐和追加采样均未执行。
- 研究依据包括 [Step 2.5 验收](../stage4abc_dataset_preparation/report.md)、[Step 3 正式分析](../stage4abc_baseline_analysis/report.md)、[Step 3D 历史误差](../step3d_stage4c_preparation/report.md) 和 [Stage 4ABC 四拓扑联合分析](../../../Inverse-main/reports/stage4abc_joint_analysis/report.md)。

| 拓扑 | 变量数 | 可检索 Train | 核心 | 普通 | 困难 |
|---|---:|---:|---:|---:|---:|
| SD-CTLE | 6 | 5,830 | 6 | 2 | 2 |
| CTLE-IND | 7 | 5,334 | 6 | 2 | 2 |
| CTLE-RC | 8 | 5,600 | 6 | 2 | 2 |
| CTLE-Path | 11 | 6,013 | 6 | 2 | 2 |

先取每拓扑历史 Validation 预测误差最大的两个 OP Pass 样本作为困难组。Path 按 100 kHz–100 MHz 排序，其余按 200 点全带排序。然后以 seed 42 从余下 OP Pass 样本抽取 6 个峰频在 10–40 GHz、Peaking 在 3–10 dB 的核心目标和 2 个核心窗外目标。配额全部满足。困难样本有意富集模型误差，40 个样本的比例只描述这次小规模实验。

正式优化前保存 [targets.csv](../../results/inverse/STEP4A/run_20261219T145748Z/targets.csv) 和 [targets.npz](../../results/inverse/STEP4A/run_20261219T145748Z/targets.npz)。清单 SHA-256 为 `5ceac0a9a7a7c0d8d3dd52ec294563d76eac3b0dbce81e2c28fbb110b31deaa5`。目标仅提供拓扑和响应，真实目标设计变量未参与初始化与更新。目标表中的功耗、增益等仅供评价。

### 2.3 三种方法和约束

1. **NN** 从实测 Train 幅度按统一损失排序，取首位真实设计。候选的 init_uid、init_si、init_true_*、init_power_w、init_* 增益与峰值列和 nn_responses.npz 保存完整基线。
2. **Random_GNN** 以独立 seed 42 随机序列从去重后的合法 Train 参数抽 3 个不同起点，抽取概率与目标误差无关。
3. **NN_GNN** 取 NN 排名前三的不同设计。40 个目标的 Top-3 已独立重算并逐一核对。

两种优化方法对每个起点分别执行 200 次 Adam 更新，学习率 0.01。用 torch.vmap 并行计算同一目标的三个独立起点，对每个起点保留第 0–200 步中损失最小的连续解，量化后重跑 Forward GNN，按最小量化损失选主候选，平局按起点顺序。没有按后续电路结果回选。NN_GNN 的第一、二、三起点分别胜出 20、11、9 次。

200 点来自正式 1,201 点轴的已保存索引，10–40 GHz 有 20 个点，原生轴该区间有 121 个点。反标准化使用双精度 Tensor 逐列乘 scale 再加 mean。定义

$$
L=0.5\,\mathrm{MSE}_{200}+0.5\,\mathrm{MSE}_{10\text{–}40\,\mathrm{GHz}},\qquad E_w=\sqrt{L}.
$$

L 的单位为 dB²，表中加权误差 $E_w$ 的单位为 dB。每个目标等权取中位数。核心频段在对数轴上占点数约十分之一，单独加权使它在搜索中有足够影响。损失只用幅度。NN 检索使用相同目标函数和真实训练曲线，GNN 列统一比较候选的模型预测。

每个起点使用 design.json 中对应 Stage、采样组的 SI 配置，结合该组 OP Pass Train 各维实测范围。无组覆盖值时采用设计默认界。宽度与长度为线性坐标，电阻、电容、电感及偏置为对数坐标。以组内有效上下界映射到 [0,1]，逐维限制在初始坐标 ±0.12，冻结零跨度维。此半径允许局部修正，同时避免跨专项组拼接参数域。W 和 Ws 按 10 nm、L 和 Ls 按 1 nm 取最近可行格点，连续量沿用 4C 的 15 位有效数字规范。NN 原样保留数据库 SI 值。器件 nr=8、multi=1。

依据正式 graph.json 的连接和符号模板重建 flat_edge_attrs，独立变量按 design.json.order 排列。regenerate_edge_features 调用 resolve_edge_features，各共享符号指向同一变量。逐槽检查了差分 MOS、两侧负载与偏置、IND 两只电感、RC 串联 RLF/CLF、Path 主辅 MOS 及 I14。模型结构、EdgeEncoder 和消息传递均按原工程执行。

## 3. 工程验收

每种拓扑选一个独立于 40 个目标的 Validation 图复现历史预测，再用三个 global_lhs 训练起点试跑 12 步。取内部坐标中梯度绝对值最大的分量，以 ±0.0002 中心差分检查。各起点的试跑量化损失均下降。

| 拓扑 | 最大复现偏差 dB | 代表变量 | 自动梯度 | 中心差分 | 相对差 |
|---|---:|---|---:|---:|---:|
| SD-CTLE | 5.88e−6 | ibias_a | −78.909 | −79.729 | 1.039% |
| CTLE-IND | 6.47e−6 | rl_ohm | 137.675 | 137.683 | 0.0057% |
| CTLE-RC | 6.14e−6 | rs_ohm | 171.960 | 171.950 | 0.0055% |
| CTLE-Path | 6.46e−6 | ibias_a | 284.979 | 284.995 | 0.0054% |

四个探针的 Tensor 逆变换与原 Evaluation 的 sklearn 结果最大差均为 0。参数扰动会改变输出。正式运行前后逐 Tensor 核对全部 state_dict，含 BatchNorm 统计量，完全一致。全部 48,240 条轨迹记录的损失、梯度、坐标均有限且满足约束。每个起点有初值及 200 次更新后的记录。记录见 [梯度验收](../../results/inverse/STEP4A/run_20261219T145748Z/gradient_checks.json) 和 [优化轨迹](../../results/inverse/STEP4A/run_20261219T145748Z/optimization_history.csv)。

Path 的 ibiass_a 在全部正式轨迹中梯度为零。I14 的 dc 槽对该独立变量的导数为 1。额外取 32 组训练参数，将辅路偏置分别设为训练最小和最大值，边编码最大变化约 9.92e−5，最终预测最大变化仅 1.40e−5 dB。可微映射已接通，已训练模型在这些点对该变量极不敏感。实际电路灵敏度仍需物理证据。

## 4. Windows 结果

### 4.1 同一 GNN 对最终参数的预测

| 方法 | 入选起点初始加权误差 | 量化后加权误差 | 全带 RMSE | 核心 RMSE | 加权误差 P95 | 优化秒数合计 |
|---|---:|---:|---:|---:|---:|---:|
| NN | 0.4084 | 0.4084 | 0.4283 | 0.3533 | 1.6430 | 0 |
| Random_GNN | 3.7718 | 1.4085 | 1.7389 | 0.9057 | 5.2211 | 84.47 |
| NN_GNN | 0.3966 | 0.1255 | 0.1540 | 0.0942 | 0.4926 | 87.93 |

计时包括每个目标三个起点的共同优化、轨迹收集和最终量化预测。两组共约 172.39 秒。40 次共享起点检索准备合计 0.318 秒，含排序、去重起点提取与随机抽取。NN 和 NN_GNN 复用这一次查询。

| 全带和核心预测同时达标 | ≤0.25 dB | ≤0.5 dB | ≤1 dB | ≤2 dB |
|---|---:|---:|---:|---:|
| NN | 3/40 | 22/40 | 33/40 | 38/40 |
| Random_GNN | 1/40 | 5/40 | 10/40 | 24/40 |
| NN_GNN | 36/40 | 37/40 | 38/40 | 39/40 |

两个优化方法各 120/120 个起点在量化后均改善了自身初始预测。随机初始化的下降幅度大，但最终误差仍常偏高。按同一目标三个起点的最大与最小最终加权误差之差衡量稳定性，随机组中位数为 3.720 dB，最近邻组为 0.093 dB。随机组 29/40、最近邻组 3/40 个主候选在最后 20 步内没有刷新最优值。其余候选用尽预算时仍在近期取得改进。该标记描述轨迹，不能证明达到局部最优。

![同目标加权预测误差的配对比较](paired_predictions.png)

每个点代表同一目标，虚线表示相等，线下为 NN_GNN 更优。左图唯一例外为 ARC_4B_001911，随机组领先约 0.041 dB。右图 40/40 个预测均改善。NN 的历史仿真与模型预测本身存在差异，200 点全带代理 RMSE 中位数为 0.205 dB，超过 NN_GNN 预测匹配 RMSE 中位数 0.154 dB，因此真实配对结果尤其重要。

### 4.2 拓扑差异和 Path 异常

| 拓扑 | 随机加权误差 | NN_GNN 加权误差 | NN_GNN 全带 | NN_GNN 核心 | NN_GNN 双 1 dB | NN_GNN 触边 |
|---|---:|---:|---:|---:|---:|---:|
| SD-CTLE | 1.236 | 0.087 | 0.101 | 0.070 | 10/10 | 2/10 |
| CTLE-IND | 1.409 | 0.171 | 0.197 | 0.114 | 10/10 | 8/10 |
| CTLE-RC | 1.668 | 0.113 | 0.123 | 0.091 | 10/10 | 9/10 |
| CTLE-Path | 1.732 | 0.170 | 0.200 | 0.131 | 8/10 | 8/10 |

SD 的典型预测误差最低，RC 次之。IND 和 Path 的加权中位数接近，但 Path 尾部更大。核心、普通、困难组 NN_GNN 的加权误差中位数分别为 0.121、0.125、0.168 dB。每拓扑只有 10 个目标，排序受选样影响。

![Path 两条困难目标的原始曲线与量化预测](path_difficult.png)

阴影为核心频段。MP_4A_000767 和 PATH_4C_D_001218 的历史模型低频误差分别为 10.16 和 8.51 dB。经 NN_GNN 优化后，新候选相对目标的低频预测 RMSE 仍为 3.71 和 1.39 dB，全带为 3.07 和 1.64 dB，核心为 1.38 和 0.69 dB。前者两项超限，后者仅全带超限。历史低频误差、预测曲线的局部起伏及辅路偏置低灵敏度都值得复核。当前实验无法把误差唯一归因于代理失真、参数域限制或局部最优。

### 4.3 量化、参数支持和外推

- 全部 120 个候选通过局部边界、步长和网表参数核对。80 个优化候选均改变了参数，与同拓扑所有 Train 设计按逐维相对容差 1e−12 比对均为新组合。两条 NN 映射 S4A_005 和 S4A_017 都取自 SD_4C_D_003532。保留 120 个验证槽位，对应 119 个不同的完整参数组合。
- 量化前后预测曲线 RMSE 中位数，随机组为 0.0068 dB，最近邻组为 0.0048 dB，最大分别为 0.0499 和 0.0193 dB。量化使 40 个随机主候选及 39 个最近邻主候选的损失略升，最近邻组加权误差增量中位数为 0.00023 dB。
- 用 design.json 默认上下界定义统一线性或对数度量，按各维归一化差值的均方根找最近的同拓扑 OP Pass Train 参数。该度量用于比较距离，搜索边界另按原采样组约束。随机组与最近邻组最近距离中位数为 0.0832 和 0.0647，最大 0.1083 和 0.0954。两组分别有 40 和 27 个候选至少一维落在局部有效边界，包含组内训练极值。满足这些约束表明有采样配置和局部训练支持，电路工作状态及可靠性仍需另行判断。
- 排除本次 40 个目标后，按保存的 Validation 预测和真实幅频对其他 OP Pass 样本复核。表中的近、远组分别为各拓扑距离最低、最高四分位。误差为该组样本全带代理 RMSE 中位数。[分位统计](validation_distance.csv)

| 拓扑 | 样本 | 距离与代理误差 Spearman ρ | 近组 dB | 远组 dB |
|---|---:|---:|---:|---:|
| SD-CTLE | 720 | 0.491 | 0.128 | 0.200 |
| CTLE-IND | 658 | 0.345 | 0.171 | 0.235 |
| CTLE-RC | 691 | 0.064 | 0.224 | 0.241 |
| CTLE-Path | 741 | 0.135 | 0.559 | 0.699 |

SD 和 IND 的距离与误差呈较明显的正相关。RC 和 Path 较弱，单靠距离难以预警。上述关联来自已有 Validation。新候选的代理误差必须等待 Spectre。若出现较多预测改善而物理恶化的配对，应优先评估 Path 低频、辅路偏置灵敏度和候选附近的模型误差，再决定 GNN 改进方向。

## 5. Linux 验证操作

[linux_step4a.zip](../../results/inverse/STEP4A/run_20261219T145748Z/linux_step4a.zip) 可在已配置 Cadence、Python 3.6+ 和 NumPy 的 CentOS 机器上独立解压。包内含原脚本依赖、只读 Stage 4B 参考网表及映射、CSV 表头和固定参数。运行时读取原配置指定的本机 PDK，并校验模型 include 哈希。解压到独立目录，包内 Stage 4B 的 data 文件只有列名。

```bash
unzip linux_step4a.zip
cd step4a_run_20261219T145748Z/Inverse-main
```

四个终端均以该 Inverse-main 目录为工作目录，分别执行一条命令。也可在已同步新脚本和 step4a_inputs 的现有 Inverse-main 根目录直接运行。

```bash
bash script/run_sd_ctle_inverse_step4a.sh
bash script/run_ctle_ind_inverse_step4a.sh
bash script/run_ctle_rc_inverse_step4a.sh
bash script/run_ctle_path_inverse_step4a.sh
```

每条命令追加 `--offline` 可仅核对输入和网表。正式命令沿用 CTLE_PYTHON 环境变量，向 Cadence 子进程恢复 LD_LIBRARY_PATH 和 LD_PRELOAD。复用 Stage 4C adapter 及 Stage 4B render、simulate、collect、Numeric OP 和 response_metrics。运行时从各拓扑正式 OCN 原样取出 ctleExtract 等过程，生成固定目录的提取调用。温度 27 °C、TT、供电 0.9 V、共模 0.5 V、每端负载 40 fF、输入相位 0°/180°。保留 (out_p−out_n)/(in_p−in_n) 和原始 Path 极性。AC 扫描为 100 kHz–100 GHz，每十倍频 200 点，共 1,201 点。

每个拓扑持有独立文件锁，重复执行同一命令可恢复。程序优先复用已完成的 execution、提取标记和逐样本记录。技术失败只追加一次同参数重试，OP Fail 保留。OCEAN 退出、文件哈希核验和原子发布完成后才清理无异常成功候选的 PSF。失败及诊断文件保留。四拓扑各 30 个固定槽位，重试次数计入实际启动次数。

输出根目录为 `Inverse-main/dataset/setup/inverse/step4a/run_20261219T145748Z/<拓扑>/`。每拓扑带 summary.json 及 data/ 下的 frequency.npy、ac_response.npz、parameters.csv、circuit_op.csv、mos_op.csv、validation.csv、response_metrics.csv、sampling_manifest.csv、summary.json。sampling_manifest 覆盖所有候选及失败原因，其余响应及 OP 表按技术成功的候选 UID 对齐。

Windows 已从独立解压目录验证 Python 3.6 语法、四个 bash 入口、全部 120 个网表、端口与器件共享、网格及 OCN 调用结构。40 条 NN 历史仿真的增益、Peaking 和峰频已通过原电路指标函数复算。当前环境没有可用的 Linux Cadence 会话，实际 PDK 加载、OCEAN 执行、技术成功率和新候选 OP 均待验证。

## 6. 回传与物理评价

将 Linux 的 `run_20261219T145748Z` 整个目录复制到 Windows 的 `Inverse-main/dataset/setup/inverse/step4a/`，保留四个拓扑子目录。从仓库根目录进入 demo，仅执行分析入口。

```powershell
Set-Location demo
& .venv/Scripts/python.exe -B -m inverse.evaluation
```

也可以通过 `--spectre` 指定包含该 Run ID 目录的其他父目录。[分析入口](../../inverse/evaluation.py) 先校验 manifest、候选 UID、SI 参数、频率轴及结果文件哈希。当前 [状态文件](run_20261219T145748Z/status.json) 显示四拓扑均待仿真。[逐候选对照表](run_20261219T145748Z/candidate_comparison.csv) 已含模型预测、NN 历史误差、与训练集比对及参数变化。后处理可重复执行。

- pred200 为预测对目标，true200 为 Spectre 对目标，surrogate200 为 Spectre 对预测。true1201 为原始网格上的真实匹配误差。每项计算全带、核心、低频与加权值。按原 Evaluation 的离散峰值和对数频率插值，另报低频、峰值和 10/25/40/50 GHz 增益绝对误差、Peaking、峰频和峰后 3 dB 交点误差。缺失交点只计入可用性。
- 方法汇总 method_statistics.csv 统计每种方法及拓扑的误差、功耗、实际启动次数、技术成功率、OP 比例和优化用时。研究成功要求技术成功、Numeric OP Pass、1,201 点全带和其中 10–40 GHz 的 RMSE 都不超过 1 dB。0.25、0.5、1、2 dB 各档分母均含技术失败，属于本次研究阈值。
- nn_gnn_vs_nn.csv 和 paired_statistics.json 以目标 UID 对齐方法 3 与方法 1。差值为优化减查询，负值表示改善。按原生轴全带、核心和加权误差分别给出改善、恶化、相同及不可比数，记录 OP 增失。预测改善但实际恶化以 200 点预测加权误差及 1,201 点真实加权误差判断，分别报告占可比配对和占预测改善配对的比例。若预测收益未转化为真实改善，应判定代理模型逆向有效性不足。

## 7. 文件与复现

- [实验配置](../../configs/inverse_step4a.yaml)、[输入与签名](../../inverse/inputs.py)、[优化器及梯度验收](../../inverse/optimizer.py)、[主入口](../../inverse/step4a.py)、[Linux 驱动](../../../Inverse-main/script/inverse_step4a.py)。
- [全部起点](../../results/inverse/STEP4A/run_20261219T145748Z/all_starts.csv)、[候选参数](../../results/inverse/STEP4A/run_20261219T145748Z/candidate_parameters.csv)、[候选误差](../../results/inverse/STEP4A/run_20261219T145748Z/candidate_results.csv)、[预测曲线](../../results/inverse/STEP4A/run_20261219T145748Z/predictions.npz)、[训练库复数响应](../../results/inverse/STEP4A/run_20261219T145748Z/nn_responses.npz)。
- [冻结 manifest](../../results/inverse/STEP4A/run_20261219T145748Z/spectre_candidate_manifest.json) 的 SHA-256 为 `6b8930ca357a916688b97f323d63cd2453bb44a5ce494ba6ee609b71de5be37e`。预测曲线通过 prediction_row 和 candidate_uid 双重定位。候选表 init_true_* 表示该起点的训练库真实匹配，loss_db2、full_rmse_db、core_rmse_db 表示选择后的模型结果。轨迹中的 z 和 grad 列按拓扑独立变量填写。
- 如需独立复现，在 demo 下执行 `& .venv/Scripts/python.exe -B -m inverse.step4a` 创建新 Run ID。使用 `& .venv/Scripts/python.exe -B -m inverse.export results/inverse/STEP4A/<新RunID>` 打包该次 Linux 输入。分析新运行时为 evaluation 增加 `--run results/inverse/STEP4A/<新RunID>`。固定 seed 控制抽样与起点，CUDA 浮点归约仍可能造成末位变化。本次物理验证以已冻结的 manifest 为准。

