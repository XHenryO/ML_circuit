# Step 2.5 独立验收报告

2026-12-15 · Windows CPU · 数据 ctle-2.5.1 · 仅 Stage 4A+B

## A　结论与证据边界

**整体 PASS_WITH_WARNINGS，分类数据及接口 PASS，前向图数据及接口 PASS_WITH_WARNINGS。** 可启动 Step 3A 与 Step 3B 的 200 点幅度基线。若 Step 3B 的交付目标是逐点重建原始全轴，当前正式包只覆盖 200/1,201 个频点，必须另建 GNN 配置与产物。无须重整仿真数据或补交四张网表。没有发现 P0、P1。正式训练、模型精度、工艺可靠性及逆向收敛均未验证。

| 证据层次 | 内容 |
|---|---|
| 前一会话声明 | README.md、reports/falcon_adaptation.md、missing_inputs.md、dataset_preparation_report.md、dataset_preparation_summary.json 声称全量整合、划分、两套训练输入、真实映射、前向及共享梯度已具备。tests/validate.py 与 tests/rebuild.py 仅作线索 |
| 本轮静态 | 先读 falcon_code 的脚本、Dataset、模型、Loss、模板、训练与逆向，再读 demo。源码及改动见 [函数级对照](falcon_compatibility.md) |
| 本轮数值 | audit/audit_step25.py:40–185 自行发现文件、按 ID 联表、复算 H 幅相与 OP 标志、校验分层。186–248 另解析源网表，249 起独立重建标准化与图参数。未调用 demo 的数据整合或自验函数来生成期望值 |
| 本轮运行 | 实际加载 PT、PKL、PyG，单向及反向传播、八种配置、隔离重建、负例测试、500 组端口复算。见下文运行记录 |
| 外部阻塞 | 剩余 19,500 组未找到四端口原波形，无法从电压层再独立推导 H。整合验收以正式 H 为参照，全部覆盖 |
| 尚未验证 | Linux、GPU、新阶段真实 4C、完整 20,000 行非默认配置、端到端训练和逆向优化。未运行 Spectre |

### 审查环境与保护

工作目录 `D:\git_ML_circuit`。实际引用根下 falcon_code、Inverse-main、demo。HEAD `d00665cd1c11bc5df1fa93ac65c30b7cf061362e`。开始时 Inverse-main 存在已暂存文件、已修改 intro.pptx 和大量未跟踪内容，demo 整体未跟踪，故 HEAD 不能单独代表交付版本。未发现适用 AGENTS.md。Windows 10.0.19045，系统 Python 和 demo/.venv 均 3.13.13，后者允许系统包，conda 命令不可用。实测环境 torch 2.11.0、torch-geometric 2.8.1、NumPy 2.4.6、pandas 2.3.3、scikit-learn 1.10.0、NetworkX 3.6.1、PyYAML 6.0.3、joblib 1.6.0。未安装依赖。

[开始](before.json) 和 [结束](after.json) 保存完整 Git 短状态、解释器、包版本及源文件 SHA-256。排除 .venv、两个新增目录和 Office 锁文件（首次读取锁文件被拒，排除后重新建基线）。三个范围共 120,596 文件、14,012,155,989 字节，文件集合、长度、哈希、Git 状态和 HEAD 全相同。使用 -B 禁止生成字节码。所有重建都指向 audit 内本轮新建的临时目录，脚本只清理自建临时副本。

## B　原始数据整合

来源为 Inverse-main/dataset/setup/stage4/<拓扑>/stage4a 与 stage4b。只选择正式目录。SD 的 4A 取 _checkpoints/batch_001、batch_002 下 data，其余七块各取一份 data。共 9 个 NPZ，4A 每拓扑 2 批、4B 每拓扑 8 批，每批 500。4 个 test 文件及历史阶段均未纳入。源 NPZ 仅含 sample_ids、H_real、H_imag，频轴另存 frequency.npy。由原始路径、阶段、拓扑和 sample_id 构造 UID，按 NPZ 行联 parameters、validation、sampling_manifest、response_metrics、circuit_op 和 MOS 复合键，逐一比到整合表、sample_index、splits 与 PT。诊断路径 diagnostics_path 为有意省略项。所有正式 UID 唯一，未发现遗漏、重复或错位。

| ID / 拓扑 | 4A / 4B | 独立参 | OP 通过 A / B | 合计通过 | MOS 行 | 未交越 −3 dB | 节点 / 边 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 SD-CTLE | 1000 / 4000 | 6 | 772 / 3032 | 3804 | 10000 | 340 | 8 / 17 |
| 1 CTLE-IND | 1000 / 4000 | 7 | 682 / 2711 | 3393 | 10000 | 157 | 10 / 19 |
| 2 CTLE-RC | 1000 / 4000 | 8 | 735 / 2924 | 3659 | 10000 | 218 | 9 / 19 |
| 3 CTLE-Path | 1000 / 4000 | 11 | 775 / 3082 | 3857 | 20000 | 942 | 11 / 27 |

按 parameter_valid、dc_success、op_data_pass、饱和、电压、偏置、节点、对称、功耗、体结十项均通过，运行完成，无 MODEL_RANGE，region 为 pass 或 unknown 重算，和原 validation、manifest、目标索引一致。共 14,713 通过，5,287 未通过仍保留。此处复算的是判定组合，未重做每项器件物理阈值的签核。50,000 行 MOS 与电路 OP 原字段按字符串比对，电流及供电功耗吻合。region 未决、Path 第二辅助源电流为空、1,657 个峰后 −3 dB 未交越按原状态保留。冗余 power_w 与 p_vdd_w 有小于 1e−16 W 的解析差异，原始 OP 表未损失。

### 全量误差

[分源统计](data_integrity.csv) 的行顺序对应 [原始块和批次](raw_validation.json) 中各拓扑的源顺序。九条独立频轴逐点一致，100 kHz–100 GHz、200 点/十倍频、1,201 点，理论对数轴 rtol 1e−8。两侧参数直接读字符串再转 float64，H 要求逐值相等。幅相用 complex abs、angle 独立计算，绝对容差 1e−12 dB 或度。exact 按整条记录所有点精确相等计。相对误差分母为非零参考值绝对值，近零 dB 以绝对误差判定。

| 字段 | 记录 / 数值 | 精确记录 | 最大绝对 | MAE | RMSE | 最大相对 | 超差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 频轴 | 9 / 10,809 | 9 | 0 | 0 | 0 | 0 | 0 |
| 设计变量 | 20,000 / 160,000 | 20,000 | 0 | 0 | 0 | 0 | 0 |
| H_real | 20,000 / 24,020,000 | 20,000 | 0 | 0 | 0 | 0 | 0 |
| H_imag | 20,000 / 24,020,000 | 20,000 | 0 | 0 | 0 | 0 | 0 |
| 幅度 dB | 20,000 / 24,020,000 | 0 | 1.4211e−14 | 5.5998e−16 | 1.0797e−15 | 1.1531e−8 | 0 |
| 原始相位 ° | 20,000 / 24,020,000 | 20,000 | 0 | 0 | 0 | 0 | 0 |
| 相位模 360° | 20,000 / 24,020,000 | 20,000 | 0 | 0 | 0 | 0 | 0 |

幅度逐行至少有一个末位差，来源于复模与 hypot 的浮点路径。没有异常 UID 或非有限响应。CTLE-IND 4A 在 Step 1 原有整块 1,000 行 FAIL，demo 保留 step1_quality，统一另标 PASS_WITH_WARNINGS。独立全量峰值核对只有 IND_4A_000513 的原 100,000 Hz 与当前网格 argmax 110,917.4815262401 Hz 不同，差 2.665e−15 dB，近并列。原峰频未覆盖，模型不以该字段为输入。今后若新增历史失败原因，prepare_dataset.py:153–166 的统一赋值不能代替重新核因。

SD、IND、RC、Path 的 100 kHz 主值相位中位数分别约 −179.994°、179.999°、−179.996°、0.068°。Path 的 M2 接 Vout−，其余接 Vout+，极性未被修正。Raw 消融可能利用绝对极性，建议配套 relative 和纯幅度对照，不能将相对相位标作原值。

Inverse-main/script 下 sd_ctle_five.py:386–410、ctle_ind_stage4b.py:356–380、ctle_rc_stage4b.py:592–616、ctle_multi_path_lhs.py:531–555 均为差分输出除以差分输入。额外对 SD_4A_000501 至 001000 的 _work_tmp/input.scs、parameters.json、ac.tsv 复查。600,500 个端口复算频点 H 最大误差 0，实际端口频轴最大相对差 8.283e−14 以内。见 [补充验证](crosscheck.json)。

## C　FALCON 继承程度

详见 [源码与调用链](falcon_compatibility.md)。原版先构图，再依赖图划分，两个 save 各自拟合。demo 先整合与划分，按模型选择频点和训练行拟合，GNN 写入时才构图。两个模型和 graph_convertor 整文件完全相同，EdgeEncoder 类 AST 一致，输入量纲补充了 MOS l 和 nf。拆分高维频响、保留真零、显式 UID 和拆开按模型构建均合理。数据读取与划分有实质重写，但无明显多余的模型重写。正式训练与逆向入口仍需后续接入。

## D　划分和 Scaler

data_splits.npz 含 train/val/test 三个一维 int64 全局行数组、int64 标量 seed=42 和 U64 标量 manifest_sha。每拓扑各 4,000/500/500。合计 16,000/2,000/2,000。合并排序精确等于 0…19,999，每一组 position 均匹配。4A 三组为 3,200/400/400，4B 为 12,800/1,600/1,600。OP 通过 11,768/1,473/1,472，比例接近。按拓扑、阶段、采样组和 OP 的 87 个非空层见 [明细](split_validation.csv)。同拓扑 float64 和降为 float32 的参数均无重复，独立重建的标准化向量也逐行唯一，未将响应相似当成泄漏。两模型通过 UID 和相同顺序验证。已有 Step 2 联合分析与采样决策使用这些数据，test 只能称 Development Test。

[400 个 Scaler 核对结果](scaler_validation.csv) 显示每模型 200 个单列 StandardScaler，各 n_samples_seen_=16,000，n_features_in_=1，开启均值和标准差。用源 H 重建训练矩阵，按列计算总体方差。两模型 mean_/var_/scale_ 最大误差依次为 3.553e−15、1.4211e−14、8.882e−16。改用全体行的均值最大偏差 0.00862742，排除全量拟合。最小 scale 3.1944，无常数列。训练矩阵恰好无精确零，另测含零列、常数列和相对相位首列，未跳零。两模型 400 万个标准化值各自转 float32 后零差异，相对 float64 最大 2.378e−7，逆变换最大 1.598e−6 dB。

用前 100 个训练索引另拟合，均值通过独立检查。现有 build 固定使用完整 train。学习曲线要先选训练子集，在原特征上重拟合并变换相同验证、测试行，记录子集 UID，不能直接截取正式标准化 PT 作为小样本实验。

## E　MLP 与输入模式

只反序列化项目本地可信文件。torch.load(..., map_location="cpu", weights_only=True) 读取 performance_class_data.pt，joblib.load 读取两个 PKL。每组 list[(float32[200], Python int)]，无内嵌 UID。索引关系由 split position → 全局行 → UID 还原，逐项匹配唯一的特征向量及标签。每类 5,000，PyG Loader 产生 long[256]。原版模型 200→256→256→256→256→4，logits 直接交叉熵。三组各一个批次，输出 [256,4]，Loss 依次 1.393519、1.391120、1.386779。训练批执行一次 backward，全部权重梯度有限。未做优化器更新。见 [MLP 结果](mlp_validation.json)。

两模型默认覆盖全频带，索引 round(1200×i/199)，严格递增、无重复。另用 80 条真实样本，在独立临时目录逐项调用特征接口、两个 writer、回读和前向。以弧度沿频率展开后转度作为独立基准，核对幅度在前相位在后，最大绝对差 1.137e−13 以内。demo 在完整轴按 360° 展开后选点，relative 再减每行 100 kHz 相位，局部频带亦同，额外加 127° 后结果不变。见 [模式记录](mode_tests.json)。

| 模式 | 点数 | 实际维度 | 覆盖 |
|---|---:|---:|---|
| magnitude | 200 | 200 | 两模型，另有正式全量 |
| raw / relative | 各 200 | 各 400 | 两模型 |
| magnitude | 1201 | 1201 | 两模型 |
| 10–40 GHz magnitude / relative | 各 121 | 121 / 242 | 两模型，网格实际止于 39.810717 GHz |
| unwrapped | 400 | 800 | 两模型 |
| complex，实部在前虚部在后 | 1201 | 2402 | GNN |

## F　GNN 数据和训练接口

四套源网表从 4A/4B template.scs 与 topology.json、config.json 交叉核对，另解析器件名、端点、属性、源电压与相位，逐个匹配生成的 netlist、graph.json、两份模板与 PT。62 个真实实例，网络为节点，器件为边，MOS 源体短接，仅保留 DG/DS/GS 三边，平行支路保留。无伪图。两份 PT 为自定义 Dataset，使用 weights_only=False，依赖 demo 模块名，不能加载不可信 pickle，避免让同名 falcon_code 模块抢先导入。

[实际 PyG 结果](gnn_validation.json) 覆盖 train/val/test 所有 20,000 条。外部 indices 为全局行，包装层按本地位置索引，按拓扑 local_row 查参数。逐样本验证 sample_id 即 UID、global_row、拓扑、类别、OP、ac_valid、x=[N,1]、edge_index=[2,E]、每条边的类型与参数、x_params、param_names、y_performance、y_normalized、performance_mask 和测试 flat_edge_attrs。边端点均在节点映射中，浮点值有限。目标和 mask 单图 [1,200]，mask 全 1，未用 OP 过滤。

原始 y_performance 逐值等于已验收幅度转 float32。与独立复模相比最大绝对误差 1.906e−6 dB 以内。仅 SD_4B_002250 的原轴索引 1043 处在近零值舍入分界，两种算法转 float32 相差 7.1054e−15 dB，即相邻表示值。已单列记录。最初审查脚本对两条浮点路径要求逐位相同而触发断言，随后分别检查已验收值的精确转换和独立计算的浮点误差，两项均通过。未改业务代码。

每个 split 做四个同拓扑双图批和一个四拓扑混合批。混合后 38 节点、82 边、x_params 一维 32 个标量，batch 归属、边索引偏移及属性次序均正确。模型消费每边参数，逆向时应逐图使用参数名。目标和 mask 直接为 [4,200]，无须再按一维 reshape。混合批 masked MSE 分别 0.419129、0.517373、0.682450。训练批 backward 有效梯度有限，原版未使用的 8 个张量见 A03。另一真实 16 图批原版与 demo Loss 均为 0.891845，单独测试真零目标且预测为 1 时原版返回 0，demo 正确返回 1。训练须使用 demo 损失。

## G　独立参数和逆向基础

设计字段按源 parameters.csv 列顺序。共同六项 W、L、RL、Rs、CS、ibias。IND 末尾加 IND，RC 加 RLF、CLF。Path 在 W、L 后插入 Ws、Ls，结尾加 Rmul、Cmul、ibiass。通过每阶段 topology.json 和 sampling_plan.json 逐组核查实际取值与网格。边界是采样定义。

- W 与 Ws 为单指宽度 0.30–2.70 µm，步长 10 nm，L 与 Ls 为 30–216 nm，步长 1 nm。wr/lr 对应实际字段。nr=8、multi=1，未将 W 乘 8 后再次送入模型。依据为源网表和生成脚本 sd_ctle_five.py:200、ctle_ind_stage4b.py:246、ctle_rc_stage4b.py:361、ctle_multi_path_lhs.py:327。PDK 内部有效宽度未独立签核。
- RL 在 IND 为 75–600 Ω，其余 100–600 Ω。Rs 在 SD、RC 为 50–2000 Ω，其余 50–1000 Ω。CS 在 SD、RC 为 10–600 fF，其余 10–300 fF。ibias 0.1–1.5 mA。IND 0.2–3.6 nH。RC 的 RLF 250–1000 Ω、CLF 10–80 fF。Path 的 Rmul 3–7 kΩ、Cmul 300–900 fF、ibiass 30–100 µA。存储采用 SI，按组覆盖范围另验。
- W/L 共享给 M2/M3，RL1/2、I8/9 各共用一个变量，L0/L1 共用 IND。RC 支路经 net5。Path 的 M6/M7 共享 Ws/Ls，Rmul1/2 共享 Rmul，Cmul 跨 net6/net7，I14 单辅助源。Vdd 0.9 V、Vin 0.5 V、交流每侧 0.5 V、0/180°，每侧 CL 40 fF。以正式运行配置为准，模板头部 ADE 默认量不能直接当正式值。
- 四个真实测试图重建边。求边参数总和对设计变量的导数，逐项等于源实例展开后的出现次数，例如主对 W 为 6。经模型求导的非零分量分别 6/6、7/7、8/8、11/11。证明可微链路存在。尚不能据此宣称有合格预训练模型、可制造解或逆向精度。

## H　路径、重复执行和扩展

审查脚本均从自身位置确定根目录。下列命令在仓库根运行，最终退出码均为 0。初次读 Step 1 表时审查脚本未过滤其中 4,704 条历史行，已修正为只比较 4A+B。修正仅在 audit 内。前后指纹脚本以独占写入保护快照，已有同名快照时不覆盖，常规复核直接运行中间四条。

```powershell
demo\.venv\Scripts\python.exe -B -X utf8 demo/audit/snapshot.py before
demo\.venv\Scripts\python.exe -B -X utf8 demo/audit/replay.py
demo\.venv\Scripts\python.exe -B -X utf8 demo/audit/audit_step25.py
demo\.venv\Scripts\python.exe -B -X utf8 demo/audit/modes.py
demo\.venv\Scripts\python.exe -B -X utf8 demo/audit/crosscheck.py
demo\.venv\Scripts\python.exe -B -X utf8 demo/audit/snapshot.py after
```

[重建命令、工作目录、耗时与输出](runtime_tests.json) 记录从仓库根与 demo 各调用一次 prepare_dataset，第二次识别完全相同。再在 audit 独立临时工作目录使用只含 demo 代码、配置和新数据的 portable 副本执行 all，单独重跑 splits、mlp、gnn。原始文件及 manifest、NPZ 划分、CSV、两套张量和统计量一致，无重复追加。修改点数触发读取及重建拒绝，另以损坏的临时 PKL 验证两包均报 bundle mismatch。没有对正式路径调用写入入口。

demo 路径默认锚定脚本位置，显式相对目录相对启动目录。所查代码、配置、表格、PT pickle 元数据、NPZ ID 和 PKL 未发现本机路径依赖。日常加载不需原始两目录。重整需要 Inverse-main 包括历史分析索引，源码对照需要 falcon_code。迁移需重建 Python 环境并保证 Git LFS 文件已落地，未实测 Linux。相同签名允许重建同名模型，--replace 可授权更换配置，文件逐个替换，非整包原子事务。正式实验优先另建版本目录。

prepare_dataset.py:38–50、269–271、323–330 支持 include_4c，预期 A/B/C 固定为 1000/4000/5000 每类，无全局 20,000 固定切片。要求元数据与模板一致、4C 有汇总或 checkpoint，UID 包含阶段和相对路径。preprocess.py:48–86 的 reserve_4c 将整阶段排除并拒绝跨池重复。保持当前源排序和种子时，预留分支应保持旧 UID 成员，global_row 会因拓扑块扩张移动，未见显式冻结旧测试 UID 的断言。若混入 4C，随机数消耗改变可能重分旧样本。建议采样前冻结开发测试 UID、盲测名单和排除规则，新目录中按 UID 比较并重拟合训练 Scaler。不能仅凭 reserved 称其为独立测试。未生成任何 4C 样本。

## I　问题分级

P0、P1 均为 0。P2 共四项，见 [问题清单](issue_list.csv) 和 [后续修复提示](repair_prompt.md)。A01 辅助 CSV 未绑定加载，A02 缺代码版本联检，A03 继承未用线性层，A04 冗余功率列微小精度差。均不改变当前基线的训练输入。可选电压追溯资料与逆向约束见 [缺件边界](missing_inputs.md)。

## J　研究建议与放行

1. Step 3A 直接接入 load_bundle("mlp")、PyG DataLoader、MLPClassifier(meta["dimension"],256,4) 和交叉熵。正式训练入口、日志与按验证集选模留给下一阶段。保持当前数据，另做幅相消融。
2. Step 3B 的 200 点幅度基线可同步启动。用 demo 的两份模板、CircuitGNN、y_normalized 和 masked_mse_loss。评估按列逆变换并在物理单位下统计。去掉原版评估默认 heldout 分支。若要求全频点，在新实验根保留相同原始文件和划分，将 gnn.points 设为 1201，按目标选 magnitude 或 complex，单独生成 GNN 包及 Scaler，再做全量验收。无需重新仿真。
3. 不建议重写 demo 或改变网络主干。训练成功、代理误差达标后再做逆向。当前所有 Loss 值来自随机初始化，仅证明接口有效。

## 最终验收表

| 验收项目 | 状态 | 关键证据 | 后续影响 |
|---|---|---|---|
|原始数据整合|PASS_WITH_WARNINGS|9 块，20,000 行，保留 IND 历史告警|否|
|全量数据数值一致性|PASS|160,000 参数，24,020,000 复频点，无超差|否|
|参数与频响对应关系|PASS|原 ID、文件、行号到 UID 全对齐|否|
|FALCON 目录及数据结构|PASS_WITH_WARNINGS|单层拓扑和 NPZ，原始两级扫描器不能直读|否，使用 demo|
|FALCON 函数调用逻辑|PASS_WITH_WARNINGS|模型与图转换字节一致，前处理已重构，训练入口待接|否|
|数据划分|PASS|每类 4,000/500/500，种子 42 重放一致|否|
|数据泄漏检查|PASS|同拓扑精确参数及 float32 向量无重复，统计量只用训练行|否，test 仅开发用|
|MLP 输入特征|PASS|全量 200 点 dB 标准化后 float32 完全相等|否|
|MLP 标签|PASS|原拓扑逐项核对，整数 0–3，批次 long|否|
|MLP Scaler|PASS|200 个单列对象，各见 16,000 行|否|
|MLP DataLoader|PASS|三组各 256 条|否|
|MLP Forward 及 Loss|PASS|[256,4]，交叉熵有限，训练批梯度有限|否|
|GNN 真实网表|PASS|8 份阶段模板，4 组相同指纹，62 个实例|否|
|GNN 图结构|PASS|四图共 38 节点、82 边，独立实例端点及属性核对|否|
|GNN 器件参数映射|PASS|6/7/8/11 维，全部图逐边核对|否|
|GNN 数据预处理|PASS|全量 20,000 个 PyG 对象、全局与局部位置均正确|否，当前 200 点|
|GNN Scaler|PASS|独立 PKL 与包内统计均通过|否|
|GNN DataLoader|PASS|12 个单拓扑批及 3 个混合批检查偏移、特征和目标|否|
|GNN Forward 及 Loss|PASS_WITH_WARNINGS|混合 [4,200]，masked MSE 有限，原版 lin_msg 未参与|否|
|逆向优化参数映射|PASS_WITH_WARNINGS|四个测试样本 32 个分量均有非零模型梯度|映射不阻塞，闭环另需权重与约束|
|相对路径|PASS_WITH_WARNINGS|Windows 三个启动位置及独立副本通过|否，Linux 未测|
|可重复执行|PASS|两次整合、all 及分别重跑，语义一致|否|
|Stage 4C 扩展能力|NOT_VERIFIED|已有静态分支，阶段数量硬编码，尚无实数运行|不阻塞 4A+B|
|全量端口波形重算|BLOCKED|500 行可重算，另 19,500 行无本地四端口 TSV|不影响 NPZ 整合验收|
|完整 1,201 点正式 GNN 包|NOT_VERIFIED|正式包 200 点，80 条临时样本通过 1,201 点及 2,402 维测试|全点实验需另建包|
|正式训练及逆向闭环|NOT_VERIFIED|本轮无权重训练、优化或新仿真|不影响数据放行|

机器可读汇总见 [audit_summary.json](audit_summary.json)。
