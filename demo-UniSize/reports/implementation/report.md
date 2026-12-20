# Model B 工程验收记录

**PASS · 2026-12-19 · 具备启动正式训练的条件。** 证据来自 [最终统一验收目录](../../results/smoke_tests/acceptance/run_20261219T153627Z_30d09a00/)、[数据摘要](data_summary.json)、[模型和梯度](model_summary.json)、[运行与负例](validation_summary.json) 和 [临时权重索引](registry.json)。本结论限定于工程能力。没有进行正式回归训练、盲测或实际电路验证。

|项目|状态|证据|
|---|---|---|
|双版本输入、原 MLP、八套拓扑/版本参数统计|TESTED|两套正式开发数据全量比对|
|四模型 CPU/CUDA、双注意力模式、反向和 Adam 更新|TESTED|真实训练记录，默认模式固定批拟合，单 Token 前向|
|ABC 独立短训练、最佳模型、恢复、评价、推理、导出|TESTED|每拓扑 4 轮，已知与 K=1…4，临时模型隔离|
|历史训练入口|TESTED|历史 CTLE-IND 4 轮小训练|
|正式全量配置与结束后自动评价流程|IMPLEMENTED、STATIC_REVIEWED|训练和评价函数已通过小规模运行，正式 300 轮为 NOT_RUN|
|完整网表及 PDK 规则、Spectre、实际频响成功率、正式消融、独立盲测|NOT_RUN|不在本次工作范围|
|最终阻塞项|无 FAILED|原始范围误判已修复，详见下文|

## A–C · 基线阅读、目录和复用

核对了 demo/README、requirements、prepare_dataset、prepare_4abc、preprocess、validate_4abc，MLP/GNN 训练入口、models、train、data_modules、utils、evaluation 及 01 和 ABC 配置。结合 step3_configuration、step3_implementation_report、stage4abc_dataset_preparation、stage4abc_baseline_analysis、step3c_learning_curve_analysis 和 Inverse-main 的 stage4abc_joint_analysis 报告，区分了历史包、4C Development、新旧正式基线与学习曲线子实验。早期报告中的 NOT_RUN 只反映当时进展，本次 MLP 以正式存档和实际重算为准。

|原位置|本项目|处理|
|---|---|---|
|models/mlp_classifier.py、configs/dataset_4abc.lock.json|同路径|原样复制并保留字节|
|utils/data_utils.scale|utils/data_utils.py|仅提取逐列正反变换，输入禁止 fit|
|preprocess、train/inputs、train/abc_entry|preprocess.py、train/inputs.py|保留元数据 fingerprint、冻结签名、分列 Scaler 和 UID 校验。只读版本分支取代运行时替换全局签名|
|prepare_dataset.design、netlist2graph|data_modules/unisize_dataset.py|读取已发布的 order、SI、固定参数和 graph.json 共享绑定，不重建图|
|train/baseline、epochs|train/baseline、checkpoints、classifier、utils/io_tools|沿用运行命名、种子、来源、验证选模、原子保存、恢复及独立评价。改用 TensorDataset 和参数 MSE，避免图依赖|
|evaluation/metrics、abc_baseline_analysis、plots|evaluation/metrics、unisize_eval、plots|继承分组和完整响应窗口，重写回归指标与可视化|
|results、reports、configs|同名独立目录|MLP 只读加载。新增校验、训练、评价、推理 CLI，未复制分类训练或前向 GNN|

## D–F · 控制变量

MLP 文件两边 SHA-256 都为 `cb9be1e8ec8c8892393b26a9e9c751cc968d7b83dc825fd211e0c551f2d02290`。两份正式 best.pt 的摘要固定在 [releases.json](../../configs/releases.json)。加载前校验文件，加载后核对实验、模型结构、版本、特征、Scaler 统计、UID、samples、config、identity、summary 和 best_epoch。拒绝 curve，严格加载 state_dict。模型为 200 → 256 × 4 → 4，每层隐藏激活 ReLU、Dropout 0.2。验收通过独立 runpy 读取原定义，使用相同真实输入和权重并在 eval 下对比。已检查 requires_grad、训练前后权重及梯度。

|运行|最优轮|开发测试 n|Top-1 / 2 / 3|最大 logits 差|
|---|---:|---:|---|---:|
|MLP-01 · run_20261215T032552Z_9258b344|182|2000|80.10% / 95.45% / 100%|0|
|MLP-ABC-01 · run_20261219T043918Z_a7a52e65|184|3800|82.00% / 96.05% / 100%|0|

历史 ctle-2.5.1 的冻结 npz 签名为 `f1b39a16f07ff55f02c9db3244da25eb3e57f2f479f8c20e46d5a051669ed0df`。ABC 核对 [原锁](../../configs/dataset_4abc.lock.json) 三个签名以及版本。两版均核验 bundle、使用的原始表、NPZ、模板、图绑定、全局行、源行、拓扑行、UID、duplicate_group 和划分 position。历史 16000/2000/2000，ABC 30400/3800/3800，历史 UID 全部保持原归属。每个拓扑内分别为 4000/500/500 和 7600/950/950。200 点来自完整 1201 点的正式索引，无插值。全量 58000 条版本记录经各自输入 Scaler 变换后与原 MLP 包逐值相同，两版有重叠，不能相加当作独立样本量。

|标签与拓扑|历史 n / OP 通过|ABC n / OP 通过|输出变量按序|
|---|---:|---:|---|
|0 SD-CTLE|5000 / 3804|9500 / 7290|w_finger_m, l_m, rl_ohm, rs_ohm, cs_f, ibias_a|
|1 CTLE-IND|5000 / 3393|9500 / 6670|以上六项再接 ind_h|
|2 CTLE-RC|5000 / 3659|9500 / 7002|SD 六项再接 rlf_ohm, clf_f|
|3 CTLE-Path|5000 / 3857|9500 / 7515|w_finger_m, l_m, ws_finger_m, ls_m, rl_ohm, rs_ohm, cs_f, ibias_a, rmul_ohm, cmul_f, ibiass_a|

保留 ABC 的 9523 条 Numeric OP 未通过记录。每个拓扑的训练子集拟合独立 StandardScaler，float64 逆变换最大相对误差历史 1.75e-15、ABC 1.80e-15。训练观测范围、训练 UID 签名及单位见 data_summary。模型输入和训练标签为 float32。每个运行的 parameter_scaler.json 与训练统计及身份摘要匹配后用于 SI 恢复。

**范围核验修正。** 首次只按默认范围校验导致 CTLE-RC 失败。low_rlf 的 RLF 允许 125–250 Ω，high_clf 的 CLF 允许 80–120 fF。ABC 中分别 340、260 条超出默认范围。改为依据样本所属阶段与组的明确边界核验，未删行或改原值。预测时分开给出默认越界、单参数采样覆盖、联合采样框和量化。可选处理只应用默认范围和明确 step。不能把单个采样组或包络当作设计与工艺合法性保证。

## G–M · 网络与论文边界

依据本地 [UniSize-Net](../../../UniSize-net.pdf) 第 2.2 节、图 2、第 3.1 节、表 2、第 3.8–3.11 节、表 15。论文以 Gain、PM、UGBW、SR、Power 预测不同放大器参数。本项目使用 200 个标准化 Magnitude dB 和四类 CTLE 标签。每个拓扑独立初始化、训练、保存，分类器沿用 Model A。此为适配实现，未使用或声称复现作者源码。

|层级|操作|输出|
|---|---|---|
|输入|Linear(200,256) → ReLU|[B,256]|
|首块|FastKAN → ReLU → FastKAN → GN → Dropout → MHA → 加原输入 → ReLU|[B,256]|
|第 2–5 块|各自 Linear → ReLU → Linear → GN → Dropout → 加原输入 → ReLU|[B,256]|
|输出|Linear(256,N)，无裁剪和激活|[B,6/7/8/11]|

论文明确五块、隐藏宽 256、首块 FastKAN 和四头注意力、GN、Dropout 0.003（0.3%）、固定高斯带宽、Adam、batch 32、300 轮和 1e-4 至 1e-6 余弦退火。正文提 RMSE，表 2 写 Mean square error。按表选择标准化参数等权 MSE，RMSE 用于评价。没有复做论文消融。

工程补充如下。

- FastKAN 内部先对 RBF 路径 LayerNorm，以固定中心 c 和宽度 h 计算 exp(−(x−c)²/(2h²))。8 个中心均匀覆盖 [−2,2]，h=4/7，以 buffer 保存。256×8 展平后无偏置线性组合，Xavier uniform 初始化。再加输入的 SiLU → Linear 基础分支。其他 Linear 和 MHA 采用 PyTorch 默认初始化。块外 GN 使用 16 组，每组 16 通道，作用于 [B,256]。
- 隐藏特征按连续 16 维组成 16 个 Token，四头各 4 维，batch_first=True，内部 dropout=0。每头按 softmax(QKᵀ/√4)V 进行样本内交互，恢复 256 维后仅有外部恒等残差。隐藏组没有直接物理频段含义。单 Token 参考为 [B,1,256]，softmax 恒 1，Q/K 无选择作用。
- 每拓扑基础种子 42 加标签，正式和单跑采用相同重置策略。Adam 权重衰减为 0，每轮结束执行 CosineAnnealingLR.step()，T_max 等于计划轮数。记录的 lr 为当轮更新值。只按验证集选择最佳模型，无早停。续训使用原周期；跨设备不保证位级复现。

## N–O · CPU、CUDA 和小训练实测

复用 demo/.venv，Python 3.13.13、Torch 2.11.0+cu128、CUDA 12.8、NVIDIA GeForce RTX 5070 Ti。NumPy 实装 2.5.4，与 demo/requirements.txt 写的 2.4.6 不同。pip check 提示 numba、numpy-typing-compat 和 pyaedt 对 NumPy 有更低上限，均不在本项目运行路径。未安装、升级或删除包。

下表是独立的 32 条真实训练样本固定批检查，12 次 Adam 更新，初末都以 eval 测量。

|拓扑|可训练参数|CPU MSE 初 → 末|CUDA MSE 初 → 末|
|---|---:|---:|---:|
|SD-CTLE|1,764,166|2.53387 → 0.26713|2.53387 → 0.26739|
|CTLE-IND|1,764,423|2.41884 → 0.30228|2.41884 → 0.30421|
|CTLE-RC|1,764,680|2.69049 → 0.34316|2.69049 → 0.34059|
|CTLE-Path|1,765,451|2.13956 → 0.42815|2.13956 → 0.42190|

两设备均验证 batch 1、32 和中间形状。GN 与手算一致，RBF 各输入位置最大基函数值大于 1e-5 的占比均超过 99.9%。默认注意力存在非对角交互，Q/K/V 权重梯度范数最小 0.1717。单独输入和整批首项的最大绝对差 9.54e-7。训练模式固定随机状态、评价模式直接替换同批其他样本，首项均通过一致性检查。所有可训练参数梯度有限且非零，更新后参数改变。保存并重新加载 state_dict 后，同一批的输出最大差均为 0。

### ABC CUDA Smoke

固定顺序取每拓扑 Train 前 128、Val 前 64，batch 32，每拓扑 16 次更新。临时输出标准化器只拟合这 128 条。以下为第 1、4 轮训练记录以及验证最优结果。独立评价针对原始 SI 真值以 float64 重新计算，与训练日志存在浮点末位差异。

|拓扑|Train MSE 初轮 → 末轮|最佳轮|Val MSE|Val RMSE|
|---|---:|---:|---:|---:|
|SD-CTLE|1.56814 → 0.53043|4|0.62490|0.79050|
|CTLE-IND|1.33169 → 0.62051|4|0.75753|0.87036|
|CTLE-RC|1.39102 → 0.69685|4|0.82054|0.90584|
|CTLE-Path|1.27058 → 0.76208|4|0.92025|0.95929|

![仅供工程检查的四拓扑验证结果](comparison.png)

另在历史 CTLE-IND 上通过命令行运行了四轮 Smoke，末轮 Val MSE 0.767856。没有据此选择数据版本或超参数。早期调试目录中可能有暂停或源文件格式化前的临时存档，复核请以这里的 registry.json 为准。

## P–Q · 恢复、评价与候选导出

- SD-CTLE 在第 2 轮暂停，恢复至第 4 轮。与从头连续训练比较，模型状态最大差 0，Adam 和 Scheduler 状态比较通过。另以 CLI 测试 --resume。负例覆盖数据集、版本、拓扑、配置、两种 Scaler、last 冒充 best 和临时权重进入正式模式。各自的拒绝信息见 validation_summary。
- 原始和后处理结果分别统计。标准化总体按元素计算，R² 在有定义的输出间等权平均。物理指标逐参数保留单位，近零分母采用训练尺度和 float64 精度阈值，详见 README。独立 [CTLE-RC 开发测试接口](../../results/smoke_tests/UNISIZE-ABC-01/CTLE-RC/evaluation/run_20261219T153713Z_80d03428/development_test/) 使用 Smoke 最佳模型验证 950 个 UID、7600 行参数，6 个分组维度各自覆盖 950 条。核心窗 171 条，扩展窗 5 条，仅作描述。原始有步长的宽长变量均未对齐步长，可选处理后该比例为零。三项独立指标边界单测均通过。
- 已知拓扑逐一绕过 MLP，Top-1 至 4 分别比对分类排序、概率、参数顺序、反标准化和直接网络输出。输入核对原始 MLP 张量，反轴、线性量标记、重复标准化、缺失模型均拒绝。示例 UID 为 SD-CTLE，MLP 首选 CTLE-RC，SD-CTLE 排第二。保留这一分类错误供检查。完整 [Top-4 JSON](../../results/smoke_tests/predictions/run_20261219T153647Z_ad5d4848/prediction.json) 和 [32 行 CSV](../../results/smoke_tests/predictions/run_20261219T153647Z_ad5d4848/parameters.csv) 含四个独立方案。共享绑定来自原始发布图，网表模板哈希来自 design，固定值不参与预测。

## R–T · 边界及正式训练建议

仅使用两套开发发布包，未读取独立盲测记录。原 demo、Inverse-main、falcon_code、历史数据、分类权重和环境未修改。开发前后检查项目外 Git 状态以及两套数据和正式 MLP 运行文件的路径、大小、修改时间指纹，均一致。未提交、推送或发起 PR。

请先按 [README](../../README.md) 采用 ABC 默认配置启动四拓扑正式训练。保留完整运行目录和明确的注册表，按验证集选模，冻结后再报告开发测试结果。建议分别记录已知拓扑、Top-1 和 Top-K，后续按相同目标、仿真条件和候选预算与 Model A 比较。频响逆映射有多解，参数误差仅衡量原样本恢复。完整网表、OP、PDK 和真实差分频响须另行验证。
