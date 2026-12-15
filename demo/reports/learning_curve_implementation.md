# Step 3C｜CTLE 训练数据量学习曲线

**状态为 NOT_RUN。** 本轮只做代码实现和静态核对。五个规模均须独立训练，包括 16,000 条的末点。所有模型选择和曲线指标来自固定 Validation。此前正式运行的 Development Test 数值不进入曲线。

## 代码核查与改动

| 功能 | 已有实现 | 是否满足要求 | 是否需要修改 | 修改位置 |
|---|---|---|---|---|
| 训练规模 | 两份 YAML 已有五档 | 是 | 补充命令行选档 | learning_curve.py |
| 嵌套与分层 | subset_positions 按拓扑及 sampling_group 交织抽样 | 是 | 增加事后 UID 与覆盖率核查 | evaluation/curve_analysis.py |
| 独立 Scaler | curve_inputs 从物理特征拟合并检查样本数 | 是 | 仅汇总拟合数及指纹 | evaluation/curve_analysis.py |
| 固定验证集 | read_data 校验正式划分，curve 只评价 val | 是 | 否 | 保留 train/inputs.py、train/baseline.py |
| 多种子 | 两种种子的笛卡尔积 | 是 | 补充去重与计划次数提示 | learning_curve.py |
| MLP 训练与评价 | execute、fit、evaluate_mlp | 是 | 否 | 沿用基线 |
| GNN 训练与评价 | execute、fit、evaluate_gnn | 是 | 否 | 沿用基线 |
| 四拓扑、混淆、频段、电路和联合分组 | 单次评价已有大部分原始表 | 部分 | 跨规模汇总和绘图 | evaluation/curve_analysis.py |
| 跨种子统计 | curve_plot 仅统计单项，图只显示均值和各次轨迹 | 部分 | 增加多指标统计、误差棒及配对变化 | evaluation/curve_analysis.py 复用 chart |
| 运行记录与恢复 | 每次成功保存明细，缺少按组合补跑 | 部分 | 读盘重建、失败日志与补跑 | learning_curve.py |
| 结果目录 | curves 下独立父目录与子目录 | 是 | 增加父目录限制 | learning_curve.py |

修改 `demo/learning_curve.py` 和 `demo/README.md`，分别扩展调度入口及更新用法。新增 `demo/evaluation/curve_analysis.py` 和本报告 `demo/reports/learning_curve_implementation.md`。保留原 curve_plot 供其他调用方使用。没有改动模型、基线训练及独立评价入口、配置、数据、权重和正式结果。新汇总模块不参与基线 checkpoint 的源码身份校验。

## 训练和统计口径

- 两份配置与正式运行对应项一致。MLP 采用 200 点幅度、256 隐层宽度、0.2 Dropout、4 类输出、学习率 0.0001、200 轮。GNN 保留 4 层、宽度 256、200 点幅度输出、学习率 0.001、最多 1000 轮、早停耐心 7 和原调度器。均为 Adam、batch 256。每项调用 execute 时重新设训练种子、构造模型、加载器和优化器，不传入 checkpoint。
- 划分种子固定为 42，训练、验证、开发测试分别为 16000、2000、2000 条。相同 subset seed 在各拓扑内对真实采样组做随机排列，按带随机偏移的相对秩交织后取前缀。LC-01 至 LC-05 每拓扑依次取 500、1000、2000、3000、4000 条，总数为 2000、4000、8000、12000、16000。MLP 与 GNN 共用抽样函数。汇总按 position 还原划分，校验嵌套、均衡、无重复、三个划分的有序 UID 和指纹。满档取尽训练池。跨模型可比较 train_uid_sha 和 val_uid_sha。
- curve_inputs 从原始未标准化幅度按 global_row 取当前子集，逐列拟合并保留零值。同一 Scaler 变换训练与验证，GNN 反变换为 dB。沿用原图、器件参数和 mask。基线仍加载并变换固定测试数据，曲线流程不对其推理、选模或计分。
- learning_curve.csv 每行对应一次训练。scaler_fit_n 来自通过逐列拟合数断言的训练条数。epochs_completed 取完整历史行数。当前加载器保留尾批，每批更新一次，故 optimizer_updates 等于实际轮数乘以向上取整的训练条数除以批量大小（先除后取整）。train_* 取最低验证损失轮次的训练过程值，含训练态 Dropout 影响。其余模型指标来自该轮权重重载后的 summary.json 中 val。loss 与 val_loss 同义，normalized_mse 为验证标准化 MSE。跨规模优先比较物理空间 RMSE 和 MAE。
- coverage_curve.csv 列出拓扑、采样组、阶段的训练数、训练 Numeric OP 通过率和验证数，未覆盖组保留零计数。任一侧少于配置阈值 30 标记 small_group。整体通过率见 learning_curve.csv。小组结果仅供探索。
- MLP 保存 Top-1/2/3、宏平均 Precision、Recall、F1 等。topology_curve.csv 合并 per_topology.csv 与 groups.csv，含每类 n、Precision、Recall、F1、Top-2。confusion_curve.csv 从 confusion.csv 计算 SD-CTLE 与 CTLE-RC 双向计数，各方向以真实类别数为分母。双向合计占全部错分的比例在零错误时留空，另列两类 Top-2。六图覆盖训练与验证准确率、验证 Top-1/2、损失、宏 F1、四类召回率及混淆比例。
- GNN 整体和分拓扑保留 dB RMSE、MAE、样本 RMSE 中位数、P90/P95/P99 及 0.5、1、2 dB 达标率等。band_curve.csv 汇合 bands.csv 与 groups.csv 的实际频点范围、点数和 RMSE。图含整体 RMSE/MAE、四拓扑全频及 5–60、10–40 GHz，并比较 CTLE-Path 全频与 1–60、5–60、10–40、20–35、35–60 GHz。
- group_curve.csv 按拓扑和实际采样组合并训练数、固定验证数、全频和两个重点频段 RMSE、全频样本 P95。各样本在同一频段点数相同，组 RMSE 为 predictions.csv 中样本 RMSE 平方均值的平方根。circuit_curve.csv 沿用 circuit_errors.csv 的低频增益、峰值增益、Peaking、峰频、有效内部峰频和 3 dB 相关误差及各自 n、偏差、MAE、RMSE。保留原有效性判定。
- curve_summary.csv 为长表，按 scope、每拓扑规模、指标和适用分组统计有效次数、均值、样本标准差、最小值和最大值。两类种子的组合等权，单次标记 single_run，标准差留空。图横轴为每拓扑训练数，重复点画均值 ± 样本标准差。种子组合的离散度不能直接解释为置信区间。
- marginal_gain.csv 仅在计划相邻两档均有同一对子集与训练种子时生成。MLP 取 Top-1、Top-2、宏 F1 和各类 Recall 的后值减前值，单位为比例。GNN 对整体及各拓扑全频和两个重点频段取前值减后值，另除以前值求相对下降率，前值为零留空。正数表示改善。gain_per_1000_total 按四拓扑合计每新增 1000 条折算。

## Windows Terminal（PowerShell）

以下为备选命令。五档 × 子集种子数 × 训练种子数为每个模型的训练次数。单种子两模型共 10 次，三训练种子共 30 次。增加 subset seed 会再成倍增加次数。

```powershell
Set-Location D:\git_ML_circuit\demo
$py = '.\.venv\Scripts\python.exe'

# 默认单种子，两个种子均为 42，设备 auto
& $py learning_curve.py mlp --config configs/mlp_01.yaml
& $py learning_curve.py gnn --config configs/gnn_01.yaml

# 固定子集，三训练种子
& $py learning_curve.py mlp --subset-seeds 42 --training-seeds 42 43 44
& $py learning_curve.py gnn --subset-seeds 42 --training-seeds 42 43 44

# 仅两档。cuda 需要支持 CUDA 的 PyTorch 和可用设备
& $py learning_curve.py mlp --sizes 500 1000 --device cpu
& $py learning_curve.py gnn --sizes 500 1000 --device cuda

# 输入程序打印的曲线父目录，含 plan.yaml。按需选择汇总或补跑
$kind = 'gnn'   # MLP 改为 'mlp'
$run = Read-Host 'Curve parent directory'
& $py learning_curve.py $kind --summarize $run
# 以下命令会实际训练尚未成功的组合
& $py learning_curve.py $kind --retry-missing $run
```

父目录分别在 `demo/results/mlp/MLP-01/curves/run_*/` 和 `demo/results/gnn/GNN-01/curves/run_*/`。父目录保留 plan.yaml、上述精简表及 figures/。每次尝试另建子 run，沿用 config.yaml、runtime.json、identity.json、samples.csv、scaler.pkl、training_history.csv、best.pt、last.pt、validation/ 和 summary.json。未额外复制图或原始响应。

每成功一次更新 learning_curve.csv。训练异常追加到 failures.jsonl，普通异常继续下一项，中断则退出。汇总以成功子目录最后写出的 summary.json 为准，发现重复或配置不匹配会报错。计划不完整时汇总已有成功项并以非零状态列出缺项。仅汇总刷新父目录表图，不加载模型或训练。补跑按保存计划从头训练缺项，保留原子目录，核对已完成项的基线源码和划分哈希。两种模式均不接受额外配置覆盖。不要并发操作同一父目录。已完成子目录若缺失明细文件，应先核查文件完整性。

## 验证边界

静态检查包括 AST、Ruff、正式配置对照、评价表头和调用路径核查。两个正式 Run 各自记录的 15 个源文件及 splits.csv 哈希与当前一致，三组 UID 指纹在两模型间一致。未运行新入口、训练、推理、绘图、重汇总或补跑。后续需实际检查各档 UID、Scaler、指标与频段、种子统计、图表、设备兼容性及中断恢复。当前没有关于饱和点、CTLE-Path 改善、双向混淆趋势或 Stage 4C 收益的实测结论。
