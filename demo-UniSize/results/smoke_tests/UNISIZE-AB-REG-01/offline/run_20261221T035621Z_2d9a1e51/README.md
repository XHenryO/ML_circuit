# CTLE-RC · UniSize Model B · Phase 1

本目录对应 UNISIZE-AB-REG-01 / reg01。只训练历史 4A+4B 的 O2_F1、CTLE-RC。未进行 Spectre 仿真，未替换默认模型。完整中文结果见 report.md 或自包含的 report.html。

## 本地训练与复核

在有原版 AB 数据、ab01 结果、GNN-01 和 CUDA 环境的工程执行。训练入口先核验历史归档，首次启动自动执行预检和独立小批量测试。preflight 对已有研究验证指纹，无需重新训练。start 与 resume 按顺序跳过校验通过的完成项。每次只有一个写入进程。恢复从 last.pt 下一轮开始，检查优化器、调度器、CPU 采样状态、CUDA 随机状态及最佳轮记录。

```powershell
Set-Location D:\git_ML_circuit\demo-UniSize
$py = '..\demo\.venv\Scripts\python.exe'
& $py reg01.py preflight
& $py reg01.py start
& $py reg01.py status
& $py reg01.py resume
& $py reg01.py recheck
& $py reg01.py export
```

results/unisize/UNISIZE-AB-REG-01/reg01 下按组名、CTLE-RC、seed_44 至 seed_46 存储三类检查点。best_freq 取单样本合法候选全频预测 RMSE 均值最小轮，best_param 取原始 Z-MSE 最小轮，last 为第 300 轮。recheck 严格重载全部 63 份检查点，独立计算完整训练和验证指标。export 仅使用复核后的数组和日志，重算统计、图表、报告并在隔离目录验证压缩包。source 中包含本研究代码和历史直接依赖的快照，reg_findings.json 为本次结果的中文解读。

## GitHub 上传与独立复算

建议上传此目录下 SHA256SUMS.txt 列出的全部文件以及清单本身，保留相对路径。无需上传 study.lock、results、训练数据、计算缓存、单独权重或整个 ZIP。解压 reg01_review.zip 后，在包含 SHA256SUMS.txt 的目录使用 Python 3.11 以上和 NumPy、pandas 运行：

```powershell
python -B reg_stats.py --out recomputed
```

脚本先校验全部文件，随后以 21 份历史和 63 份预测独立计算汇总、逐 UID、分组、成功率、配对及异常表，并逐表与原版比对。固定权重训练指标来自逐轮日志，离线不需要 GPU。若要重新绘图，安装 Matplotlib 后可在副本执行以下命令：

```powershell
python -B -c "from pathlib import Path;from reg_figures import render;render(Path('.'))"
```

## 数据字典

- plan.json、training_config.json、model_architecture.csv、dataset_audit.json、groups.csv、baseline.json 和 smoke.json 保存实验配置、来源、冻结分组及验收证据。recheck.json 和 fixed.csv 对应全部权重复核。
- histories 目录内每份日志 300 轮。train_online 是有 Dropout 的在线损失，train_eval 与 val 是轮末冻结同一模型的重评。seconds 为历史引擎计时，epoch_time 还包含固定训练集重评。run_index.csv 中 seconds 包含存盘等开销。
- summary.csv 是按组三种子平均，summary_by_seed.csv 是各次结果，summary_by_variant.csv 包含均值、样本标准差、最小值、最大值和中位数。param、freq 最佳指标按各自权重选取。candidate_core、达标率、合法性和难度指标在频响最佳权重上评价。
- shared.npz 只含验证 UID、200 点频率 Hz、目标 dB、真实器件 SI、真实器件点代理响应和 GNN 输出变换。predictions 各文件行序与共享 UID 一致。raw、continuous、candidate 分别为原始 SI、连续截断和最近合法网格点。对后缀 _db 的数组，仅在类型为 float32 时需恢复物理单位，公式为数组乘 gnn_scale 加 gnn_mean。仅对可逐位还原的数组使用这种压缩。
- tables/Full.csv、Regular.csv、Difficult.csv 提供三套分组统计。原始频响是将解码后的器件值直接送入代理的诊断量，超出代理范围时仅供检查。Raw 参数误差始终使用未投影 SI。边界字段中 uid 为样本比例，element 为坐标比例，pct 为百分数。相对误差只排除真值严格为零的器件。
- tables/paired_comparison.csv 为三种子配对平均，bootstrap.csv 同时给出逐种子结果。差值为实验减对照，改善百分比为对照减实验再除以对照。Mean 行胜率用逐 UID 三种子平均误差比较，平局不计胜。重采样始终将同 UID 的三种子作为整体。Difficult 仅 20 条。
- tables/outlier_analysis.csv 和 influence_analysis.csv.gz 对每个 UID 给出高异常标记、平方误差占比和留一影响。sensitivity.csv 在各类权重、指标内同步排除所有组和种子命中的同一批 UID。case_index.csv 中 index 为 shared.npz 和相应 predictions 文件的零基行号，可按 UID 查阅所有严重样本曲线。case_parameters.csv、case_curves.csv 和 representative_cases.csv 给出器件与代表曲线。所有模型的真实候选误差、候选位置代理误差及候选 OP 都待 Spectre。

