# UniSize 的 4C 数据增量实验

研究目录为 `reports/UNISIZE-ABC-OXF-SCALE-01/abc_scale01`。同名 results/unisize 子目录保存权重和完整逐 UID 预测。原 AB 实验和默认入口均保持原样，不更新注册表。

```powershell
Set-Location D:\git_ML_circuit\demo-UniSize
$py = '..\demo\.venv\Scripts\python.exe'
& $py abc_scale01.py preflight
& $py abc_scale01.py start
& $py abc_scale01.py status
& $py abc_scale01.py resume
& $py abc_scale01.py recheck
& $py abc_scale01.py export
```

首次启动包含预检。再次预检检查计划和版本指纹。start 和 resume 均跳过完整且哈希匹配的模型，从最后已落盘的 last.pt 的下一轮继续。训练进程持有文件锁。status 读逐项进度，原始秒数和估算包含系统睡眠。run_index.csv 在每项结束时刷新。逐轮日志在每 10 轮和末轮落盘，每个已提交的 last.pt 也含完整历史。batches 文件夹按轮记录每次更新。step37500 保存中途诊断状态，常规恢复使用轮末检查点。预检在 results/smoke_tests 中隔离。

- scale_release.py 基于 train/inputs.py 的原生校验，限制数值运算和统计在 Train、Val。测试集只核验身份。scale_data.py 核对历史指纹与全部共同训练和验证 UID，先分开核验两个发布版，再对 ABC 原始 dB 使用 AB 变换。
- scale_engine.py 沿用 oxf_engine.Engine 的反向传播，分别捕获整批与尾批。在线 param、freq、total 按每批样本数加权。训练结束时的模型以 eval 模式计算六个视图，分别以 train 或 val 和 ab、c、abc 命名。candidate_mean 是逐样本全频 RMSE 均值，core 是 10–40 GHz 的对应量，pooled 是全元素 RMSE。z_mse 与 z_rmse 按原始 SI 及 AB 训练标准差计算。mixed 和 freq 是混合参数监督与连续频响 MSE。
- scale_check.py 严格重载 AB 与 ABC 权重。各运行的 AB、ABC 子目录下按检查点存储 train.npz、val.npz 和 metrics.json，按历史 UID 顺序在前、4C 在后排列。原始输出、器件真值、连续值和候选值均用 SI，响应单位为 dB。val.npz 的前 500 行是共同样本，train.npz 的前 4000 行同理。
- scale_stats.py 中 param、freq 分别使用共同集参数与频响最优权重。step37500 对 AB 末轮，last 对两边末轮。param950、freq950 为次要选轮。view 的 ab、c、abc 分别表示共同样本、新增样本、全部样本。所有差值取 ABC 减 AB，误差为负表示改善。gap 为同一权重的验证值减训练值。
- summary.csv 的各分组可以重叠，不能相加。success.csv 提供分母及百分点差。paired.csv 区间使用逐拓扑配对重采样和拓扑等权平均。uid.csv.gz 记录逐样本变化和同步留一差值。influence.csv.gz 按平方误差记录贡献。case_curves.csv.gz 和 case_parameters.csv 用 UID、方案、训练数据和选轮规则关联。原始 OP 不代表候选 OP。
- scale_report.py 生成报告、图和复核包。复核包排除模型权重和原始训练数据，保留验证数组及固定模型的训练统计。共享文件提供目标、真值、真实参数点预测和转换统计。每一项预测按共享 UID 顺序保存。仅当逐位无损时用 float32 记录标准化 GNN 输出。

## 离线复算

在解压目录中运行以下命令。需要 Python 3.11 或以上、NumPy 和 pandas。脚本校验 SHA-256，重算验证指标、训练差距、配对区间和异常分析，核对核心表。训练差距使用已归档的固定权重训练统计。离线包不支持重训或从权重重新推断。

```powershell
python -B scale_stats.py --out recomputed
```

