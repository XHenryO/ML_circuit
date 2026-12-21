# demo-Fitting · Model C 四拓扑研究

先看 [C3A 摘要](reports/inverse/step_c3a/executive_summary.md)、[中文研究报告](reports/inverse/step_c3a/report.md) 或 [离线 HTML](reports/inverse/step_c3a/report.html)。本轮只验证预测，未运行 Spectre 或 OCEAN。

## 最小推理

将 models 整体放到 Python 路径中即可，不读训练集、OP 或真实 AC。输入是 SI 正数，频率为 100 kHz 至 100 GHz 内的一维 Hz 向量。输出为 float64 的批量幅值 dB。顺序和签名见 [注册表](models/model_registry.json)。

~~~python
import torch
from models import predict_response
x = torch.tensor([[1.5e-6,60e-9,180,800,70e-15,0.0008]],
                 dtype=torch.float64, requires_grad=True)
y = predict_response("SD-CTLE", x, [1e5,10e9,40e9,1e11])
gradient, = torch.autograd.grad(y.sum(), x)
~~~

|拓扑|模型|维数|系数|独立入口|
|---|---|---:|---:|---|
|SD-CTLE|C8|6|68|models.forward_sd|
|CTLE-IND|C6|7|91|models.forward_ind|
|CTLE-RC|C6|8|91|models.forward_rc|
|CTLE-Path|C6|11|168|models.forward_path|

## 轻量复核

若拿到 ZIP，请先解压至短路径，在含本说明的目录运行。首条只需 Python 3.11+、NumPy，第二条还需 PyTorch。FILES.csv 记录包内其他每个文件的 SHA-256 和长度。无需使用 Git LFS、旧目录、GNN 权重或 NPZ 重算主指标。包内 historical 直接保存 GNN 正式对照表。复算器读目标、正式自评、双向复评与频率 CSV，全量验证候选排序、分层摘要和各阈值计数。GNN 曲线可复算指标，重新执行 GNN 前向需要本地 demo。

~~~powershell
python -B scripts/recompute.py
python -B scripts/recompute.py --forward
~~~

[正式结果](results/inverse/STEP_C3A/FITTING-C3A-01/) 的 curves 目录以 C_self、GNN_self、C_cross、GNN_cross 区分。前缀表示选出候选的模型，cross 表示由另一模型预测。每行给出 candidate_uid、target_uid 与 db_000 至 db_199，依次对应 frequency.csv。targets 分片两列 ID 均为目标 UID。历史 initializations 与边界保留原方法名，按 Random_GNN → Random_C、NN_GNN → NN_C 对齐。联合主键是 target_uid、方法、边界、预算，加 start 定位每个起点。轨迹 batch 编号采用 0 起始的目标序号、方法序号及边界。CSV 中 start 从 1 起，NPZ 的 win 从 0 起。

summary 给出算术均值及分位数，thresholds 给出各频段数量与百分比，combined_results 合并两套系统和诊断，paired 提供目标配对区间。模型差为 GNN 减 C，预算差为较少步减较多步，撞边率差同方向。membership 中 JointClean 为共同异常排除集，History_D_clean 沿用历史名单。推荐表中 screen 仅供讨论。报告内的判断和例子针对本次冻结 ID。

## 完整本地工程

- models 保留独立方程与冻结系数。fitting 分离原研究代码，SD-CTLE 对应首阶段，common 是后三个拓扑共享的拟合实现，各拓扑另有独立示例。原脚本中相对路径、旧报告文字与旧启动器只作历史证据，勿直接运行拟合或冻结脚本。入口为新模型、scripts 和 inverse/step_c3a。
- results/forward、reports/forward 和 archive 分存数值结果、公式报告、原签名及阶段证据。详见 [迁移报告](migration_report.md) 和 [逐文件映射](migration_manifest.csv)。旧报告的链接应按映射查找。
- configs 保存实验配置镜像。results/inverse/STEP_C3A/FITTING-C3A-01 下的 experiment_config.yaml 是实际冻结配置。batches 中 160 对 NPZ 与 JSON 只保留在本机。每对记录三个独立起点。计时向量为拓扑并行均摊。
- tests/migration.py after 需要本地历史参考 NPZ 与 CUDA。scripts/verify_forward.py 在临时目录中按映射复算原两套验证器。只读历史对照依赖相邻 demo 已有的 PyTorch Geometric、GNN-ABC-01 检查点、原始数据和 Step 4A 至 4A.2 结果。requirements.txt 为本地 Model C 环境版本记录。仅运行 CSV 复核无须安装全部依赖。

### 本地状态与恢复

~~~powershell
Set-Location D:/git_ML_circuit/demo-Fitting
$py = '../demo/.venv/Scripts/python.exe'
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B inverse/step_c3a/run.py status
& $py -B inverse/step_c3a/run.py resume
& $py -B scripts/recompute.py --forward
~~~

恢复时校验来源、配置、代码及批次哈希。无完成标记则重算该批，有标记而哈希错误则停止，须先把损坏的一对文件隔离后再恢复。Windows 独占锁防止重复写入。完整本地复核可运行下列命令。

~~~powershell
& $py -B scripts/verify_forward.py
& $py -B tests/migration.py after
& $py -B inverse/step_c3a/audit.py
~~~

### 实际执行顺序

迁移阶段在旧目录仍存在时依次运行 scripts/migrate.py prepare、tests/migration.py before 与 scripts/migrate.py check。完成哈希比对及迁出后才运行 after。上述历史迁移步骤为一次性操作，不应重复。下面给出正式研究依赖顺序，prepare 仅可在未建档时使用，已完成的项目请使用上面的查询与复核入口。

~~~powershell
& $py -B inverse/step_c3a/history.py prepare
& $py -B inverse/step_c3a/run.py smoke
& $py -B inverse/step_c3a/run.py run
& $py -B inverse/step_c3a/metrics.py
& $py -B inverse/step_c3a/audit.py
& $py -B inverse/step_c3a/history.py cross
& $py -B inverse/step_c3a/analysis.py
& $py -B inverse/step_c3a/figures.py
& $py -B inverse/step_c3a/report.py
& $py -B scripts/package_review.py
~~~

首次批量量化点积的近并列例外及修正见报告。轻量包不包含原始仿真数据集、GNN 权重、拟合中间数据或逐步轨迹。报告及结论不代表真实仿真成功率。
