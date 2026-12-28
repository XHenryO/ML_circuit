# E1-B-04A · CTLE-IND 局部梯度实验

正式运行 E1B04A-20261228T101842Z-836aa。先读 protocol.md、input_audit.md 与 [本地仿真指南](spectre_instructions.md)。复核目录中打开 report.html 或 report.md。离线校验只需 Python 3.11+、NumPy、pandas，命令为 python -B recompute.py。

## 代码和数据流

入口 E2E/e1b04a.py → src/e2e/e1b04a/manage.py。audit.py 追溯已固定的设计域、注册表和两套历史工程。selection.py 在测试流参与前完成起点、梯度、合法性、实际位移和 24 个参数的封存。model.py 复用 e1b03.v2.coefficients、grad.powers，调用 physical.base.system/periodic 计算信道与 CTLE 的连续联合状态，独立 torch 矩阵指数及可微周期解求梯度。predict.py 通过 physical.rx.calibrate、measures 实现冻结采样、仿射增益、门限判决和三眼评价。

spectre_export.py 从签名匹配的 C3B 驱动提取网表核验、OCEAN、PSF、校验点和数据导出函数，组合 cadence_body.txt 的独立身份、运行及恢复逻辑。复用历史 Stage 4B/4C 的端口、映射、数值 OP 规则及 VDD 功耗定义。未启动旧实验入口。spectre_import.py 核对原始交付清单、脚本、网表及结果。evaluate.py 复用 physical.reference 的独立 P3，report.py 输出报告及图表。

## 复核表

- selection_pool、distribution、reserves、geometry 记录候选分布和筛选顺序。initial_candidates 含原参数、原功耗、历史校准指标和固定接收参数。candidate_parameters 是实际 SI 参数，candidate_manifest 是完整的候选、输出目录、随机序列和预测校验映射。
- gradient_values 的 grad_z、grad_log、grad_si 区分三种坐标。perturbation_details 逐方向逐参数列出实际量、量化和点积。gradient_validation 仅验证连续松弛。
- prediction_metrics 按 candidate_uid、mode、seed 连接原始预测。time 单位 UI，delay_ui 为整数延迟，phase 为 UI 内的 8 倍格点索引。每条记录 16384 符号、32768 比特。eye_samples 为首个测试种子前 128 UI。prediction_frequency.csv 可复算所有预测频响。
- direction_comparison 每个起点和模式一行。gradient_transfer 的 delta 为相应数据源相对 BASE 的变化，delta_model 为 V2 完整前向变化。first_order_F 只代表梯度段 F 的预测。A1 的 error 为模型变化减一阶值，A3 为独立 AC 变化减模型变化。A3 的 usable 排除技术失败、OP 不通过、参考基准异常及极性异常。R 的一阶值仅作 F 对照。几何不对称组在 central_derivatives 不报告严格导数。
- 每个 run 独立生成。复核本次使用 e1b04a.py status --run E1B04A-20261228T101842Z-836aa 和 e1b04a.py verify --run E1B04A-20261228T101842Z-836aa。以后需重开实验时先 audit、prepare（自动新 ID），依次对明确编号运行 predict、export-spectre、verify-offline、report。A2/A3 按指南操作。已发布阶段不覆盖，修改基准需更新协议及对应使用说明。

## A3 列定义

communication_metrics.csv 的 A3 表以 candidate_uid、mode、seed 定位。无前缀的接收机及通信指标和 ac_ 列均来自独立 P3。model_ 开头的列固定保存 V2 预测，ac_minus_model_ 为二者之差。技术失败保留身份及 V2，参考留空。central_derivatives 的 model_gradient_stream 和 observed_gradient_stream 使用同一条 40402 序列，另列 model_central 和 observed_central 使用三个独立测试种子的等权均值。A1 中只有 V2，所有 observed 字段均指 V2 离线量。

A1 重算和校验可在本机 PowerShell 中执行。

~~~powershell
Set-Location D:\git_ML_circuit\E2E
$run = 'E1B04A-20261228T101842Z-836aa'
& .\.venv\Scripts\python.exe e1b04a.py status --run $run
& .\.venv\Scripts\python.exe e1b04a.py verify --run $run
& .\.venv\Scripts\python.exe -B ".\review\e1b04a\$run\recompute.py"
~~~

