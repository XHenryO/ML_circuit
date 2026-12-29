# E1-B-04B · CTLE-IND 连续优化验证

打开 [交互报告](final_report.html) 查看逐点数据、20 张图和结果。也可阅读 [Markdown 版本](final_report.md)。本目录对应 E1B04B_20261229T020132Z_1b5d3。除五个检查点外，其他步骤只有模型预测。

## 复算

在本目录用普通 Python 执行以下命令，不要使用 -O。需要 NumPy、SciPy、pandas，验证版本见 environment.json。脚本无需联网、Cadence、训练框架或模型权重，不会提交任务。

    python -B recompute.py

本地还可加入原始 AC、DC 和回执摘要交叉核验。下列相对路径以本目录为起点。

    python -B recompute.py --raw ../../../runs/e1b04b/E1B04B_20261229T020132Z_1b5d3/spectre/raw

独立计算从 spectre_frequency.csv 和 model_c_frequency.csv 开始。按 candidate_uid 分组，使用 frequency_hz 公共网格与 H_real + j H_imag，frequency_raw_hz 留存原始频点。每表 36030 行，读取浮点请用 pandas 的 float_precision='round_trip'。NPZ 和 NPY 存在时额外核对数组。无 NPZ/NPY 亦可复算。180 条 P3 记录与模型的 180 条 P2 记录分别核对。P1 使用冻结模型既有输出核对汇总。

## 读表

- A001_S020 表示起点 001 的第 20 步。anchor_uid 为历史来源，sample_id 为数据集样本，candidate_uid 在本批次内唯一。job_id 为服务端任务身份。请联合 experiment_id 使用。Worker 内部 run_id 见 ledger.json，区别于本地运行目录名。
- [冻结清单](checkpoint_manifest.json)保存精确参数、接收机和哈希。[任务表](spectre_job_manifest.csv)连接计划、时间、状态与本地输出。收据 events 用来核实受理。参数单位为 SI。功耗电流按电源流出为正。
- [主结果](iteration_improvement.csv)中 ac、model 分别为 P3 和 P1，error = model − ac，transfer 为相对本轮第 0 步的误差变化。pct 为每个电路相对自身基准的百分比降幅。test_mse_sd 是三个测试种子的样本标准差。per_seed_metrics.csv 只列 P3，checkpoint_prediction_metrics.csv 包含 P1 和 P2。历史回放单列。
- 眼宽单位 UI，眼高在仿射校正后的符号域，raw_eh 保留原始输出尺度。BER 是无外加噪声条件下的有限样本结果。数字 OP 通过不代表大信号可行性。
- FILES.csv 对每个内容文件给出字节数、SHA-256 和建议归类。checksums.sha256 同时覆盖 FILES.csv。完整索引及摘要文件自身的大小和摘要位于本地运行目录 review_receipt.json，避免自引用。文本按原字节校验，传输时保持换行不变。

详见 [协议](protocol.md)、[验收](validation.md)、[文件流程](automation.md)、[上传指南](UPLOAD_GUIDE.md)。

