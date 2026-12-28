# E1-INFRA-03 独立复核

本目录仅供本地审阅。先读 [中文报告](report.md)、[状态汇总](experiment_summary.json) 和 [安装方式](startup_test.json)。使用 Python 3 与 NumPy 在本目录运行 `python -B verify_review.py`。校验脚本仅读取目录内文件，不连接 Linux，不会创建实验或运行工具。

## 核对顺序

1. checksums.sha256 覆盖本目录除清单自身以外的交付文件。code 保留本版源程序，legacy 提供旧接口及核心统计函数。不能从本副本执行安装。
2. offline_test_results.csv、logs、archive_compatibility.csv 仅为离线或旧存档兼容检查。初版失败日志也已保留。
3. 正式验收仅含 job_status.csv 中的三个作业。按 candidate_id 连接参数、网表与 OP 比对。按 job_id 对应 sampling_manifest.csv、NPZ 与每个任务的回执。experiment_budget.csv 为三个时间点的快照，不能将同一实验的计数重复相加。
4. evidence 下每项有提交意图、原始完成回执、四路 AC、DC 和复数响应。首次回执产生于 Windows 校验确认前，acknowledged 为 false。后续 check_*.json 显示确认后的真实账本，包含原任务 ID、事件与回传摘要。
5. frequency.npy 是标准网格，frequency_raw.npy 是工具原频率。ac_response.npz 使用 sample_ids、H_real、H_imag。独立脚本从原始四路 AC 重构 H，逐一核对历史复数数组摘要及全部 OP。historical_signatures.json 记录源样本和摘要。可用原工程及 input_inventory.csv 全量溯源，精简目录不重复附带 24 组历史数据。
6. 统计见 frequency_error_summary、cross_match、anomaly_analysis、sample_influence、top10_errors。运行证据见 heartbeat_check、service_status、startup_test、recovery_test、resource_usage、timing_summary 和 timing_stats。PSF 只附关键文件摘要及大小，无完整 PDK、许可配置或私有日志。

[服务结构](architecture.md) · [Python 接口](api_reference.md) · [安装与维护](linux_installation.md) · [故障排查](troubleshooting.md)
