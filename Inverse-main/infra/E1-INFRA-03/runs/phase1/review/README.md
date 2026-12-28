# E1-INFRA-03 第一阶段独立复核

**PARTIAL PASS。真实启动次数为 0。** 此目录是 Windows 开发和离线证据的本地快照。先读 [阶段报告](report.md)、[架构审计](architecture.md) 和 [汇总](experiment_summary.json)。

1. 用 `python -B verify_review.py` 校验目录内全部文件、测试记录、离线网表摘要和阶段边界。脚本只用 Python 标准库。checksums.sha256 不含自身。
2. 对照 offline_test_results.csv、logs 下三轮 33 项日志、Python 3.6.8 日志及 archive_compatibility.csv。早期失败及修复后日志一并保留。ARCHIVE_ONLY 表示只读历史文件，WINDOWS_OFFLINE 表示隔离测试。
3. 查看 code 下的协议、客户端、服务、SQLite 账本、安装器、策略和回归测试。legacy 附原接口及 E1-INFRA-02 的核心比对和统计函数，未附 PDK、私有配置、原始模板或大型数据。input_inventory.csv 列出原工程相对路径和原件摘要。要重新执行依赖历史输入的测试须使用原工程相应目录。不要从复核副本安装。
4. experiment_budget.csv 和 job_status.csv 记录待执行计划，没有真实任务 ID。parameter_comparison.csv 和 deck_hash_comparison.csv 仅标注存档兼容检查。真实频响、OP、性能和资源表当前只有表头，状态 JSON 明确区分离线验证与待测项目。
5. 本阶段没有正式 frequency.npy、ac_response.npz、工具日志或真实作业回执。不会用历史文件或模拟结果冒充。后续实机验证须另核验真实证据。

[API 使用说明](api_reference.md) · [安装与维护](linux_installation.md) · [故障排查](troubleshooting.md)
