# E1-INFRA-01

[中文实验报告](reports/E1-INFRA-01.md) · [独立复核说明](review/README.md) · [验收摘要](review/experiment_summary.json)

2026-12-28 仅对 FITTING-C3B-01 的 CTLE-IND / C3B_041 发起一次真实回放。通信、工具执行、结果完整性和数值复现均通过。唯一运行预算已使用，会话已关闭。未验证其它样本或电气合规性。

| 目录 | 说明 |
|---|---|
| scripts | Windows 采集、只读快照、离线分析、绘图和校验脚本 |
| runs | 采集前清单、接口快照、会话状态与两项任务的原样记录，含标准输出、标准错误和事件计时 |
| figures | 六幅复核图，全部由非交互式 Matplotlib 生成 |
| reports | 中文实验报告 |
| review | 可单独带走的复核目录。根目录数据为新回放返回或其派生结果，历史对照单独放在 evidence/historical |

从本目录执行 `python -B review/code/verify.py` 即可离线校验。`capture.py` 是实际使用的单次采集代码，`snapshot.py` 读取原共享目录留证。复核无需运行这两个脚本。不要重新投递任务。`.ctle_vm/` 由原接口独立管理，未打包或提交文件。
