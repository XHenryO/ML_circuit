# SD-CTLE Stage 4C 修复报告

## 本次修订

| 项目 | 修订结果 |
| --- | --- |
| 启动分流 | 默认开发 4500 组、9 批。--blind 单独运行私有盲测 500 组、1 批。维护命令沿用相同分流 |
| Linux 环境 | Shell 保存 LD_LIBRARY_PATH、LD_PRELOAD，Python 使用干净动态库环境，Cadence 子进程恢复原环境 |
| 冻结保护 | 保留全文件与单拓扑哈希、UID、配额、单位、范围、量化、批次、映射与 Git 隔离检查 |
| 技术失败 | MODEL_RANGE 和 CMI-2440 诊断进入技术失败；有效 AC 且 OP 提取完整的数值 OP 不合格样本保留 |
| 补位 | 使用同拓扑、同组、同 split 的冻结 reserve，保留原失败与新 UID |
| 预算 | 新增 budget_report.json 与 budget 命令，监控每拓扑 50 次额外启动及不确定启动上界 |
| 恢复 | 保留锁、批次验收、原始文件和延迟归档。新增 adopt 命令，校验已知旧版输出后写独立运行代码锁 |
| 隔离 | 开发报告只含开发侧。盲测输出及包含盲测的预算合计只保存在私有目录 |
| 进程安全 | 检查受管理会话及 PID 复用，活跃或不确定状态下保留原始文件 |

## 与 Stage 4B 的关系

沿用 Stage 4B 电路模板、自动端口识别、六变量映射、差分极性、AC 频点、Numeric OP 判据、响应指标及 CSV/NPZ 结构。Stage 4C 使用冻结的 4500/500 候选与 9+1 批次，新增尝试审计、预算和恢复文件。输出身份独立。Stage 4A/B、预检清单和 demo 均不修改。

| 输出 | 兼容性 |
| --- | --- |
| frequency.npy | float64，1201 点 |
| ac_response.npz | sample_ids、H_real、H_imag，后两者为 N×1201 float64 |
| parameters.csv、circuit_op.csv、mos_op.csv | Stage 4B 字段及 SI 语义；sample_id 为实际仿真候选 ID |
| validation.csv、response_metrics.csv、sampling_manifest.csv | 保留 Stage 4B 列；阶段、批次、来源按 Stage 4C 填写 |
| config.json、topology.json、template.scs、mapping.il、summary.json | 每个 split 独立保存；summary 增加尝试与启动统计 |
| attempts.csv | 新增原冻结 UID、实际 UID、前次 UID、技术状态和尝试审计 |

## 预算定义

每个原始 UID 的首次已确认启动为计划内。reserve 启动及原 UID 的重复启动计为额外。未能确认是否启动的意图进入保守上界，明确未启动的不计。达到或超过 50 次时报告告警，程序继续遵守冻结补位顺序；reserve 耗尽即停止。开发运行不读取盲测输出。显式盲测的私有预算报告合计已有开发记录和盲测记录。

## 安装与恢复

见 README。将 ZIP 中 script/ 合并到 Inverse-main，保留原 Stage 4B 依赖、冻结清单和既有数据。已有旧版输出时，等待旧进程退出，按身份执行 adopt。仅识别本交付所对应的旧版哈希；其他版本会停止，需保留现场核查。

## 验收边界

14 项合成回归通过，详见离线验收报告。真实私有清单、Cadence 解释执行、PDK 模型、PSF 提取、用户虚拟机文件锁和电气结果均需本地验证。未运行正式扫描。
