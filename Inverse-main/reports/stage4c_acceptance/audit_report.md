# Stage 4C 四拓扑工程验收

在本地共享工程成果中核查了 18,000 条 Development AC 有效记录。四套开发发布均通过工程验收，可进入仅使用 Development 的研究分析。

## 逐拓扑结果

| 拓扑 | Development | 批次 | 不同候选 / 启动 | Spectre 成功 | 技术失败 / 补位 | AC / OP 完整 | 正式发布 | Numeric OP Pass / Fail | Blind Test |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| SD-CTLE | PASS_WITH_WARNINGS | 9/9 | 4500 / 4500 | 4500 | 0 / 0 | 4500 / 4500 | 4500 | 3486 / 1014 | NOT_RUN (0) |
| CTLE-IND | PASS_WITH_WARNINGS | 9/9 | 4500 / 4500 | 4500 | 0 / 0 | 4500 / 4500 | 4500 | 3277 / 1223 | NOT_RUN (0) |
| CTLE-RC | PASS_WITH_WARNINGS | 9/9 | 4500 / 4500 | 4500 | 0 / 0 | 4500 / 4500 | 4500 | 3343 / 1157 | NOT_RUN (0) |
| CTLE-Path | PASS_WITH_WARNINGS | 9/9 | 4500 / 4500 | 4500 | 0 / 0 | 4500 / 4500 | 4500 | 3658 / 842 | NOT_RUN (0) |

Development 计划为每拓扑 9 批，每批 500。盲测计划为每拓扑 1 批、500 条。正式盲测状态来自当前统一路径与已知旧路径的输出检查。普通 Numeric OP 未通过仍保留在发布数据。

## 检查证据

- 按真实冻结 JSONL 字节和每拓扑 canonical 字节分别校验 SHA-256。核对 UID、组配额、固定批次、SI 边界、W/L 网格、备用归属和备用顺序。开发与盲测的冻结计划和备用参数向量互斥。逐条对齐正式参数、冻结 UID、实际 UID、原始输入及尝试记录。
- 校验六张 CSV、频率文件、NPZ、元数据、尝试清单和批次哈希。按发布顺序逐行比对检查点及正式输出，MOS 粒度为样本与实例。核查工作状态、尝试链及启动次数。
- 用存档四端口 TSV 独立计算复数差分传递函数，对比正式 NPZ。逐行从复数数组复算已有响应指标。用现有 Stage 4B 纯提取函数从 DC TSV 重算 OP 表和规则标签。
- AC 网格为 float64，100 kHz 至 100 GHz，每 decade 200 点，共 1,201 点。频率网格与 Stage 4B 一致性、数组形状与原始键列在 data_integrity.csv。
- 校验实际 deck 与存档绑定所渲染的 deck、固定电路条件、Stage 4B 模板和映射，以及当前源码与运行锁。Windows 上仅调用纯读取与渲染函数。POSIX 锁模块的兼容占位不提供锁操作。
- 参数重复检查读取真实 Stage 4A/B 参数表。SD-CTLE 的 Stage 4A 使用两个已提交检查点。公开数据和 demo 的文本及 NPZ 标识扫描只记录数量。

## 工程问题与下一阶段

- **P2 · SD-CTLE** 发布暂存目录仍在（1）。留存内容与发布一致。归档旁路暂存目录，保留正式发布及原证据。
- **P2 · SD-CTLE** 现有合并器采样计划输入（1）。demo/prepare_dataset.py::design: AttributeError: 'int' object has no attribute 'get'。以冻结配置的组参数界限适配新计划，将开发配额设为 4,500，并保持私有盲测独立。
- **P2 · CTLE-IND** 发布暂存目录仍在（1）。留存内容与发布一致。归档旁路暂存目录，保留正式发布及原证据。
- **P2 · CTLE-IND** 现有合并器采样计划输入（1）。demo/prepare_dataset.py::design: AttributeError: 'int' object has no attribute 'get'。以冻结配置的组参数界限适配新计划，将开发配额设为 4,500，并保持私有盲测独立。
- **P2 · CTLE-RC** 发布暂存目录仍在（1）。留存内容与发布一致。归档旁路暂存目录，保留正式发布及原证据。
- **P2 · CTLE-RC** 现有合并器采样计划输入（1）。demo/prepare_dataset.py::design: AttributeError: 'int' object has no attribute 'get'。以冻结配置的组参数界限适配新计划，将开发配额设为 4,500，并保持私有盲测独立。
- **P2 · CTLE-Path** 发布暂存目录仍在（1）。留存内容与发布一致。归档旁路暂存目录，保留正式发布及原证据。
- **P2 · CTLE-Path** 现有合并器采样计划输入（1）。demo/prepare_dataset.py::design: AttributeError: 'int' object has no attribute 'get'。以冻结配置的组参数界限适配新计划，将开发配额设为 4,500，并保持私有盲测独立。

当前证据未要求重仿真任何 Development 样本或批次。发布暂存目录属于可单独处理的残留。CSV 和 NPZ 沿用 Stage 4B 数据契约，采样清单追加五个追溯字段。

研究分析可以基于已验收的 Development 数据启动。现有 demo 合并入口须先适配组计数和冻结边界，并把开发配额改为 4,500，待经独立验证后再做整合。盲测保持独立。

## 验证边界

核查的是已落盘运行结果。仅用现有 Spectre、OCEAN 日志和提取记录验证执行证据。正常清理的 PSF 不作为缺件。未启动仿真、未发布、未清理、未合并数据。
- 本机不可读取 1/1 个引用，运行 deck 仍须匹配存档。
- 本机不能核实 Linux PID，核查的是已落盘发布与完成证据。

## 重跑

在仓库根目录执行

```powershell
python -B -X utf8 Inverse-main/script/audit_stage4c.py
```

明细见同目录 audit_summary.json、topology_acceptance.csv、batch_acceptance.csv、data_integrity.csv、format_compatibility.csv 和 issue_list.csv。
