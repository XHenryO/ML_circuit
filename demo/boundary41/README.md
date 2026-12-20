# Step 4A.1 离线边界消融

正式结果为 results/inverse/STEP4A_1/run_20261220T112704Z。报告与表格位于 reports/inverse_step4a_1_boundary_analysis。全部模块均从 demo 目录用 .venv/Scripts/python.exe -B -m boundary41.模块名 run_20261220T112704Z 调用。

- run.py 定义输入验收、RC 扩展以及 Search 的只读观测。正式计算入口为 execute。断点按拓扑目标序号和方法保存，恢复前核对配置、起点、边界、代码和已有批次 SHA-256。不要编辑冻结批次。execution.json 记录最初的严格数值检查，formal_execution.json 是原版重复对照和 diagnostic_replay.csv 复核后的正式执行记录。
- metrics B0/B1/B2 分别导出，顺序为先运行名再给边界编号，省略编号时导出三组。B0 最终性能读取历史值，非胜出起点的逐频补算有浮点误差。历史真实电路响应没有导入本轮汇总。每个 trajectory 在批次 NPZ 的第 2 轴按原槽号顺序排列，log 的第 0 列为 loss，其余为 z，raw 仅含 200 个更新。
- stats、crosscheck、extra、plots、report、verify 依次完成分析。verify 仅重新核对落盘数据。analysis_summary.json 与报告正文反映本次冻结实验，报告中的解读和具体数值说明专用于此运行。输出目录固定，另做研究时请使用单独目录。
- boundary_hit_statistics 中 projection_rate 是先算各轨迹比例再平均。正文和主表采用 projection_statistics 的 rate，按所有坐标更新汇总。历史近似持平的数值阈值与实用阈值分别为 1e-9 和 0.001 dB。首次达标步的空值表示全程没有达到阈值。
- 所有文件用于离线研究。候选 manifest 中的风险字段是事后诊断，不能作为 OP 结论。此目录无仿真入口。
