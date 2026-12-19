# Stage 4ABC 联合分析复现

在仓库根目录使用现有 demo 虚拟环境中的 Python。分析只从正式 Stage 4A/B/C Development 发布目录、公开研究表与历史 Validation UID 读取。

```powershell
demo/.venv/Scripts/python.exe -B Inverse-main/script/analyze_stage4abc_joint.py --device auto --seed 42 --repeats 10 --chunk 224
```

可用 CUDA 时使用 CUDA float64；设备探测或 CUDA 初始化不通过时使用 CPU。可显式指定 `--device cpu`。数值计算和绘图可分开重跑：

```powershell
demo/.venv/Scripts/python.exe -B Inverse-main/script/analyze_stage4abc_joint.py --modules coverage matching fixed
demo/.venv/Scripts/python.exe -B Inverse-main/script/analyze_stage4abc_joint.py --modules report
```

入口运行前对照历史锚验 SHA-256，核对公开 4C 发布摘要、UID 和频率。未改变历史划分。每拓扑固定 500 个历史 Validation 与 250 个分组抽取的 4C 目标，每个固定查询从所有参考池排除。全量欧氏模块排除同拓扑重复设计键。圆周相位在固定查询上用弦距下界精确复核，抽样核对文件单列。所有匹配都属于有限模拟候选库。

大表中，`fixed_nearest_uid` 与 `fixed_nearest_point_differences` 保存最近候选追踪，`candidate_constraint_winners` 保存同一候选联合约束，`pareto_global_candidates` 为各拓扑前沿合并后的真实离散前沿。绘图数据均在 tables。日志只记录计算过程。
