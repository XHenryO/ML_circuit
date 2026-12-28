# E1-INFRA-01 离线复核

先看 [中文报告](report.md) 与 [验收摘要](experiment_summary.json)。唯一一次真实回放已经结束，证据目录可独立使用，无需 Linux、Cadence 或 PDK。历史样本为 CTLE-IND / C3B_041，历史 final_valid=false。

## 给另一个 GPT 的材料

建议先提供以下 10 个文件，保留原文件名。它们覆盖结论、接口状态、关键时序、新结果、双侧数值和异常诊断。

1. [report.md](report.md)
2. [experiment_summary.json](experiment_summary.json)
3. [communication_check.json](communication_check.json)
4. [simulation_status.json](simulation_status.json)
5. [timing_summary.csv](timing_summary.csv)
6. [response.csv](response.csv)
7. [dc.tsv](dc.tsv)
8. [frequency_point_comparison.csv](frequency_point_comparison.csv)
9. [op_comparison.csv](op_comparison.csv)
10. [anomaly_analysis.csv](anomaly_analysis.csv)

进一步审查时按需补充以下文件。完整离线重算需保留本目录结构。

| 目标 | 对应材料 |
|---|---|
| 摘要和频点影响 | [frequency_error_metrics.csv](frequency_error_metrics.csv)、[top10_errors.csv](top10_errors.csv) |
| 任务真实性 | [探测](evidence/probe/)、[回放](evidence/replay/) 中的 request.json、result.json、observation.json、stdout.txt 及回放 running.json。另有 [Windows 文件时间和哈希](evidence/windows_checks.json)、active.json、closed.json |
| 来源及完整性 | [输入前后清单](input_inventory.csv)、[采集前条件和容差](evidence/preflight.json)、[复核文件哈希](SHA256SUMS.txt) |
| 原始对照 | [历史单样本](evidence/historical/) 中的 ac.tsv、dc.tsv、parameters.json、record.json、selection.json、frequency.npy 和按 sample_id 提取的单样本 ac_response.npz。selection.json 保存原始汇总文件摘要和匹配行 |
| 项目格式 | 根目录 [frequency.npy](frequency.npy) 为标准频率，[frequency_raw.npy](frequency_raw.npy) 为本次未改动的频率，[ac_response.npz](ac_response.npz) 为本次 H，实部和虚部形状均为 (1,1201) |
| 代码和图 | [代码目录](code/) 内含接口原件、采集与分析脚本。[图表目录](figures/) 内含幅频、展开相频、三种误差和工作点表 |

**区分同名文件。** 根目录 `response.csv` 和 `dc.tsv` 是 Linux 本次返回的原始字节。`evidence/historical/` 只存历史参考。不要把同名文件合并到同一层。新四路电压及 Linux 本地执行日志未通过原接口回传。

## 本地复算

从本目录运行以下命令。校验程序先核验 SHA256，再在临时目录中离线复算，结束后仅清理自身的临时副本。原环境为 Windows Python 3.13.13、NumPy 2.4.6，绘图使用 Matplotlib 3.10.9 和 Microsoft YaHei。跨平台的浮点库可能给出不同的末位相位残差。

```powershell
python -B code/verify.py
```

要保留复算表格与绘图，可选择尚不存在的输出目录。只需表格时省略 `--plots`，只依赖 Python 和 NumPy。

```powershell
python -B code/analyze.py --out ../offline-check --plots
```

`code/ctle_vm.py` 是实测接口副本，分析程序只调用其中的 `read_response`。`code/capture.py` 和 `code/snapshot.py` 留作审计，不用于重新采集。`SHA256SUMS.txt` 覆盖本目录内除清单自身和 Python 缓存以外的文件。近零工作点相对误差、总平方误差为零的频点贡献率留空，含义为不适用。
