# E1-INFRA-02 独立复核

[阅读中文报告](report.md) · [验收摘要](experiment_summary.json) · [校验清单](checksums.sha256)

本目录可整体复制后脱离项目和 Linux 复算。根目录 AC、DC、OP 均来自 24 份本次回执，历史参考独立存放。实验已经结束，复核不需要开启监听程序。

## 先检查身份，再检查数值

1. 对照 [候选映射](candidate_mapping.csv)、[参数对照](parameter_comparison.csv)、[网表摘要](deck_hash_comparison.csv) 与 [执行记录](simulation_status.csv)。sample_id 等于 simulation_uid，seq 是本次提交顺序。
2. [evidence](evidence/) 下的每个候选目录含 request.json、running.json、result.json、response.csv、dc.tsv 和 state.json。前五项为原始文件，最后一项含 Windows 观测时刻、任务状态与摘要。目录同层有探测、先导、预算归零、配置、启动脚本测试和隔离恢复测试记录。
3. [reference](evidence/reference/) 存历史 AC 矩阵、标准频率、历史原始频率、工作点与身份表。历史四路 TSV 的原路径和 SHA256 见 [输入清单](input_inventory.csv)。历史原始 PSF、完整 PDK 和许可证均不在内。
4. [逐样本误差](frequency_error_per_sample.csv)、[全量及分组](frequency_error_summary.csv)、[工作点](op_comparison.csv)、[异常分析](anomaly_analysis.csv)、[留一影响](sample_influence.csv)和 [Top 10](top10_errors.csv) 提供独立评价。平方和为零的贡献率、近零参考值的相对误差留空。
5. [幅频矩阵](cross_rmse_matrix.csv) 与 [复数矩阵](cross_complex_matrix.csv) 均为新样本行、历史样本列。[最近与次近匹配](cross_matches.csv) 可逐项核查。
6. [分项时间](timing_per_sample.csv)、[计时统计](timing_summary.csv) 与 [串行外推](serial_estimates.csv) 区分单任务时间、等待及两阶段间隔。

## 离线验证

在本目录运行，建议使用 Python 3.13 和 NumPy 2.4.6。校验程序会核对本目录摘要，在独立临时目录重算表格及数组，另用向量范数核查两个矩阵的 1152 个值。跨平台浮点库可能影响相位末位和输出字节。

```powershell
python -B code/verify.py
```

要额外保留复算结果及图片，可另选一个尚不存在的输出目录。绘图依赖 Matplotlib 和中文字体，省略 --plots 可单独复算数据。

```powershell
python -B code/analyze.py --out ../offline-check --plots
```

`code/ctle_vm.py` 为实测版本快照，离线分析只使用 read_response。采集程序及其离线测试副本仅供审阅，采集需要原项目布局。新启动脚本尚未在真实 Linux 上执行。清单不包含自身和解释器缓存。

## 图表

[幅频 RMSE](figures/01_gain_rmse.png) · [相位 RMSE](figures/02_phase_rmse.png) · [幅频矩阵](figures/03_gain_cross.png) · [复数矩阵](figures/04_complex_cross.png) · [任务耗时](figures/05_durations.png) · [耗时分解](figures/06_stages.png) · [趋势](figures/07_trend.png) · [幅频叠图](figures/08_gain_overlay.png) · [相频叠图](figures/09_phase_overlay.png) · [工作点表](figures/10_op_summary.png)
