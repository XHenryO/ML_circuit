# MC-CPLX-01 · 复核目录

运行 mc_20261227T160758_297245Z。可直接阅读 [中文报告](report.md)，或将本目录保留在本地，打开 [离线网页](report.html)。[选择协议](model_selection_protocol.md)和 [冻结记录](frozen.json)区分验证选模与历史开发测试评价。[接口说明](model_contract.md)描述候选加载和升幂分式。

在本目录运行 **python -I -B recompute.py**。需要 Python ≥3.11、NumPy、pandas。可离线检查散列、分位数、能量分解、配对改善、Top K、留一、极点、入选记录和代表曲线。仅凭统计复核包无法重新训练或重建全部原始频响。

- per_sample_metrics/ 每拓扑每组一份 CSV，共 150000 行。主键为拓扑、组、uid。各组每条设计只取 seed 42，V1 记 0。A2 的 seed 43 复跑与主结果逐轮一致，另存 replicate.csv。full 为 100 kHz–100 GHz，link 为 1–60 GHz，core 为 10–40 GHz。幅频单位 dB，相位度，时延 ps，complex_pct 为百分数，complex_nrmse 无量纲。带符号误差是预测减参考。28 指最近点，interp28 指双方实虚部按频率插值。
- frequency_error_statistics/ 和 pole_zero_metrics/ 中单表 gzip 压缩，可用 pandas.read_csv 直接读取，保留 12 位有效数字。复根的实虚部单位 rad/s。逐频表是各频率的跨设计统计，实部、虚部、复数的单位 V/V。原精度详细表在本地 runs/mc_20261227T160758_297245Z/detailed/。复数和实虚部各自的逐样本 RMSE、MAE 等见相应本地明细与本包汇总。
- outlier_analysis.csv 保留单项贡献超过 1% 或触发极端判据的行。share 为逐设计误差平方占比，raw_share 为原始残差平方总量占比。全集及历史测试全部逐行留一在本地 detailed/outlier_analysis/，复核可由逐样本表重算。case_comparison.csv 含具体极端样本，各组同 UID 并排复核时先按 scope 过滤。
- histories/ 包含每次正式拟合独立记录。训练总损失按本组定义。全部组概览见 training_summary.csv，最终四个选中运行号在 selected_models/registry.json。参数变化表只给出对 V1 的差值。模型近抵消诊断中的 model_cancel_ratio 是基于简化单路跨导的代理量，正文始终按历史 cancel_ratio 固定分组。
- representatives/ 提供与本地 NPZ 等价的四条复数曲线，真实 UID 与入选原因见 representative_index.csv。figures/ 中联合图、消融图和所有分拓扑子图由 report.md 链接。新旧曲线很接近时请看误差子图。
- 本地保留全部内容。按仓库上传策略，FILES.csv 的 local_only=True 行不列入默认上传，包括 NPZ、逐轮记录、模型系数及相关嵌套校验表。其余内容连同 FILES.csv 和 checksums.sha256 可用于 GitHub 统计审核，保留 .gitattributes 避免换行转换。仅统计审核版无权重、无逐轮复选，仍可复算候选排名。完整复现需原工程、原数据及历史初始化日志。未自动提交、推送或打包 ZIP。
