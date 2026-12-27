# E1-B-01 · 独立复核

运行 run_20261227T142710_073828Z。先读 [中文报告](report.md) 或在本地打开 [HTML 版](report.html)。图表使用相对路径，请保留目录结构。[输入核查](input_audit.md)和 [运行清单](run_manifest.json)记录原始数据、冻结模型和代码来源。

## 独立复算

在本目录运行 **python -I -B recompute.py**。需 Python 3.11 及以上并已安装 NumPy、pandas。程序仅使用本目录内文件，无需模型、GPU 或全量原始数据。复核 SHA256、UID、历史幅频、误差分解、主指标分位数、合并值、异常贡献率与留一法、极零点、代表曲线。只凭此包不能重建全部频点的预测，完整复现实验请使用实验根目录的 run.py 和原项目。

## 文件导航

- per_sample_metrics.csv 含全量 20000 个完整 UID。uid 是跨表键，sample_id 是图中短名。取 split=test 即开发测试，numeric_op_pass 是历史工作点标签，difficulty 沿用历史 C0。不同拓扑特有参数的空列不适用。
- summary_by_*.csv 和 summary_regular_difficult_full.csv 为分组分位数及合并值。complex_nrmse 无量纲，complex_pct 为百分数，mag 为 dB，phase 为度，delay 为 ps。逐设计单点差为预测减参考，汇总使用绝对值。频率为 Hz。near28 是最近原始网格点。
- outlier_analysis.csv 含 All 和 test 的 4 项主指标。share 与 pooled_share 分别以指标平方与原始误差能量为分母口径，loo 为去掉一例的均值。worst_samples.csv 是各组前十。sensitivity.csv 列出保留与去除单例对照。complex_error_decomposition.csv 的占比均为 0 到 1。
- pole_zero_metrics.csv 的每个根用 [实部,虚部] 记录，单位 rad/s。root_recheck.csv 专查极高频和近消。delay_diagnostics.csv 含全量差分、解析及减采样对照。
- selected.csv 每个选择原因一行，重复 UID 共用一张图。representatives/ 中 CSV 给出代表性设计的实部和虚部。figures/ 含 57 张图。
- FILES.csv 列出内容文件、字节数及上传建议，自身由 checksums.sha256 校验。散列使用原始字节，换行不转换。

## GitHub 审核范围

可上传本目录全部文件及子目录，唯一例外为本地冗余二进制 representative_responses.npz。它与 representatives/ 数据等价，复核脚本仅在文件存在时检验其散列和内容。保留 .gitattributes，避免换行转换。实验根目录的 README.md、INDEX.md、run.py、configs/、src/、tests/ 和 .gitattributes 可一起提供。排除 runs/、缓存、权重、所有 NPZ 及原始大数据。此次未提交或推送。
