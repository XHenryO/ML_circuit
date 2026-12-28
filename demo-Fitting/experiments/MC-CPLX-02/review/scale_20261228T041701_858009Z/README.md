# MC-CPLX-02　独立科研复核

本目录对应 scale_20261228T041701_858009Z。从 [中文报告](report.html) 开始，也可先看 [核心结论](executive_summary.md) 和 [上传说明](UPLOAD_GUIDE.md)。保持目录层次以显示图和链接。这里是开发测试，未执行盲测。

## 如何复算

Python 3.13、NumPy、pandas、PyTorch。独立脚本不依赖旧项目，也不需要重新拟合。请在本目录运行。第一种方式从逐设计结果与代表响应复算，第二种方式还会从正式原始数据复算 38000 组 V3 输出及每一组完整分母的极点。

~~~powershell
python -B recompute.py
python -B recompute.py --abc D:/git_ML_circuit/demo/dataset_4abc
~~~

复核使用 checksums.sha256 和 [FILES.csv](FILES.csv)。FILES 不包含自身和校验文件，校验文件另外覆盖 FILES。最终执行日志在实验根目录 manifests 下，独立于被校验文件。完整复核需要所有文件，任何精简公开副本均不能替代。

## 查找数据

- split_manifest.csv 的 uid 是完整身份，sample_id 仅方便展示。domain、split、numeric_op_pass、difficulty 定义评价集合。G2 / 各 G3 / G4 / 各 G5 列为训练集合，shared_OP 为共同先验。AB 和 C 的并集是 ABC。
- experiment_registry.csv 中每条记录都指明拓扑、训练组、协议、系数哈希和 qualified。evaluation_map.csv 将 key 映射到 alias。只有相同拓扑、系数逐字节相同才复用数值。标记为 False 的记录只用于研究。P1 和 P2 同轮时共享底层评价。
- per_sample_metrics/拓扑/alias.npz 与 pole_zero_metrics/拓扑/alias.npz 以 uid、names、data 存储。每个文件 9500 行，按 uid 与划分表连接。所有布尔检查在 data 中以 0/1 保存。无前缀为全带，low、mid、core、high、link、near28、interp28 为分带。complex_pct 为百分数，nrmse 为比值，频率 Hz，相位度，时延 ps，极点 rad/s。NaN 仅用于无截止点等不可定义的字段。frequency_error_statistics 为 ABC 测试集的逐频点统计。
- summary_by_* 和 summary_regular_difficult_full 以 model 标明协议，regions_*.csv 列出按采样组、阶段、边界、高压降、特殊区域及 OP 和难度交叉统计。additional_band_metrics.csv 给出分带辅助量的均值、绝对均值、P95 和有效数。阈值对应顺序见 [选轮与统计](model_selection_protocol.md)。
- outlier_summary、worst_samples 和 path_special_analysis 以 alias 为单位。outlier_analysis 列出 V1/V2/V3 上尾、严重退化、份额至少 1% 或历史跟踪的测试条目。代表样本原始波形按 sample_id 从 representative_responses.npz 取值，顺序 Spectre / V1 / V2 / V3。详细原始身份见 representative_index.csv。代表图中相位只为显示对齐 360 度整数圈。
- [最终模型](selected_models/registry.json) 提供 4 组 G4-P2，调用方式见 [接口](model_contract.md)。历史 V2 对照位于 MC-CPLX-01/review/mc_20261227T160758_297245Z/selected_models。histories 是训练与验证指标。全部逐轮系数及两协议 checkpoint 仅在实验根目录 runs/scale_20261228T041701_858009Z/拓扑/组名 下保留。
- source 为本次实现快照。全套训练和重新生成报告需要在原仓库目录结构下使用，旧版依赖见 experiment_manifest。报告中的解释、结论和摘要标题针对当前冻结运行，改动数据或配置后须重新核对，不能套用。
