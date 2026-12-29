# E1-B-04C · 独立复核

[交互式报告](final_report.html)　·　[Markdown](final_report.md)　·　[技术验收](validation.md)　·　[文件清单](FILES.csv)

正式运行 E1B04C_20261229T035351Z_44cd8，父运行 E1B04B_20261229T020132Z_1b5d3。工作目录为当前复核文件夹。可离线执行以下命令，无需安装 Cadence、模型权重、技能或访问原始仓库。Python 不使用 -O。科学计算依赖只有 NumPy、pandas 和 SciPy，测试版本见 environment.json。

    python -B recompute.py

本机还可以核对 46 组原始差分端口、DC 与收据摘要。先进入本复核目录后再运行下列命令。

    python -B recompute.py --old ../../../runs/e1b04b/E1B04B_20261229T020132Z_1b5d3/spectre/raw --new ../../../runs/e1b04c/E1B04C_20261229T035351Z_44cd8/spectre/raw

不带原始目录选项时，从 model_c_frequency.csv 和 spectre_frequency.csv 的完整复频响开始。每份表 55246 行。实部加 j 倍虚部，使用公共频轴 frequency_hz，原始频点在 frequency_raw_hz。导出 17 位有效数字，建议使用 pandas 的 float_precision='round_trip'。按 candidate_uid 和 job_id 关联。历史数据保留父运行身份，新增数据保留本轮身份。Worker 的内部 ID 另列。候选 A005_S015 指 005 第 15 步，优化状态属父轨迹，真实验证来自本批。

## 表格说明

- P1 为连续 M3，P2 为模型复频响的同带重建，P3 为 Spectre 复频响的独立参考。F 为模型起点冻结，R 为逐点校准，F_AC0 为 Spectre 起点冻结。正式测试 test 和新增 confirm 各三个种子。报告展示平均判决 MSE。独立重建的是 P2 和 P3，P1 读取已导出的预测结果比较。
- trajectory_prediction_metrics.csv 保留全 306 个模型状态的三模式、六种子表。checkpoint_prediction_metrics.csv 为已验证 46 点的 P1、P2 明细。per_seed_metrics.csv 仅为 P3。communication_metrics.csv 按组平均，total_errors 和 total_bits 为组内总数。原始波形是单位 PAM4 驱动的线性响应，不能据此直接推定芯片摆幅。
- iteration_improvement.csv 为主表。P3_pct0 和 P3_pct20 是相对起点和第 20 步的百分比下降，正数为改善。P1_delta 和 P3_delta 是减上一真实检查点值。transfer0 与 transfer20 为当前 P1−P3 减对应基准误差。pp0 和 pp20 为降幅百分点差。summary_regular_difficult_full.csv 的 intact 为未剔除，empty 表示空组。多种分组交叉，禁止叠加有效样本数。
- receiver_sensitivity.csv 对 005 分路径逐种子计算。按先变时间、再换增益、最后换偏置的顺序，三个 effect 为前值减后值，次序会影响分摊。isi_model、main_model、bias_model 是独立零均值等概 PAM4 的近似均方分解，符号方差为 5，不强求与有限序列精确相等。
- early_stopping_analysis.csv 中 verified 指建议步数是否恰有真实验证。未验证时 P3 和对应差值留空。汇总中的性能差只对有验证的起点取均值，请同时查看 verified 数量。保存次数是按调用计数的回顾估计。
- FILES.csv 记录内容文件的大小、SHA-256 和类别。checksums.sha256 另覆盖索引。二者自身的摘要和大小在运行目录的 review_receipt.json。保留原始字节和目录层级。上传取舍见 UPLOAD_GUIDE.md。

