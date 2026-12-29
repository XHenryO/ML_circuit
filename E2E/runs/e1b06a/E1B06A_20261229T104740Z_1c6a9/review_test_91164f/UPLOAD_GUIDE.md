# 建议上传清单

本次仅保存在本地。后续按仓库 AGENTS.md 检查内容后，可选以下文件。目录均相对 E2E。

## 代码和资料

- configs/e1b06a/formal.json
- docs/e1b06a/noise_model_definition.md
- docs/e1b06a/protocol.md
- docs/e1b06a/README.md
- e1b06a.py
- src/e2e/e1b06a/__init__.py
- src/e2e/e1b06a/analysis.py
- src/e2e/e1b06a/audit.py
- src/e2e/e1b06a/baseline.py
- src/e2e/e1b06a/common.py
- src/e2e/e1b06a/evaluate.py
- src/e2e/e1b06a/figures.py
- src/e2e/e1b06a/monte.py
- src/e2e/e1b06a/noise.py
- src/e2e/e1b06a/page.html
- src/e2e/e1b06a/recompute.py
- src/e2e/e1b06a/report.py
- src/e2e/e1b06a/validation.py
- tests/check_06a_report.js
- tests/test_e1b06a.py
- tests/test_e1b06a_results.py

## 本批次审查资料

保留 review/e1b06a/E1B06A_20261229T104740Z_1c6a9/ 下列文件的相对结构。输入 AC 表仅保留 86 个唯一作业的必要差分复数频响，用于独立复算。传递函数表是参考点的预测结果。通信主表与各码型表仅保留已验位置的汇总，逐次随机明细在 runs。按 FILES.csv 的 review 类筛选，再加 FILES.csv 和 checksums.sha256。保留 .gitattributes 以免换行转换影响校验。

- .gitattributes
- FILES.csv
- README.md
- UPLOAD_GUIDE.md
- ac_compact.csv
- analytical_ber_validation.csv
- analytical_vs_monte_carlo.csv
- best_checkpoint_by_snr.csv
- case001_002_analysis.csv
- case003_analysis.csv
- case004_006_analysis.csv
- case005_analysis.csv
- checksums.sha256
- circuit_index.csv
- communication_metrics.csv
- crossing_mc.csv
- crossing_snr.csv
- experiment_manifest.json
- eye_source.csv
- feature_association.csv
- feature_tradeoff.csv
- figure_sources.csv
- figures.py
- figures/fig01.png
- figures/fig02.png
- figures/fig03.png
- figures/fig04.png
- figures/fig05.png
- figures/fig06.png
- figures/fig07.png
- figures/fig08.png
- figures/fig09.png
- figures/fig10.png
- figures/fig11.png
- figures/fig12.png
- figures/fig13.png
- figures/fig14.png
- figures/fig15.png
- figures/fig16.png
- figures/fig17.png
- figures/fig18.png
- figures/fig19.png
- figures/fig20.png
- figures/fig21.png
- figures/fig22.png
- figures/fig23.png
- figures/fig24.png
- figures/fig25.png
- figures/fig26.png
- figures/fig27.png
- figures/fig28.png
- figures/fig29.png
- figures/fig30.png
- figures/fig31.png
- figures/fig32.png
- figures/fig33.png
- figures/fig34.png
- final_report.html
- final_report.md
- focus_counts.csv
- focus_seeds.csv
- gradient_probe.csv
- ideal_awgn.csv
- input_audit.csv
- input_audit.md
- leave_one_out.csv
- level_distributions.csv
- local_only.json
- model_transfer_function.csv
- noise_autocorrelation.csv
- noise_bandwidth.csv
- noise_example.csv
- noise_histogram.csv
- noise_model_definition.md
- noise_psd_validation.csv
- noise_seeds.csv
- noise_validation.csv
- outlier_analysis.csv
- output_psd.csv
- paired_04c_05_comparison.csv
- paired_group_mc.csv
- per_seed_metrics.csv
- protocol.md
- pytest.log
- ranking_by_snr.csv
- ranking_reversal.csv
- receiver_comparison.csv
- recheck.json
- recompute.py
- resolved_config.json
- scale_invariance.csv
- selected_parameters.csv
- snr_sensitivity.csv
- snr_validation.csv
- source_manifest.csv
- summary_regular_difficult_full.csv
- surrogate_noise_accuracy.csv
- surrogate_summary.csv
- timing_sensitivity.csv
- validation.md
- validation_summary.csv

## 仅本地保留

- trajectory_p1.csv
- focus_moments.csv
- clean_regression.csv
- independent_recheck.csv
- receiver_calibration.csv
- noise_power_metrics.csv
- inputs.json
- commands.log

完整 P1 逐步数据只用于本地重绘图 19、32。精简版保留所有图像与源数据摘要，通过 python -B recompute.py 校验已交付文件、重算主要指标。允许缺省的项目严格以 local_only.json 为限。

不上传 runs、模型权重、逐轮优化明细、逐批训练记录、大型中间数据、原始作业目录、.npz、临时文件、缓存、虚拟环境及仓库排除的 UniSize Step 3 正则化扫描内容。发布前再次检查已跟踪、暂存、待推送内容与压缩包，避免带入无关文件和授权材料。