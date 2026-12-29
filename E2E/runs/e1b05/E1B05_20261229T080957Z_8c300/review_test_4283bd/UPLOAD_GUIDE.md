# GitHub 审查清单

尚未执行 git add、commit、push 或打包。保留本地所有文件与历史结果。

## 代码和文档

从仓库根选择 E2E/e1b05.py、E2E/configs/e1b05/formal.json、E2E/docs/e1b05/*.md、E2E/src/e2e/e1b05/*.py、E2E/tests/test_e1b05.py、E2E/tests/test_e1b05_results.py、E2E/tests/check_05_report.js。复用依赖见 source_manifest.csv。独立复算不依赖训练模型、自动化服务、原始 NPZ 或虚拟机。

## 本批复核目录

保留以下文件，另含本清单、FILES.csv、checksums.sha256、figures/*.png 和 spectre_receipts/{04C,05}/*.json。保持相对目录、编码和原始换行。收据仅列作业标识、数值条件和状态，发布前按仓库要求再检查本机路径等信息。

- .gitattributes
- README.md
- accuracy_summary.csv
- anchors.json
- approved.json
- automation.md
- boundary_analysis.csv
- browser_test.log
- calibration_gain_decomposition.csv
- candidate_mapping.csv
- case001_002_comparison.csv
- case003_analysis.csv
- case004_006_comparison.csv
- case005_analysis.csv
- checkpoint_ablation.csv
- checkpoint_manifest.json
- checkpoint_parameters.csv
- checkpoint_prediction_metrics.csv
- checkpoint_receivers.csv
- communication_metrics.csv
- cross_evaluation.csv
- direction_summary.csv
- environment.json
- experiment_manifest.json
- eye_samples.csv
- figure_sources.csv
- final_candidates.csv
- final_health.json
- final_report.html
- final_report.md
- frequency_comparison.csv
- gain_diagnostics.csv
- health.json
- historical_tg.csv
- independent_seed_comparison.csv
- initial_candidates.csv
- initial_health.json
- input_audit.md
- inputs.json
- iteration_improvement.csv
- jobs.json
- leave_one_out.csv
- ledger.json
- matched_power.csv
- model_c_frequency.csv
- model_transfer_function.csv
- optimization_summary.csv
- optional_local.json
- outlier_analysis.csv
- paired_04c_05_comparison.csv
- paired_group_summary.csv
- parameter_comparison.csv
- parent_run_manifest.json
- pareto_candidates.csv
- per_seed_metrics.csv
- power_op_summary.csv
- protocol.md
- pytest_final.log
- pytest_preflight.log
- rank_agreement.csv
- receiver_transfer.csv
- recheck.json
- recompute.py
- report_tables.json
- resolved_config.json
- skill_hashes.json
- source_manifest.csv
- spectre_frequency.csv
- spectre_job_manifest.csv
- spectre_mos_op.csv
- spectre_op_data.csv
- spectre_parameters.csv
- spectre_status.csv
- spectre_validation.csv
- summary_regular_difficult_full.csv
- surrogate_error.csv
- validation.md

## 仅留本地

- client_commands.json
- commands.log
- evidence.json
- gradient_directions.csv
- gradient_history.csv
- gradient_validation.csv
- historical_recheck.csv
- independent_recheck.csv
- initial_gradient.csv
- optimization_attempts.csv
- optimization_trajectory.csv
- parameter_history.csv
- preflight_log.md
- receiver_calibration.csv
- receiver_history.csv
- receiver_sensitivity.csv
- receiver_settings.csv
- receiver_switching.csv
- trajectory_prediction_metrics.csv
- trial_recheck.csv

精简后可用 checkpoint_receivers.csv 完成独立复算。完整时间序列图保留，相关明细 CSV 只在本地。FILES.csv 的 local 表示可省略，optional_local.json 供脚本核查。精简上传时用 python -B recompute.py 校验文件并复算，直接用整目录校验工具会列出已省略的本地项。

排除整个 runs、历史原始回传目录、所有权重、逐轮优化明细、训练批记录、.npz、临时文件、缓存和无关工程。不可发布 PDK、授权信息、私密凭据、虚拟机文件。上传前逐项检查内容、已跟踪和暂存文件、待推送提交及归档，遵循根 AGENTS.md。