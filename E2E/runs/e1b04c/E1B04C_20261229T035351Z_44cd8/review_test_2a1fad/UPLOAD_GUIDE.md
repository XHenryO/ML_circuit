# E1-B-04C GitHub 后续审查清单

本轮未运行 git add、commit 或 push。以下文件名以本复核目录为根。保持目录结构和原始字节。FILES.csv 提供逐文件分类。请不要把整个 runs 或工作区提交。

## A　本轮建议必须提交

相对于仓库根，包括 E2E/e1b04c.py、E2E/configs/e1b04c/、E2E/docs/e1b04c/、E2E/src/e2e/e1b04c/ 中的源码、E2E/tests/test_e1b04c.py、E2E/tests/test_e1b04c_results.py 和 E2E/tests/check_04c_report.js。复用的父阶段代码在 source_manifest.csv 中列出。若远端没有相应依赖，可按文件内容补充前序源代码和配置，不上传模型和训练过程。

本复核目录全部 figures/*.png 和 spectre_receipts/*.json，以及 UPLOAD_GUIDE.md、FILES.csv、checksums.sha256 与下列文件。务必保留两份 17 位精度复频响 CSV 及独立复算入口。无需 NPZ 或 NPY。

- .gitattributes
- A005_S015.json
- ac0.json
- automation.md
- bandlimited_comparison.csv
- boundary_analysis.csv
- candidate_mapping.csv
- case004_006_comparison.csv
- case005_analysis.csv
- checkpoint_manifest.json
- checkpoint_parameters.csv
- checkpoint_prediction_metrics.csv
- checkpoint_selection.csv
- communication_metrics.csv
- continuation_check.csv
- convergence_summary.csv
- early_stopping_analysis.csv
- early_stopping_summary.csv
- environment.json
- error_associations.csv
- experiment_manifest.json
- eye_samples.csv
- final_comparison.csv
- final_report.html
- final_report.md
- frequency_comparison.csv
- gradient_transfer.csv
- gradient_validation.csv
- independent_recheck.csv
- independent_seed_comparison.csv
- initial_candidates.csv
- input_audit.md
- iteration_improvement.csv
- jobs.json
- leave_one_out.csv
- ledger.json
- model_c_frequency.csv
- model_c_mse_matrix.csv
- model_registry.json
- optimization_summary.csv
- outlier_analysis.csv
- parent_run_manifest.json
- pareto_candidates.csv
- per_seed_metrics.csv
- power_op_summary.csv
- protocol.md
- rank_agreement.csv
- README.md
- receiver_comparison.csv
- receiver_history.csv
- receiver_sensitivity.csv
- receiver_settings.csv
- recompute.py
- resolved_config.json
- spectre_frequency.csv
- spectre_job_manifest.csv
- spectre_mos_op.csv
- spectre_mse_matrix.csv
- spectre_op_data.csv
- spectre_parameters.csv
- spectre_status.csv
- spectre_validation.csv
- summary_regular_difficult_full.csv
- surrogate_error.csv
- validation.md

## B　建议配套提交

- approved.json
- browser_test.log
- client_commands.json
- commands.log
- evidence.json
- final_health.json
- health.json
- history_differences.csv
- initial_health.json
- inputs.json
- pytest_final.log
- pytest_preflight.log
- recheck.json
- source_manifest.csv

这些小型文件用于审计、复现及原始指纹比对。A 与 B 一并保留可直接核对本地清单。命令日志可能涉及本机路径，发布前检查路径信息。如需去标识化或裁减辅助记录，制作单独的发布副本并重建对应校验清单，不得覆盖本地原件。

## C　默认仅本地保留

- convergence_analysis.csv
- gradient_history.csv
- optimization_attempts.csv
- optimization_trajectory.csv
- parameter_history.csv
- trajectory_prediction_metrics.csv

这些逐轮明细用于本地完整审查。省略时独立 recompute.py 仍可从全部 46 点复算。HTML 的逐步模式预测是报告显示数据。仅当专项审查需要且用户专门确认时再加入逐轮明细。真实原始端口、每任务完整导出、CLI 日志、模型权重、大型中间结果、临时目录和缓存留在本机。

## D　不得发布的材料

不发布 PDK、授权文件、凭据、虚拟机账户信息、共享队列与任何包含这些内容的归档。遵守根目录和 E2E 的 AGENTS.md。以后提交前审查已跟踪、暂存文件、历史待推送提交与压缩包，避免带入无关项目或被排除内容。
