# GitHub 后续审查清单

未执行暂存、提交或推送。以下均相对本复核目录，FILES.csv 的 category 列给出逐文件建议。保留原始字节和相对路径。本目录的 .gitattributes 避免 Git 自动转换文本换行。

## 必须随审查保留

- 两份无损文本频响 spectre_frequency.csv、model_c_frequency.csv 均含 30 × 1201 个频点，含 UID、任务 ID、迭代、双频轴、实部、虚部、幅度和相位。即使有二进制也保留 CSV。
- 30 份 spectre_receipts/*.json、20 张 figures/*.png、FILES.csv、checksums.sha256、UPLOAD_GUIDE.md 以及以下根级复核文件。

.gitattributes, approved.json, automation.md, bandlimited_comparison.csv, boundary_analysis.csv, candidate_mapping.csv, checkpoint_manifest.json, checkpoint_parameters.csv, checkpoint_prediction_metrics.csv, checkpoint_selection.csv, communication_metrics.csv, environment.json, error_associations.csv, experiment_manifest.json, eye_samples.csv, final_comparison.csv, final_health.json, final_report.html, final_report.md, frequency_comparison.csv, gradient_transfer.csv, gradient_validation.csv, historical_replay.csv, independent_recheck.csv, initial_candidates.csv, initial_health.json, input_audit.md, inputs.json, iteration_improvement.csv, jobs.json, ledger.json, model_c_frequency.csv, model_c_mse_matrix.csv, model_registry.json, model_replay.csv, optimization_replay.csv, optimization_summary.csv, outlier_analysis.csv, per_seed_metrics.csv, power_op_summary.csv, preselected.csv, protocol.md, README.md, receiver_comparison.csv, receiver_settings.csv, recompute.py, resolved_config.json, seed_changes.csv, source_manifest.csv, spectre_frequency.csv, spectre_job_manifest.csv, spectre_mos_op.csv, spectre_mse_matrix.csv, spectre_op_data.csv, spectre_parameters.csv, spectre_status.csv, spectre_validation.csv, summary_regular_difficult_full.csv, surrogate_error.csv, validation.md

- 按本实验要求，以下四个小型二进制已专门保留在待审查材料中，标为 retain_binary。frequency.npy, frequency_raw.npy, prediction_frequency.npz, spectre_ac_response.npz。仓库默认排除 NPZ，实际上传时按用户确认的例外范围筛选。只上传文本时，独立脚本支持缺少这四个文件。
- 源码在 E2E/e1b04b.py、E2E/src/e2e/e1b04b/、E2E/tests/test_e1b04b.py、E2E/configs/e1b04b/、E2E/docs/e1b04b/。若审查变更前的实际提交逻辑，可附本批 runs 下 submitted_code 的 bridge.py 与 test_e1b04b.py 快照。复用代码的版本以 inputs.json 为准。独立重算无需训练工程。
- 为使原始摘要可直接核对，建议一并上传下列小型辅助文件。若只取部分辅助文件，请另做上传子集字节与哈希清单，保留本地原清单。

## 建议上传的辅助记录

client_commands.json, commands.log, evidence.json, pytest.log。命令含本机路径，发布前检查个人路径信息。受理事件与原始结果指纹可辅助审计。

## 按默认策略留在本地

- 完整本地复核目录包含用户要求的逐步明细，按默认策略保留在本地。gradient_history.csv, optimization_attempts.csv, optimization_trajectory.csv, parameter_history.csv, trajectory_prediction_metrics.csv。摘要见 optimization_summary.csv、boundary_analysis.csv、final_comparison.csv 和两份 MSE 矩阵。
- 不上传 PDK、许可证、PSF、Worker 队列、虚拟环境、缓存、模型权重、逐批训练数据、全部 runs、临时草稿和历史无关数据。不上传打包夹带这些内容的压缩文件。不得改写既往实验。
- 实际上传前按仓库 AGENTS 核验范围、已跟踪文件、暂存区和待推送提交。复核上传的副本可在该目录执行 python -B recompute.py。该命令不发起新仿真。
