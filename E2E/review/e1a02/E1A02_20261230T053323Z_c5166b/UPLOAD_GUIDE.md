# 本地复核与后续上传

本轮未上传、未提交、未压缩。只按 upload_files.txt 的逐文件清单选择本目录内容。清单含图表、汇总、端点、独立脚本、说明、输入身份、配对统计、校验值。保留目录层次与 .gitattributes，避免换行转换破坏校验。复核使用 python -B recheck.py --compact。完整本地清单含额外文件，精简目录使用 upload.sha256。

下列文件仅供本地使用。

- free_equalizer_trajectory.csv 和 inverse_fit_metrics.csv 为逐轮轨迹。
- inverse_fit_checkpoints.csv、selected_frequency_responses.csv、free_equalizer_poles_zeros.csv 和 high_frequency.csv 包括检查点或高密度诊断。上传改用 endpoint_fits、endpoint_responses、endpoint_poles_zeros、free_endpoints 对应的 CSV。原始图表来源记录保留完整本地文件名。
- history.log、pytest.log 和 checksums.sha256 为本地日志及完整目录的校验清单。

仓库源码另选 E2E/e1a02.py、E2E/configs/e1a02、E2E/docs/e1a02、E2E/src/e2e/e1a02 的 Python 源码和 E2E/tests/e1a02 的测试。不要上传 runs、缓存、权重、共享原始数组、逐次波形、逐次训练/拟合记录、NPZ 或历史扫描模型。不要更改旧实验。上传前按仓库策略核对已跟踪、暂存及待推送内容。
