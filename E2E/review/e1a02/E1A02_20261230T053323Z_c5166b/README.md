# E1-A-02-PILOT　E1A02_20261230T053323Z_c5166b

打开 [中文报告](final_report.html) 或 [一页摘要](figures/00_summary.png)。图片相对本目录引用，请保留 figures。原始运行在 E2E/runs/e1a02/E1A02_20261230T053323Z_c5166b，正式复核在 E2E/review/e1a02/E1A02_20261230T053323Z_c5166b。只读对照为 E1B06C03PILOT_20261230T040734Z_6d893a。slot=0 指公共自由均衡器，route2 文件只收录方案 C 的原始与最终值。

## 离线复核

在当前目录使用有 NumPy、pandas、SciPy 的 Python。完整本地目录用第一条，按上传清单保留的精简目录用第二条。

    python -B recheck.py
    python -B recheck.py --compact

完整校验清单为 checksums.sha256。精简清单为 upload.sha256，文件列表为 upload_files.txt。请保留文件字节和换行。运行时长秒数 active_sum 汇总所有 16 个阶段，staged_elapsed 含分段间隔，均止于报告阶段，不含发布与外部测试。

## 实际执行与恢复

在原仓库 E2E 下运行，原始分段命令及 UTC 时间见 history.log。直接复核当前运行用第一条。第二条按阶段哈希检查并恢复同一运行，已有阶段不会重新优化。第三条开启全新 ID 的独立复现实验，需本地原始依赖、共享包和封存的路线二结果。

    .\.venv\Scripts\python.exe -B e1a02.py --run E1A02_20261230T053323Z_c5166b --verify
    .\.venv\Scripts\python.exe -B e1a02.py --run E1A02_20261230T053323Z_c5166b --until 07_reports
    .\.venv\Scripts\python.exe -B e1a02.py
    .\.venv\Scripts\python.exe -B -m pytest -q

失败时保留工作目录与日志。断点粒度为完整阶段或单路拟合，未封存部分从该阶段起点重做。实验入口与数据流见 E2E/docs/e1a02/README.md。禁止据此把模型结果作为器件验证。
