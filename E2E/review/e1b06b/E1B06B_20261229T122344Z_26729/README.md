# E1-B-06B 独立复核

打开 final_report.html，浏览器可以断网。报告里 05_003_00 表示 05 轨迹 003 第 0 步，004 与 006 等均按相同规则。04C 与 05 的第 0 步共用作业。主表用 receiver=R2、cohort=test、snr=20 查看 20 dB 正式结果，clean 表示无噪声，confirm 是独立确认。R1 是全窗口联合连续搜索，另在历史相位表比较 R1-local。语言环境需 UTF-8，读 CSV 建议指定 dtype={'design':str,'snr':str} 和 float_precision='round_trip'。

## 无需原仓库的复核

在 review 批次中运行下列命令。验证需要 Python、NumPy、SciPy、pandas、Numba，绘图另需 Matplotlib 与微软雅黑、Noto Sans CJK SC 等中文字体。具体版本见 experiment_manifest.json。

    python -B recompute.py
    python -B figures.py --output 新的绘图目录

复核脚本验证文件摘要，从 60 个入选 AC 响应和码型恢复历史谱，独立重算 1024 个历史期望 MSE 点及增益，按重复重新汇总 2084 行主表与 104 行追加结果，复核各组 MSE 降幅和长测验收。另用独立逐符号控制实现重建 59 个闭环试次，包含全部未通过试次。核对完整整数相位字摘要、整数对齐和判决错误。其余试次在精简目录只复核统计。完整重跑依赖 E2E 原始环境和历史数据。独立脚本不检查所有眼宽或所有随机闭环样点。

## 原仓库重跑

在 E2E 根目录用 PowerShell 执行。先检查现有批次，若需完整重跑再执行第二段。

    $py = '.\.venv\Scripts\python.exe'
    & $py -B e1b06b.py verify --run E1B06B_20261229T122344Z_26729

    & $py -B e1b06b.py init
    $id = '替换成 init 打印的新编号'
    foreach ($stage in 'plan','baseline','phase','build','develop','freeze','acquisition','frequency','noisy','matrix','analysis','validation','report','verify') {
        & $py -B e1b06b.py $stage --run $id
        if ($LASTEXITCODE -ne 0) { break }
    }

init 总是新建，独立重试可在 init 加 --parent 和原编号。断点恢复使用同一编号从第一个未封存阶段继续。程序按阶段拒绝覆盖并核查源码、输入、上阶段摘要和分片。不要用 Python -O。封存后改代码需新批次。命令及报错保存在 runs 同编号的 commands.log。历史回归测试使用 05 的离线安装快照，未调用任何仿真服务。

## 代码及数据路线

- audit.py 和 protocol.py 锁定版本。baseline.py 严格重放历史码型，receiver.py 做联合连续搜索，interpolation.py 供采样调度和独立参考检查。
- signals.py 从符号、白噪声及历史复数传函生成信号。controller.py 仅接触采样、判决、反馈状态，cdr.py 管理自由时钟和定时读取。metrics.py 在闭环结束后才接触真值。scoring.py 分期计分和轨迹回放。
- tests.py 检查理想环路，development.py 在开发数据选择并冻结参数。simulation.py 生成长程与全矩阵数据。analysis.py、diagnostics.py、validation.py 汇总和复核。figures.py 与 report.py 输出图表报告。
- runs/e1b06b/本编号/pieces 下，acquisition 是零偏长测，frequency 为非零长测，noisy 为八个代表点短测，matrix 为其余点短测，extra 为第 8–31 次追加。每路 trials.csv 保存全部指标，长测 votes.npy 每块一个有符号净票，按 trace_index.csv 索引。由配置和净票可重建整段时钟，traces.csv 为部分抽取的时序。未保存大规模全尺寸波形。短测需按种子重放。收据为 review_receipt.json。pending 及 preview、independent 前缀工作目录属于调试或核验副本。
- per_draw.csv 与 additional_draws.csv 按发送种子和噪声重复聚合初相。追加表含最初 8 次，不能与主表相加。clock_traces.csv 的 seed 为 62011、rep 为 0。零偏长测各初相和正负频偏初相 0 部分抽取。eye_source.csv 使用正式 62011、rep 0、20 dB、初相 0。图和数据见 figure_sources.csv。所有上传建议见 upload_manifest.csv。

