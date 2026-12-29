# 验收记录

复核目录的 recompute.py 可脱离仓库运行。SHA-256 核对本地文件或允许缺少 optional_local.json 明确列出的本地文件。原始模式额外传 --raw 和依次为 04B、04C、05 的三个 spectre/raw 目录。复算使用 SciPy 部分分式独立积分矩形保持，重建 P1；P2、P3 用正频率谐波、UI 折叠、共轭恢复，100 GHz 截止、80–100 GHz 余弦平方渐消，DC 取首点实部。重新生成 Gray 符号并校验摘要；分别用一列和两列最小二乘重搜。直接从比特重判，独立分位数和门限余量复核三眼，抽头前后各 24 UI。检查收据、哈希、供电电流、MOS、差分端口、1201 点复数频响、A/B/C 分解及 MSE 均值。精简版不含原始端口时只能复核收据与导出数据。

共 10764 条，容差为主要指标 1e−8、模型频响 1e−10、差分端口 1e−12、功耗 1e−14 W，所有整数误码和时刻索引严格一致。原始模式最大绝对差如下。

| 指标 | 最大绝对差 |
| --- | --- |
| mse_abs | 7.072e-14 |
| eh_abs | 6.126e-13 |
| ew_abs | 0 |
| interp_abs | 1.76e-14 |
| isi_abs | 1.527e-14 |
| gain_abs | 6.994e-14 |
| bias_abs | 4.712e-15 |
| main_abs | 2.953e-14 |
| rms_abs | 1.181e-13 |
| power_abs | 4.337e-19 |
| frequency_abs | 0 |

所有表格由对应 CSV 直接生成，report_tables.json 保存标题、源文件和表格摘要。图片由 figure_sources.csv 列出自身和输入摘要。复核两版报告的图像、索引、HTML 135 种查询与收据链接。读 CSV 请指定 design 为字符串并禁用分块类型推断，避免 05 被转换为整数。正式摘要已在完整复算后生成。

在 E2E 使用下列环境运行全量离线测试，C 的历史技能来自同摘要存档。前置 71 项，最终 74 项。运行日志见 pytest_preflight.log 和 pytest_final.log。

    $env:E1B04A_RUN='E1B04A-20261228T101842Z-836aa'
    $env:E1B04B_RUN='E1B04B_20261229T020132Z_1b5d3'
    $env:E1B04C_RUN='E1B04C_20261229T035351Z_44cd8'
    $env:E1B05_RUN='E1B05_20261229T080957Z_8c300'
    $env:CHECK_C_OUTPUT='yes'
    $env:CHECK_05_OUTPUT='yes'
    $env:PYTHONPATH="$PWD\src"
    .\.venv\Scripts\python.exe -B -m pytest -q -p e2e.e1b05.historical_tests

执行期间首次初始化把不同盘符的技能路径当作仓库相对路径，未进入正式运行。改为单独的 skill_hashes.json。正式批第一次预检遇到服务忙，未提交。分析阶段修正同名采样索引列，独立复算阶段修正分块读取时的设计编号类型。上述重试未修改任何优化状态、接收机定义或实仿输入输出。