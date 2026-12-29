# CTLE-IND 前端带限高斯噪声研究

首先打开 final_report.html。报告、页面查询、图片均在本地。主结果采用正式三条码型、P3、RX0，取 50 步终点，其他结果单列。P3 由已存晶体管级 AC 在离线链路重建，全部新增随机实验与解析计算均为软件评价。

## 独立复核

审查目录中使用 Python 3、NumPy 2、SciPy、pandas 运行 python -B recompute.py。该脚本验证文件、输入参考功率、P1/P2/P3 复数传递、接收校准、解析值、按码型汇总的随机计数及主表，不需要原仓库或网络。ac_compact.csv 只保存 86 组唯一差分频响的必要三列和 ID，model_transfer_function.csv 是检查点的无量纲 s/56e9 多项式。重新绘图使用 python -B figures.py --output 新目录，需 Matplotlib 和中文字体，图 19、32 还需要本地完整轨迹数据。精简副本缺少该文件时会跳过这两张图，其余 32 张仍可重绘。

## 在 E2E 重现全流程

已封存批次只需核查，在 E2E 目录的 PowerShell 执行以下命令。

    & .\.venv\Scripts\python.exe -B e1b06a.py verify --run E1B06A_20261229T104740Z_1c6a9

如需完整重新运行，使用原有 .venv、Node.js、已审计的源文件和历史输入。运行编号由 init 新建，后续将示例编号换为实际打印的编号。已完成的阶段均受保护。若中断，原编号从第一个未封存阶段继续，保留旧日志。MC 按候选与路径分片，校验实现摘要和输入后才可复用。

    $py = '.\\.venv\\Scripts\\python.exe'
    & $py -B e1b06a.py init
    $id = '填入新建编号'
    & $py -B e1b06a.py baseline --run $id
    & $py -B e1b06a.py analytic --run $id
    & $py -B e1b06a.py mc --run $id
    & $py -B e1b06a.py analysis --run $id
    & $py -B e1b06a.py validation --run $id
    & $py -B e1b06a.py report --run $id
    & $py -B e1b06a.py verify --run $id

代码流程从 src/e2e/e1b06a/audit.py 核对历史输入开始。common.py 复用 04C waveform 和 05 C_TG。noise.py 处理 PSD、无噪声及统计校准和条件 BER。baseline.py 校验带宽、统计、PAM4 与尺度不变性。evaluate.py 走解析路径，monte.py 生成时域随机判决。analysis.py 先验证两种方法和异常影响，再配对、排名、反转与特征分析。validation.py 包含追加随机验证和回归测试。report.py、figures.py 生成最终研究材料。

## 表格定位

读取 CSV 指定 dtype={'design':str,'snr':str}、low_memory=False 和 float_precision='round_trip'。design 是 04C 或 05。snr 的 clean 指 +∞。test、confirm、fresh 分别是 405、406、407 系列，fresh 沿用旧字段，均为历史已用流。cohort 内每个码型 16,384 符号、32,768 bit。

通信表以 design、slot、iteration、path、rx、snr、cohort 定位。per_seed_metrics.csv 再分发送 seed。精确逐次记录在 runs 同编号的 mc/random_P1.csv、random_P2.csv、random_P3.csv，rep 从 0 开始。按上述键连接 receiver_calibration、circuit_index 和 analytic/analytical_seed.csv 即可恢复各次解析值、输入标尺及工作点。input_ms、output_ms 是有效全相位噪声均方，sample_ms 是实际判决相位的噪声均方，后者乘 gain² 得校正噪声方差估计。主 MC 和追加 128 次的基数分开，追加结果包含原 32 次。
