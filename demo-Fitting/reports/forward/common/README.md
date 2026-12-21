# MODEL-C-THREE-AB-01

本地目录 D:\git_ML_circuit\demo-ModelC-Step2。中文对照见 [summary/report.md](summary/report.md)。三个研究目录分别为 [CTLE-IND](CTLE-IND/report.md)、[CTLE-RC](CTLE-RC/report.md)、[CTLE-Path](CTLE-Path/report.md)。本地另有自包含 HTML。原 SD-CTLE 目录只读。

## 直接复核

在已安装 NumPy、PyTorch 的环境，解压后从本目录执行 python verify.py。完整本地命令如下。

~~~powershell
Set-Location D:\git_ML_circuit\demo-ModelC-Step2
$py = '..\demo\.venv\Scripts\python.exe'
& $py verify.py
& $py CTLE-IND\example.py
& $py CTLE-RC\example.py
& $py CTLE-Path\example.py
~~~

程序核对复核包 SHA-256、频率、UID 及 200 点真值与预测。每个新拓扑重新计算冻结 C6 的 500 条开发测试全部 1201 点和各频段，按已保存逐条误差复算正式 C0、C1、C6 的三划分五频段，共 135 行，输出 recomputed.csv。SD 从历史数组核对 200 点、双达标和已存逐条误差，不运行旧模型。独立复数节点矩阵对全部新设计的本地交叉验证在 checks.py，结果见每个 tests.json。

- 每个 review 子目录的 inputs.csv 按 UID 附 SI 输入、OP、难度和全带/核心/200 点 RMSE。grid200.csv 下标从零起，列 db_0 到 db_199 按该表顺序。truth200、pred200、truth1201 分片每份 25 条，文件名数字为首行零基位置。uid_*.csv 按每份 250 行保存新拓扑全划分逐条结果。本地 per_uid.csv 是未分片版。SD 文本在 summary/SD-CTLE/review。
- 公共数学实现为 forward.py。单独部署只需这个文件和对应 CTLE-*/coefficients.json。接口 forward_ind、forward_rc、forward_path 均支持正的 SI 输入及任意带内 Hz 频率向量，返回 float64 dB 矩阵。字段顺序见各 coefficients.json 的 inputs。各模型参数独立，无运行时数据依赖。
- 本地 curves_*.npz 保存全频率真值 y、预测 C0/C1/C6、f、idx、x、uid、passed、group、difficult、lo、hi。project200_*.npz 保存对应子网格。历史 SD 保存在原目录。轻量包排除 NPZ、缓存、原始 OP、逐迭代记录与重复嵌图的 HTML。保留 progress.csv、候选和系数、冻结哈希、各项统计与程序。解压后请保留目录布局，Git 可直接查看 CSV。SHA256SUMS.txt 用于核验包内文件原始字节。冻结文件中的缓存哈希仅用于本地原始运行。

## 在新目录重放

依赖原始 demo/dataset 以及生成历史对照用的 demo-ModelC。环境为 Windows 的 demo/.venv，版本见 requirements.txt 和 audit_complete.json。请勿在发布包内覆盖冻结结果。各阶段正式计算命令由 run.ps1 汇集。实际探索按 0–4、5、6、Path 7 分批，等价于顺序运行。完整重放参考如下。

~~~powershell
Set-Location D:\git_ML_circuit
$dst = 'demo-ModelC-Step2-replay-' + (Get-Date -Format yyyyMMdd-HHmmss)
New-Item -ItemType Directory -Path $dst
Copy-Item -Path demo-ModelC-Step2\*.py,demo-ModelC-Step2\protocol.json,demo-ModelC-Step2\run.ps1,demo-ModelC-Step2\README.md,demo-ModelC-Step2\requirements.txt -Destination $dst
Set-Location $dst
$py = '..\demo\.venv\Scripts\python.exe'
foreach ($t in 'IND','RC','Path') {
    .\run.ps1 $t preflight
    .\run.ps1 $t fit
    .\run.ps1 $t evaluate
    .\run.ps1 $t check
    .\run.ps1 $t report
}
& $py export.py
& $py verify.py
& $py report.py
& $py summary.py
& $py package.py
~~~

data.py 按 UID 抽取训练缓存。fit.py 做内部候选比较。refit.py 生成五折 C0 和全训练候选。evaluate.py 的 select 及 test 阶段分别验证选型及冻结评价。checks.py 包含梯度、时延、物理极限、独立进程重载。diagnostics.py 做物理量与消融分析。plots.py、report.py、summary.py 在原冻结数据上生成图表和报告。报告中具体样本讨论、模型名称及数值解释针对本次冻结运行，重放后以当次 CSV 为准。实际重放不能作为独立新测试。若运行早期阶段中断可从相应入口恢复。原始样本、旧模型和数据划分均保持不变。


## 运行记录

2026-12-21 本地 11:22 开始核验，11:33 完成三次独立冻结评价，约 11:50 完成报告与打包。各目录 fit_records.json 汇集逐候选初值、先验、最终系数、实际训练数和 UID 哈希、迭代数、停止原因、计时与训练/留出误差，未打包逐迭代轨迹。计时以本机环境为准。正式评价只比较 C0、C1 和入选 C6，其他候选仅作内部比较或验证选型。输入列的长度、电容、电感、电流一律用 m、F、H、A，电阻用 Ω。

正式模型逐 UID 统计中，full、core、low、high、p200 分别表示全带、核心、低频、高频和项目 200 点。share 是该 UID 在同模型同划分的平方误差份额，drop 是去除它后均值下降量。异常与困难样本原样保留，数据无对外上传。建议解压到独立目录使用，.gitattributes 仅在复核包中为保留哈希字节与避免 CSV 走 LFS 设置。
