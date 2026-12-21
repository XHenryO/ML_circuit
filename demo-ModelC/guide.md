## 复现与文件说明

本次运行目录为 D:\git_ML_circuit\demo-ModelC，使用相邻 demo 的 .venv。保留原仓库所有已暂存、未暂存和未跟踪内容，无提交、推送或项目数据上传。实际使用 Python 3.13.13、PyTorch 2.11.0+cu128、RTX 5070 Ti、CUDA 12.8 和 float64。环境及 Git 基点见 environment.json。原料哈希见 source_sha.json，冻结文件见 freeze.json，完整产物见 all_sha256.txt。每次拟合拥有独立 logs 文件，含初值、先验、最终系数、计时及迭代记录。history 每行依次为轮次、当前未加罚 MSE、总目标、阻尼、退回次数、步长范数。

### 只做六输入推理

仅需 forward.py、coefficients.json 和 PyTorch。传 [6] 或 [B,6]，返回 [B,F] dB。支持乱序带内频率。输入请直接使用双精度，传入已经量化的 float32 无法恢复原精度。

~~~python
from forward import forward
print(forward([1.5e-6,60e-9,180,800,70e-15,0.0008], [1e5,10e9,40e9,100e9]))
~~~

### 现有结果重载与复核

~~~powershell
Set-Location D:\git_ML_circuit\demo-ModelC
$py = '..\demo\.venv\Scripts\python.exe'
& $py forward.py
& $py checks.py
& $py verify.py
~~~

轻量包解压后在包根运行 python verify.py，仅需 NumPy。它会核对 SHA256SUMS.txt，通过独立复数节点公式重建三模型，在五个频带逐 UID 和逐统计量比较，输出 recomputed.csv。复核依赖 review_*.npz 的真值、x、频率和 UID，不需要原始数据或 GPU。包内不重复放置大型预测矩阵、原始数据目录和自包含 HTML，report.md 可直接配合 fig 阅读。完整目录另有 curves_*.npz 和 project200_*.npz，含对应预测和真值，键 y 为 Spectre 幅值，f 为 Hz，idx 为原生零基下标，C0/C1/C8 为预测。

### 从头拟合的 PowerShell 命令

原目录保留冻结记录。下面的命令在新的同级目录重放，使用现有 AB 包，复现结果不能视作新盲测。运行脚本时若已有冻结记录，evaluate 阶段复用缓存，不再次从开发测试集生成模型预测。重跑后以当次生成的 CSV 为准，报告中的研究解读、样本举例和原始时间针对本次冻结版本。

~~~powershell
Set-Location D:\git_ML_circuit
$dst = "demo-ModelC-replay-" + (Get-Date -Format yyyyMMdd-HHmmss)
New-Item -ItemType Directory -Path $dst
Copy-Item -Path demo-ModelC\*.py,demo-ModelC\run.ps1,demo-ModelC\protocol.json,demo-ModelC\formula.md,demo-ModelC\guide.md -Destination $dst
Set-Location $dst
.\run.ps1 preflight
.\run.ps1 fit
.\run.ps1 evaluate
.\run.ps1 reload
.\run.ps1 verify
.\run.ps1 report
~~~

本次按阶段执行 data.py、diagnose.py、fit.py（分批 C0 至 C8）、refit.py、evaluate.py select、evaluate.py test、checks.py、verify.py、plots.py、supplement.py、report.py、pack.py zip。run.ps1 汇集等价命令。预检、内部拟合、全量重拟合、冻结、开发评价均落盘。训练缓存仅供拟合与诊断，数值复核可脱离这些缓存。Windows 环境与包版本见 requirements.txt。

### 结果索引

- identity.csv 含原 UID、阶段、源包、合并及全局行号、冻结划分。oof.csv 保存五折编号和 C0 折外误差。audit_*.json 及 additional_audit.json 保存核验清单。sampling.json 仅列 SD 分组边界。
- protocol.json、candidates.json、selection.csv、coefficients.json、freeze.json、test_event.json 依次记录规则、候选、验证集排名依据、冻结模型、代码哈希和开发测试事件。
- metrics.csv、rates.csv、peaks.csv、outliers.csv 提供完整分组统计。per_uid.csv 保留每个设计的参数、工作点标记、峰值、误差、异常标志、贡献及去一影响。cases.csv 用完整 UID 串联曲线与最偏频点，row 为划分内零基行号。
- residual_*.csv 保存各频率分位数，fig 下按划分保存全部图。tests.json、gradients.csv、paired.json、op_diagnostic.json、ablation.csv 和 recomputed.csv 分别给出自动测试、梯度、同样本对照、工作点代入、内部比较和独立复算。

