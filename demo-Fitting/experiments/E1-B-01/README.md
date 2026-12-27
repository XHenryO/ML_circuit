# E1-B-01 · 冻结 Model C 复数频响恢复与 Spectre 验证

[运行索引](INDEX.md)　·　[首轮中文报告](review/run_20261227T142710_073828Z/report.md)　·　[独立复核](review/run_20261227T142710_073828Z/README.md)

仅使用已发布的 4A/4B 实际 AC 数据和 demo-Fitting 冻结模型。SD C8、IND C6、RC C6、Path C6 各 5000 个设计，1201 点。以完整 UID 保留原 4000/500/500 划分。四个模型均复现历史幅频并通过样本内连续时间稳定性检查。建议 SD、RC 先验证 M3，IND 优先研究复数联合拟合，Path 区分低频抵消和高压降风险。本实验未重拟合、校正相位、修改 E2E 或仿真电路。

## 在原仓库完整复跑

在 PowerShell 中使用项目已有虚拟环境，依赖版本见每次 review 下的 run_manifest.json。需要原始数据、历史结果、冻结系数、模型源码和报告。需 Git、Python 3.11+、PyTorch、NumPy、pandas、scipy、PyYAML、Matplotlib、Pillow、Markdown 及中文字体 Microsoft YaHei。CPU 全量执行，CUDA 可用时附加 GPU 检查。禁用 Python 优化模式以保留断言。

~~~powershell
Set-Location D:/git_ML_circuit/demo-Fitting/experiments/E1-B-01
$py = 'D:/git_ML_circuit/demo/.venv/Scripts/python.exe'
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B run.py all
~~~

每次 all 先创建新 UTC run_id 并保存配置和输入哈希，再执行预检、32 条曲线试运行、全量计算、分析及独立复核。只测量可用 run.py measure。对已经测量且尚无审核目录的运行可用 run.py review RUN_ID，将 RUN_ID 换成新生成的名称。已完成目录不会覆盖。复核旧结果用下列命令，不触发新实验。

~~~powershell
& $py -I -B review/run_20261227T142710_073828Z/recompute.py
~~~

## 目录与接口

- configs/experiment_config.yaml 记录 AB 基准、分组与诊断阈值。报告解读对应此冻结基准，变更数据或模型后需重新审定文字。
- src/response.py 提供独立接口。src/inputs.py 核对来源，measure.py 与 stability.py 做全量测量，statistics_e1.py、diagnostics.py、plots.py、report.py 和 review.py 完成后处理。tests/checks.py 的独立节点方程和梯度检查由入口自动执行。
- runs/ 按运行和拓扑存放 samples.csv、roots.csv、频段压缩表、频点表和 coefficients.npz。数组按 uid 关联，n、d、full_d 分别为升幂分子、基础分母和含 τ 分母。其余为 tau、poles、zeros。无全量 Spectre 数据副本。
- review/ 提供汇总和全部逐设计指标、报告、图表、复核工具及校验清单。上传范围为本 README、INDEX.md、.gitattributes、run.py、configs/、src/、tests/ 和选定 review 子目录，排除所有 NPZ、缓存与 runs/。保留本地原件。

以下示例在实验目录运行，直接读第一条 SD 真实设计的 SI 参数。输入支持单设计向量或二维 batch。张量输入可使用 CUDA。输出频响为 [batch, frequency]，分母已包含附加极点。

~~~python
import pandas as pd
import torch
from src.response import predict_complex, models

t = "SD-CTLE"
d = pd.read_csv("../../../demo/dataset/SD-CTLE/dataset.csv", nrows=1)
x = torch.tensor(d[models.REGISTRY[t]["order"]].to_numpy(), dtype=torch.float64, requires_grad=True)
y = predict_complex(t, x, [1e5, 1e9, 28e9])
print(y["H_complex"], y["numerator_coefficients"], y["denominator_coefficients"], y["tau"])
print(torch.autograd.grad(y["H_real"].sum(), x))
~~~

示例可指定任意 Hz 频率。与原 AC 数据比较时报告只用原网格，近 28 GHz 点实际为 27.8612116863 GHz。
