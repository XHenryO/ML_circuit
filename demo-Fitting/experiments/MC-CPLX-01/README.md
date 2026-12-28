# MC-CPLX-01 · 四拓扑 Model C 幅相联合拟合

[中文报告](review/mc_20261227T160758_297245Z/report.md) · [本地网页](review/mc_20261227T160758_297245Z/report.html) · [复核说明](review/mc_20261227T160758_297245Z/README.md) · [模型接口](review/mc_20261227T160758_297245Z/model_contract.md) · [实验索引](index/experiments.json) · [本地 V2 注册表](models/V2/registry.json)

四套 V1 沿用 sd.py 和 three.py 的物理公式及原 OP 先验，各 4000 条训练、500 条验证、500 条历史开发测试。只优化原可训练系数。24 组主消融、四次 A2 重复和两组 W1 已完成，验证集锁定 A4，SD、IND、RC、Path 分别选轮 7、3、5、5。A4 的数据项为原始幅频和每条设计归一化的复数残差。全带复数均值均有改善，幅频均值小幅上升。Path 的低频群时延长尾加重，建议与 V1 限域对照。未接入 E2E，未进行通信训练或新仿真。

## Windows 复现

在原仓库运行，需原数据、原冻结模型、拟合日志及 E1-B-01。环境为 demo/.venv，具体版本在 experiment_manifest.json。保留 Python 断言。使用相同 GPU、PyTorch、BLAS 及字体可减少运行间数值或渲染差异。本版报告的文字解释对应原 AB 数据、配置和已测 CUDA 环境。更改协议或数据时需要重新审阅解释。不要将后续实验的权重覆盖到原模型。

~~~powershell
Set-Location D:/git_ML_circuit/demo-Fitting/experiments/MC-CPLX-01
$py = 'D:/git_ML_circuit/demo/.venv/Scripts/python.exe'
$env:PYTHONUTF8 = '1'
& $py -B run.py all
~~~

all 按顺序自动运行 audit、smoke、train、score、publish，生成新的 UTC 编号。首次实验逐阶段执行，后处理函数逐项运行后由 publish 汇总复核。审核旧结果直接运行下列命令。

~~~powershell
& $py -I -B review/mc_20261227T160758_297245Z/recompute.py
~~~

## 中断时恢复

新实验用 run.py audit 生成新编号。对中断的运行，只执行尚未完成的阶段。在 PowerShell 中将 $id 设为该运行的编号。smoke 只在尚未锁定训练前执行。train 检查输入和已锁定代码哈希，从每个组 seed 子目录的原子 state.json 恢复 LM 系数、阻尼和已完成轮次，已有 frozen.json 时跳过整个 train。score 在冻结后执行，按组用 scores.json 检查完整性并跳过已算组，生成 scored.json 后跳过整个 score。最后执行 publish，已有 verified.json 时只运行独立复算。已完成运行不用于续训。

~~~powershell
& $py -B run.py smoke $id
& $py -B run.py train $id
& $py -B run.py score $id
& $py -B run.py publish $id
~~~

## 文件组织

- configs/plan.json 为协议。run.py 是统一入口。src/api.py 只依赖 PyTorch 及原有模型引擎。src/lm.py 为联合损失、Jacobian 与全批量更新。fit01.py 处理选模与断点。score01.py、stats01.py、fig01.py、report01.py 处理全量计算与报告。tests/ 含小规模、梯度与复核检查。
- runs/<id>/ 下按拓扑、实验组、seed 存放 best_validation、last、完整逐轮和断点。detailed/ 保存未缩减逐样本表、逐频统计、根和异常诊断。未复制全量 Spectre 数据。日期和命令见 commands.log。各阶段时间有间隔，不将其计作训练时间。
- models/V2/<拓扑>/<训练编号>/ 存放各组独立参数和合约，注册表按明确的训练编号寻址。review/<id>/selected_models/ 保留四个选定候选，单独注册。根 index/ 下的同名 JSON 是该次审核包选定模型的元数据索引，文件相对 selected_models/ 解释。
- 按仓库策略，仅提供统计审核时可选本说明、.gitattributes、run.py、configs/、src/、tests/、index/ 与 review/<id>/ 中 FILES.csv 的 local_only=False 文件，并加上清单自身和 checksums.sha256。保留本地模型和完整历史，无需上传 runs/、models/、模型权重、迭代轨迹、缓存或 NPZ。未提交或推送。
