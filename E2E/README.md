# E2E · E1-INIT-01

归一化 PAM4 接收链路的首项数值实验。以接收符号 MSE 训练波形 FIR，核对独立 LS 解，再用冻结模型比较四种方法。范围止于 E1 初期。所有输入在本项目生成，无外部数据依赖。

**本机从 E2E 根目录直接运行正式 reference**，每次会生成新的运行 ID。

```powershell
.\.venv\Scripts\python.exe e1.py run reference
```

只读复核已有结果可直接打开 [实验总览与运行 ID](docs/experiments.md)、[正式报告](review/e1_initial/E1-INIT-01-20261226T102153Z-63573a38-158dec/SUMMARY.md) 和 [扫描报告](review/e1_initial/E1-INIT-01-20261226T102251Z-c5794661-8edf08/SUMMARY.md)。查看本地最近记录用 `python e1.py list`，按 UTC 排列。查证模型必须使用明确 ID。

## 快速运行

已在 Windows、Python 3.13.13、NumPy 2.4.6、SciPy 1.17.1、PyTorch 2.11.0+cpu、Matplotlib 3.10.9、pytest 9.2.0 上执行。建议 Python 3.11–3.13，源码使用 hashlib.file_digest。本机沿用已有科学计算包，只在 .venv 中补装 pytest。仅在首次安装且本目录没有 .venv 时执行建环境命令。干净环境用 requirements.txt 安装匹配版本。

### Windows PowerShell

```powershell
Set-Location D:\git_ML_circuit\E2E
if (-not (Test-Path .venv)) {
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
}
$py = '.\.venv\Scripts\python.exe'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
& $py -m pytest -q
& $py e1.py run smoke
& $py e1.py run reference
```

### Linux

```bash
cd /path/to/ML_circuit/E2E
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --no-cache-dir -r requirements.txt
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
python e1.py run smoke
python e1.py run reference
```

Linux 与 CUDA 入口未在本机实跑。已安装可用的 GPU 版 PyTorch 时可加 `--device cuda`。参考与扫描的设备配置必须相同。脚本由自身位置解析项目，可在仓库根使用 `python E2E/e1.py list`。正式配置每个种子 IID 训练 100000、验证 20000、测试 100000 UI。smoke 低计数的 INCONCLUSIVE 不可用于正式结论。

## 扫描、查询和复评

下面命令均从 E2E 运行，使用本机已存在的 ID。复用新 reference 时，将 --base 后面的 ID 替换为该次确切输出。无 --base 的 sweep 会独立重算全部 10 点。已有 ID 的源码、设备、配置必须与待复用点兼容。主工况和 40 GHz 对照由 reference 完成，其余 8 点分别重训。不要将重复行再次累加。

```powershell
& $py e1.py run sweep --base E1-INIT-01-20261226T102153Z-63573a38-158dec
& $py e1.py list
& $py e1.py list --experiment-id E1-INIT-01 --version 1.0 --model-version fir-v1 --profile reference --fc-ghz 20 --snr-ref-db 20 --seed 42 --method trainable_fir --pattern iid
& $py e1.py show E1-INIT-01-20261226T102153Z-63573a38-158dec
& $py e1.py eval E1-INIT-01-20261226T102153Z-63573a38-158dec --case f20s20_iid_298c2 --seed 42 --method trainable_fir
& $py e1.py eval E1-INIT-01-20261226T102153Z-63573a38-158dec --case f20s20_iid_298c2 --seed 42 --method trainable_fir --target dd3cc10ff44eb9d753ed2
& $py e1.py reindex
& $py e1.py verify E1-INIT-01-20261226T102153Z-63573a38-158dec --deep
& $py e1.py verify E1-INIT-01-20261226T102251Z-c5794661-8edf08 --deep
& $py e1.py review E1-INIT-01-20261226T102153Z-63573a38-158dec
& $py e1.py review E1-INIT-01-20261226T102251Z-c5794661-8edf08
```

```bash
ref=E1-INIT-01-20261226T102153Z-63573a38-158dec
sweep=E1-INIT-01-20261226T102251Z-c5794661-8edf08
python e1.py run sweep --base "$ref"
python e1.py list
python e1.py list --experiment-id E1-INIT-01 --version 1.0 --profile reference --fc-ghz 20 --snr-ref-db 20 --seed 42 --method trainable_fir --pattern iid
python e1.py show "$ref"
python e1.py eval "$ref" --case f20s20_iid_298c2 --seed 42 --method trainable_fir
python e1.py eval "$ref" --case f20s20_iid_298c2 --seed 42 --method trainable_fir --target dd3cc10ff44eb9d753ed2
python e1.py reindex
python e1.py verify "$ref" --deep
python e1.py verify "$sweep" --deep
python e1.py review "$ref"
python e1.py review "$sweep"
```

- **复评**使用源 IID 工况、种子及方法定位模型。省略 --target 时复现原测试分区。显式给出目标 dataset_id 才能更换码型或物理条件。示例目标为 PRBS13Q。校准、权重不变，另建 eval 目录。扫描中复用行请按 metrics.csv 的原 run_id 查找。复评没有重新训练，history.csv 只有表头。
- **校验**检查运行产物、配方、权重、来源引用、review/FILES.csv 及证据引用，重新计算逐行 BER、SER 和 pooled.csv 计数。--deep 另重建配方并比对 bits、噪声和波形摘要。自动生成复核目录后执行一次清单校验，review 命令在目录不存在时生成，存在时校验，损坏时报错。检查通过只说明完整性，科研验收另查 checks.csv。外部仅有复核材料时按 [离线核对](docs/audit.md) 检查。
- **找权重**在 index/models.csv 按 run_id、case_id、seed、method 精确查找 weights、best_epoch 与 training_dataset_id。种子 42 主工况训练模型为 `m25c95f3f5c1c4bd7b9b5`。禁止按文件时间挑选。
- **失败与重试**执行 `python e1.py list --status failed` 或 `python e1.py list --status partial`，查看运行内 logs/error.txt、checks/checks.csv。中断进程也可留下 running。使用 `python e1.py run reference --parent E1-INIT-01-20261226T102153Z-63573a38-158dec` 创建有来源的新运行，保留原件。扫描重试还要显式传 --base。

## 结构和演进

|目录|内容|
|---|---|
|[src/e2e](src/e2e) / [tests](tests)|信号、信道、均衡、接收、计分、清单和测试|
|[configs/e1_initial](configs/e1_initial)|三份 JSON，编辑运行前明确阈值、条件和版本|
|[docs](docs)|[数据流图](docs/architecture.md)、[数学定义](docs/math.md)、[字段和单位](docs/data_dictionary.md)、[实验记录](docs/experiments.md)、[变更记录](docs/changelog.md)|
|data/e1_initial / runs/e1_initial|不可静默覆盖的配方、运行清单、源码快照、原始日志、完整抽头、权重和各工况证据|
|index / [review/e1_initial](review/e1_initial)|可重建索引及独立的小型复核目录|

更新数据生成规则时修改 signals.py 和三份配置的 generator，改变抽头结构时更新 equalizers.py 与 model_version。只换均衡器时保留输入配方、裁剪区间、校准预算和训练目标。扩展阶段时独立设置实验 ID、阶段目录、配置及检查项，共用库不复制。隔离及上传规则见 [AGENTS.md](AGENTS.md)。
