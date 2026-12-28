# E1-B-02　执行和复核

[综合报告](README.md) · [代码清单](inventory.csv)

## 入口和复现

从 E2E 目录运行。源码与配置在本地完整保留，正式条件由 configs/e1b02/formal.json 和 docs/e1b02/design.md 定义。使用 Python 3.13 和已有 NumPy、SciPy、Numba、pandas、Matplotlib、PyTorch、pytest、psutil，详细版本见阶段清单。Windows 运行。CUDA 检查只读使用已有 demo 环境的 torch。B 在 CPU 上计算。

```powershell
Set-Location D:\git_ML_circuit\E2E
$py = '.\.venv\Scripts\python.exe'
$env:PYTHONPATH = "$PWD\src"
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:TEMP="$PWD\tmp"
$env:TMP=$env:TEMP
$env:MPLCONFIGDIR="$PWD\.cache\mpl"
$env:NUMBA_CACHE_DIR="$PWD\.cache\numba"
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
& $py -m e2e.physical.audit
& $py -m pytest -q --tb=short --deselect=tests/test_link.py::test_checks --deselect=tests/test_link.py::test_learning_and_label_independence --deselect=tests/test_storage.py::test_repeat_replay_and_corruption
& $py e1b.py smoke A --parent A-20261228T015033Z-de9155
& $py e1b.py formal A
$a = 'A-20261228T015103Z-a490fe'
& $py e1b.py smoke B --a A-20261228T015048Z-6ae474
& $py e1b.py formal B --a $a --workers 10
$b = 'B-20261228T015610Z-49e98d'
& $py e1b.py post $b
& $py -m e2e.physical.refine $b
& $py e1b.py review $a
& $py e1b.py review $b
& $py docs/e1b02/focus.py
```

上面使用本轮的明确 ID 展示运行关系。完整新跑时首个 smoke 可省 parent，后续传递新输出 ID。A smoke 初次的脉冲参考长度多了 7 个样点，修正至 4096 后重试通过；早期单元测试把一维 B 直接传给 dlsim，已按列矩阵修正。B smoke 导入时曾发现缺 threadpoolctl，改用进程启动时单线程 BLAS 配置。没有更换输入或放宽阈值。单元测试共 33 项通过，排除三项会启动旧 FIR 训练的测试。A 只在正式列出的 43 个设计上运行高开销专项，seed 42 全覆盖，另两种子覆盖每拓扑首个代表与三例 Path 历史设计。脚本生成的研究文字按本轮锁定的配置和数值撰写，变更基准应重新分析后更新结论。

B 每 60 个设计与信道组合写一块 CSV 和 SHA。失败重试追加 `--parent 原B编号`，用新目录，只有代码、基准及原分块签名匹配才会复用。A 重试从头运行。已完成 review 再次调用仅查验。post 为后处理缓存，refine 为主矩阵结束后单独的带宽敏感性诊断，不参与主候选池变更。

## 只读复核（无需再次仿真）

```powershell
& $py e1b.py verify A-20261228T015103Z-a490fe
& $py e1b.py verify B-20261228T015610Z-49e98d
& $py -B review/e1b02a/A-20261228T015103Z-a490fe/recompute.py
& $py -B review/e1b02b/B-20261228T015610Z-49e98d/recompute.py
& $py e1a.py verify E1-A-01-20261227T120431Z-231988-1bc66
```

独立脚本可跟随各 review 到仓库之外执行，仅需 NumPy 和 pandas。A 检查 UID、稳定性、误差、代表频响和波形。B 重算分组、分位数、平方贡献、留一、并列召回、期望 Regret，核查代表性残差及频率幅值。未复算物理电路。不可用 Git 的自动 CRLF 转换或 Excel 保存改变 CSV 字节后再将原始文件的哈希通过视为理所当然。建议将两个 review 目录按原始字节传输。表格中未定义的相关系数和不同拓扑不共用的参数允许为空。

## 阅读代码

1. [audit.py](../../src/e2e/physical/audit.py) 根据 E1-B-01 的 measurement.json 完整 SHA256 校验源文件、原始上升幂 n/d/full_d 和注册表副本。[base.py](../../src/e2e/physical/base.py) 的 adapter 动态加载，tf 和 system 接收批系数，differentiable 使用 PyTorch 自动微分。
2. [stage_a.py](../../src/e2e/physical/stage_a.py) 负责独立阶跃、留数、SPS、周期历史、分块及梯度。UI 状态转移用整 UI ZOH，分数时刻在同一连续系统中求值。
3. [stage_b.py](../../src/e2e/physical/stage_b.py) 中 case 接收同一符号，构造三条路径。[reference.py](../../src/e2e/physical/reference.py) 的 synth 恢复连续矩形的周期稳态。[rx.py](../../src/e2e/physical/rx.py) 先用校准段确定增益和定时，再用冻结规则采样、测眼和判决。
4. [study.py](../../src/e2e/physical/study.py) 负责统计与排名。[refine.py](../../src/e2e/physical/refine.py) 只按校准选出入围者。[cases.py](../../src/e2e/physical/cases.py) 复放代表电路。[publish.py](../../src/e2e/physical/publish.py) 在独立核验成功后才交付目录。运行快照在 runs 下，后处理与文档单独列出签名。

## V2 接口

使用 [benchmark.py](../../src/e2e/physical/benchmark.py) 的 locked_inputs 读取本次基准，保留原始 designs.csv、symbols、共同 P3、所有 OP Fail 及筛选规则。基准 ID 固定为 PAM56-27e24c1e7690a1f3。版本、注册表绝对路径和 SHA256 由未来 V2 的正式冻结记录提供。不要更改 V1 注册表或覆盖任何本次文件。

```python
from pathlib import Path
from e2e.physical.benchmark import locked_inputs, paired_cases

folder = Path("review/e1b02b/B-20261228T015610Z-49e98d")
benchmark_id = "PAM56-27e24c1e7690a1f3"
designs, protocol = locked_inputs(folder, benchmark_id)
```

未来单独的模型适配器实现 provider(topology, version, SI_batch, frequency_hz)，返回按 UID 排列的 float64 分子与完整分母数组，SI 升幂，τ 只计一次。冻结包应带按拓扑索引的 order、sha256、对应拓扑目录下的 coefficients.json。先针对 V2 独立通过 A 等价性与稳定性核验。再从独立入口遍历 `paired_cases(folder, benchmark_id, registry, version, registry_sha256, provider)`，把结果存到新运行，按 uid、fc、seed、s、接收模式与同一 P3 配对；重新按相同规则计算排名。不同的模型表达形式需先转换为同一物理量或补充适配器。本轮仅执行了 locked_inputs 的 V1 读取验证，无 V2 预测。

## GitHub 建议范围

完整复核请保留两个目录及其子目录、说明、原始字节与 checksums.sha256。

- [A，约 60.8 MB](../../review/e1b02a/A-20261228T015103Z-a490fe)
- [B，约 290.4 MB](../../review/e1b02b/B-20261228T015610Z-49e98d)，逐种子分表，保留供独立复核的指标和代表样本。未附全部波形。最大单文件约 40.5 MB。
- 配套可上传 e1b.py、src/e2e/physical/、configs/e1b02/、tests/test_physical.py、docs/e1b02/ 和 index/e1b02/events.csv。仅包含现阶段代码时，复跑还依赖项目已有公共模块和签名对应的上游 V1/AC 原件。完整性检查请用各自目录自带的 recompute.py。
- 不上传 dependencies/、data/、runs/、.venv、.cache、tmp、任何 NPZ、模型权重或旧训练明细。未执行提交、压缩或上传。

