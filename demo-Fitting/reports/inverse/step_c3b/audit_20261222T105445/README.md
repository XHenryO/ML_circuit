# FITTING-C3B-01 本地复核快照

2026-12-22 在 D:/git_ML_circuit 的现有工作树完成。首批五文件为 report.md、per_candidate.csv、curves_200.csv、integrity.csv、verify.py。直接把五文件放在同一目录即可复核，支持在其他工作目录执行 python -I -B 路径/verify.py。保留原始字节和换行，报告记录另外四项哈希。verification.txt 保存本次空目录隔离测试。FILES.csv 对自身之外的所有输出列相对路径、字节数和 SHA-256。

## 本地复现

原快照使用 Git d00665cd1c11bc5df1fa93ac65c30b7cf061362e 上的实际文件。以 integrity.csv 为输入版本依据，含被忽略文件。Python 3.13.13，NumPy 2.5.4，pandas 2.3.3，Matplotlib 3.10.9，torch 2.11.0+cu128。只读导入现有模块，-B 禁用字节码落盘。脚本依赖该完整冻结快照，缺失或版本不符即停止，不适用于模拟生成其他批次。

在仓库根目录以 PowerShell 运行。首次分析的目录名为 audit_20261222T105445。重现时，以下命令先在同级建立新目录，只复制分析源码，已有输出保留。

~~~powershell
$ErrorActionPreference = 'Stop'
$py = '.\demo\.venv\Scripts\python.exe'
$root = 'demo-Fitting/reports/inverse/step_c3b'
$src = "$root/audit_20261222T105445"
$o = "$root/replay_$(Get-Date -Format yyyyMMddTHHmmss)"
New-Item -ItemType Directory -Path $o
Copy-Item -Path "$src/*.py","$src/README.md" -Destination $o
& $py -B "$o/official.py"
if ($LASTEXITCODE -ne 0 -or (Get-Content -Raw "$o/official/availability.json" | ConvertFrom-Json).status -ne 'READY') { throw 'Not READY' }
& $py -B "$o/official.py" --evaluate
if ($LASTEXITCODE -ne 0) { throw 'evaluation failed' }
foreach ($file in 'collect.py','stats.py','focus.py','report.py','delivery.py') {
    & $py -B "$o/$file"
    if ($LASTEXITCODE -ne 0) { throw $file }
}
~~~

official.py 调用原版 evaluate.main，仅在内存重定向 REPORT 与 OUT。原版输出在 official 下。generate.build 仅在内存核对冻结数据。未执行 generate.main、validate.main 或任何仿真与提取入口。report.py 的中文解释专用于这一快照，不能拿来解释新实验。delivery.py 再查输入指纹与数组，复制五文件至新临时目录并启动隔离解释器。临时副本在校验后自动清理。

## 数据字典

- physical.csv 按物理任务，candidate_mapping.csv 以 candidate_uid 连接逻辑与物理。H_row、target_row 是 H.npy、target.npy 的零基行号。两者为 complex128 原始差分响应，shape 分别为 (337,1201) 与 (40,1201)。frequency_hz.npy 为共用 Hz 横轴，indices_200.npy 为冻结零基索引。
- per_candidate.csv 为 observations.csv 加异常标记。model 表示参数搜索模型，group 表示条件。stage 是目标来源，init_stage 是起点来源。parameters_si、min_si、max_si 按模型注册顺序编码 JSON。签名用拓扑及有序 SI float.hex 值。bounds.csv 给出两项目全部起点的逐参数对照。quant_hit、beyond_group、beyond_train、beyond_default、outside_ab_train、outside_ab_box 继承 C3A 联合分析。空白字段按拓扑或历史格式不适用，GNN 无 1201 点预测、无 C3B 提取次数审计字段。
- true、predicted、proxy 均先作 dB 差，按 full、core、weighted 汇总。max_hz 为最大绝对差的 Hz，endpoint_db 为带符号端偏。low、mid、high 依次为 100 MHz 以下、100 MHz 至不足 10 GHz、40 GHz 以上。lf_db 为 100 kHz。op_failure 仅列本批数值失败，failure_reason 还保留审查告警。reconcile.csv 为独立值减原版值，rate_reconcile.csv 为原版 C 阈值对账。
- summary.csv、thresholds.csv 覆盖全体、各拓扑、难度及阶段，百分比列以 100 为满分。common_targets.csv 为相同 40 目标的全部方法。paired.csv、paired_summary.csv、paired_loo.csv 按左减右，功耗差单位 mW，误差差单位 dB。共享按精确参数判定。AD_cluster 将同目标多条件作为整簇。
- outliers.csv 与 sensitivity.csv 含整体与各拓扑的全频、核心、加权真实误差。high_impact.csv 按整体 W 的 IQR 或 MAD 异常、平方份额至少 10% 或指定目标展开所有方法。distributions.png 为箱线与散点，focus.png 为四个实例的实测、预测与残差。cross.csv、cross_summary.csv 为同参数双向交叉代理误差，参数来源与模型列分开。
- integrity.csv 的 status 表示证据验证，op 和 reason 单列 OP。expected 仅在存在直接可比摘要时填写。路径相对仓库根，记录同一文件参与多个拓扑校验时可重复。五文件验证脚本检查逻辑、曲线和物理键的唯一性。独立验证无需读取路径所指文件。

