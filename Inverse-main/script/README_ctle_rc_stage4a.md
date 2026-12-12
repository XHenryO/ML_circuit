# CTLE-RC Stage 4A 正式扫描（v01）

## 1. 安装与启动

将 `ctle_rc_stage4a.py`、`ctle_rc_stage4a.ocn`、`ctle_rc_stage4a_v01.json` 放进项目原有的 `script/`。不替换 Stage 4 Test 或历史 Add-RC 脚本。使用 Linux 原 Cadence/Spectre 环境及原 Python 3.6 + NumPy；不需要 SciPy。

```bash
cd /mnt/hgfs/Inverse-main
python3 script/ctle_rc_stage4a.py plan > /tmp/ctle_rc_stage4a_plan.json
python3 script/ctle_rc_stage4a.py run
```

`plan` 仅打印确定性计划，不调用 Cadence、不会创建正式数据目录。`run` 是正式驱动入口，内部按顺序启动两次 `ocean -nograph -restore script/ctle_rc_stage4a.ocn`，每次只处理500组。它等待 OCEAN 进程退出、验证 Checkpoint、独立调用 Python 清理逻辑，再启动下一批。不要直接启动 OCN：独立 OCN 缺少批次及锁的上下文，会拒绝运行。无需额外 shell 文件。

原默认 ADE 网表：`/home/minlei/simulation/4-ctle-add-RC/spectre/schematic/netlist/netlist`。只有实际路径变动时，才设置 `export CTLE_NETLIST=/actual/path/netlist`。原来的 `CTLE_PORTS_JSON`、`CTLE_PYTHON` 机制保留。启动时检查两个 RF NMOS、nr=8、multi=1、8个变量的器件绑定、额外 RC 串联支路拓扑及固定模型。模型 include 的直接文件哈希在批次开始时检查；未对 PDK 的递归子 include 做独立认证。实际 OP 数值与 PSF 提取仍由原 Cadence 工具产生。

## 2. 冻结采样

阶段种子 4103，组种子 410301–410308，Batch 分配种子选定为 410300（100×阶段种子）。各组先独立生成完整 LHS，再使用同一个独立分配 RNG 逐组打乱、均分到两个 Batch。保存原 strata、组内行号、分配排列和种子。W/L 使用原10 nm/1 nm几何网格，其余对数 LHS。完整8维量化向量全局去重，若冲突仅在原 strata 内重采样（仿真前）。实际计划 1000 组、重复0、Batch各500；不注入 baseline，不依据仿真结果补样。

| 组 | 总数 | 001 | 002 | seed |
|---|---:|---:|---:|---:|
|global_lhs|450|225|225|410301|
|moderate_peaking|250|125|125|410302|
|high_frequency|100|50|50|410303|
|dual_objective|50|25|25|410304|
|high_peaking|100|50|50|410305|
|low_rlf|20|10|10|410306|
|low_clf|20|10|10|410307|
|high_clf|10|5|5|410308|

全部完整 SI 边界见 JSON `groups`。`outside_global_bounds` 为超出 Global 范围的字段名（分号分隔；空表示未超出）；`exploratory_group=true` 仅标记获准突破 Global 边界的 low_rlf/high_clf；low_clf 为 Global 内的专项组。20个 low_rlf 和10个 high_clf 样本被标记，不视为 parameter_valid 失败。实际 Spectre 模型范围/可靠性仍依据原检查；不改变器件硬约束。组名是采样来源而非实测性能承诺。

## 3. 执行及断点恢复

```bash
# 仅在正式目录已经存在、且原 OCEAN / Spectre / helper 已退出时执行
python3 script/ctle_rc_stage4a.py resume
# 查看已提交状态（不仿真）
python3 script/ctle_rc_stage4a.py status
# 仅清理已提交数据；不仿真
python3 script/ctle_rc_stage4a.py cleanup
# 完成两批合并后，重新验证正式数据
python3 script/ctle_rc_stage4a.py verify
```

新 `run` 不允许已有正式目录。`resume` 校验锁定计划及配置、网表元数据，不生成不同采样计划。使用本机 /tmp 的项目路径相关 flock，防止同一 Linux VM 并发驱动；不是跨多个 VM 的分布式锁。请只在原 VM 执行。PID + Linux /proc 启动身份识别旧 OCEAN、helper、Spectre 进程，仍运行时拒绝恢复/清理。Ctrl-C 可能使当前 OCEAN/Spectre 尚未退出，需确认退出后再 resume。不要手动删除 `_work_tmp` 或 `_checkpoints`。

状态恢复：
- 已提交 Checkpoint：直接验证并跳过 Spectre/OCEAN 批次；清理未完成可重试。
- execution.json 已记录、PSF 存在：恢复 OCEAN 提取，不重新运行 Spectre。
- extraction_status.json 已提交：核对提取文件哈希后跳过仿真和提取，直接用于 Checkpoint。
- 提取中断、未有提取完成标志：保留已有 TSV/日志副本，再从原 PSF 重提取。
- 进程异常中断且没有 execution.json：如有明确 `spectre completes with 0 errors` 终止日志及 PSF，恢复 completed；否则标记 interrupted，保留诊断及可提取 AC，不自动重新仿真或补样。进程记录尚未产生的极短崩溃窗口不作绝对无重复保证。
- 已失败样本作为终态保存参数、状态及诊断，不进行补样。120 s 单样本 Spectre 超时。
- 最终合并先在 `_checkpoints` 准备完整数据和 summary，核验后提交；若数据已移动到正式 data 但 summary 尚未写入，resume 从已验证 pending summary 恢复。未通过验证不覆盖或删除已发布数据。

每个 Batch 的临时 Checkpoint 包含8个数据文件及 summary，先写 staging 并回读核验，再以同文件系统 rename 原子提交。OCEAN 退出后，验证 CSV/NPY/NPZ、ID、计划、数据及元数据 SHA-256、诊断哈希及统计计数，才逐样本删除 `_work_tmp`。保留原 Test 修复版 ENOTEMPTY/EBUSY/ENOENT/EAGAIN/ESTALE 最多6次尝试。删除失败暂停后续流程，记录失败；cleanup/resume 只清理已提交批次，不重新仿真。两个 Batch 合并验证完成后才删除全部临时 Checkpoint。文件锁留在 /tmp，不进入科研数据目录。

## 4. 输出与数据规范

`dataset/setup/stage4/CTLE-RC/stage4a/`：

```
stage4a/
  data/
    frequency.npy
    ac_response.npz
    parameters.csv
    circuit_op.csv
    mos_op.csv
    validation.csv
    response_metrics.csv
    sampling_manifest.csv
  config.json
  topology.json
  sampling_plan.json
  template.scs
  mapping.il
  summary.json
  diagnostics/  # 必要时存在
```

`ARC_4A_000001`–`ARC_4A_001000`，第一批 1–500，第二批501–1000。所有 CSV（MOS 除外）1000 行，MOS 2000 行；缺失数值为空。NPZ 只包含 AC 有效样本，sample_ids 动态字符串，H_real/H_imag float64 `(N_AC,1201)`，不注入失败的虚假频响。原 OP 字段和内部节点扩展字段保留。OP hierarchy 的实际路径存于 mos_op.csv，并检查同器件路径一致性；冻结的 topology.json 不在批次间修改。所有 SI 参数保留；manifest 包含输入网表 SHA、参数及映射状态。

`numeric_op_pass`：run_status=completed，parameter_valid、dc_success、op_data_pass、saturation_pass、voltage_pass、bias_pass、node_pass、symmetry_pass、power_pass、body_junction_pass 均 pass，region_pass 为 pass/unknown，且无 MODEL_RANGE。满足时 pass，否则 fail。`dc_operating_valid`：明确失败或 MODEL_RANGE 为 fail；有未验证项为 unknown；全部数值条件及 region pass 才 pass。原 region/raw/final_valid 保留，不将 numeric OP 当成最终可靠性认证。OP 不合规但 AC 有效的样本保留。

指标：LF=100 kHz，峰为原频点全局最大值并列取首个；峰后首次 -3 dB 及指定频率采用 log10(f)-dB 线性插值。零幅值无法定义 dB 时留空；全零响应为 undefined_zero_response；交点括号含零幅值为 crossing_bracket_zero_magnitude，不擅自用幅值插值。没有交点为 not_reached_by_100ghz；峰在上边界为 peak_at_upper_boundary。原复数频响不改。

summary 包含公共统计、各组和各批统计、两批哈希以及最终数据和元数据哈希。completed_count 指 Spectre 和核心提取完整，不要求物理 OP 合规。failed_count = planned_count - completed_count。最终检查 integrity_verified=true、cleanup_status=complete、planned_count=attempted_count=1000、frequency_points=1201。AC 和 OP 合规率应由真实输出决定，不要求100%且不补样。`verify` 不修改数据。

## 5. 已进行的离线测试及限制

- Python 3.6 语法解析；真实配置的确定性1000组采样、组/Batch配额、几何量化、0重复、专项边界标记。
- 保留 Test 的核心 Python 网表解析、渲染、AC/OP提取、网表验证函数和 OCN PSF 提取过程；原删除重试函数不变。
- 隔离临时目录中用简化的等价连接测试网表和合成 AC/DC TSV 走完1000条记录（未运行任何 Spectre 仿真）：998条 AC有效、996条 numeric OP通过、2条模拟终态失败，验证两批提交、数据合并和清理。已测试提取完成跳过、Spectre日志恢复、PSF重提取、Checkpoint重复提交、篡改哈希拒绝清理、模拟 Errno39 重试、重复最终cleanup及重新verify。
- 实际 OCEAN/Spectre、VMware HGFS、真实 PDK 未在当前环境运行；真实终止日志形式和 OCN 批次控制需在用户环境验证。未取得 SD-CTLE 正式4A源码，按历史已确认的状态恢复规则实现，不声称逐行复用 SD-CTLE 源码。
- 没有修改原测试数据或历史脚本，没有启动正式仿真，没有生成 Stage 4B/4C。
