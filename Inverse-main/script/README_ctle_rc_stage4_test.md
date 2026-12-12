# CTLE-RC Stage 4 Test（v0.3，cleanup 修复版）

本次仅运行 10 组全局 Latin Hypercube Sampling（LHS），测试 Stage 4 的新输出及清理流程。不会运行 Stage 4A/B/C，不注入 baseline，不做峰化/峰频筛选、补样或专项采样，不纳入正式 Stage 4 数据集。

## 1. 文件和 Linux 启动

将 `ctle_rc_stage4_test.py`、`ctle_rc_stage4_test.ocn`、`ctle_rc_stage4_test_v03.json` 三个文件置于原 `Inverse-main/script/`。保持原 CentOS、Cadence、OCEAN、Spectre 及 Python 3 + NumPy 环境（Python 3.6 语法兼容，无需 SciPy）。

```bash
cd /实际路径/Inverse-main
unset CTLE_RC_STAGE4_TEST_BATCH CTLE_REEXTRACT
python3 script/ctle_rc_stage4_test.py plan
ocean -nograph -restore script/ctle_rc_stage4_test.ocn
# 等待 OCEAN 退出、返回 shell 后执行：
python3 script/ctle_rc_stage4_test.py cleanup
```

`plan` 仅生成并显示确定性的采样计划，不写数据、不调用 Spectre。核对 count=10、seed=42、duplicate_count_after_quantization=0，ID 从 ARC_TEST_000001 到 ARC_TEST_000010。正式命令由 OCEAN 调用 Python prepare → 逐组 Spectre → OCEAN PSF 提取 → 记录提取状态 → finish 汇总、验证并发布；OCEAN 退出后独立执行 cleanup。原 ADE 网表仍使用 `/home/minlei/simulation/4-ctle-add-RC/spectre/schematic/netlist/netlist`。重命名的是输出目录，不要求更改 Virtuoso cell 名。如果网表路径实际不同，运行前设置 `export CTLE_NETLIST=/实际路径/netlist`。可沿用 `CTLE_PYTHON` 指定 Python 解释器；输出路径不接受重定向变量。原端口映射可用 `CTLE_PORTS_JSON`（仅实际需要时）。

已有 `dataset/setup/stage4/test/CTLE-RC/` 时将拒绝启动，无论已有结果完整与否；请检查并手动归档该目录后再执行，不要直接删除失败日志。不修改旧 `add_rc/`，不支持静默覆盖或自动续跑。

## 2. 采样配置（全部采用 SI 单位保存）

| 参数 | 候选范围 | 尺度 | 量化 |
|---|---|---|---|
| W（每 finger） | 0.3–2.7 μm | 线性 | 10 nm |
| L | 30–216 nm | 线性 | 1 nm |
| RL | 100–600 Ω | 对数 | 无 |
| Rs | 50–2000 Ω | 对数 | 无 |
| Cs | 10–600 fF | 对数 | 无 |
| Ibias | 100–1500 μA | 对数 | 无 |
| RLF | 250–1000 Ω | 对数 | 无 |
| CLF | 10–80 fF | 对数 | 无 |

每维在指定尺度上分为 10 个等宽 strata，每个 strata 一次采样；使用 NumPy RandomState(42) 和独立排列。W/L 按原量化步长四舍五入并限制在边界内；量化后检查整个八维向量的重复，若发生碰撞仅在同一 strata 内重抽候选，绝不增加实际仿真数量。`sampling_plan.json` 保存 strata、seed 和完整精度参数。候选范围是采样边界，不要求 10 个样本包含上下界。原 PDK、top_tt、27°C、nr=8、multi=1、VDD=0.9 V、共模 0.5 V、差分 AC 每侧 0.5 V（0°/180°）、每侧 CL=40 fF、100 kHz–100 GHz、dec=200、1201 点全部继承旧设置。

## 3. 映射和仿真

沿用已上传的 `ctle_add_rc_cs_clf` 三文件（GitHub main 分支对应 blob SHA：Python 1271abc7f6b9594a3f3a6755eda63b59184aa89c；OCN a8b07b9b9fd2b5e624e44d3506f92429109e04ba；JSON 5090c03f40e000ec174991c5e2129115719c73cd）。原模型参数、网表渲染、端口识别、OP 及 AC 提取方法保留。新增检查：Rs/Cs 直接跨接两个源节点；RLF/CLF 串联支路跨接同一对源节点，中间节点只连接该 RC 支路，与 GitHub 历史网表一致。检查八个设计变量与实际器件属性、连接及生成 deck 内 SI 声明一致；每个 deck 的 SHA-256 保存并在执行前和汇总时再次核对。该检查验证 Spectre 输入文件，不等于验证模型内部有效参数或已实际执行的仿真结果。

## 4. 最终输出结构

```
dataset/setup/stage4/test/CTLE-RC/
├── data/
│   ├── frequency.npy
│   ├── ac_response.npz
│   ├── parameters.csv
│   ├── circuit_op.csv
│   ├── mos_op.csv
│   ├── validation.csv
│   ├── response_metrics.csv
│   └── sampling_manifest.csv
├── config.json
├── topology.json
├── sampling_plan.json
├── template.scs
├── mapping.il
├── summary.json
└── diagnostics/                 # 必要时生成
```

`frequency.npy` 为 float64 (1201,)；NPZ 只含 sample_ids、H_real、H_imag，后两者为 float64 (N_AC,1201)，ID 使用 U15（不截断 ARC_TEST_000001）。AC 有效样本均保留，即使 OP 暂定不合规。没有 AC 的样本仍保留在 parameters、validation、OP、metrics、manifest 的对应行，不伪造 H。全部 AC 失败时 NPZ 矩阵为 (0,1201)。parameters.csv 包含 8 个变量；原 circuit_op、mos_op、validation 字段不删减，包含原全节点附加字段、每样本两行 MOS 记录。`sampling_manifest.csv` 保存 stage、topology、global_lhs、seed、实际 SI 参数、输入哈希、映射检查、AC/OP/执行/提取状态、是否保留诊断。`topology.json` 保存真实器件映射与输入网表哈希。

## 5. 频响指标

复数 H=(Voutp−Voutn)/(Vinp−Vinn)。Magnitude=20log10(|H|)，Phase=angle(H) 转为 degree，均不重复保存。`response_metrics.csv`：

- `lf_gain_db`：100 kHz 的绝对增益；`peak_gain_db`：1201 点全局最大绝对增益；`peaking_db`：两者差值。
- `peak_frequency_hz`：离散原始频率点；同最大值取第一个点。`peak_location` / `peak_boundary_status`：lower_boundary、interior、upper_boundary。
- `post_peak_3db_frequency_hz`：峰后首次下降至 Peak Gain−3 dB 的频率；在对数频率轴上对 dB 线性插值。含零幅值端点时改用幅值插值。`post_peak_3db_status` 区分 crossing、未达到、上边界峰、无有效 AC 等；无交点时留空，不将 100 GHz 伪装成带宽。
- `gain_10ghz_db`、`gain_25ghz_db`、`gain_40ghz_db`、`gain_50ghz_db`：同样按对数频率插值；零增益的对数值未定义时留空，不任意设置 dB 下限。

## 6. 清理与验收

仿真期间 `_work_tmp/ARC_TEST_*/` 保存输入网表、参数、PSF、TSV、日志和状态。整个批次完成 OCEAN 提取后才开始汇总。先在临时发布目录写入数据，回读检查全部 CSV、NPY、NPZ、ID、形状及数值，复制诊断目录并校验内容；写入并回读 summary、同步科研数据及配置文件后仅标记 cleanup_status=pending，不删除 `_work_tmp/`；退出 OCEAN 后由独立 cleanup 命令核对数据及诊断校验和再删除。仿真或核心提取失败，以及有提取异常日志的样本，保留对应原始文件于 diagnostics/。单纯物理 OP 不合规且提取完整不算执行失败，也不删科研数据。全局汇总、磁盘写入或完整性检查失败时停止清理，保留 `_work_tmp/` 以便排查；这种情况下可能尚未形成完整 summary。若清理本身失败，会在 summary 标明。退出非零不意味着数据一定不可用。

`summary.json` 的 planned_count=10；attempted_count 为有执行记录数；spectre_completed_count 为 Spectre 返回成功数；completed_count 为仿真与核心 AC/DC/OP 提取均完成数；failed_count=10−completed_count；ac_valid_count 为 AC 有效数。provisional_op_pass_count 按旧 `parameter_valid=pass` 且 `dc_operating_valid=pass`，strict_provisional_op_pass_count 额外要求 saturation/voltage/body_junction 均 pass；`ac_and_provisional_op_pass_count` 为 AC 与前一口径 OP 同时合规。两个口径均不代表完整 PDK 可靠性认证。另保存数据哈希、诊断 ID、完整性及清理状态。若全部成功且无提取异常，输出无 diagnostics/、无 _work_tmp/。

## 7. 实际已完成的离线检查

- Python 3.6 语法解析；确定性 LHS 数量、strata、量化、参数范围、重复检查。
- 以 GitHub 历史网表的连接关系构建简化结构 fixture（非真实 PDK 模型），验证预检、RC 映射、生成网表声明、篡改拒绝、重复启动拒绝。
- 合成 AC/DC TSV 和执行状态跑通汇总：10/10 成功；混合场景 8/10 完成、9/10 AC 有效、7/10 暂定 OP 合规（包括 OP 不合规仍保留 AC、提取失败保留诊断）；全部失败仍保存 10 个计划样本并生成空 AC 矩阵。测试汇总与清理、15 字符 ID、20 行 MOS 记录、频响边界指标。
- 尚未实际运行 Cadence/Spectre/OCEAN，也没有生成真实 Stage 4 Test 仿真数据；真实 PSF 提取与当前 Linux 模型/许可证需要用户执行验证。旧 GitHub 文件未被修改。

## 8. Errno 39 清理修复及已有结果恢复

`Directory not empty: 'psf'` 在 OCEAN 尚运行时删除 VMware HGFS 共享目录可能发生。新版 `finish` 不再尝试删除任何工作文件，待 OCEAN 退出后手动执行 `cleanup`。对于旧版已发布、`integrity_verified=true` 且 `cleanup_status=failed` 的结果，仅需替换三个脚本文件（JSON 内容不变），在项目根目录运行：

```bash
python3 script/ctle_rc_stage4_test.py cleanup
cat dataset/setup/stage4/test/CTLE-RC/summary.json
```

无需重新仿真或归档现有数据。cleanup 不调用 Spectre/OCEAN，不改动 data/、配置、采样计划；核对 8 个科研文件 SHA-256、CSV/NPZ ID、AC 数组与频率轴，验证诊断副本，针对 ENOTEMPTY/EBUSY/ENOENT/EAGAIN/ESTALE 最多尝试 6 次（指数退避，上限 4 秒）。只删除固定路径下 `_work_tmp/`；再次验证已发布数据后原子更新 summary.json 清理字段。旧版有诊断但无法完整核对原始副本时拒绝清理，不猜测完整性。未发布或哈希不一致的结果拒绝清理。重复执行 cleanup 安全；持续失败时保留剩余临时文件并记录错误，不强行删除。

修复版额外离线验证：旧 summary 恢复、模拟 ENOTEMPTY 两次失败后成功、持续失败 6 次、数据篡改拒绝、诊断副本保留、重复 cleanup、缺少 summary 拒绝。原 LHS 计划与旧版完全一致。未在真实 VMware HGFS/Cadence 环境执行修复。
