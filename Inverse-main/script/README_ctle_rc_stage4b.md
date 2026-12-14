# CTLE-RC Stage 4B 使用说明（v01）

本次只运行新增 4,000 组，8 × 500；不读取旧频响参与训练、不重做 Stage 4A、不运行 Stage 4C，不覆盖历史数据。以实际 GitHub Stage 4A 文件为母版，保留原 Spectre、OCEAN、PDK、网表解析及 RC 映射。Python 3.6 + NumPy，无新增第三方依赖；Linux 需已有 Cadence 环境及 ADE 原网表。

## 1. 安装与启动

将 `ctle_rc_stage4b.py`、`ctle_rc_stage4b.ocn`、`ctle_rc_stage4b_v01.json` 放在 `/mnt/hgfs/Inverse-main/script/`。不要覆盖原 Stage 4A 或 Test 文件。Python 驱动负责逐批启动 OCEAN、等待退出、提交检查点与独立清理；不要直接启动 OCN。

```bash
cd /mnt/hgfs/Inverse-main
export CTLE_CADENCE_LD_LIBRARY_PATH="$LD_LIBRARY_PATH"
export CTLE_CADENCE_LD_PRELOAD="$LD_PRELOAD"
env -u LD_LIBRARY_PATH -u LD_PRELOAD python3 script/ctle_rc_stage4b.py plan > /tmp/ctle_rc_stage4b_plan.json
```

检查计划中的 `count=4000`、`duplicate_count_after_quantization=0`、`duplicate_count_against_history=0`、`history_check.rows=2203`。阶段 seed=4203，组 seed=420301–420308，Batch 分配 seed=420300（延续 Stage 4A 规则）。plan 只读历史文件并输出 JSON，不执行仿真，不生成正式输出目录。`run` 会重新用同一历史快照生成计划并将其锁定到正式 `sampling_plan.json`；历史文件在 plan 与 run 之间不得变动。

```bash
env -u LD_LIBRARY_PATH -u LD_PRELOAD python3 script/ctle_rc_stage4b.py run
```

命令在原有 Cadence shell 中执行，不能全局 unset 动态库变量。Python 使用干净环境，Cadence 子进程恢复原有环境。每次开新 Terminal 应重新 export 两个变量。

## 2. 固定采样计划

| Group | Total | B001–B004（每批） | B005–B008（每批） | Group seed |
|---|---:|---:|---:|---:|
| global_lhs | 2100 | 263 | 262 | 420301 |
| moderate_peaking | 700 | 87 | 88 | 420302 |
| high_frequency | 300 | 38 | 37 | 420303 |
| dual_objective | 300 | 37 | 38 | 420304 |
| high_peaking | 400 | 50 | 50 | 420305 |
| low_rlf | 80 | 10 | 10 | 420306 |
| low_clf | 60 | 8 | 7 | 420307 |
| high_clf | 60 | 7 | 8 | 420308 |
| 合计 | 4000 | 500 | 500 | |

八个组完整 SI 参数范围写在 JSON 中，W/L 线性，其他参数对数，W/L 量化分别 10 nm/1 nm。每组先生成整体 LHS，按独立 seed 进行分配，再按固定配额划入 8 批。实际量化后的几何变量可能共享值，完整八变量向量不得重复。候选重复时仅在同一组原 LHS strata 重新抽取，最多 128 次，无法解决则拒绝计划；不使用仿真结果决定补样。

Global RLF 250–1000 Ω、CLF 10–80 fF；low_rlf 125–250 Ω、high_clf 80–120 fF 为授权扩展，low_clf 10–20 fF 是 Global 内部定向组。`sampling_group` 区分全部专项，`exploratory_group` 沿用 4A 定义（授权超 Global 范围的组），`outside_global_bounds` 记录实际越界参数名。合法扩展不触发 `parameter_valid=fail`，原模型约束仍有效。

## 3. 历史去重（只读）

正式 plan/run 必须可读取项目根目录相对路径下的六份原始 parameters.csv（GitHub 已核对文件路径、字段和记录数）：

| 路径 | 记录数 |
|---|---:|
| dataset/setup/stage4/CTLE-RC/stage4a/data/parameters.csv | 1000 |
| dataset/setup/add_rc/lhs500_v03_urc2h5t2/CTLE_Dataset/04_CTLE_ADD_RC/parameters.csv | 500 |
| dataset/setup/add_rc/stage3b592_v03_3bb9c0ku/CTLE_Dataset/04_CTLE_ADD_RC/parameters.csv | 592 |
| dataset/setup/add_rc/cs_clf52_v03_jh7icnpx/CTLE_Dataset/04_CTLE_ADD_RC/parameters.csv | 52 |
| dataset/setup/add_rc/single54_v03_hhdo78ls/CTLE_Dataset/04_CTLE_ADD_RC/parameters.csv | 54 |
| dataset/setup/add_rc/smoke5_v03_1a97hkae/CTLE_Dataset/04_CTLE_ADD_RC/parameters.csv | 5 |
| 合计 | 2203 |

使用完整 8 变量 SI 向量，解析为 float64，比较键采用 15 位有效数字以兼容历史浮点文本序列化；仅用于保守判重，原始及实际参数不做 15 位舍入、不修改旧 CSV。历史失败/重复对照样本也纳入判重。记录每个历史文件的原始字节 SHA-256、行数、唯一键数，记录被拒绝历史/内部候选数量。任何必需文件缺失、格式或样本数量异常则停止，不跳过历史去重。恢复时使用已冻结计划和元数据哈希，不重新抽样。

## 4. 恢复及清理命令

在同一 Cadence shell（新 shell 先恢复 export）运行：

```bash
env -u LD_LIBRARY_PATH -u LD_PRELOAD python3 script/ctle_rc_stage4b.py status
env -u LD_LIBRARY_PATH -u LD_PRELOAD python3 script/ctle_rc_stage4b.py resume
env -u LD_LIBRARY_PATH -u LD_PRELOAD python3 script/ctle_rc_stage4b.py cleanup
env -u LD_LIBRARY_PATH -u LD_PRELOAD python3 script/ctle_rc_stage4b.py finalize
env -u LD_LIBRARY_PATH -u LD_PRELOAD python3 script/ctle_rc_stage4b.py verify
```

`run` 仅允许新目录；`resume` 保留计划，跳过已提交批次、继续未开始样本；有已完成 Spectre 状态/成功终态日志与 PSF 的样本直接提取，已记录提取状态并通过文件哈希的样本不再执行。未记录完整终态而留下不确定的仿真痕迹沿用 4A 策略标记 interrupted 并保留诊断，不猜测成功、不自动重复仿真。确认 OCEAN/Spectre 进程已退出后再恢复。文件锁为同一 Linux VM 本地锁，不能多 VM 同时运行同一输出目录。

每批终态后提交验证过的 Checkpoint，OCEAN 退出后再清理样本工作目录（原六次共享文件系统删除重试）。清理失败停止，可靠 Checkpoint 保留。`cleanup` 不仿真；可清理已提交批次。`finalize` 不仿真；只接受全部八个 Checkpoint 或已发布/待发布的最终结果，自动安全合并及清理。合并或清理失败后可重试，不删除或手动覆盖已发布结果。`verify` 只读验证最终文件的实际字节哈希、CSV/NPZ 样本关联、参数、频率、指标、OP、统计。

## 5. 最终输出与字段

`dataset/setup/stage4/CTLE-RC/stage4b/`：

```
stage4b/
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
└── diagnostics/   # 必要时
```

全部 ID 为 ARC_4B_000001–ARC_4B_004000。frequency.npy 为 float64 (1201,)；NPZ 三字段，复数实部/虚部 float64 (N_AC,1201)，ID 动态字符串类型。AC 无效样本无虚假频响，但保留状态及参数。正常全计划 CSV 有 4000 个样本记录；MOS 每样本 2 个器件记录。AC 有效而 numeric OP 不合规的数据保留。numeric_op_pass 继续采用指定 10 个条件、region pass/unknown、MODEL_RANGE 排除；dc_operating_valid 与 final_valid 独立保存。指标与 4A 一致，LF=100kHz，峰值并列取首个，log-frequency 上 dB 插值，无法定义留空。运行过程中 _work_tmp/、_checkpoints/ 存在，最终数据完整验证后删除，不永久保留 Batch 副本。

## 6. LF 与 Git 字节哈希

新 CSV 强制 UTF-8、LF，写完 fsync 再读回并计算真实字节 SHA-256；验证拒绝 CR 字节与任何哈希差异，不修改科研数值、不用归一化哈希代替真实哈希。历史 CSV 可以是 CRLF，读取原始参数时记录其实际字节哈希。

建议在 Git 仓库根目录的已有 `.gitattributes` 中追加（不要覆盖已有文件；仅对 Stage 4B 生效）：

```gitattributes
/Inverse-main/dataset/setup/stage4/CTLE-RC/stage4b/** -text
```

这样 Git 不会对这些文件做 CRLF/LF 自动转换，保留写入时的字节。若 `.gitattributes` 位于 Inverse-main 内，则使用 `/dataset/setup/stage4/CTLE-RC/stage4b/** -text`。应在首次 git add Stage 4B 数据前设置；不要执行针对历史数据的 `git add --renormalize .`。检查 `git check-attr text -- Inverse-main/dataset/setup/stage4/CTLE-RC/stage4b/data/parameters.csv`，预期 `text: unset`（从仓库根目录运行）。如果有更深层级属性，应确认最终生效结果。验证必须基于实际工作树文件，不能通过重写 summary 哈希掩盖转换。

## 7. 验收

执行 `verify` 后检查 `summary.json` 中 planned_count=4000、attempted_count=4000、8 个 batch_summaries、frequency_points=1201、duplicate_count_after_quantization=0、duplicate_count_against_history=0、integrity_verified=true、cleanup_status=complete。实际 AC/OP/失败数量由 Spectre 决定，不预设通过率。不要把模拟测试数值当成科研结果。

离线测试使用独立临时目录的合成历史 CSV 和合成 AC/OP 记录，验证分组、重复冲突重采样、缺历史文件拒绝、恢复、检查点、LF 字节哈希、合并与清理。真实历史完整 8 维向量在用户机器上的 plan/run 阶段读取验证。未启动 Cadence 或正式 4000 组仿真。未改动 GitHub 或历史数据。
