# CTLE-RC Stage 4C：冻结候选正式仿真入口

从 **Inverse-main/** 运行，使用与 Stage 4B 相同的 Python → Ocean → Spectre
调用关系；不要直接运行 OCN。本脚本不调用任何采样器。需保留现有
`script/ctle_rc_stage4b.py`，其网表处理、Ocean 提取格式、AC 指标与 Numeric OP
定义作为 Stage 4C 的实际执行依赖。

## 本地文件与依赖

- `script/ctle_rc_stage4c.py`、`script/ctle_rc_stage4c.ocn`、
  `script/ctle_rc_stage4c_v02.json`、`script/run_ctle_rc_stage4c.sh`；
- 现有 `script/ctle_rc_stage4b.py`；
- `dataset/setup/stage4/CTLE-RC/stage4b/template.scs` 与
  `dataset/setup/stage4/CTLE-RC/stage4b/topology.json`（字节与预检报告一致）；
- `dataset/setup/stage4/stage4c_preflight/stage4c_preflight_config.json`、
  `preflight_results.json`、`validation_report.json`、
  `netlist_mapping_review.json`、`development_manifest.jsonl`；
- `dataset/setup/stage4/stage4c_preflight/private_blind/blind_manifest.jsonl`
  与 `reserve_manifest.jsonl`。该目录已有 `.gitignore` 的
  `/private_blind/` 规则；保持私有文件在本机，不放入 Git。
- Cadence Ocean、Spectre、原 Stage 4B 使用的 PDK model include，以及 Python
  的 NumPy。程序按原 Stage 4B 设置给 Cadence 子进程恢复动态库环境，
  Ocean 调用 Python helper 时清除 Cadence 的 `LD_LIBRARY_PATH` 和
  `LD_PRELOAD`。

GitHub 公开预检目录没有三份实际 manifest；在这些文件从**原冻结预检输出**
恢复到本地对应路径之前，正式命令会先失败，绝不重新生成候选或把虚拟测试候选投入扫描。
`private_seeds.json` 不被执行器读取；运行不需要输出私有 seed。

## 启动与维护

```bash
cd /mnt/hgfs/Inverse-main
bash script/run_ctle_rc_stage4c.sh run
```

默认仅运行 9 个开发批次，每批 500 条。盲测 500 条必须显式启动：

```bash
bash script/run_ctle_rc_stage4c.sh run --blind
bash script/run_ctle_rc_stage4c.sh resume
bash script/run_ctle_rc_stage4c.sh resume --blind
bash script/run_ctle_rc_stage4c.sh status
bash script/run_ctle_rc_stage4c.sh status --blind
bash script/run_ctle_rc_stage4c.sh finalize
bash script/run_ctle_rc_stage4c.sh finalize --blind
bash script/run_ctle_rc_stage4c.sh verify
bash script/run_ctle_rc_stage4c.sh verify --blind
bash script/run_ctle_rc_stage4c.sh cleanup
bash script/run_ctle_rc_stage4c.sh cleanup --blind
```

`run` 可重复执行以恢复未完成批次。也可以从项目根目录直接使用
`python3 script/ctle_rc_stage4c.py run`；Shell 入口可处理 Cadence 动态库
环境与 Python 的冲突。`finalize`、`verify` 不会启动 Ocean 或 Spectre。
开发目录为 `dataset/setup/stage4/CTLE-RC/stage4c/`；
盲测为
`dataset/setup/stage4/stage4c_preflight/private_blind/CTLE-RC/stage4c/`。
不同目录分别保存 `raw/`（每个成功样本的原始参数、deck、PSF、TSV、日志）、
`diagnostics/`（所有技术失败的原始资料）、`_state/`、`_checkpoints/`、
`data/`、`summary.json`。私有 blind 数据不会加入开发 data 或开发日志。

## 冻结与补位规则

配置文件 `ctle_rc_stage4c_v02.json` 固定公开预检配置、预检报告、验证报告、
网表映射审阅文件、三份全局清单、三份 RC 子清单及 Stage 4B 网表/topology 的 SHA-256。
每次 `run`/`resume` 开始（维护命令亦然）先完整核对三份完整清单的字节
SHA-256、RC 子清单 SHA-256、UID 顺序、各组数量、9+1 批次、
SI 字段、组内上下限、几何量化、
Stage 4B 模板及 topology 哈希。专项组使用自己的冻结范围：
`low_rlf` 可到 125 Ω；`high_clf` 可到 120 fF。
每批 Ocean 的 Python helper 使用放在私有 Git 忽略目录中的短期 HMAC 缓存，
对父进程 PID/启动身份、split、批次、驱动/OCN/配置哈希及冻结源文件状态做轻量检查；
父进程退出、缓存篡改或冻结源文件变化立即停止。恢复会重新完整读取和核对冻结文件。
Linux 启动前用 `git check-ignore` 和 `git ls-files` 检查私有清单、
私有输出与运行缓存；检查不通过立即停止。
检测到技术失败时，按同组、同 split 的
`reserve_order_within_split` 使用备用 UID；原尝试始终保留。
有效 AC 与完整 OP 但 Numeric OP fail 的样本保留，不补位。
补位耗尽会停止，已有资料保留。
预检协议估算每拓扑预留 50 次额外尝试；这个数字记录在配置和 summary 中，
不是硬性失败阈值。每组每 split 有 32 个冻结备用候选；
`reserve_remaining_by_group` 记录剩余数量，组内备用耗尽才停止。

批次 checkpoint 先完整验收，再等待 Ocean 退出并归档原始文件。
重启时检查已有 checkpoint 并跳过；已开始但未完成的批次依次恢复，
可确认原 Ocean/Spectre 仍活动时停止。不会强杀未知 Cadence 进程。
`cleanup` 只在确认退出、数据发布及哈希校验后处理临时工作目录；
原始 PSF、网表和 checkpoint 继续保留。

## 格式与兼容

`data/` 的八个文件名、CSV 的原字段及顺序、`frequency.npy` 的 1201 点、
`ac_response.npz` 的 `sample_ids/H_real/H_imag` 三数组、MOS/OP
列、复响应极性和指标计算直接采用 Stage 4B 的代码。
`sampling_manifest.csv` 在旧字段末尾增加
`frozen_uid,actual_uid,replacement_for_uid,attempt_number,split,
frozen_config_sha256,frozen_manifest_sha256,technical_failure_count`。
`parameters.csv` 等旧表按**实际成功 UID**编码；
可通过新增列把成功 UID 映射回原计划 UID。
每批 `attempts.csv` 保留失败原因、尝试顺序、原/实际 UID 与输入 deck 哈希。
`summary.json` 记录技术失败和实际尝试次数。

离线验收：

```bash
python3 script/offline_test_ctle_rc_stage4c.py
```

该测试只在系统临时目录构造 **synthetic** 清单及响应，不写正式清单，
不使用私有 seed，不启动 Ocean/Spectre。真实 manifest 全量验收与 Cadence
实际 PDK/OP/PSF 运行仍需在原 VM 本地进行。
