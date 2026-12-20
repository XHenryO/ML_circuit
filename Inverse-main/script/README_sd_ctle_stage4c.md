# SD-CTLE Stage 4C 修订版

本版只负责 SD-CTLE。请在运行 Stage 4B 的 Linux Terminal 中使用。不要直接启动 OCN。脚本从冻结清单读取候选，运行时不会调用采样器。

## 安装

先确认旧版 Stage 4C 的 Shell、Python、Ocean 和 Spectre 任务均已退出。若已有 Stage 4C 输出，保留原目录并备份。将 ZIP 中的 `script/` 文件合并到项目的 `Inverse-main/script/`，覆盖同名 Stage 4C 脚本。不要覆盖 Stage 4A/B、冻结预检文件、私有清单或 demo。

从 `Inverse-main/` 解压下载的 ZIP，路径换成实际下载位置。

```bash
unzip -o /path/to/sd_ctle_stage4c_revised.zip -d .
```

保留原项目的 `sd_ctle_stage4b.py`、`sd_ctle_five.py`、`sd_ctle_joint.py`、`sd_ctle_v03.json`，以及 `dataset/setup/stage4/SD-CTLE/stage4b/` 下的模板、配置和拓扑。沿用 Stage 4B 的 Cadence、PDK、Linux、Python 3 和 NumPy 环境。驱动依赖 Linux `/proc`、`fcntl` 和 Git。默认使用 `python3`，如有需要可用 `CTLE_PYTHON` 指定解释器路径。

预检目录为 `dataset/setup/stage4/stage4c_preflight/`。原始 `development_manifest.jsonl` 和 `private_blind/blind_manifest.jsonl`、`private_blind/reserve_manifest.jsonl` 必须存在。其余冻结配置、报告和映射审查文件也必须保留原始字节。脚本检查全部清单哈希、UID、参数单位、上下限、几何量化、组别、批次、LHS 记录和参考文件。开发启动也会在内存中核验私有清单，开发输出不保存盲测候选或私有种子。私有目录必须被 Git 忽略且未被跟踪，忽略规则不替代本地权限管理。

## 启动与恢复

默认只运行开发集 4500 组，9 批，每批 500。再次执行同一命令可恢复，已验收批次会被跳过。

```bash
bash script/run_sd_ctle_stage4c.sh
```

盲测 500 组必须单独显式启动，默认开发任务不会接着运行盲测。盲测恢复也必须带 `--blind`。

```bash
bash script/run_sd_ctle_stage4c.sh --blind
```

旧版若已初始化或产生批次，先完成上述安装并确保旧任务退出，再对已有的每个身份分别执行迁移。迁移只接受已识别的上一版代码哈希，校验冻结计划、已有记录和已提交批次后写入运行代码锁。不会重写历史采样计划或输出数据。未初始化的身份无需迁移。若出现不匹配，请保留现场并检查版本。

```bash
bash script/run_sd_ctle_stage4c.sh adopt
bash script/run_sd_ctle_stage4c.sh --blind adopt
```

Shell 保存 Cadence 的 `LD_LIBRARY_PATH` 和 `LD_PRELOAD`，清除它们后启动 Python，再为 Ocean 和 Spectre 子进程恢复所需环境。驱动持有 Linux 文件锁。中断后若受管理的进程仍存活，请等待其退出。未知状态文件和原始文件会保留。程序不会强制终止未知 Cadence 进程。

## 维护

以下命令均从 `Inverse-main/` 执行。默认只针对开发输出；私有盲测维护命令加 `--blind`。

```bash
bash script/run_sd_ctle_stage4c.sh preflight
bash script/run_sd_ctle_stage4c.sh deck-check
bash script/run_sd_ctle_stage4c.sh status
bash script/run_sd_ctle_stage4c.sh budget
bash script/run_sd_ctle_stage4c.sh finalize
bash script/run_sd_ctle_stage4c.sh verify
bash script/run_sd_ctle_stage4c.sh cleanup
bash script/run_sd_ctle_stage4c.sh --blind status
bash script/run_sd_ctle_stage4c.sh --blind budget
bash script/run_sd_ctle_stage4c.sh --blind finalize
bash script/run_sd_ctle_stage4c.sh --blind verify
bash script/run_sd_ctle_stage4c.sh --blind cleanup
```

`preflight` 不运行仿真。`deck-check` 在内存中检查所选身份的少量网表，需要本地可读的 PDK 模型。`finalize` 只合并已提交并验收的全部批次，不启动仿真。正常运行结束时自动合并并验证。 `verify` 检查已发布结果、批次和原始输入。`cleanup` 仅在发布通过且受管理的进程退出后，将原始工作目录延迟归档到 `raw/`，保留 PSF、日志及失败记录。遇到文件锁会重试，仍失败可稍后重试。

## 配额与失败

| 组 | 开发 | 盲测 |
| --- | ---: | ---: |
| global_lhs | 2300 | 200 |
| high_frequency_tradeoff | 1150 | 200 |
| high_frequency_extension | 80 | 20 |
| high_frequency_long_channel | 370 | 80 |
| high_peaking | 600 | 0 |
| 合计 | 4500 | 500 |

技术失败包括 Spectre 未完成、AC 无效、必要 OP 提取缺失、提取不完整及 MODEL_RANGE。按同拓扑、同组、同 split 的冻结 reserve 顺序补位。reserve 耗尽即停止。有效 AC 且 OP 提取完整的数值 OP 不通过样本保留并打标签。不会根据响应或 OP 筛选盲测。

`budget_report.json` 监控每拓扑 50 次额外仿真的预算。每个原始 UID 的首次启动计为计划内，reserve 的启动及同一原始 UID 的重复启动计为额外。已落盘的启动意图尚不能确认是否启动时，计入保守上界。`not_started` 不计为启动。报告另列技术失败和记录的尝试数。预算是告警指标，不会自动更改冻结补位顺序或在达到 50 时终止；reserve 耗尽仍会停止。开发报告只含开发数据。显式盲测的私有报告包含盲测和已有开发输出的拓扑合计；若开发尚未完成，该合计只是当前已记录值。运行中每批及退出时更新报告，也可用 `budget` 查看当前统计。

## 输出与格式

开发输出位于 `dataset/setup/stage4/SD-CTLE/stage4c/`。盲测输出仅位于 `dataset/setup/stage4/stage4c_preflight/private_blind/stage4c_results/SD-CTLE/`。请确保此私有目录继续受 Git 忽略，并在本地限制访问。不要把盲测终端输出重定向到公开日志。

各身份分别保存 `data/`、`sampling_plan.json`、`state.json`、配置、映射、检查点和原始尝试。Stage 4B 的 CSV 列和 NPZ 键保留，`frequency.npy` 为 1201 点 float64，`H_real`、`H_imag` 形状为有效样本数 × 1201。采样清单的 ID 使用实际仿真 UID。`attempts.csv` 记录原冻结 UID、实际 UID、前次 UID、技术状态和启动意图数。原始输入与日志保留在 `_work/` 或 `raw/`，每批发布位于 `_checkpoints/`。盲测不并入开发 `data/`。

电路、端口自动识别、六变量 SI 映射、W 10 nm / L 1 nm 量化、nr=8 / multi=1、差分极性、TT/27°C、40 fF、Vin_cm=0.5 V、100 kHz–100 GHz 的 1201 点 AC 和数值 OP 判据沿用 Stage 4B。响应保留复数实虚部，指标及插值沿用 Stage 4B。

## 离线测试

测试使用临时合成清单、波形和进程替身，不启动真实 Cadence。

```bash
env -u LD_LIBRARY_PATH -u LD_PRELOAD python3 script/test_sd_ctle_stage4c.py
bash -n script/run_sd_ctle_stage4c.sh
```

见 `SD_CTLE_STAGE4C_OFFLINE_REPORT.md` 和 `SD_CTLE_STAGE4C_FIX_REPORT.md`。真实私有清单、PDK、Ocean、Spectre 和 PSF 仍需在本地验证。
