# 四拓扑 Stage 4C 运行说明

在原 Stage 4B 的 Cadence Terminal 中进入 /mnt/hgfs/Inverse-main。每条启动命令负责一个拓扑和一个身份。Development 为 9 × 500，盲测为 1 × 500。相同命令可恢复，全部批次提交后自动合并。

## Development

    cd /mnt/hgfs/Inverse-main
    bash script/run_sd_ctle_stage4c.sh
    bash script/run_ctle_ind_stage4c.sh
    bash script/run_ctle_rc_stage4c.sh
    bash script/ctle_path_stage4c.sh

## Blind Test

    bash script/run_sd_ctle_stage4c.sh --blind
    bash script/run_ctle_ind_stage4c.sh --blind
    bash script/run_ctle_rc_stage4c.sh --blind
    bash script/ctle_path_stage4c.sh --blind

Shell 保留原 Cadence 动态库设置，为 Python 去掉相应环境变量，交回给 Ocean 和 Spectre。四个 OCN 文件是内部 worker，通过对应 Shell 进入。Python 保持 3.6 语法和 API，沿用原 NumPy 与 Cadence 环境。

## 预检、试验与恢复

以下例子用 IND，其他拓扑更换 Shell 文件名即可。preflight 只校验冻结清单、配置和原 Stage 4B 参考文件。pilot 命令会在真实主机上启动仿真，取得第一开发批次的 3 个有效槽位后暂停，技术失败使用冻结 reserve。确认首批样本的 AC、OP 与提取日志后，用标准开发命令继续同一批。重复指定 3 会停在原位置。pilot 只接受 1 至 499 个开发槽位。

    bash script/run_ctle_ind_stage4c.sh preflight
    bash script/run_ctle_ind_stage4c.sh --pilot-slots 3
    bash script/run_ctle_ind_stage4c.sh status
    bash script/run_ctle_ind_stage4c.sh finalize
    bash script/run_ctle_ind_stage4c.sh verify
    bash script/run_ctle_ind_stage4c.sh cleanup
    bash script/run_ctle_ind_stage4c.sh --blind verify

finalize 需要所有批次已提交，verify 校验已发布数据，两者都无需启动 Cadence。cleanup 仅检查并清理已提交批次的成功 PSF，保留失败尝试和诊断。旧实现产生的输出如在目标位置，先退出旧进程并将该目录改名备份。脚本看到无法识别的旧 checkpoint 会停止。旧脚本的备份在 stage4c_previous_20261218，旧版各拓扑 README 仅用于查阅旧版。

如果首次启动的 Ocean 日志显示从 development_001/script/ 查找 OCN，请更新 stage4c_batch_support.py 后重跑原命令。这个版本会用绝对路径启动 worker。仅当冻结输入、其他运行文件和初始批次状态仍符合原配置，且没有样本执行记录时，才会在运行锁内更新旧代码锁。原批次日志会保留。

## 输入和输出

使用预检配置及原始 development、blind、reserve JSONL，保持原文件字节和换行。启动核对配置、报告、全局清单与对应拓扑的 canonical 哈希。将原盲测清单、reserve、私有 seed 和预检配置、报告按原字节备份到访问受限的加密位置。恢复时使用原文件和报告哈希。Git 忽略 private_blind，盲测 OCEAN 的工作目录和日志也位于其中。

| 身份 | 位置（相对于 Inverse-main） |
| --- | --- |
| Development | dataset/setup/stage4/&lt;拓扑&gt;/stage4c/ |
| Blind Test | dataset/setup/stage4/stage4c_preflight/private_blind/stage4c/&lt;拓扑&gt;/ |
| 私有 reserve 索引 | dataset/setup/stage4/stage4c_preflight/private_blind/stage4c/_reserve_index/ |

data/ 延续各自 Stage 4B 的 CSV、1,201 点频率向量与 NPZ 键。sampling_manifest.csv 追加 split、frozen_uid、actual_uid、frozen_candidate_id、attempt_number。sample_id 使用实际接受的 candidate_id，batch_id 使用冻结批次 ID。开发原始候选保留可用的组随机流。无对应值的 Stage 4B seed 和私有 seed 栏位留空。参数、频响及 Numeric OP 的列和单位继续按各自 Stage 4B 解释。逐字段表位于 dataset/analysis/stage4c_csv_compatibility.csv。

每批验收后可重入跳过。技术失败链和补位 UID 记录到 attempts.json，原始失败目录及日志保留在对应身份的 _work_tmp/。同组和同身份的 reserve 耗尽时停止，额外尝试超过 50 次发出提示。AC 与必要 OP 提取完整时，Numeric OP 未通过仍进入正式数据。盲测预算统计保存在私有输出。summary.json 记录尝试、技术失败、补位、AC 有效及 Numeric OP Pass。突然中断而缺少 Spectre 完成标记时，启动次数按已持久化的启动记录统计。

## 离线验收

| 检查 | 结果 |
| --- | --- |
| 四套 Python / JSON 解析、Python 3.6 语法与 Bash 语法 | PASS。Python 3.6 运行时仍待在 CentOS 7 验收 |
| 冻结输入校验 | PASS。开发 18,000、盲测 2,000、reserve 1,536。每拓扑组配额、UID、9+1 个 500 样本批次及参数已核对 |
| 网表 | PASS。用原模板、Stage 4B 解析及渲染函数检查 24 个开发组的代表性 deck。离线临时替代模型文件用于解析，真实 PDK 验证留给 Cadence 主机 |
| OCN 静态检查 | PASS。四套提取过程与母版相同，入口结构已检查 |
| 路径和隔离 | PASS。四拓扑及两身份的目标路径独立，Git 忽略盲测目录且底下没有 Git 跟踪文件 |
| 恢复、补位、Numeric OP 保留、已提交批次跳过、finalize 中断恢复 | PASS。每拓扑用两个合成 TSV 结果槽位运行 Stage 4B collector、状态和发布代码，注入一次必要 OP 缺失。另用 mock Popen 核对原 Spectre argv、超时和 Cadence 环境 |
| CSV / NPZ | PASS。读取真实 Stage 4B CSV 表头并回读测试产物，验证顺序、UID、MOS 行、NPZ 频点和补位关系 |
| 真实 Linux 进程、PDK、OCEAN、Spectre、PSF | NOT_TESTED_SPECTRE。本轮未启动任何正式仿真 |

部署时同时复制四套 Python、OCN、JSON 和 Shell，外加 stage4c_batch_support.py、stage4c_frozen_inputs.py。保留原 Stage 4B 模块、其依赖及落盘的参考配置、模板、映射和 data/ CSV。先逐拓扑执行 preflight，再用开发 pilot 验证目标 Linux 的锁、PDK 文件、OP 层级及实际 1,201 点数据。离线测试入口为 python -B script/test_stage4c_offline.py，结果写入 dataset/analysis/stage4c_offline_acceptance.json。
