# Model C · Step C3B 离线验收与 Linux 手册

实验 FITTING-C3B-01，来源 FITTING-C3A-01。交付时 200 条逻辑记录、177 个物理任务均为 PENDING_SPECTRE。Spectre 0 次，OCEAN 0 次，未使用任何 Cadence 程序。真实指标留空。以下正式、恢复、回传、评价命令供用户分阶段手动执行。

## 1　部署及安全检查

使用原 GNN Step 4A.3 Linux 环境。将 FITTING-C3B-01-incremental.zip 与独立的 archive.sha256 复制到现有 Inverse-main 根目录。若 Windows 和 Linux 使用同一共享目录且脚本已在原处，仍可用 -n 跳过同名文件。校验失败先核实版本，停止启动，不覆盖文件或修改摘要绕过校验。

```bash
cd /mnt/hgfs/Inverse-main
sha256sum -c archive.sha256 && unzip -n FITTING-C3B-01-incremental.zip && sha256sum -c docs/FITTING-C3B-01/SHA256SUMS.txt
bash script/run_sd_ctle_inverse_step_c3b.sh --offline
bash script/run_ctle_ind_inverse_step_c3b.sh --offline
bash script/run_ctle_rc_inverse_step_c3b.sh --offline
bash script/run_ctle_path_inverse_step_c3b.sh --offline
```

包内为 script 下的 inverse_step_c3b.py、inverse_step_c3b_candidates.json、四个 run 脚本和 recover_step_c3b_psf.sh，以及 docs/FITTING-C3B-01 下的 README.md、dependencies.json、SHA256SUMS.txt。校验表列出自身之外九项，外部摘要覆盖整个 ZIP。无历史结果、PDK、许可证、用户环境设置。全部 .sh 使用 LF。

原目录依赖和 SHA-256 见 dependencies.json。沿用四个 Stage 4C 适配器、OCN 提取过程、配置、Stage 4B 和共用 Python 依赖，读取 dataset/setup/stage4/<拓扑>/stage4b/ 的签名模板、配置、映射和六份 CSV 的表头。无需训练工程、PyTorch、旧候选或盲测清单。Linux 需 Bash、Python 3.6+、兼容 NumPy、fcntl、/proc、可用互斥锁和原子改名。默认 python3，可沿用 CTLE_PYTHON。Shell 在 Python 侧隔离 LD_LIBRARY_PATH、LD_PRELOAD，保留 Cadence 子进程环境。正式运行还要求原有 Spectre、OCEAN、许可、原模型路径和文件哈希。--offline 临时使用解析占位 include，渲染后恢复历史 PDK 路径，正式模式校验真实文件。

## 2　仅由用户启动正式仿真

四个终端各自进入 /mnt/hgfs/Inverse-main，分别选一条执行。确认离线检查均通过并有相应许可、磁盘空间后再启动。无参数显示帮助。每个入口仅处理自己的拓扑。

```bash
bash script/run_sd_ctle_inverse_step_c3b.sh run
bash script/run_ctle_ind_inverse_step_c3b.sh run
bash script/run_ctle_rc_inverse_step_c3b.sh run
bash script/run_ctle_path_inverse_step_c3b.sh run
```

只读查询和汇总可在同一根目录执行。进度以已提交记录计，COMPLETE 表示该拓扑已经发布，可能包含技术失败。若中断，待原驱动及子进程退出，重复该拓扑原 run 命令。无需手工 prepare 或 finalize。

```bash
for t in sd_ctle ctle_ind ctle_rc ctle_path; do bash "script/run_${t}_inverse_step_c3b.sh" status; done
```

目录为 dataset/setup/inverse/step_c3b/FITTING-C3B-01/<拓扑>/。每拓扑独立 .lock、identity.json、_work_tmp/fixed 和 _work_tmp/retry。运行时核对冻结清单、历史脚本、模板、参数、输入 deck、提取过程与已有记录签名。成功记录跳过。逐物理设计打印进度并保存 record.json，整拓扑核对完成后原子发布 data，再补齐根 summary.json。保留诊断和失败现场，成功且无诊断的 PSF 在验收并等待进程退出后按历史流程清理。运行中不要移动目录或替换脚本。

每个设计正常一次，同参数技术失败最多 retry 一次。AC_INVALID 为 AC 判据未过，OP_INVALID 为 OP 字段缺失或提取不完整，其余技术错误按 TECHNICAL_FAILURE 及原因记录。NUMERIC_OP_FAIL、NUMERIC_OP_UNKNOWN 保留原样，不当作 SUCCESS，不触发补位或性能重试。技术失败、重复提取和中断分开计数。无法确认已完成 Spectre 的 PSF 完整性时停止保留现场。不会因误差大而更换设计。

## 3　Spectre 已完成而 OCEAN 中断

先看 status、终端及对应 UID 的 ocean_console.log。若原驱动和子进程均退出，原 run 可继续已有 PSF 的未完成提取。若共享目录提取反复中断，可改用下列本地恢复。将示例的拓扑和 UID 换为实际失败项，若位于 retry，给两行恢复命令均加 --batch retry。不要与 run 并发。

```bash
cd /mnt/hgfs/Inverse-main
bash script/recover_step_c3b_psf.sh sd_ctle C3B_001
```

默认仅检查身份、输入、执行状态、PSF 索引、二进制尾部和签名并试复制。确认检查通过后用户才可手动执行下一行，会启动 OCEAN，仅做该 UID 的提取。成功后再运行对应拓扑原 run。

```bash
bash script/recover_step_c3b_psf.sh sd_ctle C3B_001 --extract
```

恢复只在 /tmp 下的隔离副本读 PSF，复核源文件不变、AC 和 OP 可提取后才提交提取标记。保留之前的部分输出和日志。若校验失败，请保留整个 UID 目录和终端报告的 /tmp 路径，不伪造完成标记。恢复脚本无 Spectre 启动路径。

## 4　仿真后回传清单

待四个 status 均为 COMPLETE 且进程已退出，在原目录执行。--pack 只核对并打包，不启动仿真。它核查四个拓扑身份、清单、汇总、数据签名、UID、参数、AC、OP、每次尝试的记录和技术失败日志。已有同名包时拒绝覆盖。缺失时保留目录并查明原因。

```bash
cd /mnt/hgfs/Inverse-main
env -u LD_LIBRARY_PATH -u LD_PRELOAD "${CTLE_PYTHON:-python3}" -B script/inverse_step_c3b.py --pack && sha256sum FITTING-C3B-01-return.tar.gz > FITTING-C3B-01-return.tar.gz.sha256
tar -tzf FITTING-C3B-01-return.tar.gz | grep -E '/data/(ac_response.npz|frequency.npy)$'
```

最后应列出 8 项。完整回传 FITTING-C3B-01-return.tar.gz 及其 .sha256，禁止仅发 CSV 或通过 Git 忽略规则筛选。包内应包含以下内容。

- SD-CTLE、CTLE-IND、CTLE-RC、CTLE-Path 每个目录下的 identity.json、summary.json、data/summary.json、data/candidate_mapping.json。
- 各 data/ 下的 sampling_manifest.csv、parameters.csv、circuit_op.csv、mos_op.csv、validation.csv、response_metrics.csv、frequency.npy、ac_response.npz。四份 NPZ 均须包含 sample_ids、H_real、H_imag，列数 1201。
- 完整 _work_tmp，包括 fixed 和实际发生的 retry、input.scs、parameters.json、execution.json、record.json、console.log、spectre.log、ocean_console.log、提取输出、失败或诊断 PSF 等实际留存文件。尚未进入相应环节的尝试可能没有后续日志。另附原 C3B driver 和候选 JSON。
- 先核对包摘要。共享目录已同步时直接使用原结果。否则解到临时目录，核对 script 两份文件与本地摘要后只把新增 dataset/setup/inverse/step_c3b/FITTING-C3B-01 原样放回 Inverse-main 对应位置，不覆盖已有结果。

## 5　回传后在完整仓库评价

从 Windows 仓库根目录先运行第一行。仅 READY 后再手动运行第二行。缺失时查看 reports 下的 availability.json，含分拓扑提交数、发布状态和未完成 UID。已提交但未整拓扑发布时执行原 run 完成发布。

```powershell
& .\demo\.venv\Scripts\python.exe -B .\demo-Fitting\inverse\step_c3b\evaluate.py
& .\demo\.venv\Scripts\python.exe -B .\demo-Fitting\inverse\step_c3b\evaluate.py --evaluate
```

按 simulation_uid 和 sample_ids 联结，禁止按数组位置猜测。继承 4A.3 的技术成功行进入参数、OP、验证、响应指标和 NPZ，sampling_manifest 保留所有物理记录及技术失败原因。OP 提取失败时即使有部分 AC 原始数据也不混入技术成功数组。另列 ac_data_pass、op_data_pass、numeric_op、可靠性、功耗和可用于 dB 的 ac_available。后者要求技术成功且整条复数响应有限、模非零。按 candidate_mapping 回填全部 200 行，失败保留空指标。共享设计的真实结果和重试状态一致，预测按各自来源保留。

正式输出位于 demo-Fitting/results/inverse/STEP_C3B/FITTING-C3B-01/evaluation/。physical.csv 统计物理执行，logical_metrics.csv 分网格、误差类型展开，focus.csv 标出 MP_4A_000767、PATH_4C_D_001218、RC_4C_D_001651。gnn_control.csv 单列历史对照。statistics.csv、thresholds.csv、influence.csv、paired.csv、paired_statistics.csv、paired_loo.csv 和 complete.json 用于分层和配对复核。

- 主口径沿用 frequency.csv 与 targets.npz 的零基 200 点索引，端点 0 和 1200。补充口径为 1201 点。10–40 GHz 闭区间分别有 20 和 121 点。C 的 200 点来自存档 quantized_db，1201 点由冻结系数前向计算。GNN 仅 200 点有归档预测，1201 点只对照真实误差。无插值。
- 对每个目标按 20 log10 |H| 计算预测减目标、实测减目标、预测减实测。分别保存全频、核心、加权 RMSE，权重为两者均方各半再开方。另存最大绝对误差与频率、100 GHz 带符号偏差。
- 各组按全体及各拓扑、Full / Regular / Difficult 汇总均值、中位数、P90、P95、最大值。按 0.05、0.1、0.25、0.5、1、2 dB 统计全频、核心、同时满足。end_to_end 用可用 AC 达标数除计划数，conditional_ac 除可用 AC 数，available_rate 按当前指标可计算样本统计。OP 通过数独立报告。
- IQR、MAD、平方贡献和逐目标剔除仅作敏感度分析。D−E 比较预算，D−C 比较初始化，B−E 比较边界，A−B 比较 B1 预算。A–D 同组减历史 GNN，E 无 GNN 配对。仅对双方有值的同一目标作差，同时剔除同一 UID。shared 标出物理复用，不能把共享结果当成两份独立证据。

## 6　离线验收报告

|组|方法|边界|预算|逻辑数|
|---|---|---|---:|---:|
|A|NN_C|B1|200|40|
|B|NN_C|B1|500|40|
|C|Random_C|B2|2000|40|
|D|NN_C|B2|2000|40|
|E|NN_C|B2|500|40|

NN 为原近邻初始化。每组同一有序 40 个目标，各拓扑 6 核心、2 普通、2 困难。每组 Regular 32 和 Difficult 8。GNN 4A.3 原为四组 160 项，本次使用 C3A 胜者，增加 E，按物理身份合并。源 batch、start、init_uid、预测行、迭代、标签和系数签名见完整 JSON。目标 stage、sampling_group 与初始化 init_stage、init_group 单独保存，112 条目标和初始化 stage 不同。保留 28 条风险标记和 54 条 quant_hit，含困难和外推。无训练、重新优化、重选或重新量化。

|拓扑|参数维度|逻辑|物理|单例|B/E 共享|
|---|---:|---:|---:|---:|---:|
|SD-CTLE|6|50|40|30|10|
|CTLE-IND|7|50|44|38|6|
|CTLE-RC|8|50|48|46|2|
|CTLE-Path|11|50|45|40|5|
|合计| |200|177|154|23|

按拓扑、签名电路上下文及注册顺序的全部 SI 浮点精确值去重。23 对均是同目标 B/E，SD 的这两组物理设计全部相同。逐对目标及两条 candidate_uid 见 duplicates.csv，完整映射见 candidate_to_simulation.csv。边界判定仅允许 1e-12 相对序列化误差，例如 RC 的 9.99999999999999e-15 F 原值保留。B2 RLF 125–1000 Ω、CLF 10–120 fF，另受各自边界约束。物理键和网表回读不使用容差。

|检查|结论|证据和限制|
|---|---|---|
|来源与覆盖|PASS|C3A 26 项文件签名、640 条正式胜者和起点交叉核对、200 条入选、1600 项 SI、A–D 的 160 组目标对应。依赖未发现阻断性缺失、空文件、LFS 指针或签名冲突|
|网表与提取文本|PASS|全部 177 份 input.scs 及提取 OCN 在临时目录生成。与历史 160 份输入的非参数行签名按拓扑一致，参数精确回读，端口、W/L、共享电感、RC 支路、Path 辅助偏置和极性均核查|
|固定条件|PASS|TT、top_tt、Vdd 0.9 V、Vin 和 Vdc 0.5 V、CL 40 fF、temp 和 tnom 27 °C、reltol 1e-3、vabstol 1e-6、iabstol 1e-12、nr 8、multi 1、acResp ac start=100k stop=100G dec=200。H 为 (Vout+ − Vout−)/(net3 − net4)|
|频率与预测|PASS|100 kHz–100 GHz 1201 点、200 点索引和核心掩码一致。全部 200 条冻结预测与 1201 点前向取子集绝对差不超过 1e-8 dB|
|入口|PASS|Windows Git Bash 运行五份 bash -n，四入口无参帮助、--offline 和 status，Python 3.6 语法静检。正式路径未创建|
|合成状态与后处理|PASS|临时目录禁止外部进程，177 个物理记录、185 次合成尝试，覆盖断点、重试上限、OP 失败与未知、提交中断恢复、重复发布、共享回填、配对、缺失或篡改拒绝。模拟回传包核对四套二进制数据、映射、验证及 185 份尝试日志|
|PSF 保护|PASS|只读核查 stage4/test 每拓扑 10 组旧 PSF 的结构。隔离合成文件验证恢复身份、试复制、错 UID、截断拒绝。历史 step4a3 已无原 PSF，无法从它重放|
|真实环境|NOT_TESTED|Linux 实机 Python/NumPy、共享卷 flock、PDK、许可、Spectre、OCEAN、真实 PSF 读取与恢复、真实后处理评价均未测试。离线通过不表示电路通过|

## 7　完整工程内的复核路径

- Inverse-main/script/ 中增量包所列七个文件。清单 SHA-256 为 d9d5a1248a27432a36249f040316db298945dcbbd21b77cf37dad59a802e7319。
- demo-Fitting/inverse/step_c3b/ 下 generate.py、validate.py、evaluate.py，demo-Fitting/scripts/package_c3b.py。validate.py 和打包复验只在正式运行前使用。打包脚本会在仅补齐 dependencies.json 列出依赖和表头的临时目录解压并复跑安全入口，通过才交付 ZIP。
- demo-Fitting/results/inverse/STEP_C3B/FITTING-C3B-01/ 下 logical_candidates.csv、unique_simulations.csv、candidate_to_simulation.csv、duplicates.csv。
- demo-Fitting/reports/inverse/step_c3b/ 下 README.md、offline_checks.json、availability.json、dependencies.json、SHA256SUMS.txt、archive.sha256。增量包位于 Inverse-main 根目录。
