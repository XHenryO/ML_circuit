# E1-B-04A · 用户本地 Cadence 操作指南

对应唯一运行 E1B04A-20261228T101842Z-836aa。A1 已完成，A2 等待用户本地验证。仅在原有 Linux Cadence 环境中由用户启动。脚本只运行 CTLE-IND 的 24 份 AC/DC OP 作业，含必须重跑的 6 份 BASE。不要从历史项目复制运行状态。

## 1　部署

Windows 本地来源为 D:/git_ML_circuit/E2E/runs/e1b04a/E1B04A-20261228T101842Z-836aa/spectre_export/Inverse-main/script/ 。

将里面的 8 个文件以二进制方式原样复制到原 C3B 所在 Inverse-main/script/。保留 LF，避免 Windows 编辑器转码。仅添加新文件，原 script 目录、Stage 4B 数据及脚本全部保留。若目标已有同名异版，另用完整工程副本隔离。无需复制 E2E、训练环境、模型、临时网表或原始 PDK。无需新建输出目录。

- inverse_e1b04a.py 和 inverse_e1b04a_candidates.json
- e1b04a.sha256
- run_ctle_ind_e1b04a.sh、offline_e1b04a.sh、status_e1b04a.sh、resume_e1b04a.sh、recover_e1b04a_psf.sh

虚拟机需要原来的 script/ctle_ind_stage4b.py、ctle_ind_stage4c.py、ctle_ind_stage4c.ocn、ctle_ind_stage4c_v01.json、stage4c_batch_support.py、stage4c_frozen_inputs.py 和 dataset/setup/stage4/CTLE-IND/stage4b/ 下的 config.json、topology.json、template.scs、mapping.il 与 data 下六张原始 CSV 的表头。这些均按历史版本校验。旧 C3B 入口无需执行。

## 2　环境与启动

沿用原 Linux 终端、许可、PDK 和 Cadence 环境。在原 Inverse-main 根目录执行所有 bash 命令。脚本自动切到根目录。需要 Python 3.6+ 和 NumPy，默认 python3。若历史环境另有解释器，可在终端预设 CTLE_PYTHON 为该解释器的绝对路径。脚本只为 Python 隔离 LD_LIBRARY_PATH 与 LD_PRELOAD，Cadence 子进程恢复原值。无需改 PDK 路径。若原 Stage 4B config.json 中 provenance.resolved_model_files 的路径不可读或 SHA256 不一致，请先恢复旧挂载及版本，不能跳过签名。需可写的工程输出目录和本机 /tmp 空间。

~~~bash
pwd
sha256sum -c script/e1b04a.sha256
command -v spectre
command -v ocean
bash script/offline_e1b04a.sh
~~~

离线检查通过后，用户执行以下一条启动命令。不要附加 run 参数。

~~~bash
bash script/run_ctle_ind_e1b04a.sh
~~~

内部逐候选运行已验证的 Spectre PSF binary 命令与独立 OCEAN 提取。7 维参数从冻结清单生成，非参数电路体与历史签名一致。先核验输出身份和进程锁。已完成且校验通过的本轮候选会跳过。技术仿真失败保留首次记录并最多追加一次 retry，OP 不通过照样保存，不按技术失败重复仿真。

## 3　进度与恢复

另开同一工程的终端查询进度。完成数按已验证记录统计，非已启动数。

~~~bash
bash script/status_e1b04a.sh
~~~

输出目录为 dataset/setup/inverse/e1b04a/E1B04A-20261228T101842Z-836aa/CTLE-IND/ 。每个 simulation_uid 在 _work_tmp/fixed/ 有独立的 input.scs、parameters.json、console.log、spectre.log、execution.json 和 PSF。重试单列在 _work_tmp/retry/。extraction_* 子目录保留提取日志和临时目录线索。异常还会记录在 incident_*.json。任何输入、旧输出或 PSF 签名不符时先排查，禁止手改完成标记。不要手动删除锁或并行启动多个驱动。

正常中断后，确认旧进程已退出，再继续。

~~~bash
bash script/resume_e1b04a.sh
~~~

若中断发生在身份文件创建前，重用首次启动命令。已完成 Spectre 但 OCEAN 提取失败时，驱动会继续其他独立候选，保留出错项等待恢复。下面第一条仅针对本次有完整 PSF 且未写入成功记录的项目，在 Linux /tmp 复制并复核签名，再调用 OCEAN。它不会启动 Spectre。第二条负责其余未完成候选及最终导出。

~~~bash
bash script/recover_e1b04a_psf.sh
bash script/resume_e1b04a.sh
bash script/status_e1b04a.sh
~~~

已成功冻结整套 data 后程序只作校验。若有技术失败或 OP Fail，先保留原始状态，不补造响应。遇到 PSF 不完整、PDK 或校验冲突请保留整个目录及日志排查。

## 4　复制回 Windows

以 COMPLETE 和 summary.json 为准。将 Linux 下的整个文件夹

~~~text
dataset/setup/inverse/e1b04a/E1B04A-20261228T101842Z-836aa/CTLE-IND/data/
~~~

复制成下面的目录。不要多套一层 data，不转码、不用 Excel 重存。只需返回 data，PSF、额外日志和原始运行目录保留在虚拟机。

~~~text
D:/git_ML_circuit/E2E/runs/e1b04a/E1B04A-20261228T101842Z-836aa/incoming/data/
~~~

应有 summary.json、candidate_mapping.json、sampling_manifest.csv、parameters.csv、validation.csv、response_metrics.csv、circuit_op.csv、mos_op.csv、frequency.npy、ac_response.npz 和 ac_polar.npz，共 11 个文件。即使存在技术失败也保留所有 24 行状态，失败项不可用响应不得填零。

## 5　A3 导入和分析

在 Windows PowerShell 中从 E2E 运行。每步成功再继续。

~~~powershell
Set-Location D:\git_ML_circuit\E2E
$py = '.\.venv\Scripts\python.exe'
$run = 'E1B04A-20261228T101842Z-836aa'
& $py e1b04a.py import-spectre --run $run
if ($LASTEXITCODE -ne 0) { throw 'Import failed' }
& $py e1b04a.py evaluate --run $run
if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed' }
& $py e1b04a.py verify --run $run
~~~

首次导入成功后按封存副本评价。evaluate 将自动生成 review/e1b04a/E1B04A-20261228T101842Z-836aa/A3/final_report.html 和配套表格及图片。先看 base_consistency.csv 的六个复跑基准和 power_op_summary.csv 的有效性。若基准不一致先查环境，再判断梯度。无需重新生成参数。
