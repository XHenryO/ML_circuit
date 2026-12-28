# CTLE-IND 参数与接口参考

## 输入

一个文件对应一组参数。复制 `assets/ctle_ind.json`，另存为 UTF-8 JSON。只允许下表七个键，值用 SI 单位的有限数字。缺项、重复键、额外键、布尔值、字符串或超出范围都会失败。表中范围含端点。脚本不裁剪参数。

| 字段 | 物理量 | 输入单位 | 允许范围 | 步长 |
|---|---|---|---|---|
| `w_finger_m` | 每指宽度 | m | 0.3–2.7 µm | 10 nm |
| `l_m` | 沟道长度 | m | 30–216 nm | 1 nm |
| `rl_ohm` | RL | Ω | 75–600 Ω | 连续 |
| `rs_ohm` | Rs | Ω | 50–1000 Ω | 连续 |
| `cs_f` | Cs | F | 10–300 fF | 连续 |
| `ibias_a` | 偏置电流 | A | 100–1500 µA | 连续 |
| `ind_h` | 电感 | H | 0.2–3.6 nH | 连续 |

例如 82 nm 写为 `82e-9`，150 µA 写为 `150e-6`。必要时在上游另行检查更严格的设计约束。服务只接受 CTLE-IND 参数，不接受任意网表、Shell 命令、模型路径或其他拓扑。

## 任务身份

- `experiment_id` 与 `candidate_id` 均为 1–64 个 ASCII 字母、数字、下划线或连字符，首字符为字母或数字。每次有意复测都要使用新的候选名或实验名。
- 包内 CLI 根据实验名和候选名生成稳定的 `job_id`，与文件名、参数值和聊天会话无关。`plan` 离线计算 ID 和参数摘要，不预留任务。调用前保存这两个值和输入。改参数时为新设计选择新候选名。
- `run` 先打印计划，收到 `accepted` 才表示已受理。`result` 表示已校验并取回。客户端的意图记录位于 `$HOME\.ctle-spectre-client\<job_id>.json`。存在记录仅说明曾准备提交。以服务返回的任务状态为准。
- `collect` 等待并校验原任务，首次成功取回会确认收件。若指定 `--out`，使用尚不存在的新目录。`--timeout` 默认为 1650 秒，等待超时不会终止 Linux 上的仿真。保存日志时注意每行是一个独立 JSON 对象。

<a id="batch"></a>
## 连续调用

明确需要多组时，用一个新的实验名和一张固定候选清单。先逐组 `plan`，保存候选名、参数摘要、job_id，确认组数与用户要求一致。按清单串行执行，每次只处理一组。每条命令用各自的 `--candidate`、`--params`、`--out`。检查退出码、`result` 和实际任务状态后再继续，遇到异常先核查原任务。切勿无条件重跑整个列表。

2.1.0 的默认总实验数、累计仿真数和每实验次数均无限制。`--limit N` 为新实验设置可选的局部上限。复用实验时保持一致，已耗尽或关闭的实验不可继续。`available_to_submit=null` 配合 `status=OPEN` 表示不限次数，不能把 null 判成零。默认不限次不扩大用户指定的执行范围。

## 在 Windows Python 中复用结果

以下代码使用包内客户端与版本检查，只取回已有的一次历史结果。若在解压目录运行，将 `skill` 改为 `Path.cwd() / "ctle-spectre"`。用独立 Python 进程，避免与其他同名模块混用。

```python
from pathlib import Path
import sys
skill = Path.home() / ".codex" / "skills" / "ctle-spectre"
sys.path.insert(0, str(skill / "scripts"))
from spectre import connect
from spectre_client import export_results

project = Path(r"D:\git_ML_circuit\Inverse-main")
client, health = connect(project)
job_id = "6c4c7dbb38324354b831f7bee1d4da13"  # 本机历史任务
row = client.get_job(job_id)
print(row["status"])
if row["status"] == "SUCCEEDED":
    result = client.get_result(job_id)
    f, H = result.frequency_hz, result.H_complex
    print(len(f), result.power_w * 1000, "mW", result.numeric_status)
    print(result.circuit_op, result.mos_op["M2"])
    # 需要本地副本时才执行，目标目录必须尚不存在
    # export_results([result], Path.home() / "ctle-results" / job_id)
```

若直接使用 `SpectreClient(project=project)`，务必显式传入 Windows 项目根目录。首选 `connect(project)`，它额外核对共享目录标识、发布清单摘要和实际 Worker 版本。下面是现有接口的调用约定。

| 用途 | 方法 |
|---|---|
| 检查服务 | `health()` 观察心跳推进。`status()` 只读快照，可能过期。`probe()` 检查工具、模板和 PDK 可读性，`license_checked=false` 属正常行为 |
| 查实验或原任务 | `get_experiment(exp)`、`list_jobs(exp)`、`get_job(job_id)`、`wait(job_id, timeout=1650)` |
| 管理实验 | `create_experiment(exp, max_simulations=None)`、`close_experiment(exp)`。不要关闭其他任务的实验 |
| 提交单组 | `submit(exp, params, candidate_id=cand, job_id=job_id, audit=True)` 返回 ID。`simulate(...)` 还会等待并校验。先持久化 ID，优先使用 CLI 的重复拦截机制 |
| 批量接口 | `simulate_batch(exp, parameters, candidate_ids=ids, audit=True)` 顺序调用，遇错停止，自动生成 job_id。需要跨聊天续跑时优先用固定清单逐个调用 CLI |
| 校验和导出 | `get_result(job_id)` 返回已校验结果。`recover(job_id)` 请求重发可用的原文件，不重新仿真。`export_results(results, destination)` 按输入顺序导出 |

## 解读结果

- 频响从 100 kHz 到 100 GHz，共 1201 点。`H_complex` 为差分输出除以差分输入。`gain_db` 和 `phase_deg` 分别为增益和相位。CLI 开启 `audit=True`，对原始复数端口数据复算传输函数并校验哈希。
- `power_w` 是瓦特，乘 1000 转为 mW。`circuit_op` 为电路工作点，`mos_op` 包含 M2、M3 的器件工作点，保留原始 region 和电容符号。技术成功、基础数值检查、设计指标验收须分别判断。
- CLI 的 `--out` 导出 `receipt.json`、`frequency.npy`、`frequency_raw.npy`、`ac_response.npz` 与 `parameters.csv`、`circuit_op.csv`、`mos_op.csv`、`validation.csv`、`sampling_manifest.csv`。`frequency_raw.npy` 对应回传频轴，`frequency.npy` 是标准网格。用 `sample_id=job_id` 对齐，`H_real + 1j * H_imag` 恢复复数响应。仅 Python 的 `export_results` 不写收据。

## 常见情况

| 现象 | 应对 |
|---|---|
| `OFFLINE`、没有新心跳 | 确认 VMware 已运行、Linux 桌面已登录且共享目录已挂载。本机为 login 模式，`Linger=no`。登录后等心跳再检查。必要时在 Linux 查看 `bash /mnt/hgfs/Inverse-main/infra/E1-INFRA-03/linux/status.sh`。勿自动重装或重启 |
| `WRONG_PROJECT`、`CHECK_PROJECT_VERSION`、`CHECK_WORKER_VERSION`、找不到配置 | 检查 Windows 根目录和本机 E1-INFRA-03 发布文件。工具固定对应 2.1.0，升级后需核对配套版本。不要绕过校验 |
| `disk_warning=true`、`LOW_DISK` | Linux 工作区、临时区或共享盘低于 3072 MiB 会告警，低于 2048 MiB 停止接收新仿真。告警时报告空间，阻塞时停止，勿擅自删除数据 |
| `WORKER_NOT_IDLE`、`unresolved>0` | 查询当前任务，等待空闲或查清未决状态。勿抢占、取消或跳过未决任务 |
| `INTENT_EXISTS_USE_COLLECT`、`JOB_EXISTS_USE_COLLECT`、`INSTANCE_CHANGED`、`TIMEOUT_CHECK_ORIGINAL` | 恢复连接后按原 job_id 查询。`UNKNOWN_JOB` 时核对意图、实验清单和服务实例，保留现场，勿换 ID 重投 |
| `OUTPUT_EXISTS`、`RETURN_INTEGRITY` | 检查原目录和任务。成功后使用新目录重新收取。校验异常时查原收据及文件，必要时对已成功任务调用 `recover`，若原文件已不可用则如实报告 |
| `FAILED`、`UNRESOLVED`、`CANCELLED` | 记录失败阶段、原因和原 ID。保留诊断信息，不能填补缺失结果或把基础设施故障当作电路性能 |

