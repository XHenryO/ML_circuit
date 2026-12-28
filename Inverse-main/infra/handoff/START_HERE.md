# 在其他聊天或 Agent 中调用本机 Spectre

**适用环境**　Windows 上的 Inverse-main 项目已通过 VMware 共享给 Linux，已安装 E1-INFRA-03 Worker 2.1.0。当前支持 CTLE-IND 七参数仿真和结果回收。这个包提供 Windows 客户端和操作说明。Linux Worker、Cadence、PDK、许可证及仿真数据均需使用现有环境。

## 直接复制给新聊天

> 请使用 `$ctle-spectre`，或读取解压包里的 `ctle-spectre/SKILL.md` 和 `ctle-spectre/references/usage.md`。Windows 项目在 `D:\git_ML_circuit\Inverse-main`，Linux 通过 VMware 共享目录运行常驻 Spectre Worker 2.1.0。先运行 `python -B "$HOME\.codex\skills\ctle-spectre\scripts\spectre.py" check`。若未安装技能，改用解压包内的同名脚本。请报告在线状态、能否提交、磁盘告警和已启动次数。现在只检查，不启动仿真。以后按我明确要求的参数和组数执行，先保存 job_id，断线后只按原 ID 查收。若你无法访问这台 Windows 主机，请准备本地命令或分析我提供的文件，并说明执行限制。

本机新开的 Codex 会话可以直接提及 `$ctle-spectre`。其他 Agent 可解压 ZIP，读取 [SKILL.md](ctle-spectre/SKILL.md) 并运行包内 Python 脚本，无需安装技能。普通云端聊天可上传 ZIP 或粘贴上面这段话。**仅上传 ZIP 不会获得本机执行权限。**

## 在 Windows 上开始

需要 Python 3 和 NumPy。下列 PowerShell 命令在解压后含本文件的目录中运行。使用本机已安装版本时将第一行改为 `$s = Join-Path $HOME '.codex\skills\ctle-spectre'`。

```powershell
$s = Join-Path (Get-Location) 'ctle-spectre'
$cli = Join-Path $s 'scripts\spectre.py'
$p = Join-Path $s 'assets\ctle_ind.json'
python -B $cli check
python -B $cli plan --experiment demo_001 --candidate p01 --params $p
```

- `check` 通过文件消息检查心跳和工具环境，不创建实验、不启动仿真、不申请许可证。`plan` 仅离线校验参数，给出稳定的 job_id。无子命令时默认为 `check`。
- 就绪时应看到 `online=true`、`can_submit=true`、`state=IDLE` 和 `environment.backend=spectre`。当前未设置全局仿真次数上限。任一受监控位置剩余空间低于 3072 MiB 时告警，低于 2048 MiB 时阻止新任务。
- Windows 根目录默认是 `D:\git_ML_circuit\Inverse-main`，可在子命令前加 `--project` 指定同一套服务的共享项目根目录。Linux 对应 `/mnt/hgfs/Inverse-main`。虚拟机重启后仍需登录 Linux 桌面，Worker 随登录自启。正常使用无需在 Linux 终端执行任何命令。
- 若只有本说明且本机技能不可见，仍可使用项目自带的检查命令 `python -B "D:\git_ML_circuit\Inverse-main\infra\E1-INFRA-03\scripts\check_policy.py"`。

## 以后想执行时

可直接发送给本机 Agent 的示例请求

> 用 `$ctle-spectre` 的基准参数实际执行一组 CTLE-IND 仿真。只执行一次，使用新的实验名，导出至新目录。报告任务 ID、频点数、功耗、警告、数值检查及输出路径。若中途失联，查原任务，不要重新提交。

**以下命令会启动一次真实仿真。仅在明确需要时执行。** 沿用上面已规划的参数和 ID。换任务时先改实验名或候选名并重新规划。单次示例的 `--limit 1` 只应用于示例实验，其他多组任务见[参数表与 Python API](ctle-spectre/references/usage.md)。

```powershell
python -B $cli run --experiment demo_001 --candidate p01 --params $p --limit 1 --out "$HOME\ctle-results\demo_001\p01" --execute
```

保存 `job_id`。看到 `accepted` 代表受理，看到 `result` 和 `SUCCEEDED` 才代表校验完成。超时或跨聊天时用 `collect --job` 找回同一个任务。下例读取上次重启后的历史任务，**不会新增仿真**。历史数据后续可能被清理。

```powershell
python -B $cli collect --job 6c4c7dbb38324354b831f7bee1d4da13
```

历史基准为 1201 个频点、约 0.200425 mW、8 条警告。`NUMERIC_PASS` 表示基础数值检查通过，`NOT_ASSESSED` 表示设计指标尚未验收。结果文件保留在本地。包内 `SHA256SUMS.txt` 可核对解压后的文件完整性。
