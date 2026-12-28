---
name: ctle-spectre
description: 通过 Windows 和 VMware 共享目录调用 Inverse-main 已部署的 E1-INFRA-03 Spectre 2.1.0 服务。用于检查 Linux Worker、验证 CTLE-IND 七个参数、执行用户要求的真实仿真、按 job_id 找回结果、导出 AC 频响和工作点。仅支持已部署的 CTLE-IND 模板。
---

# CTLE-IND 仿真

## 确认环境和任务

使用能访问本机的 Windows PowerShell、Python 3 和 NumPy。Windows 项目为 `D:\git_ML_circuit\Inverse-main`，通过 VMware 共享给 Linux 的 `/mnt/hgfs/Inverse-main`。Worker 在 Linux 桌面登录后自启。正常调用无须打开 Linux 终端、SSH、端口、sudo 或重装服务。仅有上传文件的云端聊天可准备输入和分析文件，不能据此声称运行过本机 Spectre。

先判断用户要检查、规划、收取旧结果，还是执行明确的仿真任务。安装、读说明、打包及检查均无需真实仿真。根据请求确定参数和次数。若只要求验证一次，可选用[已验证的基准参数](assets/ctle_ind.json)，注明这一选择。勿用基准参数替换用户指定的设计。

## 操作

将 `$s` 指向本文件所在的目录。下列命令使用本机默认安装位置。自定义项目根目录时在子命令前加 `--project '实际的 Inverse-main 路径'`。

```powershell
$s = Join-Path $HOME '.codex\skills\ctle-spectre'
$cli = Join-Path $s 'scripts\spectre.py'
python -B $cli check
```

检查 JSON 中 `can_submit=true`、`state=IDLE` 及 `environment.backend=spectre`。若 `disk_warning=true`，报告剩余空间。探测不申请许可证，不能据此判断实际仿真成功。服务忙时仅查询，不抢占任务。计划和已有结果查询可分别直接使用 `plan` 和 `collect`。

**离线规划**。按[参数表与故障处理](references/usage.md)准备独立 JSON 文件。为新任务选定唯一的实验名和候选名，记录这两个名称、参数文件、`job_id` 和 `parameter_hash`。中断后沿用原记录。

```powershell
$p = Join-Path $s 'assets\ctle_ind.json'
$exp = 'demo_001'
$cand = 'p01'
python -B $cli plan --experiment $exp --candidate $cand --params $p
```

**实际执行**。仅在用户要求真实仿真、检查和参数均通过时执行。下例在一个新实验中只运行一组，并导出到新的本地目录。使用任务专属名称和目录。`--limit 1` 仅约束此实验。多组任务参见[连续调用](references/usage.md#batch)。

```powershell
$out = Join-Path $HOME "ctle-results\$exp\$cand"
python -B $cli run --experiment $exp --candidate $cand --params $p --limit 1 --out $out --execute
```

**找回结果**。已提交、断线、超时或重复提示时，按原 ID 查询。相同实验名和候选名计算出相同 ID，即使改了参数也一样。超时不会取消任务。禁止换 ID 自动重投。

```powershell
python -B $cli collect --job $jobId
```

将 `$jobId` 设为上次的 32 位小写十六进制 ID。需要保存时可加 `--out` 和新目录。保留任务记录，勿修改共享队列或清理现场。

## 交付

以 `action=result` 和 `status=SUCCEEDED` 作为脚本完成校验的依据。报告实验及候选、job_id、是否新启动、频点数、功耗与单位、警告数、数值状态、电气可行性及实际导出目录。`NUMERIC_PASS` 仅说明基础数值检查通过。`NOT_ASSESSED` 表示尚未按设计指标验收。发生错误时报告原始错误码和现有 ID。遵守仓库上传规则，未要求上传时保留本地。
