# 安装及运行故障排查

先保留安装输出和首个错误码，不要为试错提交真实任务。下面的命令仅查询信息，日志不存在可能说明安装尚未走到启动步骤。

```bash
cd /mnt/hgfs/Inverse-main
bash infra/E1-INFRA-03/linux/status.sh
findmnt -T /mnt/hgfs/Inverse-main
df -h /tmp "$HOME" /mnt/hgfs/Inverse-main
tail -n 60 "$HOME/.local/share/ctle-spectre/state/service.log"
```

使用 systemd 或诊断管理器可用性时再检查以下输出。旧系统可能没有用户日志访问权限，此时保留报错和本地 service.log 即可。

```bash
systemctl --user show default.target -p LoadState
systemctl --user status ctle-spectre.service --no-pager -l
journalctl --user -u ctle-spectre.service -n 60 --no-pager
loginctl show-user minlei -p Linger
```

仅反馈安装末尾输出、状态、必要的错误行和已脱敏日志。不贴 env、cadence.json、完整 Cadence 日志、许可证服务器、密钥、密码、模型文件或数据库。服务日志单文件约 1 MiB，轮转保留 3 份。

| 现象或报错 | 检查与处理 |
|---|---|
| sha256sum 失败、HASH_MISMATCH、LOCAL_RELEASE_HASH | 停止安装。对照发布清单和 Windows 入口哈希，检查共享版本和换行。不要跳过校验或自行改摘要 |
| MISSING_SPECTRE、MISSING_OCEAN | 在原 Cadence 终端用 `command -v spectre` 和 `command -v ocean` 验证，使用正常用户安装 |
| Python 符号错误 | 确认入口为 bash install.sh。检查 `env -u LD_LIBRARY_PATH -u LD_PRELOAD /usr/bin/python3 -I --version`。不要修改全局动态库 |
| CADENCE_OR_TEMPLATE_CHECK_FAILED | 本机核对私有环境文件权限、模型引用可读性、工具执行权限。首装失败后如配置已变更，服务停止时使用 --refresh-env |
| NO_HEARTBEAT、SHARE_NOT_MOUNTED、SHARE_MARKER、WAITING_FOR_SHARE | 在 Linux 本地用 current/control.sh status 查询。核对实际挂载、读写权限及 configs/share.id。不要手建空目录冒充共享。挂载恢复后等至少两个心跳 |
| OLD_WORKER_ACTIVE、WORKER_ALREADY_ACTIVE、LOCKED | 检查旧版服务及正在执行的任务，等待正常结束。不要删锁或强杀工具 |
| USER_SYSTEMD_UNAVAILABLE | 若后续显示 MODE=login 且健康，则已使用登录启动方案。既有 systemd 安装显示 USER_MANAGER_UNAVAILABLE 时先恢复原登录会话 |
| SYSTEMD_ENABLE_FAILED、SYSTEMD_START_FAILED | 检查用户管理器和单元日志。修复原因后可执行 `systemctl --user reset-failed ctle-spectre.service` 并启动。勿反复强行重启 |
| DEGRADED、LOW_DISK | 查资源及 reason。共享盘约 16 GiB 预计触发预警，低于 2 GiB 阻止新启动。临时目录和 Linux 本地数据盘也要检查。勿清理历史数据 |
| MISSING_EXISTING_LEDGER、REVIEW_INTERRUPTED_JOB | 保留本地身份和状态，检查先前账本及服务日志。只能从一致备份恢复，切勿清空或创建空库 |
| SERVICE_BUDGET_LIMIT、BUDGET_EXHAUSTED | 查询原实验和累计额度。失败与未决任务也可能已经占用预算。请勿提高本次验收上限 |
| TIMEOUT_CHECK_ORIGINAL、INSTANCE_CHANGED、COMMUNICATION | 先 health，使用本地记录中的原 job_id 查询 get_job。已成功才用 recover。不要新建任务补投 |
| RETURN_INTEGRITY | 保留原始回传，核对工作目录、回执和摘要，调用 recover 从 Linux 本地副本恢复，不触发重算 |
| SPECTRE、OCEAN、AC_INCOMPLETE、OP_INCOMPLETE | 在 Linux 私有 state/work/运行ID/任务ID 中查看对应日志和提取标记，勿直接发送整个目录 |

## 中断后的保守处理

进程重启时，尚未启动的作业可以继续，已预留启动次数且终态丢失的任务进入 UNRESOLVED，禁止自动重投和后续启动。人工核对工作目录、工具进程、日志、回执和预算。若仍有疑问，维持原状。只有已确认工具全部退出、决定把原任务按失败结案，且服务已停止时，才可在 Linux 本地使用以下管理入口，将 JOB_ID 替换为已核验的原始 32 位小写十六进制 ID。

```bash
bash "$HOME/.local/share/ctle-spectre/current/control.sh" resolve-failed JOB_ID --reviewed
```

这项操作仅将未决任务记作 FAILED，不退款、不执行工具、不提供远程调用。重启前核对已排队任务，避免启动未经核查的作业。
