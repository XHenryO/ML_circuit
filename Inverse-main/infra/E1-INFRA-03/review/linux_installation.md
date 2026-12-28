# CentOS 7 用户服务安装与维护

## 首次安装和状态查询

以 minlei 登录，在通常能运行 Cadence 的 Linux 终端执行。保留原有环境，不用 sudo 或 root，不需要重启虚拟机。若旧版监听还在运行，先等旧任务完成并正常退出旧监听。安装包来自本次项目工作树，不能在 review 副本中执行。

```bash
cd /mnt/hgfs/Inverse-main
bash infra/E1-INFRA-03/linux/install.sh
bash infra/E1-INFRA-03/linux/status.sh
```

本机已完成安装，实际为 MODE=login、LINGER=no。以下说明用于维护或重新部署，当前无需重复安装。请保存输出。预期安装末行 `CTLE_INSTALL_OK`，状态查询包含 `ACTIVE=True STATE=IDLE`。初次版本为 `2.0.0-be0183482b9a`。同版再次运行可能显示 `ALREADY_INSTALLED`。安装会比对本地和共享心跳的实例、版本摘要和递增序号。`BUSY` 时先核对现有任务，勿再提交。成功只说明服务已经启动且可发布心跳，尚未检验许可证或仿真结果。

可在运行前用 `sha256sum infra/E1-INFRA-03/linux/install.sh` 核对入口。此次 SHA256 为 `8e75df2f38591821fe30f97ae49c5f7d2c3e7971a8a34023ea8dce4eedb24743`。入口校验 deploy.py 和 release.json，安装器逐文件校验源码、固定模板及提取脚本。Linux 需要普通用户、本地 home、Python 3.6 以上及 SQLite、PID 1 为 systemd、版本至少 219。安装时 VMware 挂载必须就绪，后续启动允许延迟挂载。

## 如何解释 MODE

**MODE=systemd** 表示能连接用户管理器并读到 default.target。安装器在 `~/.config/systemd/user/ctle-spectre.service` 注册服务并执行 daemon-reload、enable 和 start。采用 systemd 219 的 [服务限流配置](https://raw.githubusercontent.com/systemd/systemd/v219/man/systemd.service.xml) 和 [KillMode](https://raw.githubusercontent.com/systemd/systemd/v219/man/systemd.kill.xml)。失败后间隔 15 秒重启，300 秒最多启动 4 次，停止上限 1600 秒。停止时优先让主进程等当前串行任务结束。手动停止后需手动启动或等下一次登录自启。

当前 Linger=no，实际使用登录启动方案，无需更改。仅当 MODE=systemd 且希望未登录也能开机启动、注销后仍保留用户管理器时，才由用户按需手动执行以下可选命令。参见 [systemd 219 的 loginctl 说明](https://raw.githubusercontent.com/systemd/systemd/v219/man/loginctl.xml)。

```bash
sudo loginctl enable-linger minlei
loginctl show-user minlei -p Linger
```

期望 `Linger=yes`。该设置影响整个 minlei 用户，卸载时不自动撤销。如之前由本人专为此服务开启，确认其他用户服务无依赖后可用 `sudo loginctl disable-linger minlei` 恢复。是否真正实现无人登录启动，需要用户配合重启后另验。

**MODE=login** 表示安装器未能确认用户管理器可用。已提供的 `systemctl --user is-system-running` 返回 unknown，单凭这条不足以判定。安装器实际运行 `systemctl --user show default.target -p LoadState` 并要求 loaded。失败时在用户目录启动独立会话的监督进程，写入 `~/.config/autostart/ctle-spectre.desktop`，下次进入支持 XDG 自启动的图形桌面时拉起。此模式依赖桌面登录，纯命令行登录及无人登录开机均无保证。它不会创建系统级服务，单独打开 linger 也不能替代用户管理器。在用户管理器可用但安装单元失败时，保留错误供排查。

## 部署位置

| Linux 用户目录 | 用途 |
|---|---|
| `~/.local/share/ctle-spectre/releases/` | 通过哈希核对的版本、原有 ctle_vm.py 和三个模板 |
| 同级的 current、previous | 已启用版本及可回退版本的符号链接 |
| 同级的 state/ | ledger.sqlite、身份、状态、日志、work 和 spool。不得移动到共享盘 |
| `~/.config/ctle-spectre/` | 本机策略 policy.json、私有环境 cadence.json、启动模式 |
| `~/.ctle_vm/worker.lock` | 与旧服务互斥，不要删锁或并行启动旧 Worker |
| 项目内 `.ctle_spectre_v2/` | 受限消息、回传数据及心跳 |

安装时从当前 Cadence 终端按白名单提取配置，私有文件权限 0600，目录 0700。先保存并清除两项 LD 变量，以 `/usr/bin/python3 -I -B` 启动，只有固定工具的子进程使用私有 Cadence 环境。自动定位 spectre、ocean，并读取锁定网表中的模型引用检查可读性。不改 .bashrc、fstab、全局库或网络设置。许可可用性仍需实机任务确认。

## 后续管理命令

以下是按需选用的独立命令。请勿在首次交接时整组运行。维护前确认无在途任务或排队作业。共享目录离线时也能从本地调用。

```bash
ctl="$HOME/.local/share/ctle-spectre/current/control.sh"
bash "$ctl" status
bash "$ctl" stop
bash "$ctl" start
bash "$ctl" restart
tail -n 60 "$HOME/.local/share/ctle-spectre/state/service.log"
```

工程下的 `linux/status.sh`、`start.sh`、`stop.sh`、`restart.sh` 也可从 infra/E1-INFRA-03 下调用。正常停止期间停止受理，已有作业等待当前工具结束。超时强制结束的作业需人工确认。

**更新环境**。在配置正确的 Cadence 终端中，空闲停止后，从工程根目录运行 `bash infra/E1-INFRA-03/linux/install.sh --refresh-env`。同版本普通安装保留既有环境和预算。

**升级**。维护者在 Windows 工程中评审改动、更新版本并运行 `python -B infra/E1-INFRA-03/scripts/build_release.py`，重新跑测试并确认版本与摘要。只接受可信发布。再从 Linux 工程根目录在空闲停止后运行 `bash infra/E1-INFRA-03/linux/install.sh --upgrade`，核对状态。已有本地 policy.json 不会被覆盖。新版本如涉及数据格式变更，先确认数据库兼容并在服务停止时备份本地数据。

**回退和卸载**。存在 previous 且状态格式兼容时用 `bash infra/E1-INFRA-03/linux/rollback.sh` 切回上一版并启动。用 `bash infra/E1-INFRA-03/linux/uninstall.sh` 停止并移除本工具管理的启动入口，默认保留私有配置、版本、原始作业、结果和全部预算。不要通过删除数据库、身份文件或共享队列重置额度。
