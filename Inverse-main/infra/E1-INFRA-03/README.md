# E1-INFRA-03 · Spectre 常驻服务

已在 CentOS 7 的 minlei 桌面会话安装用户监督进程，版本 2.0.0-be0183482b9a。Windows 的两项实验已完成 3 次真实 CTLE-IND 仿真。预算全部用完。无需重新安装或手动启动旧监听。当前采用 MODE=login，依赖图形桌面登录。

- [完整报告与验收范围](reports/report.md)
- [架构和故障语义](reports/architecture.md)
- [通用 Python API 与只读示例](reports/api_reference.md)
- [Linux 安装与维护](reports/linux_installation.md) 和 [排障](reports/troubleshooting.md)
- [本地复核入口](review/README.md) 与 [实机记录](runs/real)

## 从 Windows 复核

在 Inverse-main 下执行，需 Python 3 和 NumPy。第一条仅验证本地复核快照。第二条只读核查原始验收输入。

```powershell
python -B infra/E1-INFRA-03/review/verify_review.py
python -B infra/E1-INFRA-03/scripts/accept_after_install.py check-inputs
```

Linux 状态可从任意目录查询，命令不消耗预算。

```bash
bash "$HOME/.local/share/ctle-spectre/current/control.sh" status
```

## 维护边界

client 是通用 API，worker 是引擎、队列和 Linux 本地账本，linux 与 configs 包含部署程序和固定发行版清单。tests 仅限隔离测试。scripts/accept_after_install.py 的实机入口已完成本轮任务，禁止重复运行。check_recovery.py 只做状态和原结果回收检查。finalize.py 从本地已有证据生成复核材料。runs/phase1/review 保留部署前复核快照，主 review 为当前结果。第一阶段的 prepare_review.py 有正式队列保护，不适用于实机阶段。
