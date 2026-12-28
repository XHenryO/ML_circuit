# E1-INFRA-03 · Spectre 常驻服务

当前为 **PARTIAL PASS**。阶段一开发和 Windows 离线测试通过，下一步由用户在 Linux 手动安装。尚未进行本版真实仿真。不要在安装时另开监听或运行 API 中的仿真示例。

```bash
cd /mnt/hgfs/Inverse-main
bash infra/E1-INFRA-03/linux/install.sh
bash infra/E1-INFRA-03/linux/status.sh
```

收到 CTLE_INSTALL_OK 且状态显示 ACTIVE=True STATE=IDLE 后，请反馈 MODE、STATE、LINGER 及安装输出。暂时不用重启。

- [阶段报告](reports/report.md) 与 [架构审计](reports/architecture.md)
- [Linux 安装与管理](reports/linux_installation.md) 和 [故障排查](reports/troubleshooting.md)
- [Python 接口](reports/api_reference.md) 与 [精简复核目录](review/README.md)

## 文件组织

client 为通用接口，worker 负责串行引擎、状态和配额，linux 提供受校验的安装程序、管理入口与用户单元，configs 包含发布清单与服务端首次默认值。历史参考仅进入 tests 和实验验收脚本。runs 为本地测试证据。review 只供阅读和校验。

在完整工程的 Inverse-main 目录下，用 Windows Python、NumPy 和 Git Bash 执行以下离线命令。它们会更新本次实验的离线测试明细，不提交真实任务。Python 3.6.8 的独立测试使用该版本运行 tests/compat36.py，无需在 Linux 安装额外包。

```powershell
python -B infra/E1-INFRA-03/tests/offline.py
python -B infra/E1-INFRA-03/tests/check_archives.py
python -B infra/E1-INFRA-03/scripts/accept_after_install.py check-inputs
python -B infra/E1-INFRA-03/review/verify_review.py
```

实机验收由用户确认安装后另行执行。总共最多 3 次，不自动重投。不要使用历史归档或合成数据填补未运行的结果。
