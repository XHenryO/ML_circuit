# SD-CTLE Stage 4C 离线验收

本轮使用 Linux、Python 3.12.16、NumPy 2.3.5。未启动真实 Ocean 或 Spectre。

| 检查 | 结果 |
| --- | --- |
| Python 编译与 Python 3.6 语法解析 | PASS |
| JSON 解析及 4500/500、9+1 批配额计算 | PASS |
| Bash 语法 | PASS |
| Stage 4B 依赖、参考模板及公开预检文件 SHA-256 | PASS，使用仓库可见文件 |
| Stage 4B 网表自动识别与六变量渲染、AC 设置 | PASS，使用临时 PDK 文件占位及合成参数 |
| 完整规模冻结格式、哈希、UID、组别、量化与批次 | PASS，使用独立生成的合成清单 |
| 清单篡改及 Git 私有文件跟踪拦截 | PASS，临时 Git 仓库 |
| 默认仅开发、显式 --blind 仅盲测 | PASS，模拟命令入口与 Cadence 调用 |
| 动态库保存、Python 环境清理及 Cadence 环境恢复 | PASS，Shell 进程替身 |
| 技术失败、MODEL_RANGE、同组顺序补位和 reserve 耗尽 | PASS，合成波形及日志 |
| 数值 OP 不通过但提取完整的记录保留 | PASS |
| 断点恢复、跳过已提交批次、旧版代码锁迁移 | PASS，临时目录和模拟 Ocean |
| 活跃进程和 PID 复用时阻止过早清理 | PASS，真实本机进程标记及模拟会话 |
| 开发与盲测独立发布 | PASS，合成数据 |
| 50 次预算计数、未知启动意图和私有合计 | PASS |
| finalize 不启动仿真 | PASS，禁止子进程的模拟测试 |
| Stage 4B CSV 表头、NPZ 数组及 OCN 括号静态检查 | PASS，表头对照源码，数组经合成发布检查 |
| 用户真实冻结清单、私有 seed 和本地 Git 状态 | NOT_TESTED，本环境没有用户私有原件 |
| 真实 PDK、Ocean 解释执行、Spectre、PSF、真实电气结果 | NOT_TESTED，按要求未运行 Cadence |
| Python 3.6 解释器与用户 HGFS 实际文件锁 | NOT_TESTED，仅解析 3.6 语法，未在用户虚拟机运行 |

14 项 unittest 全部通过。测试仅写入临时目录，进程替身不会调用 Cadence。
