# CTLE-RC Stage 4C v02 修复与离线验收

## 修复内容

1. `ctle_rc_stage4c_v02.json` 独立固定以下 SHA-256：公开预检配置、
   `preflight_results.json`、`validation_report.json`、映射审阅 JSON、
   开发/盲测/备用三份**全局**清单、三份 **CTLE-RC 子清单**、
   Stage 4B 模板和 topology。驱动开始或恢复时完整读入并校验四拓扑的清单；
   预检报告与固定锚点不一致即停止。绝不生成新候选。
2. Ocean 每批使用独立私有 `0600` 短期缓存。Python helper 校验
   HMAC-SHA-256、驱动 PID/启动身份、批次、split、脚本/配置哈希及
   冻结源文件的 inode/大小/mtime/ctime；启动失败、父进程退出、
   缓存或源文件改变即停止。缓存位于 Git 忽略的 `private_blind/CTLE-RC/_runtime/`，
   不在开发目录。每次恢复重新读取和校验原冻结清单。
3. 首次运行前 `git check-ignore` 检查 blind、reserve、private_seeds、
   私有输出和缓存的路径；`git ls-files` 检查私有目录中没有已跟踪文件。
   任一失败停止。需要在实际 Git checkout 中运行。
4. `run` 和 `resume` 默认仅处理开发 4,500；500 盲测仅在显式
   `--blind` 时执行。Linux Shell 入口保留 Cadence 的动态库变量，
   为 Python 清除这些变量。
5. 仍使用 Stage 4B 的网表适配器、RLF–CLF 串联连接核验、
   8 个 SI 参数、AC/OP 提取和 Numeric OP 定义。MODEL_RANGE 为
   技术失败；AC/OP 完整的普通 Numeric OP fail 不补位。同组同 split
   按冻结 reserve 顺序补位。每拓扑 50 次额外尝试为**估算预算**；
   真正硬停机条件为该组/该 split 的 32 个 reserve 耗尽。

## 离线结果

| 项目 | 状态 | 说明 |
| --- | --- | --- |
| Python/JSON/Bash 语法 | PASS | `py_compile`、`json.tool`、`bash -n` |
| 预检配置/报告/验证报告、全局/RC 哈希不混用 | PASS (synthetic + static) | 固定锚点与公开实际报告逐项核对；更改报告或清单测试均失败 |
| 缓存篡改、源文件变化、父进程退出 | PASS (synthetic) | HMAC、源文件状态及进程启动身份模拟 |
| `git check-ignore`、`git ls-files` | PASS (synthetic Git repo) | 忽略规则缺失或强制跟踪私有文件均停机 |
| 默认开发/显式盲测 | PASS (synthetic) | 拦截驱动启动，确认调用 split |
| 专项边界、RLF/CLF 网表与 SI 参数注入 | PASS (mock model) | 按 Stage 4B 网表生成 low_rlf/high_clf/dual_objective deck |
| 技术失败补位、Numeric OP fail 不补位 | PASS (synthetic) | 重入同一 slot 不会重复分配 |
| 500 行 checkpoint、CSV/NPZ、finalize、verify、恢复、重复 finalize | PASS (synthetic) | 所有正式仿真调用由 mock 拦截 |
| 真实冻结 manifest 全量比对 | NOT_TESTED | 三份原冻结 JSONL 不在公开 GitHub；原 VM 上启动时完成 |
| Ocean/Spectre/PDK 真正执行 | NOT_TESTED | 本轮按要求未运行 |

### 性能

在本轮隔离测试的虚拟 20,000 + 1,536 条清单上，重复全量 `frozen_inputs()`
中位数 **0.1910 秒/次**；HMAC 缓存核验中位数 **0.0316 秒/次**，
约 **6.0 倍**。这是测试环境的一次观测，仅比较两种函数的校验部分；
不包含 Python 进程启动、Ocean 或 Spectre。用户 VM 的绝对时间需要本地测量，
但每个 helper 已不再解析四拓扑完整 JSONL。恢复时的全量校验只做一次。

## 启动与限制

从用户 VM 的 Linux terminal：

```bash
cd /mnt/hgfs/Inverse-main
bash script/run_ctle_rc_stage4c.sh run
```

独立盲测需显式：`bash script/run_ctle_rc_stage4c.sh run --blind`。
恢复：`bash script/run_ctle_rc_stage4c.sh resume`；
`finalize`、`verify` 加 `--blind` 可单独处理私有结果，不启动仿真。

完整目录/格式见 README。当前未取得用户原 VM 的三份真实清单或 Cadence
运行结果；缓存是针对同一可信 Linux 用户账户的防篡改与运行一致性检查，
不构成针对可读取驱动环境和任意修改代码的同权限攻击者的独立安全边界。
