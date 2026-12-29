# E1-B-04B 自动化与文件流向

入口为 E2E/e1b04b.py。工作目录为 E2E，使用本地 .venv。命令记录在 runs/e1b04b/E1B04B_20261229T020132Z_1b5d3/commands.log。本轮任务额度已耗尽，无须再执行运行入口。

1. audit.py 读取 04A 和设计库，核对起点、技能、发布清单与模型，生成 manifest。
2. optimizer.py 复用 e1b04a/model.py 的模型及 M3 周期传播，优化序列输入、二阶信道、CTLE、固定采样、仿射校正、判决 MSE 和量化回退构成优化闭环。结果在 trajectories。
3. paths.py 将冻结的五点参数与模型测试对应，调用官方 plan，生成 checkpoints。P1 使用精确 M3，P2 与 P3 复用 physical/reference.py 的频域重建和 physical/rx.py 的接收机。
4. bridge.py 逐项校验冻结参数与计划，通过已安装客户端串行执行，命令和受理事件在 spectre/logs。只允许对未提交且满足批准和预算检查的身份执行。已有意图先查原 ID，无法判定时停止，绝不删除意图或换 ID 重试。确认需要重新导出时使用新空目录。reconcile.py 只读对账，当前 returns 已封存。
5. spectre_import.py 读取独立回传，实际结果在 spectre/results，原始差分端口在 spectre/raw。evaluation.py 和 diagnostics.py 生成 evaluation 下的逐种子、历史回放、功耗和分组表。
6. report.py、figures.py、recompute.py 生成本批中文报告、20 张图和独立复核材料。分析文字仅匹配本批次，入口拒绝覆盖既有复核目录。

本地全量查验在 E2E 目录执行下列只读分析命令，入口会追加本地命令日志。

    .\.venv\Scripts\python.exe -B e1b04b.py verify --run E1B04B_20261229T020132Z_1b5d3

不读取历史仓库的独立复算说明见 review 目录 README.md。

