# E1-A-02-PILOT 本地复现实验

在 E2E 目录执行。共享包及两条历史基准只读。固定正式配置 configs/e1a02/formal.json。运行需已经封存的 E1-B-06C-03-PILOT 对照。每次新实验生成独立 ID。

    .\.venv\Scripts\python.exe -B -m pytest -q
    .\.venv\Scripts\python.exe -B e1a02.py --until 00_preflight
    .\.venv\Scripts\python.exe -B e1a02.py --run <ID> --until 04_endpoints
    .\.venv\Scripts\python.exe -B e1a02.py --run <ID> --until 07_reports
    .\.venv\Scripts\python.exe -B e1a02.py --run <ID> --verify

中断后用相同 ID 重复指定终点，未完成阶段从最近的封存阶段开始。04_endpoints 提供核心表和首张图，07_reports 完成全部。review/e1a02/<ID> 内有独立轻量复算。

## 阅读代码的顺序

1. e1a02.py 负责命令、阶段、封存和恢复。src/e2e/e1a02/preflight.py 读取共享数据和历史记录，核对符号、噪声、SI、模型及频格。common.py 固定跨实验依赖。
2. free.py 生成连续传递函数，使用 e1b06c01/plant.py 的矩形保持状态和软锁点，再由 FreeGraph 求增益及隐式时刻的梯度。40401 校准，40402 计算干净失真和解析噪声总损失。
3. target.py 直接计算均衡器本身的目标与输入权重。fit.py 的 Objective.align 优化单个增益和时延，derivative 经 Model C V2 反传，按原 04B 物理投影与制造网格迭代。此阶段不使用接收机分数。
4. dynamic.py 的 run_one 把真实模型复频响送入 e1b06b/signals.py 的 spectra，分别处理符号保持和白噪声，经过信道及均衡器后相加并校准。track 执行数据与边沿采样和反馈，synchronize 定帧，score 进行 PAM4 判决及稳态计分。e1b06c01/feedback.py 和 e1b06b 下的 controller、cdr、scoring 为复用入口。
5. analysis.py 重新核对逐次仿真、对照及配对差。figures.py、report.py 负责绘图、报告和发布，recheck.py 可脱离仓库使用。

仅研究数学模型。初始 OP 和功耗沿用历史记录，终点仍须物理验证。

