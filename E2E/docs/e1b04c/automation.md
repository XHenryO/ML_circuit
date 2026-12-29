# 文件流程与运行身份

工作目录为 E2E，入口 e1b04c.py。当前正式运行 E1B04C_20261229T035351Z_44cd8 已完成，所有 16 组额度均已使用。只在验证时使用下列离线命令，不要重新提交。

    .\.venv\Scripts\python.exe -B e1b04c.py verify --run E1B04C_20261229T035351Z_44cd8

各阶段在 runs/e1b04c 的独立运行目录中先写临时子目录，完成后改名并封存。入口先核验已完成阶段，拒绝覆盖。命令时间为 UTC。日志与未完成的初期工作目录保留在本地。

1. audit.py 读取父批次注册表、设计范围、发布摘要、运行记录与原始数据。重放检查依赖 04B 的 optimizer、paths 和 spectre_import。manifest 管理输入，replay 保存差异。
2. optimizer.py 恢复 20 步，调用 04B 的 gradient、search、score。从周期矩形保持 PAM4 经 20 GHz 信道和 CTLE 的 M3 状态方程，到第 0 步冻结的采样、仿射校正与判决损失，再反传到七维坐标。状态、试探、参数和梯度在 trajectories。
3. paths.py 只对 16 个新增候选调用安装版 CLI 的 plan。checkpoints 保存参数、原 ID 与网表摘要。bridge.py 在 preflight 校验后串行使用 run --execute --limit 16。完整 CLI 参数和返回记录在 spectre/logs，原始端口数据在 spectre/raw，标准化输出在 spectre/results。每个候选先写意图，再提交，收到结果核对原始摘要、端口、频点、功耗和工作点。每批核对服务账本。协议 2 的 list_jobs 按字符串列表读取。
4. 若未封存的批次出现中断，沿用原实验名、候选名与参数。已完成任务核验原收据。已有意图但缺结果时只按原 job_id 调用 collect 并导出到新目录。无法确认受理时停止，保留意图和现场。已封存 returns 后程序拒绝再次运行真实任务。后续离线分析使用 returns/evidence.json 核验，不访问共享任务队列。
5. evaluation.py 读新的及父批次的原始端口，复用 physical/reference.py 和 rx.py。正式测试和确认组分别输出。diagnostics.py 先进行离群检查，再汇总误差、排名、功耗、Pareto。convergence.py 只传入训练记录确定建议停止点，再关联已冻结的性能表。
6. validation.py 运行独立 recompute.py 并执行回归。figures.py 和 report.py 负责图表和报告，本批解读与运行 ID 绑定。审查目录里可直接执行 recompute.py，不依赖历史工程。

