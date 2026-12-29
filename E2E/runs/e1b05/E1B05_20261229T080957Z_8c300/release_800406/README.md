# 运行与复核

从 E2E 进入，使用项目 .venv。e1b05.py 以自身位置解析根目录。init 新建唯一身份。其余命令形如 python -B e1b05.py verify --run 运行编号。各阶段校验上游 SHA-256，已封存的阶段不会重做。所有正式任务完成后只需 verify。实际命令见 runs 的 commands.log。禁止在已完成的批次上再次提交。

- audit.py 在 init 和 replay 核实数据、初始参数、同版本历史快照和 04C 的 F、R、F_AC0，独立回放新增 C_TG。
- optimizer.py 的 optimize 对六个初值分别求 50 次更新。信号由 e1b04a.model.trace 生成，physical/base.py 把矩形保持的 PAM4 经二阶信道与 CTLE 级联并求周期稳态。receiver.py 的 choose 只看 40401，branch 在固定分支重建可微波形，derivative 对解析增益和 40402 波形一起反传。e1b04b.optimizer.search 进行投影、量化、重校准及回退。
- paths.py 的 plan 冻结真实检查点。bridge.py 的 preflight 运行测试、验证版本、模板和 Worker。只有 run 且带 --execute 才能串行提交。中断后原身份验证已完成结果，有意图者按原 ID collect，受理不明时停止。检查点、返回数据及源码哈希均受保护。
- evaluation.py 的 evaluate 调 e1b04c.evaluation.waveform，P1 走状态空间，P2 与 P3 走 physical/reference.py 的同频带路径。采样索引为 8×(80+k)+d，校正后进入 physical/rx.py 的门限判决与眼图测量。diagnostics.py 的 analyze 先查离群影响，再作汇总。validate 执行独立脚本及全套测试，report 生成审查材料。
- 测试可在 E2E 使用 python -B -m pytest -q。全部历史与结果回归需见审查目录中的 validation.md，历史测试专用插件只把 04C 查询的旧版技能路径指向字节一致的归档。

离线主结果可在 review 内直接运行 python -B recompute.py，仅需 Python、NumPy、SciPy、pandas。带 --raw 后顺序传入 04B、04C、05 三个 spectre/raw 目录可加验原始端口。代码不连接 Worker。
