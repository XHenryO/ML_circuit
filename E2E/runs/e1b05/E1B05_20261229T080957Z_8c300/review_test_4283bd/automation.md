# 仿真自动化

Windows 安装版 ctle-spectre 2.3.0 的 check 返回 DEPLOYED_RELEASE_MISMATCH。按技能故障处理规程核对本机发布，实际服务为 2.4.0，协议 2，服务 ID 9eac9a83dab44b1e95744d9db158df14，实例 37e372e710ac4eb98a20c61fb526dda5，发布 08766db94521934691b09e6c793e504ff4b30eb89b015f122ce1412396edadc7。安装版与 infra/E1-INFRA-06/scripts/spectre_multi.py 显式指定 CTLE-IND 逐项双规划，输出一致。真实执行通过配套 2.4.0 官方 CLI 的 run，保留发布、预算和恢复保护。旧版技能只用于只读历史校验。没有改动部署或手工操作队列。收到的每组数据均通过 parse_result 和独立差分端口检查。

初始 / 最终健康状态为 IDLE / IDLE，共享盘空余 16193 / 16152 MiB，本地 88626 / 88580 MiB，临时区 88626 / 88580 MiB。磁盘告警 False / False。提交前要求 idle、无未决或队列、Spectre/OCEAN/PDK/模板检查全部通过。服务端额度见 ledger.json。提交意图、原始 CLI 输出、批量账本在 runs 的 spectre/intents、logs、gates，完整回传在 results，原始差分数据在 raw。

原始 04B、04C 与 05 作业按 source 和 job_id 追踪。candidate_uid 表示对应电路及步数，必须连同 design 使用。六个 05 起点保留 04B 原始 ID。用 worker_version、deck_sha256、parameter_hash、receipt_hash 和 submit_time/finish_time 核对。功耗为直流供电功率 W，汇总换算为 mW。NUMERIC_PASS 只代表数值条件，动态电气可行性仍为 NOT_ASSESSED。警告正文未由接口完整提供。