# E1-B-06C-02A 操作说明

在 E2E 的 Windows PowerShell 使用对应离线报告 README 中的固定 ID。Linux 环境沿用 /mnt/hgfs/Inverse-main 的常驻 Worker，已在线时无需启动服务。请保持虚拟机、共享挂载与 Worker 可用。没有新的 Linux 仿真脚本，也无需手工搬运参数。

准备顺序为 init、regress、plan、preflight。init 创建新目录，重新准备须传 --parent 指向旧批次。后面各阶段要求显式 --run。plan 仅检查并写入本地计划。preflight 运行含历史测试的全套 pytest、离线分析、绘图和独立复核。封存后用 verify 校验。已有通过的正式计划直接复用，禁止另建批次重投。运行期锁和批次归属保护总配额。

simulate --run 批次号 --execute 是唯一提交入口。每次仅处理一个 CTLE-IND 作业。status 检查已落地且通过身份验收的输出，INTENT 表示本地有意向记录且尚无校验结果。断点重用同一 simulate 命令。保持 Worker 台账与用户目录原有意向文件。遇到未决或台账冲突时保留日志和任务，按原 ID 查收，禁止删除意向或重建 ID。终态失败保留原因。finish --run 批次号 在全部到达终态后只读导入、分析并封存。verify --run 批次号 校验各阶段。全部复核包均为目录，离线版另加 _offline 后缀，后处理不覆盖它。

源代码从 main.py 调度到 audit.py、receiver.py、bridge.py、ingest.py、spectra.py、statistics.py、replay.py、figures.py、report.py。输入为 06C-01 固定提案与 05 起点。复数频响经 06B 的信号和噪声传递、独立校准、完整 R2、同步与判决后形成逐启动记录，再做配对与专项分析。测试不提交任务。

