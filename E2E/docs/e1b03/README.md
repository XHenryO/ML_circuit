# E1-B-03　从电路参数追到判决与梯度

正式结果为 [E1B03-20261228T073544582710Z-6eb72](../../review/e1b03/E1B03-20261228T073544582710Z-6eb72/report.md)。建议先看 [结论](../../review/e1b03/E1B03-20261228T073544582710Z-6eb72/executive_summary.md) 和 [分拓扑候选](../../review/e1b03/E1B03-20261228T073544582710Z-6eb72/recommended_candidates.csv)。冻结条款见 [protocol.md](protocol.md)。

## 代码阅读路线

1. 从 [入口](../../e1b03.py) 到 [manage.py](../../src/e2e/e1b03/manage.py)。common.audit 核对分区、全 UID、已归档复响应、来源及冻结文件。v2.api 用原 run_id 注册表独立调用上游，v2.coefficients 则只取冻结向量驱动本地物理方程。mathcheck.execute 比较两者和状态空间。
2. [matrix.py](../../src/e2e/e1b03/matrix.py) 的 inp 通过 physical.reference.symbols 和 physical.base.sequence 产生周期 PAM4。v2.pairs 同时返回 V1 和 V2 的传递函数。physical.base.system 以 channel 为第一级、CTLE 为第二级，joint 合并连续状态。generate 用 periodic_state 做 UI 边沿递推，rows 精确读取 UI 内波形。输入先保持，连续级联只做一次 ZOH。
3. prepare 为 F1、F2、AC 分别获得周期频点上的复响应。AC 直接由原库 H 进入 physical.reference.response_grid，未借用模型响应。grid 负责低通信道、保持与频窗，generate 分三条路径作 irfft。
4. task 对同一物理时刻抽取。measure 先调用 [physical/rx.py](../../src/e2e/physical/rx.py) 的 calibrate，在校准段定时和求仿射参数。measures 在固定时刻抽样、校正，再按 −2、0、2 判决，统计 MSE、误码、分位数眼图和游标。主结果使用 own，cal 表示校准段分数。compare5 另外在原始波形上计算未对齐误差。
5. stats3 聚合误差和标记异常。rank 对全池和拓扑内 OP Pass 排序。fine 重算入围集、频带变体与游程。grad.forward 从 log 输入经 V2 联合传播至损失，显式保留周期初值的依赖，grad.execute 先验算前向，再对四目标求导。
6. publish.supplemental 独立递推核验差分异常并复查 512 SPS。graphics、writer、recompute 分别作图、生成报告和离线复核。查看历史结果时以运行目录 snapshot 和相应签名为准。

## PowerShell 复现

在 E2E 下使用本地 Python 环境及 [上游清单](inputs.json)。首次运行 audit 固定映射，并逐一核对来源。新运行从 A 申请新编号，后续显式传同一编号。以下命令示例供以后独立复现，已完成的产物无需重跑。

~~~powershell
$py = '.\.venv\Scripts\python.exe'
& $py e1b03.py audit
& $py e1b03.py smoke A
# 将上一步打印的编号保存为 $smoke
& $py e1b03.py smoke B --run $smoke
& $py e1b03.py formal A
# 将 formal A 打印的编号保存为 $run
foreach ($stage in 'B','stats','rank','fine','C') {
    & $py e1b03.py formal $stage --run $run
    if ($LASTEXITCODE -ne 0) { throw $stage }
}
& $py e1b03.py review --run $run
& $py e1b03.py verify --run $run
~~~

- 只验本轮结果可直接执行 .\.venv\Scripts\python.exe e1b03.py verify --run E1B03-20261228T073544582710Z-6eb72。离线复核进入对应 review 目录执行 python -B recompute.py。
- 对同签名中断阶段运行 e1b03.py resume B --run 编号。B 按拓扑每 20 个设计记录内容哈希和签名，已封存阶段只核验，不覆盖。轻量阶段在原签名下从阶段起点重算。变更代码或模型后从 formal A --parent 旧编号 新开运行，不能把不同签名的分片拼入同一期。postprocess stats 或 postprocess rank 也支持显式 --run。
- smoke 只用于 A/B 和小表联调。fine、C、review 依赖完整候选与正式样本数。发布阶段附带的补充验证和叙述针对当前冻结实验。若变更基准需新建协议、重做诊断并更新结论。
- [上传范围](../../review/e1b03/E1B03-20261228T073544582710Z-6eb72/UPLOAD_GUIDE.md) 仅供以后明确要求共享时使用。当前没有上传。运行目录有历史尝试，不能按最新时间取模型或结果。

