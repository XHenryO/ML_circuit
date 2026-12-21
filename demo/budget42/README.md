# Step 4A.2 迭代预算复核

正式运行使用 demo 下原有 Windows 虚拟环境。执行以下命令会继续或核对同一批次。已有完整标记和哈希的优化批次不会重跑。若要重新导出统计，先运行 verify，再依次执行后面的命令。报告中的结论和数字解释针对本次正式 ID，复制到另一实验前须重新审阅。

~~~powershell
Set-Location D:\git_ML_circuit\demo
$py = '.\.venv\Scripts\python.exe'
$id = 'run_20261220T160139Z'
& $py -B -u -m budget42.run --run $id --status
& $py -B -u -m budget42.run --run $id --check
& $py -B -u -m budget42.run --run $id
& $py -B -u -m budget42.verify $id
& $py -B -u -m budget42.metrics $id
& $py -B -u -m budget42.analysis $id
& $py -B -u -m budget42.plots $id
& $py -B -u -m budget42.audit $id
& $py -B -u -m budget42.report $id
~~~

原始启动命令为 & $py -B -u -m budget42.run，不指定 ID 时按 UTC 新建目录。只查状态应带 --status。锁定文件是并发互斥用的字节锁，进程正常退出或中断后由系统释放，无需手动删除。每个批次先原子提交压缩 NPZ，后写带签名的 JSON。中断只需以同一 ID 再执行 run。已保存的签名不匹配时会中止，不能混用修改过的代码或输入。

结果在 results/inverse/STEP4A_2/$id，报告在 reports/inverse_step4a_2_budget_analysis。所有命令只写本次研究区域。旧 Step 4A 和 Step 4A.1 作为只读依赖，复核时不要移动旧目录。源码 run.py 自身哈希写入冻结身份。verify 会对出现容差例外的小批次单独进行数值诊断，原结果保留。audit 对漂移批次在历史与当前坐标上重新计算响应及梯度，独立核对三起点与正式胜者。CUDA 诊断的末位可能变化。

- batches/ii_m_Bn.npz 的 ii 为 targets.csv 零基行号，m=0 为 Random_GNN，m=1 为 NN_GNN。每个文件含一批三个起点，z、si、grad、db、loss 的前两轴为 step 和起点。raw 为每步 Adam 未截断提议，raw[k] 对应 z[k] 到 z[k+1] 的更新。投影阻断量为 raw[k]−z[k+1]。
- best、quantized、pred、qloss、win 按 200、500、1000、2000 步顺序排列。NPZ 起点轴与 win 均从 0 计，CSV 从 1 计。预测响应单位为 dB。seconds 为 experiment_config.yaml 中检查步的累计同步秒数，时间跳变见 timing_audit.csv。
- candidate_manifest.json 是后续仿真清单。candidate_uid 含预算与槽号，预测矩阵按 prediction_row 读取。端点、连续最佳和量化后的预测曲线在 predictions.npz 中。每个原始候选的 actual_rmse、surrogate_rmse、numeric_op、power 均为 PENDING_SPECTRE。
- 报告表按 method、boundary、budget、scope、topology 和 level 组织。level=winner 指各预算独立选出的量化胜者，start 指原槽。风险诊断和三起点离散性均在选优后计算。paired.csv 的 gain 为左减右，paired_pass.csv 的达标率变化为右减左的百分点。所有配对抽样均以 UID 为单位。
- 样本分层及同步剔除名单见 tables/membership.csv。D_clean 使用 Full 全频单条平方份额达到 25% 的并集。AnyMetricClean 作为额外敏感性检查，覆盖全带、核心、加权和三种分层。Difficult 每拓扑仅两条，仅作描述。
