# Phase 1B · CTLE-RC Dropout 强度实验

`report.html` 可离线打开，`report.md` 适合代码仓库阅读。图表的原始 CSV 放在 figures/data，文件名与同名 PNG 对应。summary.csv 逐组汇总，summary_by_seed.csv 逐次报告，summary_by_dropout.csv 列出均值、样本标准差、最小值、最大值与中位数。

## 本地工程

```powershell
Set-Location D:\git_ML_circuit\demo-UniSize
$py = '..\demo\.venv\Scripts\python.exe'
& $py dropout01.py preflight
& $py dropout01.py start
& $py dropout01.py status
& $py dropout01.py resume
& $py dropout01.py recheck
& $py dropout01.py export
```

首次 start 包含预检。preflight 对冻结计划检查指纹。训练时保持单写进程。start 和 resume 均按哈希跳过完整运行，恢复从 last.pt 的下一轮开始。只有 D1 至 D4 训练。D0 是 REG-01 的 R2，原路径和种子映射见 run_index.csv。origin=REG-01 的 run 相对于 results/unisize/UNISIZE-AB-REG-01/reg01，NEW 相对于 results/unisize/UNISIZE-AB-DROPOUT-01/dropout01。

主检查点 best_param、best_freq、last 保留完整训练状态。新增模型的 front 子目录保留训练过程中曾经非支配的轮次，文件为推理权重，最终前沿见 tables/pareto_front.csv。按 tables/tradeoff_checkpoints.csv 的 weight_path 从 demo-UniSize 加载。weight_path 指向的文件包含 model 字段，构造模型时使用 identity.model 配置。selection.json 记录对应 SHA-256。LOG_ONLY 仅表示原历史归档没有该轮的可恢复权重。不同规则可以选到同一轮。recheck 对主检查点和新增折中选择分别按实际轮次复核。历史组逐轮日志原样保留，没有把历史缺失的逐轮投影距离补成估算值。历史三个主检查点的几何指标已通过重载补齐。

## 复算与上传

建议上传 upload_manifest.txt 中的文件，保持相对路径。该清单还包括清单本身和 SHA256SUMS.txt。git_audit.csv 记录导出时每个 history CSV 是否被忽略、是否已被跟踪。不要把 results 下的模型、缓存、历史训练数据或复核 ZIP 再加入清单。source 子目录收录代码快照和配置。复核包解压后，在包含 SHA256SUMS.txt 的目录执行：

```powershell
python -B dropout_stats.py --out recomputed
```

Python 3.11 以上、NumPy、pandas 即可复算分析表。脚本校验哈希后复算全部核心表并与交付版本逐表比较。独立重评模型权重仍需要本地原工程、冻结数据和 CUDA。在复核包副本内可用 Matplotlib 运行 `python -B dropout_figures.py` 重新绘图。

## 核心口径

- histories 是逐模型原始 300 轮记录。train_online 为在线损失，train_eval 和 val 是相同权重关闭 Dropout 后的完整训练集与验证集评价。原有 out_of_bound_rate 表示超包络坐标比例。新增 raw_oob_uid、clamp_uid 以样本为单位，projection_distance 是按 AB 训练标准差换算的欧氏位移均值。
- shared.npz 保存验证 UID、Hz 频率、目标 dB、真实器件 SI、真值点参考及代理变换。predictions 的行序与之完全相同。raw、continuous、candidate 为未投影、连续截断、合法候选。仅当 _db 数组是 float32 时，须乘以 gnn_scale 并加 gnn_mean 还原 dB，转换已逐位核验无损。
- Full、Regular、Difficult 三表涵盖三类主权重。分组跨实验固定。成功率按样本先求 RMSE 后和阈值比较，both 要求全频、核心带同时达标。边界字段 uid 是样本比例，element 是坐标比例。相对误差仅排除严格为零的真值。raw_db 是直接输入代理的诊断，不参与选轮。候选真实 RMSE、候选的代理误差及 OP 均待 Spectre。
- paired_comparison.csv 为三种子配对均值，bootstrap.csv 还给出单种子结果。差值为实验减对照，改善百分比为对照减实验再除以对照。逐 UID 胜率按三种子均值严格更优定义。区间按整组 UID 重采样，不含训练随机性与选轮不确定性。
- parameter_frequency_divergence.csv 方向固定为频响最佳轮减参数最佳轮，可能与时间顺序相反。divergence_by_uid.csv.gz 给出逐 UID 分类。平局单列。divergence_by_device.csv 的净增量贡献以全部器件标准化平方误差的净变化为分母，可能为负或高于 100%。分母为零时留空。
- outlier_analysis、influence_analysis 和 sensitivity 记录异常、留一影响和同步去极端敏感性。case_index 的 index 是从零开始的验证行号。保留完整 Full，筛后结果只用于诊断。

