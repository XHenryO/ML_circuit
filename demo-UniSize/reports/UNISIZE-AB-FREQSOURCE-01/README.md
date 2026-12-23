# UniSize Model B · Phase 2A · 频响监督来源

实验编号 UNISIZE-AB-FREQSOURCE-01。四个方案分别为 F0 纯参数、F1 原始 GNN-01、F2 GNN-ABC-01、F3 Model C（C6）。只训练 CTLE-RC。模型、数据和投影定义见 plan.json、dataset_audit.json、integrity.json 和 source。实际网络配置以 plan.index 每项的 model 为准。plan.base 是上游基础配置，已由 R2 将 dropout 覆盖为 0.20。报告中的候选性能都来自冻结模型，未运行真实候选仿真。

## 轻量分析包

将 review 下所有 ZIP 解压到同一个空目录。每个都是普通 ZIP，文件互补。外层 SHA256SUMS.txt 核对分卷，内层 SHA256SUMS.txt 核对文件。进入含 recompute.py 的目录后执行以下命令。

~~~powershell
python -B recompute.py --out recomputed
python -B plots.py
~~~

第一条要求 Python 3.11+、NumPy、pandas。推荐复现版本为 Python 3.13、NumPy 2.5.4 和 pandas 2.3.3。会重新推导 SI 输出、连续截断、联合盒与网格投影、频响指标、分组、异常、选轮与配对统计，逐表比较并在差异时终止。第二条另需 Matplotlib，图表会重建于 figures。文件清单 files.csv 只列数据与脚本，不自列，也不列校验清单。为缩小体积，离线 HTML、PNG 和 SVG 单独留在报告目录。图表输入由 figure_data.csv 映射，无须重复保存同一表格。报告 Markdown 在绘图后可直接显示插图。

结果包不含权重、NPZ、批级明细、断点和其他大型中间文件。local_only.csv 逐文件列出本地路径、字节与用途。复核包可以独立重算表格，但不能独立从头训练或运行 GNN。后两项还需要原始工程、训练数据与冻结代理。输入文件身份、代码与数据版本、UID、scaler 和代理权重摘要见计划和审计。历史 R2 对照见 historical_replay.json。

## 工程使用

从 demo-UniSize 运行以下命令。单组和全部训练共享同一目录和计划，已完成的记录只验证和跳过。建议一次运行一个命令。

~~~powershell
$py = '../demo/.venv/Scripts/python.exe'
& $py -m freqsource preflight
& $py -m freqsource smoke
& $py -m freqsource train --run O2_F2_R2_s44
& $py -m freqsource train
& $py -m freqsource status
& $py -m freqsource resume
& $py -m freqsource recheck
& $py -m freqsource analyze
& $py -m freqsource plot
& $py -m freqsource verify
~~~

train 和 resume 含预检、首批梯度、历史首轮与恢复测试。每 10 轮原子保存优化器、余弦调度、随机流和选轮状态。中断后从最新完整断点恢复，未提交到断点的轮次可重放。全部训练结束自动独立重评。recheck 在正式接口下关闭 Dropout，重载五类模型，在全部训练与验证样本上逐字段核对。analyze 导出候选、统计和图表。verify 生成报告、核对清单、打包、解压和复算。报告结论与本次冻结实验绑定。

## 数据字典

- run_index.csv 和 histories 记录 12 项训练，名称含实验方案和种子。online 是训练模式的批均值，train 和 val 是同一轮末权重关闭 Dropout 后的全量评价。freq 是本组连续参数上的频响 MSE，F0 为 0 表示未启用。各代理的 mse 独立列出。full、core 指最终候选逐样本 RMSE 的均值。z 为原始 SI 空间标准化 MSE，param 为混合对数空间 MSE。gap 为验证减训练。grad_max 为本轮最大批梯度范数。
- gradients.csv 在各模型真实首批计算全网络梯度。ratio 为加权频响梯度范数除以参数梯度范数。weighted_over_total 的分母是合成梯度范数。finite_difference.csv 用频率维上 0.4 到 1.6 线性权重的平均 dB 作为导数探针，只用于检查。相对步长对每个坐标分别扰动，比较 SI 导数乘以该坐标值后的向量。正式损失始终为等权 MSE。
- checkpoints.csv 列出 60 项，按 epoch 从 1 计数。以每个模型全部 300 轮的首次最小值选轮。z 与预测均值来自不同指标，不可把不同轮次的优点合并成单个模型。各代理全频及核心误差均按相同的最终参数计算。
- candidates.csv.gz 共 30,000 行。主键为 model_id、checkpoint、target_uid。每行包含目标身份、权重文件和数据摘要、输出及参数。truth 是真实器件，output 是网络输出的无量纲混合 Z 值，raw 是反标准化结果，continuous 是连续截断，candidate 是最终联合盒网格参数。除 output 外器件列都用 SI。distance 为以原始训练标准差归一的欧氏距离。outside 为至少一个坐标超出全局包络。boundary 为最终至少一个坐标接触包络上下界。projected 包括尺寸网格取整。phase1c_candidates.csv 为 40 个原目标的全部 2,400 条记录。不同规则可能落在同一轮。权重与分层抽样信息保留在 phase1c.csv 中，不用于全体验证排名。
- 曲线存放于 curves，键与编码见 curves.csv，频率顺序为 axis.csv 的 index_1201。每个 gzip 解压为行优先的 500 × 200 矩阵，行号从 0 开始，与 groups.csv 完全同序。shared/target 表示原始 dB，truth/代理表示真实器件正向重建。其余键取候选行的 curve_key 与代理名。小端 float64 为 dB，若为小端 float32 则乘 decoder.csv 中对应代理的 scale 并加 mean。导出时逐值验证还原一致。可以直接调用下面的函数。

~~~python
from pathlib import Path
from recompute import csv, curves
b = Path('.')
r = csv(b/'phase1c_candidates.csv').iloc[0]
hz = csv(b/'axis.csv').frequency_hz.to_numpy()
target = curves(b, 'shared', 'target')[r.curve_row]
pred = {p: curves(b, r.curve_key, p)[r.curve_row] for p in ['gnn01','gnnabc','modelc']}
~~~

- tables/cross.csv、success.csv 为逐种子长表，含独立的原参数重建行 reference。各自 summary 仅汇总训练模型，后缀 mean、std 表示三种子均值与样本标准差。成功率分母为当前组样本数，both 要求同一个样本同时满足两个频段的上限。full_mae 和 core_mae 是逐频点绝对误差均值。per_uid.csv.gz 包含逐样本误差、离群标签、留一结果和代理曲线距离。frequency.csv.gz 为逐频点分布。
- outliers.csv 的 IQR、极端 IQR 和 MAD 各用单侧上界。Top k 按样本 RMSE 平方计。sensitivity 在每个选轮规则、评价器和频段内先取 Full 上所有模型与种子的异常 UID 并集，再对每组同步排除。paired.csv 记录配对均值差、逐 UID 差值中位数、三种子各自差值、胜率、留一、配对区间及筛后差。差值小于零代表实验组更好，正好相等不计胜。training_anomalies.csv 记录训练早中晚窗口的异常梯度与边界统计。
- transfer.csv 中正收益表示相对 F0 的误差下降。own_advantage 为本代理收益减另外两个代理的平均收益。seed=0 表示先在同一 UID 上平均三个种子。ranking.csv 比较每个目标在三个评价器下的最优方案是否相同。agreement.csv 的 Spearman 比较不同目标的误差排序。disagreements.csv 按三个代理间最大的两两曲线 RMSE 列出各模型分歧最大的 10 项。cases.csv 记录案例锚点与全部曲线索引。所有统计仅用于离线研究。
