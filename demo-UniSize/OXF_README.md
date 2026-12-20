# UNISIZE-AB-OXF-01 历史 4A+4B 逆向实验

研究 ID 为 ab01。训练和权重复核需要本地已锁定的数据、历史代理、Windows 和 CUDA 环境。所有命令从 demo-UniSize 运行。入口不会改写默认训练脚本、正式发布或模型注册表。仅接收 ab01，已有计划不会被再次冻结。启动和恢复都先校验计划、代码、运行环境及发布指纹。完整运行跳过，未完成运行从 last.pt 的下一轮继续。不要同时启动两个写入进程。

~~~powershell
Set-Location D:\git_ML_circuit\demo-UniSize
$py = '..\demo\.venv\Scripts\python.exe'
& $py oxf.py preflight --study ab01
& $py oxf.py start --study ab01
& $py oxf.py status --study ab01
& $py oxf.py resume --study ab01
& $py oxf.py recheck --study ab01
& $py oxf.py export --study ab01
~~~

初次 preflight 执行 oxf_tests.py 全部真实小批量测试和恢复对照。已有计划时核对冻结证据。若需独立重跑测试，可用下列命令，新建的 smoke 目录与正式运行隔离，结果不替换计划。示例使用同一 PowerShell 会话。

~~~powershell
& $py -c "from oxf_core import setup,ROOT,TASK; from oxf_tests import test,projection; from utils.io_tools import new_run; print(projection()); data,proxy=setup(); test(data,proxy,new_run(ROOT/'results/smoke_tests'/TASK))"
~~~

## 文件和复核路径

- reports/UNISIZE-AB-OXF-01/ab01 下的 plan.json 和 index.csv 是冻结计划与顺序。preflight.json 记录版本、历史源码和数据签名、GPU、原始 Z 与混合变换、校准 UID、梯度和回放。groups.csv 依固定位置列出 Val UID。
- results/unisize/UNISIZE-AB-OXF-01/ab01 按配置、拓扑、run_ab01_01 至 run_ab01_40 分目录。progress.json 是原子轮次及完成文件哈希。run_index.csv 在每项结束时刷新，训练中使用 status 查看最新轮次。中断后可能保留未提交的 tmp，恢复只读取已提交的 last.pt。若最佳轮恰在中断的已提交轮，恢复程序从该轮补齐对应最佳文件。
- config.json 中 experiment 保留 UNISIZE-01，task 区分本研究。scaler.json 的 names 和 units 对应各矩阵列。history.csv 的 uid_sha 和 rng_sha 对应训练样本顺序和每轮结束时的 CPU 及 CUDA 随机状态。训练沿用原 DataLoader 顺序，并显式保留每轮验证迭代器原有的一次 CPU 种子消耗。GNN 和实际评估不使用训练随机流。固定 32 行批量使用 Torch FX 记录原版 regenerate_edge_features 及 vmap 路径，CUDA Graph 仅重放前后向，Adam 独立更新。验收比较未捕获路径与捕获路径。
- history 中 param、bound、freq 为在线损失，weighted 为对应加权量。F0 不计算在线频响，freq 留空，weighted_freq 为零。zero_outside_fraction 是 clamp 外侧对 raw 的频响梯度为零的坐标占全部坐标的比例，F0 仅指假设经过 clamp 时的几何比例。val_freq 是连续参数全元素 dB² 均值。candidate_mean 是候选逐样本全带 RMSE 的均值。z_mse 按原始坐标计算。le 字段是预测达标数，分母 500。
- metrics.json 保存三套权重固定后的全 Train 和 Val 及差距。原始 NPZ 每行一个 UID，target、continuous_db 和 candidate_db 是物理 dB。truth、raw、continuous、candidate 和 delta 是 SI，delta 为 candidate 减 raw。box 是最小位移联合盒，box_clip 表示最近网格取值或连续值再受该盒约束，distance2 是标准化位移平方和。old_point_diff 表示旧排序得到不同的器件组合。
- tables/spectre_candidates.csv 只供后续仿真，candidate_si、parameter_names、units 是同序 JSON 数组。weight_sha 指对应检查点。候选 OP、真实响应及候选代理误差全部待仿真。不得把原始 OP 当作候选 OP。
- tables/uid.csv.gz、parameter_uid.csv.gz、leave_one_out.csv.gz、case_pairs.csv 和 case_parameters.csv.gz 可用 pandas.read_csv 直接读取。以 rule、trial、topology、uid 关联，器件明细还要加 parameter。case_index.csv 的 case 末尾三位是该拓扑 Val 的零起始行号，直接索引所有配置同一行的目标和预测曲线。figures 为影响最大的 UID 提供曲线图。Full 是完整分母。equal.csv 的分组比例为拓扑等权，计数为总数，分组大小不等时不可用总数之比替代等权均值。空组指标为 N/A。
- paired.csv 的 F_0 至 F_4 表示同一输出下 F1 减 F0，F_average 是五项均值，interaction_i 是 F_i 减 F_0。_pct 差值使用百分点。R² 逐 UID 胜负按平方残差，其余误差按变小，预测达标按变大。平局不计胜。覆盖同一列的多个拓扑取等权，专属器件只列本拓扑。配对重采样仅处理验证 UID 变化，不含训练种子或选轮不确定性。

## 轻量包离线复算

解压后在含 SHA256SUMS.txt 的目录运行。复算主表只需 Python 3.11+、NumPy、pandas 和 threadpoolctl。先逐文件校验，再重算。包内无权重和训练数据，不能用于重新训练或严格载入权重。完整环境的 recheck 会校验 120 份权重并重算全部指标。

~~~powershell
python -c "import hashlib,pathlib; pairs=[s.split('  ',1) for s in pathlib.Path('SHA256SUMS.txt').read_text(encoding='utf8').splitlines()]; assert all(hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()==h for h,p in pairs); print(len(pairs),'verified')"
python oxf_stats.py --out recomputed
~~~

共享的目标、真值、频率和 UID 保存在报告目录下的各拓扑 shared.npz。各运行 compact.npz 仅在可以逐位还原时，以 float32 存储 GNN 原生标准化输出。加载时用 shared 中的 float64 gnn_scale、gnn_mean 乘加还原 dB。若数组已为 float64 则直接使用。oxf_stats.py 自动识别两种归档。无需访问开发测试集、盲测、网上资源或 Spectre。
