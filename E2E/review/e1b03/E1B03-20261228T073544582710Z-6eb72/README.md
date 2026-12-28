# E1-B-03 · 独立复核

运行编号 E1B03-20261228T073544582710Z-6eb72。建议从 [摘要](executive_summary.md)、[报告](report.html)、[12 组判定](acceptance.csv) 或 [文件清单](FILES.csv) 进入。

在本目录运行 python -B recompute.py。需 Python 3.11+、NumPy、SciPy、pandas。无需 GPU、上游 AC 或权重。读取 SHA256 与尺寸，核对注册表、基准、UID、OP、三档差分和数值门槛，独立聚合 48,000 条记录，复算配对均值、留一和平方贡献、主要 MSE 名次、五指标全表 Top-K、入围池冠军与方向符号。PASS 表示记录和复算吻合。原数值超差仍按 ok 列保留。脚本不从原始器件重生波形，不认证硬件或外部来源可信度。对外核验时另存顶层 checksums.sha256 摘要。

## 文件与单位

- benchmark_manifest.json 原样记录 E1-B-02。resolved_config.json 的 protocol 记录新增覆盖，system 保留历史通信合同。model_registry.json 专指 V2。V1 见 v1_registry.json。inputs.json 以仓库根为起点。uid_audit.csv 的拓扑也可从完整 UID 第一段读取。
- A 查看 coefficient_validation、state_space_validation、stability_summary、pulse_tail、sps_convergence。tau 单位秒，slow_ui 为 UI，pz_gap 为每对差模长除以两者较大模长的最小值，rhp_zeros 汇总为计数。
- B 查看 per_seed_metrics/g倍率_种子.csv。uid、fc（GHz）、s（SPS）、seed 为联合键。V1/V2 为 P1，F1/F2 为 P2，AC 为 P3。fixed/shared/own 是 R1/R2/R3 测试，cal 为 R3 校准选型。time 与 ew 单位 UI。每行每路径共测试 16384 符号，bits 给出测试位数。raw 为校准前眼高，norm_eh 为 raw_eh 除以主游标绝对值。drift 为每 256 UI 分块均值的标准差。wave 是按第二路径能量归一化的误差，max 为绝对最大差，corr 为原始相关，disagree 为判决分歧比例。
- per_design_metrics 先计算各次绝对误差后再平均。seed=0 表示可用种子平均，16、32 仅有种子 42。带 own/cal 的字段是原值。communication_summary 的空拓扑或信道表示合并，pool 取 pass、fail、all。eye_confusion 含全样本，eye_pass 单列 64 SPS R3 通过集。frequency 的 band1/10/40 表示 1–60、10–40、40–100 GHz。frequency_system_correlation 含全设计，仅诊断。
- 异常分析分为 outlier_pass、outlier_fail、outlier_all。summary_regular_difficult_full 的 all 含 Fail。worst_samples 取 V2 误差前五含边界。v1_v2_comparison 报 UID bootstrap 区间。special_cases 的 reason 可多选。
- ranking_metrics 中 pred_rank 是代理首选的参考名次，ref_rank 方向相反。topk.csv 合并 recall、regret、relative，slots 为实际名额，百分比向上取整。best_candidates 为校准 MSE 前 20。recommended_candidates 是按拓扑分列的 64 SPS 三种子 V2 校准入围列表，保留实际设计参数，空单元格对应不适用的拓扑参数。topology_selection 为联合池，pairwise_ranking 为跨拓扑。cross_sps 对照固定 64 SPS P3 三种子均值。ranking_reversals 为前 10% 近并列敏感性，严格计数见主表。空相关或相对量表示无定义。
- shortlist 与 fine_designs 的 in_pool 才进入 128 排名。per_seed128、reference_sensitivity 保留全部诊断。band_ranking 的 unstable 和 stable_wrong 固定比较 base 与 edge90 两窗，discordant 固定 base，其余指标各按 band。dense_grid 和 gradient_replay 是事后补充，未替换初始结果。representative_cases 仅保留精选片段，插图用前 96 UI 的 2 UI 折叠，指标用完整测试段。
- C 查看 gradient_cohort、gradient_forward、gradient_validation、gradient_direction_validation。direction 为 log 坐标名或单位向量，随机数按 protocol.random、拓扑排序和 cohort 顺序生成。d 为 64 SPS 下的整数采样索引。direction 表的 grad/model/ac 均为固定中心接收条件下的 MSE 变化。
- experiment_manifest.json 汇集环境、签名、正式步骤时间和资源。commands.log 为正式阶段启动命令，events.jsonl 截至发布启动，最终核验记录另存项目 docs/e1b03。报告和图的相对路径请一并保留。
