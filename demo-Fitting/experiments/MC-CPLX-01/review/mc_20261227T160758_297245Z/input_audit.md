# MC-CPLX-01 · 只读输入审计

核查通过。基准来自 E1-B-01 索引 run_20261227T142710_073828Z。执行 E1 原审计、核对历史清单和 E1 审核包 SHA256。数据为 demo/dataset 的 ctle-2.5.1、4A 和 4B。真实 AC 二进制可解压，各数组 5000×1201，全有限，频率向量相同且严格递增。核对 dataset.csv、sample_index.csv、splits.csv、data_splits.npz、manifest、design、模板、网表和 values。以 sample_ids 中的完整 UID 关联参数、分组、数据划分与 OP，复核来源、行标与历史 identity。MOS 按 UID 和器件名联合去重，复核支路电流及输出压降。无关键文件缺失、LFS 指针、UID 重复或错位。四拓扑分别计算，未使用扩容数据或其他模型标签。

| 拓扑 | n | 训练 | 验证 | 历史测试 | OP通过 | 系数 | V1迭代 | 最大幅差/dB | 最大圆周差/° | 复数实现差 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SD-CTLE | 5000 | 4000 | 500 | 500 | 3804 | 68 | 20 | 7.10543e-15 | 0 | 1.77636e-15 |
| CTLE-IND | 5000 | 4000 | 500 | 500 | 3393 | 91 | 15 | 7.10543e-15 | 0 | 6.06064e-15 |
| CTLE-RC | 5000 | 4000 | 500 | 500 | 3659 | 91 | 15 | 7.10543e-15 | 0 | 2.22045e-15 |
| CTLE-Path | 5000 | 4000 | 500 | 500 | 3857 | 168 | 31 | 1.42109e-14 | 0 | 2.66973e-15 |

OP 标签只作分组。保留未通过样本。历史辅助元数据、region_label、未观测到的截止频率和 Path 第二辅助电流空字段未作为输入。原表已经采用 SI。Vdd 0.9 V、Vin/Vdc 0.5 V、CL 40 fF 固定。四个 netlist 与提取约定均使用差分输出除以差分输入，H_real+j H_imag，未做极性选择。

原训练先以训练 OP 对数尺度做岭回归（10⁻⁴），然后做全带 dB² 加 10⁻⁵ 先验偏移平方和，float64 阻尼 Gauss–Newton。SD、IND、RC 最多 65 步，Path 曾采用 0.04、0.005、0 平滑幅度的分段热启动。原先按验证集平均全带幅频 RMSE 选模，落在最小值 0.001 dB 内先取较少系数，再看核心段和尾部。本次从已收敛 V1 继续，全部组都用精确 dB，不重复 Path 初始平滑阶段。

### SD-CTLE / C8

w_finger_m (m) → l_m (m) → rl_ohm (ohm) → rs_ohm (ohm) → cs_f (F) → ibias_a (A)

- V1 系数 SHA256 为 880920daabcd31b3ee8ca95032056f0c8df1c21a7adeff1ae2084ec90cda5d50。68 个原系数全部允许更新。未发现额外系数盒约束。等效量继续使用原有指数和 sigmoid 映射。
- 先验从 results/forward/SD-CTLE/logs/full_C8.json 的 prior 读取，已核验日志 theta 与正式文件逐值相等。
- 所有 SI 边界、各组采样范围和固定量见 [input_schema.json](selected_models/SD-CTLE/input_schema.json)。训练中不改变电路输入。
- 非必需空值计数为 {"op": {}, "mos": {"region_label": 10000}, "parameters": {"post_peak_3db_frequency_hz": 340, "batch_assignment_seed": 1000, "exploratory_group": 1000}}。

### CTLE-IND / C6

w_finger_m (m) → l_m (m) → rl_ohm (ohm) → rs_ohm (ohm) → cs_f (F) → ibias_a (A) → ind_h (H)

- V1 系数 SHA256 为 7c1e941c37f379857e7c0a63a71ad32c94d51d0dc070c79a8194cf8a7f0bc13d。91 个原系数全部允许更新。未发现额外系数盒约束。等效量继续使用原有指数和 sigmoid 映射。
- 先验从 results/forward/CTLE-IND/logs/full_C6.json 的 prior 读取，已核验日志 theta 与正式文件逐值相等。
- 所有 SI 边界、各组采样范围和固定量见 [input_schema.json](selected_models/CTLE-IND/input_schema.json)。训练中不改变电路输入。
- 非必需空值计数为 {"op": {}, "mos": {"region_label": 10000}, "parameters": {"post_peak_3db_frequency_hz": 157, "peak_minus_3db_lower_hz": 1872, "peak_minus_3db_upper_hz": 157, "peak_minus_3db_width_hz": 1998, "peak_minus_3db_width_decades": 1998, "sampling_evidence_status": 1000}}。

### CTLE-RC / C6

w_finger_m (m) → l_m (m) → rl_ohm (ohm) → rs_ohm (ohm) → cs_f (F) → ibias_a (A) → rlf_ohm (ohm) → clf_f (F)

- V1 系数 SHA256 为 07481cda7c51aee653bd781b71bf898371fc0326957017e9c38cda914934d370。91 个原系数全部允许更新。未发现额外系数盒约束。等效量继续使用原有指数和 sigmoid 映射。
- 先验从 results/forward/CTLE-RC/logs/full_C6.json 的 prior 读取，已核验日志 theta 与正式文件逐值相等。
- 所有 SI 边界、各组采样范围和固定量见 [input_schema.json](selected_models/CTLE-RC/input_schema.json)。训练中不改变电路输入。
- 非必需空值计数为 {"op": {}, "mos": {"region_label": 10000}, "parameters": {"post_peak_3db_frequency_hz": 218, "outside_global_bounds": 4830}}。

### CTLE-Path / C6

w_finger_m (m) → l_m (m) → ws_finger_m (m) → ls_m (m) → rl_ohm (ohm) → rs_ohm (ohm) → cs_f (F) → ibias_a (A) → rmul_ohm (ohm) → cmul_f (F) → ibiass_a (A)

- V1 系数 SHA256 为 7152d73e3d7ed7fc16609c37738b77ef0cf9231984af32775c76bd050429cb07。168 个原系数全部允许更新。未发现额外系数盒约束。等效量继续使用原有指数和 sigmoid 映射。
- 先验从 results/forward/CTLE-Path/logs/full_C6.json 的 prior 读取，已核验日志 theta 与正式文件逐值相等。
- 所有 SI 边界、各组采样范围和固定量见 [input_schema.json](selected_models/CTLE-Path/input_schema.json)。训练中不改变电路输入。
- 非必需空值计数为 {"op": {"i_ibiass2_a": 5000}, "mos": {"region_label": 20000}, "parameters": {"post_peak_3db_frequency_hz": 942, "diagnostic_flags": 4988}}。
