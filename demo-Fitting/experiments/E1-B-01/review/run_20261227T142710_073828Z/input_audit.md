# E1-B-01 输入完整性核查 · 通过

运行 run_20261227T142710_073828Z。冻结模型、有效输入、UID、数据划分、复数曲线和 Numeric OP 标签齐全。无需补充文件。原始记录及逐文件 SHA256 见 [run_manifest.json](run_manifest.json) 的 files、registry 和 checks，共核查 92 个文件。

| 拓扑 | 版本 | 输入 | 冻结系数 | 设计数 | OP通过 | MOS行数 | 困难数 | C0阈值/dB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SD-CTLE | C8 | 6 | 68 | 5000 | 3804 | 10000 | 505 | 1.04359 |
| CTLE-IND | C6 | 7 | 91 | 5000 | 3393 | 10000 | 493 | 1.07649 |
| CTLE-RC | C6 | 8 | 91 | 5000 | 3659 | 10000 | 498 | 1.01902 |
| CTLE-Path | C6 | 11 | 168 | 5000 | 3857 | 20000 | 513 | 1.42139 |

## 来源与核查方法

1. 从 demo-Fitting/models 的绝对路径独立加载，检查模块真实路径、model_registry.json、冻结张量长度、有限性及 requires_grad=False。与 version_manifest.csv、各模型 freeze、历史数据哈希及原报告交叉核查。实际加载路径如下。

- D:\git_ML_circuit\demo-Fitting\models\__init__.py
- D:\git_ML_circuit\demo-Fitting\models\sd.py
- D:\git_ML_circuit\demo-Fitting\models\three.py

2. 使用 demo/dataset 发布版 ctle-2.5.1 的 4A 与 4B。核对 manifest.json 所列文件、data_splits.npz 的 manifest_sha 和 seed=42。每个拓扑核查 design.json、values.yaml、template.scs、netlist、dataset.csv、op_data.csv、mos_op.csv 和 AC 文件。四份 NPZ 都通过 ZIP 识别和数组实际读取，排除 LFS 指针。
3. 以 AC sample_ids 的完整 UID 为键，关联 sample_index.csv、splits.csv、每拓扑 dataset、OP、设备、历史 identity 与 per_uid。复核全局位置、分组、来源、阶段、样本名及 NPZ 行标。MOS 用 UID 和器件名联合去重。四组各 5000 个不同参数向量，未发现重复或缺失 UID、错拓扑、错划分。各 4000/500/500，OP 通过共 14713，未通过全部保留。通过数按历史 Numeric OP 标签复核，同时检查供电、电流及输出压降关系，未重新定义 OP 规则。
4. H_real、H_imag、magnitude_db、phase_deg 均为 5000 × 1201，全有限。四个频率向量一致、严格递增，符合 10⁵ 至 10¹¹ Hz 的等对数网格。输入与历史参数逐一核对，验证步进与分组边界。原表已用 SI，直接输入，换算系数为 1。固定 Vdd 0.9 V、Vin 与 Vdc 各 0.5 V、CL 40 fF。
5. 空的 region_label、分批或探索元数据及 Path 第二辅助电流字段均未用作模型输入。Path 以设计的 ibiass_a 对照实际 i_ibiass1_a。缺失的峰后 −3 dB 频率不填零，仅在该项相关分析中按成对有效行统计。未由空值推断带外截止频率。

## 参数顺序与逐拓扑记录

### SD-CTLE · C8

w_finger_m (m) → l_m (m) → rl_ohm (ohm) → rs_ohm (ohm) → cs_f (F) → ibias_a (A)

- 系数文件为 demo-Fitting/models/SD-CTLE/coefficients.json，SHA256 为 880920daabcd31b3ee8ca95032056f0c8df1c21a7adeff1ae2084ec90cda5d50。
- AC 文件为 demo/dataset/SD-CTLE/ac_response.npz，SHA256 为 48fa3b67f5ceb0aec713ffdab8c9f2559c2a85a20bef98522934fa92e13da517。
- 非必需字段中的空值按表列出。{"op": {}, "mos": {"region_label": 10000}, "parameters": {"post_peak_3db_frequency_hz": 340, "batch_assignment_seed": 1000, "exploratory_group": 1000}}

### CTLE-IND · C6

w_finger_m (m) → l_m (m) → rl_ohm (ohm) → rs_ohm (ohm) → cs_f (F) → ibias_a (A) → ind_h (H)

- 系数文件为 demo-Fitting/models/CTLE-IND/coefficients.json，SHA256 为 7c1e941c37f379857e7c0a63a71ad32c94d51d0dc070c79a8194cf8a7f0bc13d。
- AC 文件为 demo/dataset/CTLE-IND/ac_response.npz，SHA256 为 247304a6f2ecba886cab8d692970eb22963a9c34966db36347c9b3c27db06b1e。
- 非必需字段中的空值按表列出。{"op": {}, "mos": {"region_label": 10000}, "parameters": {"post_peak_3db_frequency_hz": 157, "peak_minus_3db_lower_hz": 1872, "peak_minus_3db_upper_hz": 157, "peak_minus_3db_width_hz": 1998, "peak_minus_3db_width_decades": 1998, "sampling_evidence_status": 1000}}

### CTLE-RC · C6

w_finger_m (m) → l_m (m) → rl_ohm (ohm) → rs_ohm (ohm) → cs_f (F) → ibias_a (A) → rlf_ohm (ohm) → clf_f (F)

- 系数文件为 demo-Fitting/models/CTLE-RC/coefficients.json，SHA256 为 07481cda7c51aee653bd781b71bf898371fc0326957017e9c38cda914934d370。
- AC 文件为 demo/dataset/CTLE-RC/ac_response.npz，SHA256 为 3773f7d133ac530ad7d356ab0fc9dc2d0fdec051bb7880fec647a825a6971503。
- 非必需字段中的空值按表列出。{"op": {}, "mos": {"region_label": 10000}, "parameters": {"post_peak_3db_frequency_hz": 218, "outside_global_bounds": 4830}}

### CTLE-Path · C6

w_finger_m (m) → l_m (m) → ws_finger_m (m) → ls_m (m) → rl_ohm (ohm) → rs_ohm (ohm) → cs_f (F) → ibias_a (A) → rmul_ohm (ohm) → cmul_f (F) → ibiass_a (A)

- 系数文件为 demo-Fitting/models/CTLE-Path/coefficients.json，SHA256 为 7152d73e3d7ed7fc16609c37738b77ef0cf9231984af32775c76bd050429cb07。
- AC 文件为 demo/dataset/CTLE-Path/ac_response.npz，SHA256 为 2227c98ab307a42c673d531d0d8060b2319ac9a60175cfcfafb8865fdde5172c。
- 非必需字段中的空值按表列出。{"op": {"i_ibiass2_a": 5000}, "mos": {"region_label": 20000}, "parameters": {"post_peak_3db_frequency_hz": 942, "diagnostic_flags": 4988}}
