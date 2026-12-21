# UniSize Model B Phase 1C 离线验收

固定运行编号为 `run_reg01_s44_20261221`。阶段状态为 **PENDING_SPECTRE**，本轮未执行正式入口、Spectre、OCEAN、训练、模型推理或优化。

## 来源与抽样

使用 UNISIZE-AB-REG-01/reg01 的 CTLE-RC、O2_F1、seed 44。已核对 plan、运行日志、固定轮次、checkpoint 文件与权重张量哈希、Scaler、GNN-01 和预测归档。复核 4 × 500 条历史验证预测的逐 UID 指标，候选仅从归档 candidate 数组按 shared_row 读取。原始预测、连续结果与最终 SI 各自独立保存。

抽样前已用原始 splits.csv 与验证 UID 顺序哈希核对全部 500 个身份。按难度固定常规 32、困难 8。每类对 Stage 和 OP 边际数量按比例取整，再使四格名额与比例的平方偏差最小。按 UID 排序，在各层无放回抽样，使用 NumPy PCG64 和种子 20261221。详见 selection_manifest.json。最终 4A 有 8 条，4B 有 32 条。目标 OP 通过 28 条、未通过 12 条。每个目标的四个模型均使用同一响应。

|模型|文件|轮次|验证全频 dB|Checkpoint SHA256|
|---|---|---:|---:|---|
|S0|R0/CTLE-RC/seed_44/best_freq.pt|44|0.369659130|`3bcc2a56a0f3d79d317e415beedfd083d15ea302de6c8739f64911a9e11ee2da`|
|S1|R2/CTLE-RC/seed_44/best_param.pt|56|0.375637248|`c50b310f75253c40ac2b89a1d1bb8513e69f63d8c6d437b42f7f5bae4f742ebf`|
|S2|R2/CTLE-RC/seed_44/best_freq.pt|203|0.310047859|`ece9470419ff97d6961288e9639585fc65fb4f4cf672fe720c139c0caf46614e`|
|S3|R6/CTLE-RC/seed_44/best_freq.pt|175|0.347427676|`c2676f54c426372fbc5212f925cd35bc14443cc132a3fb1fa28bdccbe720654f`|

S3 按原档采用第 175 轮，数值与任务给定近似值相差约 0.00000168 dB。

## 固定 40 条目标的预测值

|模型|全频 dB|10–40 GHz dB|原始 Z-MSE|原始坐标越界率|原始样本越界率|
|---|---:|---:|---:|---:|---:|
|S0|0.412290652|0.507616142|0.534413895|0.6250%|5.00%|
|S1|0.370036740|0.376913503|0.483326623|0.9375%|7.50%|
|S2|0.315429752|0.413380740|0.674644763|0.9375%|7.50%|
|S3|0.379734445|0.453620900|0.624161716|0.6250%|5.00%|

使用 40 个目标逐样本 RMSE 的等权均值。困难样本占 20%，全验证集为 4%。估计总体时应另用 selected_targets.csv 的 weight。原始越界按 320 个参数坐标或 40 个目标统计，Z-MSE 用训练集冻结尺度和原始 SI 误差。最终 160 个器件向量均不同，联合域和格点均合法。

## 离线检查

|项目|结果|
|---|---|
|候选、完整 SHA256、唯一 UID、重复抽样核对、模型配对和来源检查|PASS|
|160 份临时 input.scs、1280 个 SI 值、与 Step 4A.3 相同输入逐字节对比|PASS|
|单指 W、L、nr=8、multi=1、双侧共享几何和偏置、RLF 与 CLF 串联、差分输入和输出端口|PASS|
|TT、top_tt、27 ℃、Vdd 0.9 V、Vin 和 Vdc 0.5 V、CL 40 fF、DC、OP、100 kHz–100 GHz 每十倍频 200 点、OCN 提取段哈希和结构|PASS 静态|
|Python 3.6 语法、Bash -n、LF、环境变量恢复函数、临时解压后独立 --offline 和 status|PASS|
|清单篡改、错误 UID、错误权重、锁冲突异常分支、损坏结果拒绝|PASS 离线|
|临时隔离的 159/160 恢复、原参数重试、发布中断和重新提交、重复收尾及诊断保留|PASS|
|用历史 40 条 RC 提取文件副本注入 AC 或 DC 缺失并回放，保留 3 条 Numeric OP Fail。未将回放写到正式目录|PASS|
|demo/inverse/evaluation.py 的 load_physical 读取历史和隔离回放结果，乱序候选按 UID 配对，缺失身份拒绝，技术失败无有效 AC|PASS|
|Linux Python 3.6 运行时、内核 flock 互斥、挂载盘和 Cadence 动态库|NOT_TESTED|
|真实 PDK、仿真收敛、OCEAN、正式波形与 OP、真实中断恢复|NOT_TESTED_SPECTRE|

## 回传与配对

保留 `dataset/setup/inverse/unisize_phase1c/run_reg01_s44_20261221/CTLE-RC/` 全目录。技术失败最多重试原参数一次。技术失败行保留在 sampling_manifest.csv，AC 和 OP 表仅按技术成功的 sample_id 对齐。完整频响由 H_real 和 H_imag 构成。首选检查顶层和 data 下的 summary.json、identity.json 与各文件哈希。

使用 candidate_uid 连接 sample_id，按 target_uid 和 model_id 确认四模型配对。paired_responses.csv 的 index_1201 是零基行号，应先核对 frequency_hz。复数频响按历史流程转为幅度 dB，再按原频点索引读取。Predicted 比较 GNN 候选与目标，True 比较 Spectre 与目标，Proxy 比较 GNN 候选与 Spectre，Reference 比较 GNN 真参数与目标。技术失败不填零，Numeric OP Fail 保留真实标签。

## 文件 SHA256

- `unisize_rc_phase1c.py`  `919396f00a5b69498637c4ec95cbf2e0b2629d0d00d003d10ae79d17766409bf`
- `unisize_rc_phase1c_candidates.json`  `d6e47cc3191d1e84cb4c05225818b811b23507c00c01e617716e1dd2a9c4e27c`
- `run_ctle_rc_unisize_phase1c.sh`  `add74d15b729a2b46af791861de7dd118c719910225948e93e0bace3cbfc535c`
- `unisize_rc_phase1c_160cases_run_reg01_s44_20261221.zip`  `7d113610be75bd5dc222cc9fbc1fca76cb68fe907932c5609be2d236ded76f1a`
- `paired_responses.csv`  `76d1ef0c208a6fa9cf3a428f49a3cd71f90a91331ca1603f028407781658e467`
- `prediction_summary.csv`  `6ebf1379577dd66e8c8a158c3f280d4b5e316c0ced2a7b5e0628056be6867b2c`
- `selected_targets.csv`  `cf0487d07d63c6e7385ac8e8ab96d98fc67f5dadf2586a6ee2dc3bea817cdfcc`
- `candidate_trace.json`  `346adb612194d74cb82b02f3d964f86bc460c0c4e4e2a4d05a339f2c27e271ed`
- `selection_audit.json`  `8a55aa85549f45f4ec0012cda14439fa1fdda7e4099412784782869b878626b3`
- `selection_manifest.json`  `5f5b3d88078e65f4925e76a2b00570f73296ad40eaf533fd9492972f8bea719c`
