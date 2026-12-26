# 数据字典与核查顺序

所有时间 ID 均为 UTC。源码以 E2E 根相对路径解析。数值为归一化幅度、幅度平方、秒或 Hz，列名标有 ps、GHz、dB、UI 的用该单位。CSV 默认 UTF-8，部分带 BOM。行号和索引从零开始。

## 身份与保存

|字段或文件|解释|
|---|---|
|experiment_id / version / model_version|实验编号 E1-INIT-01、配置版本、均衡器结构版本|
|dataset_id|由生成器版本、实验编号、物理条件、数据源、分区及子流种子等配方计算 SHA-256 前 20 个十六进制位，前缀 d。另存原始字节的内容摘要。增改数据生成规则时必须升级 generator|
|case_id|GHz 带宽、参考 SNR、码型与公共信号参数摘要。seed 和数据集单列。例如 f20s20_iid_298c2|
|run_id / parent_run_id / base_run_id|实验、UTC、配置摘要和随机后缀组成目录名。parent 标记重试或复评来源，base 标记扫描明确复用的参考运行|
|model_id / training_dataset_id / source_run_id|确切来源模型、IID 训练集、拟合所属运行。跨码型结果的 dataset_id 为目标数据集|
|data/e1_initial/d…/manifest.json|包含 bits_seed、noise_seed、两侧保护长度、有效半开区间 valid_ui、样例与 SHA。PRBS 的 bits_seed 控制保护段|
|runs/e1_initial/运行ID/manifest.json|状态、时间、HEAD、源文件摘要、派生量、环境、数据摘要、模型和运行内相对文件清单。模型 weights 和配方引用相对 E2E 根。manifest 不自哈希，由复核清单另行登记|
|source/|只包含可恢复计算的源码、测试、依赖清单与配置。实际参数用 resolved_config.json，执行环境和命令分别见 environment.json、command.txt|
|cases/工况/seed_编号/shared/input.json|共享输入、条件、接收波形哈希和有效范围。冻结测试另列来源工况、运行和种子|
|methods/方法/best_val.pt、last.pt|w、model_id 和训练 dataset_id。固定算法两份相同。复评时读取来源权重和原校准，frozen.json 保留精确引用，不再训练|
|index/runs.csv、datasets.csv、models.csv|派生查询缓存，以原清单为准。models.csv 中 weights 精确指向最佳验证权重|

## 方法与汇总

|文件或字段|解释|
|---|---|
|metrics.json / metrics.csv|单次计分与跨工况长表。主键使用 run_id、case_id、seed、method、split。扫描的复用行保留源 run_id，不能把两份表直接拼接计数|
|symbols / bits / symbol_errors / bit_errors|有效符号数、有效位数、符号错误数、逐位错误数。BER 和 SER 分别由各自分母计算|
|raw_* / raw_delay|原始未校准计分及样点偏移。delay、phase、integer_ui 为验证冻结后的样点延迟、相位格号和整 UI 数|
|scale / bias / polarity / thresholds|全局仿射乘数、偏移、极性和判决门限。calibration.json 保存冻结值|
|train_mse / val_raw_mse / val_mse|所用权重的原始训练 MSE、设计文件中的原始验证 MSE、接收校准后的验证 MSE|
|test_mse / last_mse / j_ls / gap|校准后的测试 MSE、末轮原始训练 MSE、LS 原始训练目标、后两者之差。末轮与最佳验证轮可不同|
|design.json|索引、SVD 诊断、ZF 拟合延迟与增益、学习终止与最佳轮次。非适用字段可空|
|history.csv|方法目录为逐轮训练记录和 taps。summary 与 review 精简为逐轮损失、步长、梯度范数和身份。固定算法无需迭代|
|taps.csv / isi.csv|w 的因果抽头与无噪 NRZ 单符号响应的 UI 间隔游标。main_tap 为 c0，peak_sample 为主峰相对发送边沿的位置|
|eh1…3 / ew1…3 / *_min|从下至上的三眼有符号眼高、连续宽度和最小值。raw_ 表示原幅度，norm_ 表示按主抽头归一化。单位为归一化幅度和 UI|
|eyes.csv|每行一个 2 UI 波形，依次为输入、均衡输出、冻结校准和主抽头归一化，每组 2×SPS+1 列，无表头。输入居中在发送 UI 中点，输出居中在冻结判决相位|
|wave.csv|UI、发送波形、无噪低通输出、噪声注入后、原始输出、以冻结时刻对齐并校准的输出|
|noise_in / noise_out|低通后、均衡后校准前的噪声功率。enhancement_db 是后者除以前者，normalized_noise_db 再折算主抽头|
|inj_snr_db / output_snr_db / sinr_db|注入点实际 SNR、输出含 ISI 信号功率与噪声功率之比、主抽头信号相对残余 ISI 与噪声功率和的比值|
|Channel / Analog / Equalizer / Overall|各自单份 CSV 为 100 kHz 至 100 GHz、每十倍频 200 格共 1201 行。复数为线性比值，幅度为 dB，相位为主值角，保留因果延迟。仅表示数学模型直接计算，低激励处无辨识保证|
|responses.csv|首个预设种子的主工况全套复响应和其他工况的学习 FIR 复响应。Channel 和 Analog 是公共量，挂在 bypass 的身份行下。每个种子的完整频响在原始方法目录|
|pooled.csv / groups.csv|逐工况码型汇总与外部条件分组汇总。BER 用总误码除以总位数。其他量为种子算术平均，本轮同组等长。seed_ber 与 seeds 一一对应|
|outliers.csv|最大单样本、最大 SSE 块、贡献率、IQR、MAD、稳健 z、去除后 MSE、留一种子 BER 及两段波形。flag=small_n 表示块数不足，severe 仅供调查，不删行|
|checks.csv / awgn.csv / sps.csv|检查结果与证据、理想 AWGN 模拟、共同时间网格及分段级联收敛。threshold 为绝对容差，训练目标下界另按配置限制|
|review/.../manifest.json / FILES.csv|前者记录便携身份与原运行清单哈希，后者覆盖除自身外的每个相对文件和字节数、SHA-256。review 是小型导出，不含权重和大波形|

## 复核

从 SUMMARY.md 的验收表进入 checks.csv，再按标识核对 metrics.csv 与 outliers.csv。以各行 bit_errors、bits 复算 pooled.csv，逐次检查响应频点、抽头和绝对相位。原始实验、复评、冻结跨条件评估单独计分。命令见 [README](../README.md)。
