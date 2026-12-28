# ABC 数据审计 · 通过

正式 ctle-4abc-development-1 逐拓扑核查 4A 1000、4B 4000、4C 4500 条。只取正式开发发布，盲测每拓扑计划 500，来源验收标为 NOT_RUN，未接触盲测样本。无缺少的开发标签。

依据 demo/dataset_4abc/manifest.json 核查全部文件哈希、二进制解压及 1201 点实虚部、幅度和相位。完整 UID 关联 splits、sample_index、data_splits、参数表、OP、MOS、AC 和历史评价，逐组核查 SI 边界与网格。模板、网表、偏置、负载和差分端口与历史相同。共 38000 个独立 UID，无重复设计或跨集重复组。原 AB 参数、H_real、H_imag、magnitude_db、phase_deg 在 UID 对齐后逐值相同，划分未变。保留峰顶并列复核标记和所有 OP Fail。无效截止频率只按该字段缺测。

参数极值和分位数见 [分布表](dataset_distribution.csv)，样本和 OP 统计见 [阶段表](dataset_summary.csv)，各组配额见 [采样组](sampling_groups.csv)。4C 包含定向采样，不能假设与 AB 同分布。边界定义为任一参数距组边界小于区间的 1%。困难分类保留历史 AB 标签，C 由原 C0 与原折外 P90 分类。Path 抵消比由 V1 主路 gm·U/(U+gm+gds) 与辅助 gm 的绝对差除以和，U=2/Rs。已复核原 5000 个标签。
