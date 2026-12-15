# 后续实现任务 · Step 2.5 非阻塞改进

只在用户另行授权的实现会话中处理 demo。禁止修改 falcon_code、Inverse-main、现有正式产物和本审查存档，禁止训练、仿真、重分正式划分或提交 Git。先读本目录 audit_report.md 与 issue_list.csv。未发现 P0/P1。以下改进不应延迟现有 200 点基线。

1. A01。demo/preprocess.py 的 generate_splits 和 load_bundle 目前允许独立于 splits.csv 加载。保留纯模型加载能力，增加读取审计表时的严格验证，或从 sample_index.csv 和 data_splits.npz 即时生成。用临时副本交换两条 position、篡改 uid、模拟缺表。验收要求能拒绝错误映射或重建正确映射，正式 20,000 条 UID 不变。
2. A02。build 的 signature 和 load_bundle 补充明确的处理版本、类别映射与特征定义兼容性判断。区分旧包与新包，提供显式兼容读取，拒绝未知版本或同维度不同语义。仅在新目录测试。验证错误 seed、raw/relative 对调、旧 Scaler、错误标签表都能被检测，并保证原始 bundle 可按原语义复读。
3. A03。原 CircuitGNN.forward 中 lin_msg 未使用，与参考源码一致。仅补说明和梯度回归，保持主干及 checkpoint 键不变，不擅自把 lin_msg 接入计算。测试除已知未用参数外的有效梯度，覆盖四拓扑混合批次。
4. A04。优先在消费 power 字段时使用 op_data.csv.p_vdd_w。若要改下一版整合，在 prepare_dataset.assemble 由按 ID 对齐的原字符串构造 power_w，保留 Step 1 loader 原件。仅在全新目录重建，逐行验证二者 round-trip 一致，并核查由此引起的版本哈希变化。不得用新结果覆盖当前正式包。

最后复跑 demo/audit 下的全量、模式、重建和交叉验证。针对新版写额外独立测试，保持旧版基准只读。输出改动文件、命令、退出码和精度对照。保持现有源数据、四类、划分成员、现有训练统计、真零语义、图和共用参数梯度。完整 1,201 点是另一个实验配置，另建数据根，不借改进任务更换正式模型目标。
