# 资料与验证边界

四种拓扑的当前分类和前向建模均无需补件。每个固定连线拓扑一套参数化 baseline 足够，四种共四套。每个拓扑两阶段的源模板均已按 SHA-256 交叉核对。无需 20,000 份独立网表。

| 拓扑 | 已找到的特有映射 | 训练缺件数 | 仍需外部确认的场景 |
|---|---|---:|---|
| SD-CTLE | M2/M3、RL1/2、RS、CS、I8/9 | 0 | 若要求电压级追溯，还缺 4A 前 500 行和 4B 全部端口波形 |
| CTLE-IND | 以上主对与共享 IND→L0/L1 | 0 | 电压级追溯缺 5,000 行 |
| CTLE-RC | 主对及 RLF、CLF 经 net5 连接 | 0 | 电压级追溯缺 5,000 行 |
| CTLE-Path | M6/M7、Rmul1/2、Cmul、I14 与独立主对 | 0 | 电压级追溯缺 5,000 行。系统若要求统一相位约定，可提供一份原理图或端口说明 |

源位于 Inverse-main/dataset/setup/stage4/<拓扑>/stage4{a,b}/，每阶段 template.scs、topology.json、config.json、sampling_plan.json 与正式参数及 AC/OP 表配套。现有 demo/dataset/<拓扑>/template.scs 是实例片段，不能单独仿真。prepare_dataset.assemble 可以生成 design.json、values.yaml 和片段。preprocess.save_gnn_data → process_all_netlists 可自动产生规范 netlist、graph.json 和公共模板。真实端序及符号已对上，无需手工重绑。OCN 只能提供测量对象、端口次序等，不能独自恢复所有支路。若以后更换拓扑，保留上述扁平参数化实例和 D/G/S/B、wr/lr/nr/multi、各源和被动件符号才可重验。缺图时将阻塞 canonical_netlist 和 save_gnn_data，现有分类产物无此依赖。

仅在要求重新证明仿真端口电压到 H 时，另提供剩余 19,500 行对应的四端口复数 AC 数据即可，可按拓扑/阶段打包，例如独立资料目录 port_review/<拓扑>/<阶段>.npz，含 sample_ids、frequency 和四组复电压 Vinp、Vinn、Voutp、Voutn。现有正式源 NPZ 已存 H，可充分检验本次整合。

完整逆向设计仍需要经确认的约束版本、目标频响误差定义、可制造网格、功耗与可靠性判据、已训练的前向权重。建议后续在 demo/config/constraints.yaml 按四种拓扑分节，一份即可。采样范围只证明本次采样定义，不能替代工艺签核。当前不是补交网表的问题。
