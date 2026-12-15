# 资料清单与来源

**当前四拓扑的 MLP 和前向 GNN 数据没有缺件，无需补交网表。** 以下 T 表示 SD-CTLE、CTLE-IND、CTLE-RC 或 CTLE-Path。源路径相对 Inverse-main，生成路径相对 demo。

| 资料与状态 | 拓扑 | 位置 | 用途 | 阻塞 MLP | 阻塞 GNN |
|---|---|---|---|---|---|
| Spectre 模板已找到，4A 与 4B 每拓扑一致 | 全部 | dataset/setup/stage4/T/stage4a、stage4b 内的 template.scs | 真实实例、并联支路、MOS 端口、主辅路径 | 否 | 否 |
| 运行参数、端口、器件与采样计划已找到 | 全部 | 上述目录的 config.json、topology.json、sampling_plan.json | 固定偏置、输入输出、设计符号、范围、数量和步长 | 否 | 否 |
| 实例片段和 FALCON 格式已生成 | 全部 | dataset/T/template.scs、netlist、values.yaml、design.json | 提取实际连接和属性，解开共享与固定参数 | 否 | 否 |
| 图与公共模板已生成 | 全部 | dataset/T/graph.json、dataset/param_templates.yaml、dataset/str_params_templates.yaml | 参数槽位、词表和 PyG 批处理 | 否 | 否 |
| 设计意图和相位参考，若要统一外部极性可补充 | CTLE-Path | 可另放 reports/port_review.md | 核对原理图端口命名及系统级正负输出约定 | 否 | 否 |
| 正式逆向约束、PDK 可靠性和版图签核依据，暂未提供完整证据 | 全部 | 后续可放 config/constraints.yaml 和 reports/ 下 | 定义可实现边界、量化、功耗与器件限制 | 否 | 否 |

## 映射依据

在正式目录中读到的模板 SHA-256 分别与 topology.json 一致。脚本侧可从 script/sd_ctle_five.py、ctle_ind_stage4b.py、ctle_rc_stage4b.py、ctle_multi_path_lhs.py 的源、负载和 MOS 绑定，以及各阶段执行脚本与 OCN 的提取逻辑回查。OCN 负责提取，连接证据取自实际器件语句和 topology.json 的 D/G/S/B。SD 与 Path 的模板中包含导出时的 ADE 默认值，正式运行按配置覆盖。图采用 Vdd=0.9 V、Vin=0.5 V、Vdc=0.5 V/侧、0°/180°、CL=40 fF/侧、nf=8、m=1。

- 全部拓扑的 W、L 同时控制 M2/M3，RL 控制 RL1/RL2，ibias 控制 I8/I9。Rs 和 CS 各自对应一个实际支路。
- IND 的 IND 同时控制 L0/L1。RC 的 RLF 与 CLF 经 net5 构成支路。
- Path 的 Ws、Ls 控制 M6/M7，Rmul 控制 Rmul1/Rmul2，Cmul 在 net6 和 net7 之间，ibiass 控制 I14。主对 M2 的漏接 Vout−，另三拓扑的 M2 漏接 Vout+。输出标号按原始定义保留。

## 如果以后更换电路

每个连线固定的拓扑只需一份参数化的 Spectre baseline，在新数据源的相应阶段根目录保存为 template.scs，并保留配套 config.json、topology.json、sampling_plan.json 和原始数据表。无需每个样本一份网表。提供扁平实例语句、明确的 D/G/S/B 顺序、模型名、网名、源及偏置、可追溯到参数表字段的符号。只有全数值快照时，要另给符号到各实例属性的映射，靠数值相等不能证明共享关系。

在新数据根目录执行 prepare_dataset.py 和 preprocess.py all。若原始整合时确实缺失模板且 design.json 已有完整定义，可在 dataset/T/template.scs 补回参数化实例片段后单跑 preprocess.py gnn。已校验过的模板若发生变化，应新建版本。当前解析器针对这四套扁平实例，新增器件、层次子电路或其他 PDK 必须再核对，不自动猜测端口。
