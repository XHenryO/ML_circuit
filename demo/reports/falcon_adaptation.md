# FALCON 源码对照

## 实际依赖顺序

原版 README 给出的顺序是 process_netlists → generate_splits → save_mlp_data → save_gnn_data。四者是 scripts 下的独立入口。读取源码和现有 PT 的序列化头后确认，两个 save 脚本都读 data_splits.npz，彼此没有调用或文件依赖。

原版以 dataset/家族/拓扑 为目录，如 LNA/CGLNA。netlist 描述连接和属性，values.yaml 替换固定符号。process_netlists 检查 dataset.csv 和 netlist 并生成 graph.json。CircuitGraphDataset 按两级 os.listdir 扫描，缺 graph.json 或 CSV 就跳过。CSV 中列名属于 config/data_config.yaml 的 16 个 Performance 键之一才是性能，其余都是参数。每次 get 读图、展开边并用该行参数解析属性。因此原版连划分与分类也依赖图，且索引顺序依赖目录枚举。两个参数模板在 Dataset 初始化时缺失才自动创建。

本项目只保留一个电路家族，目录为 dataset/拓扑。prepare_dataset → splits 后，mlp 和 gnn 独立。只有 gnn 需要构图。源文件路径以下均相对 falcon_code，右栏路径相对 demo。

| 原始文件或函数 | demo 对应实现 | 复用程度 | 具体变化 | 原因 |
|---|---|---|---|---|
| data_modules/circuit_dataset.py 的 CSV 读取 | prepare_dataset.py、preprocess.features | 适配 | 按 design.json 的 order 选参，CSV 存摘要，NPZ 存完整响应 | 防止 OP、标签、ID 混进设计变量，避免重复存储高维列 |
| Inverse-main 根目录的 ctle_dataset_loader.py | ctle_dataset_loader.py、prepare_dataset.sources | Loader 原样复制 | 使用 discover、load_block、校验和及 UID，另行处理 4C 目录、采样组边界和审计对照 | 继承 SD checkpoint 与 OP 规则。Path 按原参数表顺序还原 |
| scripts/generate_splits.py | preprocess.generate_splits、split_rows | 逻辑适配 | 原版两次 sklearn train_test_split 按拓扑分为 70/15/15，seed 42。现为固定顺序、同种子分组抽样，80/10/10，保留 train/val/test 键 | 精确重复设计不能跨集，细分层可能只有两行 |
| scripts/save_mlp_data.py | preprocess.save_mlp_data | 格式复用 | 保存 dict，每一划分为 list，元素为 (float32 一维 Tensor, Python int) | 原 PT 抽查符合该格式，原分类 DataLoader 可直接处理 |
| utils/data_utils.py 的 fit_performance_scaler_ignore_zeros、PerformanceToClassWithPerMetricScaler | utils/data_utils.py 同名 Dataset、fit_performance_scaler、scale | 适配 | 原来按 16 列跳过零拟合并跳过零变换。现在按真实宽度逐列拟合、向量化变换，仍为 joblib 保存的 StandardScaler 列表 | 真实零值有效，训练行以外只变换 |
| scripts/process_netlists.py、data_modules/netlist2graph.py | data_modules/netlist2graph.py | 复用解析、连边代码并适配 | 增加 canonical_netlist，识别正式 RF MOS、绑定 SI 参数、核验 D/G/S/B 与指数量。固定值从运行参数读取 | 避免原表达式求值和小数位舍入导致 fF 量级丢失 |
| data_modules/graph_convertor.py 的 networkx_to_pyg | 同路径 | 原样复制 | 保留网络节点编号、边顺序与多重边键 | 与原消息传递机制一致 |
| utils/io_tools.py 的 save_graph | process_all_netlists | 格式复用 | 保留 x、edge_index、node_mapping 和字符串三元组键 edge_attr_dict，附加 instances、bindings、ports | 明确端口、器件实例、共享变量来源 |
| build_param_templates、build_str_params_templates | process_all_netlists | 适配 | 从实际图取数值和参数化属性，去掉 type，保留 source_type、region、fundname 词表 | 无旧电路类型，统一槽位，拒绝未解析参数 |
| resolve_edge_features、resolve_edge_features_with_grad、regenerate_edge_features | data_modules/circuit_dataset.py | 适配 | 固定数值与可微张量索引合并解析，缺失则报错，测试集保留 flat_edge_attrs | 同一变量多次引用且梯度可累积，不引入任意表达式执行 |
| scripts/save_gnn_data.py、CircuitGraphDataset、CircuitGraphWithNormalizedY | preprocess.save_gnn_data、data_modules/circuit_dataset.py、utils/data_utils.py | 接口复用 | train/val 和 test 分文件。每个子集只序列化该划分的行、参数和目标，共享图模板，按需生成 PyG Data | 原 PT 含 WindowsPath 和原始 CSV 行，迁移后会依赖旧路径 |
| scripts/train_mlp.py、train/train_eval_mlp.py | models/mlp_classifier.py、tests/validate.py | 模型原样复制 | 输入读取 mlp_config.dimension，输出 4，隐藏宽度 256，五层 Linear 和 Dropout 保持不变 | 后续可沿用交叉熵和 PyG DataLoader |
| scripts/train_gnn.py、train/train_eval_gnn.py | models/circuit_gnn.py、utils/encoders.py、utils/data_utils.masked_mse_loss | GNN 主体原样复制 | out_dim 取 gnn_config.dimension，扩展 nmos 的 l、nf 缩放，损失只看有效 mask | 原 train/loss.py 对 target != 0 再过滤，会丢掉真实目标 |
| utils/model_utils.py、evaluation/gnn_backward_eval.py、utils/backward_utils.py | preprocess.load_bundle、utils.data_utils.scale、regenerate_edge_features、design.json | 数据依赖适配 | 使用匹配的列 Scaler 和模板，保留设计名、范围和测试图属性。没有移植优化循环 | 原 load_model 默认 perf_dim=16，原反变换过滤零，器件约束、面积与损失需按 CTLE 定义 |

## 图和批处理约定

- 节点是电气网络。x 为 [N,1] float32 网络编号，edge_index 为 [2,E] int64。NetworkX MultiGraph 按原版每条边导出一次，保留并联支路与原来的遍历方向，未额外添加反向边。端口就是已有网络。
- MOS 按 DG、DS、GS 三条边表示，体端与源端相连且已核对，体端仍记入 instances。器件属性来自 wr→w（单指宽）、lr→l、nr→nf、multi→m。模板中的 sca/scb/scc 等 PDK 几何表达式保留在实例片段中，没有作为独立变量或网络特征。
- edge_features 为长度 E 的字典列表，每项有 type、source_type、params。nmos 顺序 [l,m,nf,w]，vsource 为 [dc,mag,phase]，R/C/L/I 分别为 [r]/[c]/[l]/[dc]。源类型 dc 和非源 none 由 source_type 编码。x_params 保持 SI，EdgeEncoder 用 1 nm、1 µm、1 kΩ、1 pF、1 nH、1 mA 等物理单位缩放，指数量和倍数无量纲。该固定换算不拟合样本。
- 每图 param_names 与一维 x_params 一一对应。y_performance、y_normalized、performance_mask 均为 [1,D] float32，分别为物理量、标准化值和全 1。OP 状态独立。还包括 circuit_type、circuit_type_code、sample_id（UID）、global_row。混合四图后 x_params 沿长度拼接为 [32]，param_names 保留四组，edge_features 是嵌套列表，由原模型展平。做逆向重建请先取单个测试样本。
- 原版 generate_splits 并未剔除 RVCO。只有 save_gnn_data 将 RVCO 从三个划分移至 heldout。原 train_gnn 不读 heldout，utils.model_utils.load_data 默认会读，逆向入口传 heldout=False。本项目无留出拓扑，load_bundle 不读取 gnn_heldout_data.pt。
- 训练脚本使用的输出维度原本来自 Performance 配置，16 维默认值还出现在预处理、评估和模型加载函数。后续应始终用对应配置的 dimension 与 order，并用新的权重。当前不含已训练 checkpoint。
