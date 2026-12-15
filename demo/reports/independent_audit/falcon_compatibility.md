# FALCON 与 CTLE 实现对照

左列以 falcon_code/ 为根，右列以 demo/ 为根。行号按审查开始时磁盘文件计。依据为源码、配置、样例文件、源文件 SHA-256、AST 和实际对象。原项目未执行训练入口。

## 实际调用关系

- 原版在 dataset/家族/拓扑 下组织电路。实盘有 20 套 netlist、graph.json、dataset.csv 和 17 份 values.yaml。例如 LNA/CGLNA 的 values 含 fin、pin、VDD、Iref、WN2 等工程记法。config/data_config.yaml 定义 16 项 Performance、20 个 Classes。scripts/process_netlists.py:4–10 调用 process_all_netlists 写图。scripts/generate_splits.py:15–52 先构造依赖图的 Dataset，再按类别分层。两个 save 脚本都依赖已生成的 split，各自拟合训练 Scaler，彼此独立。MLP 先把三组样本展开保存。GNN 训练和验证保存包装 Dataset，测试单放，RVCO 另拆。训练脚本读取各自 PT。Scaler 另存 joblib，GNN 包装对象还持有 Scaler。
- demo 通过 prepare_dataset.assemble 读取 Inverse-main 原始表、Step 1 dataset_index 和 Step 2 input_audit，按拓扑固定顺序输出 dataset/拓扑、manifest 和 sample_index。preprocess.py:291–304 的 all 顺序是 generate_splits、build(mlp)、build(gnn)。单独执行任一 build 都先校验版本与划分，重建特征，训练行拟合，全部行变换，再写对应模型文件。仅 GNN 在 save_gnn_data 内调用制图。MLP 与 GNN 可分别生成。读取应使用 load_bundle，随后 PyG DataLoader 和模型。demo 没有正式训练脚本，训练接口由独立审查脚本实测。
- 结论为模型与图编码直接继承，流水线部分重构。绝非只沿用文件名。目录、保存类及初始化接口有变化，不能把原训练或评估脚本直接指向 demo。改动集中在数据适配，有明确理由，未见需要回退的架构重写。

## 函数与接口

| 原文件及入口 | 对应文件及入口 | 继承程度 | 主要变化 | 原因 | 评价 |
|---|---|---|---|---|---|
| data_modules/circuit_dataset.py:365–430 CircuitGraphDataset.__init__/get | prepare_dataset.py:120–320 assemble，preprocess.py:141–153 features | 完全重新设计 | 两级 os.listdir 和 CSV 性能列改为单层拓扑、显式顺序、复数 NPZ 和索引 | 避免把诊断和 ID 当成参数，解耦分类与图 | 必要，原 reader 会跳过当前单层目录 |
| scripts/generate_splits.py:11–52 主程序 | preprocess.py:48–109 split_rows/generate_splits | 完全重新设计 | 两次 stratify 的 70/15/15 改为重复组归并、拓扑和阶段内按组与 OP 累计分配 80/10/10，再打乱 | 新比例、可追溯、同设计不跨集 | 结果通过，有跨阶段重复时按首行归层，比例需复查 |
| utils/data_utils.py:22–43 fit_performance_scaler_ignore_zeros | utils/data_utils.py:9–20 fit_performance_scaler/scale，preprocess.py:233–236 | 基本继承，仅必要适配 | 逐列 StandardScaler，取消忽略 0 和 16 维常量，拟合提至 build | 真零有效、统一两条处理链 | 必要 |
| scripts/save_mlp_data.py:23–57，utils/data_utils.py:46–74 PerformanceToClassWithPerMetricScaler | preprocess.py:156–163 save_mlp_data，utils/data_utils.py:23–31 同名类 | 保留接口但重新实现 | 改为从标准化矩阵按全局索引取特征，包装类不再自己拟合 | 无须逐行读图 | PT 仍为 split → list[(Tensor,int)]，类名含 Scaler 容易误解 |
| data_modules/netlist2graph.py:13–106 preprocess_netlist/parse_netlist_line/extract_attributes | 同路径:14–109 | 直接复用 | 三个函数 AST 一致 | 沿用扁平实例语法 | 可用 |
| data_modules/netlist2graph.py:109–266 categorize_attributes/replace_values_and_evaluate，utils/io_tools.py:22–28 load_values | data_modules/netlist2graph.py:215–298 canonical_netlist/process_all_netlists | 完全重新设计 | PDK 器件改标准类型，按设计字段映射，固定量直接取 SI 值，校验端序 | 保留 fF、nm 等小量，避免原版 221 行小数舍入及任意表达式求值 | 必要，只适用现有网表方言 |
| data_modules/netlist2graph.py:269–372 netlist_to_graph | 同路径:112–209 | 基本继承，仅必要适配 | 改属性解析，保留 MultiGraph、接地归一、MOS DG/DS/GS 规则、并联边 | 端口和属性需要显式核对 | 拓扑通过，非通用 Spectre 解析器 |
| data_modules/graph_convertor.py:6–74 networkx_to_pyg | 同路径同函数 | 直接复用 | 整文件逐字节相同 | 继续编号网络节点并保存多重边键 | 原版每条无向边只输出一个方向，未双向化 |
| data_modules/circuit_dataset.py:44–77、302–348 build_param_templates/build_str_params_templates | data_modules/netlist2graph.py:289–324 process_all_netlists | 保留接口但重新实现 | 写图时汇总并强制各类型槽位一致，保留 source_type | 无需再次扫描两级目录 | 文件布局兼容，必须使用 CTLE 词表和槽位 |
| data_modules/circuit_dataset.py:124–198、208–264、351–362 resolve_edge_features_with_grad/resolve_edge_features/regenerate_edge_features | 同路径:7–32 resolve_edge_features/regenerate_edge_features | 保留接口但重新实现 | 符号引用同一 x_params 分量，不走 .item 或求值失败填零 | 支持共享变量可微注入 | 梯度已测，未移植通用 computing_attrs |
| data_modules/circuit_dataset.py:409–470 get | 同路径:35–98 CircuitGraphDataset | 保留接口但重新实现 | 每个 split 按拓扑压紧参数，图常驻内存，保留测试 flat_edge_attrs | 适配大矩阵，避免训练集持有测试目标 | 字段兼容，初始化签名改变 |
| scripts/save_gnn_data.py:25–95，utils/data_utils.py:77–105 CircuitGraphWithNormalizedY | preprocess.py:166–190 save_gnn_data，utils/data_utils.py:34–47 同名类 | 基本继承，仅必要适配 | 原 base_idx=indices[idx] 改为本地 idx，外部 indices 保留全局行号，无 RVCO | 四类均已知 | 20,000 条映射已验，禁止二次套全局索引 |
| models/mlp_classifier.py:5–24 MLPClassifier | 同文件 | 直接复用 | SHA-256 相同，构造参数 16→200，20→4 | 维度适配 | 五层 Linear，四次 256 维 ReLU + Dropout(0.2)，输出 logits |
| utils/encoders.py:9–27、31–170 EdgeEncoder | 同路径同类 | 基本继承，仅必要适配 | 类 AST 相同，nmos 增 l/1e−9、nf/1 | 补长度与指数量纲 | 原 w/1e−6、R/1e3、C/1e−12、L电感/1e−9、I/1e−3 保留 |
| models/circuit_gnn.py:9–99 CircuitGNN | 同文件 | 直接复用 | 文件 SHA-256 相同，输出按配置设为 200 | 预测频响 | 维持 256 隐层、4 层 add 传播、均值池化和 Linear/BN/ReLU/Linear |
| train/loss.py:4–14 masked_mse_loss | utils/data_utils.py:50–53 masked_mse_loss | 基本继承，仅必要适配 | 只用显式 mask | 原版还过滤标准化零 | 必须使用 demo 版本，见 crosscheck.json |
| scripts/train_mlp.py:45–95、train/train_eval_mlp.py:16–31，scripts/train_gnn.py:38–58、train/train_eval_gnn.py:8–24 | preprocess.py:264–288 load_bundle，models/，audit/audit_step25.py:validate_models | 尚未实现 | 交付为数据及模型接口，未提供正式训练循环 | 本阶段范围 | 已测 DataLoader/Forward/Loss/backward，后续补入口 |
| utils/model_utils.py:26–68 load_model/load_data，evaluation/gnn_forward_eval.py:63–86 | preprocess.py:264–288 load_bundle | 尚未实现 | 仅加载本项目数据 | 无 unseen topology | 原评估默认请求 heldout，须去掉关联分支 |
| evaluation/gnn_backward_eval.py:19–21、36–96、108–115，utils/backward_utils.py:134–186 | data_modules/circuit_dataset.py:24–32 和 dataset/*/design.json | 尚未实现 | 仅提供设计空间和梯度接口 | 尚无训练权重和 CTLE 优化目标 | 逆向基础通过，完整闭环未验 |

## 语义与边界

原版 graph.json 的 x 为网络编号列，edge_attr_dict 用 (u,v,key) 区分并联器件。demo 保留这些字段并增加 instances、bindings、ports。网名本身没有作为端口 embedding 输入。EdgeEncoder 拼接器件类型、源类型嵌入和分器件参数 MLP。原始类型表已有本次需要的全部编码。节点 Linear(1,256)，message=x_j+edge_attr，聚合后 ReLU(lin_upd(m)+x)。lin_msg 虽声明却未调用。单向边及节点编号使模型可能依赖网表枚举顺序，适用于目前固定的四张图，不能据此推断对任意等价重编号或新拓扑的泛化。

原 Classifier 的 PyG Loader 将整数转 long，cross_entropy 无需 one-hot。原 GNN 用 y_normalized 和 performance_mask，不直接以 y_performance 为 Loss 目标。原版逆向 load_data(heldout=False) 从 test_dataset.scaler 取 Scaler，load_model 默认 16 维并读 checkpoints/best_gnn_model.pt、两份模板。还依赖 config/clamp_bounds.json、源拓扑面积限制和相对误差逻辑。新模板可供原结构的 EdgeEncoder 读取，不能直接复用旧权重、边界和对近零 dB 不稳定的相对误差。逆向阶段宜用按量纲缩放的独立变量、真实工艺约束与离散投影，保存同一迭代点的参数与预测。原逆向循环在更新后记录参数、却记录更新前的输出，移植时应同步。
