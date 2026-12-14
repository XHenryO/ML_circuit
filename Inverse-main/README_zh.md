# CTLE Stage 4A+B：Step 2 本地联合分析

## 放置
将 `stage4ab_joint_analysis.py` 和 `test_stage4ab_core.py` 复制到 `D:\git_ML_circuit\Inverse-main`，和 GitHub 已存在的 `stage4a_joint_analysis.py` 同级。不要覆盖旧脚本；不需要改任何仿真数据。

## Windows Terminal / PowerShell

```powershell
cd D:\git_ML_circuit\Inverse-main
python -m pip install numpy pandas scipy matplotlib scikit-learn threadpoolctl
python test_stage4ab_core.py
python stage4ab_joint_analysis.py --module audit
```

等待 Step 1 完成并确认 AC/端口定义、频响可比性、实际参数对齐、OP 判定口径不存在阻塞问题后，再运行。以下命令假设 Step 1 同时确认所有历史数据可比较：

```powershell
python stage4ab_joint_analysis.py --module all --audit-approved --history-approved --n-jobs 8 --chunk-size 64 --repeats 20 --phase-shape
```

如果历史数据不兼容或尚未验收，先去掉 `--history-approved`，只研究正式 20,000 组。历史数据不得仅凭频率网格相同自动纳入。若部分历史数据兼容、部分不兼容，本版本需要先根据 Step 1 确认的来源清单修改 `sources()`，不要启用全量历史开关。正式数据不因历史问题而被删除。

可分模块执行，保持选项一致。例如：

```powershell
$common = @('--audit-approved','--history-approved','--n-jobs','8','--chunk-size','64','--repeats','20','--phase-shape')
python stage4ab_joint_analysis.py --module traditional_metrics @common
python stage4ab_joint_analysis.py --module novelty @common
python stage4ab_joint_analysis.py --module cross_topology @common
python stage4ab_joint_analysis.py --module phase_ablation @common
python stage4ab_joint_analysis.py --module parameter_coverage @common
python stage4ab_joint_analysis.py --module convergence @common
python stage4ab_joint_analysis.py --module visualization @common
python stage4ab_joint_analysis.py --module inverse_ambiguity @common
python stage4ab_joint_analysis.py --module sampling_decision @common
```

`--n-jobs` 控制数值库线程数，不保证所有 Python 循环并行。`--chunk-size` 控制查询分块。全量原始频响最近邻和相位搜索计算量大；程序按查询任务保存最近邻摘要（不是完整两两矩阵）到 `_cache`，中断后同一选项重新运行可跳过已完成模块、复用已缓存查询。`--force` 重跑指定模块，但会复用同一签名的近邻缓存。更改代码、数据、分析选项会导致缓存签名更新。不要把不同签名输出混在一起使用；建议改变分析口径时指定新的 `--output`。

## 计算定义
- 全部定量频响比较保留原始 1,201 点，float64，块内穷举；GEMM 欧氏距离对可能严重相消的近距离用直接残差复核。
- 圆周相位距离按 [-180°,180°) 计算；弦距离为严格数学下界，配合直接计算得到精确最近邻；采用数值容差。联合匹配针对每一个幅频阈值找同一候选中的最小圆周相位误差；不会分别匹配两个电路。统计 1dB/10° 联合候选数量；其余阈值可从完整矩阵表读取。
- 归一化幅频减去 100kHz 增益；相位偏移消融减去每条响应 100kHz 相位；此外计算展开相位形状距离、低频相位与群时延诊断。不对真实端口极性进行修改。100kHz 锚点消融不是任意常数偏移最优拟合或群时延消除。
- Complex RMSE 使用实际 H_real/H_imag；归一化复响应使用每条响应的能量归一化。阈值仅作敏感性分析。
- 参数空间从各拓扑实际 `sampling_plan.json` 读取全局范围与各组范围。SD/IND/Path 的尺度来自配置，RC 的计划 JSON 未显式给出尺度，暂以几何线性、R/C/偏置对数作为分析假设，输出 scale_source；待实际采样代码进一步核实。超出全局范围的合法专项样本不裁剪。
- OP 子集只用正式数据的已记录 Numeric OP Pass，历史 OP 不直接并入正式 OP 口径。
- 固定开发参考集按相同参数键分组隔离；随机/分层/单组覆盖 20 次。由于固定参考保留，训练池最大规模小于完整 5,000；完整 5,000 采用实际顺序及边际新颖性描述，不自匹配伪造 100%。本开发参考不应再作为独立模型测试集。
- t-SNE 四张主要图采用全部正式样本及统一预处理的共享 PCA 表征（最多 50 维），属于辅助可视化；不同拟合之间的坐标不能定量对比。PCA 默认最多计算 256 维，若未达到解释率阈值则明确报告 >256，可通过 --pca-max 提高。
- 参数近重复按 .15g SI 参数键作为本阶段比较约定；几何网格、历史兼容性以及更细致的容差去重仍以 Step 1 为准。

## 输出目录
`dataset/analysis/stage4ab/joint_analysis/`

优先上传：`analysis_config.json`、`module_status.json`、`joint_analysis_summary.json`、`input_counts.csv`、`formal_config_comparison.csv`、`stage4b_sampling_bounds.csv`、`parameter_duplicates_summary.csv`、`traditional_metrics_summary.csv`、`target_coverage_summary.csv`、`traditional_group_counts.csv`、`sampling_group_evaluation.csv`、`within_topology_novelty.csv`、`sampling_group_novelty.csv`、`reference_size_sensitivity.csv`、`cross_topology_matching.csv`、`cross_topology_uniqueness.csv`、`phase_ablation_summary.csv`、`phase_physical_diagnostics.csv`、`parameter_coverage_summary.csv`、`parameter_coverage_by_group.csv`、`parameter_response_associations.csv`、`coverage_convergence_summary.csv`、`coverage_convergence_by_group.csv`、`coverage_actual_sequence.csv`、`representative_matching_cases.csv`、`inverse_ambiguity_summary.csv`、`downsampling_summary.csv`、`pca_summary.csv`、`stage4c_decision_status.json` 以及 figures 下主要矩阵、覆盖和 t-SNE 图。其余小型统计文件也可压缩上传。

不上传 `_cache`、原始 NPZ 或频响全量数据。若报错，上传完整终端 traceback、`input_audit.csv`（若已生成）、`module_status.json`（若已生成）。

## 当前边界
本版本读取已核实的旧联合分析脚本及数据结构，但尚不能直接调用正在独立聊天制作的 Step 1 Loader（仓库未找到其 API）。`--audit-approved` 是人工验收门槛，不等于执行了 Step 1。脚本已做语法检查和合成数组上的精确距离、圆周相位、联合匹配、相位消融及固定参考距离测试；尚未在你的完整项目和真实 NPZ 上运行，因此不是端到端验证通过的保证。配置读取和完整模块运行仍需实际本地验证。未自动生成任意 Stage 4C 配额；完成计算后基于实际结果形成研究报告与暂定方案，四拓扑每个配额固定 5,000。暂未实现独立的 ML 训练、任意常数最优拟合、群时延校正匹配、所有候选的多目标 Pareto 工程替代率及每个频段/采样组的完整权重扫描；工程可替代性先用 Numeric OP 子集、匹配候选及增益/功耗差异来评价。Wilson 区间仅为描述性二项区间，定向样本非独立同分布，不能当作物理总体置信区间。
