# MC-CPLX-02 文件交付与公开边界

未提交、推送或发布。所有路径相对本次实验目录。完整私下验收与 Git 上传用途不同。禁止将整包直接提交。

## A　受控科研验收

需要完整验收时，在得到数据和模型共享许可后交付 review/scale_20261228T041701_858009Z/ 整个目录，含 FILES.csv、checksums.sha256 和所有子目录，维持相对路径。明细按文件列在 [FILES](FILES.csv)，A+E 需要明确的私下共享决定。核心项为报告、数据审计、划分、选轮、冻结、历史回归、逐样本误差、训练指标、极零点、代表响应、四模型、source、recompute.py。若授权范围不含 E，只能做部分统计复核。另附 manifests/scale_20261228T041701_858009Z.verification.txt。原始全量 AC 核验须由验收方在获授权环境提供匹配的 demo/dataset_4abc/。

## B　详细分析及 Git 候选

建议包括全部分层明细 regions_*.csv、频率统计 frequency_error_statistics/、figures/、模型对照与统计表。仅在将来明确要求上传时，才按仓库 AGENTS.md 按内容筛选代码、配置、分析报告、图、汇总统计与最终预测结果。详细图和引用个体 UID 的表也需检查数据授权。不要把 FILES 标记当作 Git 白名单。

## C　本地复现

保留 run.py、configs/、src/、tests/、index/、manifests/、runs/scale_20261228T041701_858009Z/、models/V3/scale_20261228T041701_858009Z/ 和本次完整 review。保留相同仓库的 demo/dataset、demo/dataset_4abc、demo-Fitting 的 models、fitting、results/forward、E1-B-01 与 MC-CPLX-01 代码和指定冻结目录。外部依赖逐文件哈希见 experiment_manifest.json。原仓库内按 README 的步骤重新运行，新实验使用独立 ID。

## D　临时数据

Python 字节码、绘图库缓存和意外中断产生且已确认无效的 .pending 文件不属于交付内容。无需补传本地虚拟环境。正式 NPZ、训练记录和已冻结状态均应保留于本地。

## E　敏感内容

selected_models/、models/V3/、runs/ 内的全量系数、先验、逐轮状态、parameter_changes.csv、histories/、全部 .npz、逐设计数据、样本 OP 和 MOS、原始频响、含本机路径的日志及未公开参数范围需另行决定共享范围。Git 默认排除权重、逐迭代明细、大型中间数据、临时缓存和一切 NPZ。不得用压缩包规避筛选。原始 Spectre 数据不随实验复制，不要整包 ZIP。
