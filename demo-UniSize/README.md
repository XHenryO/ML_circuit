# Model B · CTLE 多拓扑直接逆向参数预测

**工程验收 PASS。** 已完成真实数据小批量验收。[实现与验收报告](reports/implementation/report.md)记录了可复核的实验路径。项目尚无正式回归权重。

Model A 在 MLP 拓扑分类后使用 Forward GNN 代理做参数优化。Model B 沿用相同的 200 点幅度、冻结划分、输入 Scaler 和正式 MLP，在候选拓扑上各调用一次独立的 UniSize-Net。已知拓扑可跳过分类器。训练使用真实拓扑分组，只有频响进入网络。最终设计质量要通过网表回填和 Spectre 实测频响评价。

## 快速开始

在仓库根目录用 PowerShell 进入子项目。可直接复用现有环境，不需要重新安装依赖。后文命令均在 `demo-UniSize` 执行。

```powershell
Set-Location demo-UniSize
$py = '..\demo\.venv\Scripts\python.exe'
& $py preprocess.py
& $py validate_unisize.py --config configs/unisize_abc_01.yaml --device cuda
```

- `preprocess.py` 只读校验输入和 MLP，并在内存中核对输出标准化。历史版追加 `--config configs/unisize_01.yaml`。
- `validate_unisize.py` 同时核对两套发布包，跑 CPU 和选定设备模型检查、四拓扑小训练、断点、评价、路由和负例。结果在 `results/smoke_tests/acceptance/run_*/`，每次另开目录。两个数据集及两套正式 MLP 都需要可访问。`& $py -m unittest tests.test_metrics` 只跑指标边界测试。
- 本机实际为 Python 3.13.13、PyTorch 2.11.0+cu128、CUDA 12.8。`requirements.txt` 对应实测主要依赖，另建环境时选用匹配硬件的 Torch 构建。无需 PyG、GNN、Spectre 或网络服务。设备可用 `auto`、`cpu`、`cuda`。显式 CUDA 不可用时会报错。
- 配置、注册表、输入、检查点中传入的相对路径均以 `demo-UniSize` 为基准，也可传绝对路径。所有输出固定在本项目 results 下。只使用可信本地存档，正式 MLP 的原存档带 Python、NumPy 随机状态，先校验文件哈希再兼容加载。

## 目录与依赖

|位置|职责|
|---|---|
|configs/|ABC 和历史 YAML、原 ABC 锁、两版正式 MLP 与输入包及器件绑定哈希|
|preprocess.py、train/inputs.py、data_modules/unisize_dataset.py|UID 和频率核验、逐拓扑数据、SI 参数标准化和范围处理|
|models/|原 MLP、Gaussian FastKAN、残差块、独立 UniSizeNet|
|train/|分类器核验、训练、选模、保存和恢复|
|evaluation/|标准化与物理指标、分组、逐样本 CSV、曲线和图表|
|utils/|逐列输入变换、身份签名、路径、设备与运行记录|
|train_unisize.py、evaluate_unisize.py、predict_unisize.py|训练、单独评价、推理与仿真参数导出|
|tests/、validate_unisize.py|自动化验收和负例|
|results/unisize/、results/smoke_tests/|正式和临时运行隔离，目录不纳入 Git|
|reports/implementation/|本次报告、三份 JSON 摘要、示例输入与验收注册表、跨拓扑比较|

只读依赖同级 `../demo` 的两个数据目录、`configs/mlp_01.yaml`、`configs/mlp_abc_01.yaml`、`models/mlp_classifier.py` 和 `configs/releases.json` 指明的两个正式 MLP 运行目录。每次进程启动会读取并校验所选开发包，包含推理时对训练统计的复核。保留原样的文件内容及换行。无需重新生成数据、复制原包或加载 Inverse-main 源数据。

|实验|目录与版本|每拓扑 Train / Val / Dev Test|总数|MLP|
|---|---|---:|---:|---|
|UNISIZE-ABC-01 默认|dataset_4abc · ctle-4abc-development-1|7600 / 950 / 950|38000|MLP-ABC-01|
|UNISIZE-01|dataset · ctle-2.5.1|4000 / 500 / 500|20000|MLP-01|

ABC 在 4A+B 基础上增加每拓扑 4500 条 4C Development，继承历史 UID 的划分归属。test 始终指开发测试。保留所有 AC 有效样本及 Numeric OP 标志。先核对 manifest、正式 split、sample_index、duplicate_group、position，再用 merged_row 和 UID 对齐拓扑 CSV 与 NPZ。npz_row 保留为源行索引。输入按 mlp_config.json 的 200 个冻结索引从 100 kHz 至 100 GHz 共 1201 点中提取，使用原逐列 StandardScaler，全部与 performance_class_data.pt 比对。不插值，不使用相位、OP、标签或参数作为特征。

### 输出参数和单位

输出顺序以各自 design.json 的 order 为准，并同 CSV 和预期模式校验。

|标签|拓扑|维度|按序输出|
|---:|---|---:|---|
|0|SD-CTLE|6|w_finger_m, l_m, rl_ohm, rs_ohm, cs_f, ibias_a|
|1|CTLE-IND|7|w_finger_m, l_m, rl_ohm, rs_ohm, cs_f, ibias_a, ind_h|
|2|CTLE-RC|8|w_finger_m, l_m, rl_ohm, rs_ohm, cs_f, ibias_a, rlf_ohm, clf_f|
|3|CTLE-Path|11|w_finger_m, l_m, ws_finger_m, ls_m, rl_ohm, rs_ohm, cs_f, ibias_a, rmul_ohm, cmul_f, ibiass_a|

后缀 m、ohm、f、a、h 分别代表 m、Ω、F、A、H。宽度按单指输出。每个独立变量只预测一次，graph.json 的 bindings 保留共享关系。每拓扑用本次训练 UID 单独拟合 float64 StandardScaler，以 `z = (y − μ) / σ` 训练，推理用已保存且复核的统计恢复 `y = zσ + μ`。无对数变换。临时运行只用 128 条训练记录拟合输出变换，不能载入正式模式。

## 网络与训练

参考 [UniSize-Net 论文](https://doi.org/10.1016/j.mejo.2026.107129) Figure 2 和 Table 2 的 CTLE 适配实现。MLP 源码原样复制，200 → 四层 256（每层 ReLU、Dropout 0.2）→ 4 logits。严格加载对应正式 best.pt，冻结并 eval。没有重训分类器的入口。

1. Linear(200,256) → ReLU。首块支路为 FastKAN → ReLU → FastKAN → GroupNorm(16,256) → Dropout(0.003) → 四头自注意力。与原输入相加后 ReLU。
2. 四个独立普通块依次使用 Linear → ReLU → Linear → GroupNorm → Dropout，加上原输入后 ReLU。所有块保持 [B,256]。输出 Linear(256,N) 无限幅。
3. FastKAN 的 RBF 分支先 LayerNorm，8 个等距中心覆盖 [−2,2]，默认 h 为 4/7。将高斯展开的 2048 维输入作线性组合，再加 Linear(SiLU(x))。中心与带宽是固定 buffer。网格和基础分支可在 YAML 设置。
4. `model.attention_mode: grouped` 将 [B,256] 变为 [B,16,16]，每头宽 4，按样本进行自注意力再展平。Token 是经过全局混合的隐藏特征组。改为 `single` 时用 [B,1,256]，权重恒为 1，供将来对照。修改模型后请保留对应 YAML，按新运行保存。
5. 标准化参数等权 MSE，Adam，初始 1e-4，weight decay 为 0，CosineAnnealingLR 每轮更新至下限 1e-6。正式训练 300 轮，batch 32，无早停。每个拓扑由基础种子 42 加标签独立重置随机状态。只按验证 MSE 最小值选模，平局保留先到的轮次。

```powershell
# 仅跑四拓扑 Smoke，4 轮，取冻结顺序每拓扑前 128 条训练和 64 条验证
& $py train_unisize.py --config configs/unisize_abc_01.yaml --topology all --smoke-test --device cuda

# 正式单拓扑，可替换为表中任一拓扑名
& $py train_unisize.py --config configs/unisize_abc_01.yaml --topology CTLE-IND --device cuda

# 正式四拓扑顺序训练
& $py train_unisize.py --config configs/unisize_abc_01.yaml --topology all --device cuda

# 历史规模独立对照
& $py train_unisize.py --config configs/unisize_01.yaml --topology all --device cuda
```

### 检查点与单独评价

运行目录为 `results/unisize/<实验>/<拓扑>/run_<UTC>_<随机后缀>/`。包含 config.yaml、runtime.json、identity.json、samples.csv、parameter_scaler.json、parameter_schema.json、history.csv、summary.json、best.pt、last.pt、figures/。输入 Scaler 在 identity 中保存路径与哈希。保留完整目录。检查点含模型、优化器、余弦进度、历史、最佳轮次、配置、源文件哈希及 RNG。模型源文件、配置或配套数据不一致时拒绝加载。

`--stop-after 100` 可在第 100 轮后暂停且保持 300 轮余弦周期。续训从尚未结束的 last.pt 恢复单个拓扑，继承旧 best，另开运行。已完成的 300 轮不支持直接追加周期。以下将 RUN 换成目标目录名。

```powershell
$run = 'results/unisize/UNISIZE-ABC-01/SD-CTLE/RUN'
& $py train_unisize.py --resume "$run/last.pt" --device cuda
& $py evaluate_unisize.py --checkpoint "$run/best.pt" --split val --device cuda
& $py evaluate_unisize.py --checkpoint "$run/best.pt" --split test --device cuda --postprocess
```

正式训练结束自动加载验证最优模型，分别生成 validation/ 和 development_test/。小训练只自动评估验证子集。单独评价另开 evaluation 目录，对临时模型须显式加 `--smoke-test`。选择 test 时评估该拓扑完整开发测试集。

- metrics.json 按元素计算标准化 MSE、MAE，RMSE 为总体 MSE 的平方根，R² 对有定义的输出等权平均。SI 空间逐参数计算。RE 为绝对误差除以真值绝对值，记录分位数和阈值比例，均用小数。真值绝对值不超过 `64 × eps64 × max(|μ|, σ)` 时记为未定义并单独计数。
- groups.csv 按拓扑、阶段、采样组、Numeric OP、两个目标窗分组，n < 30 仅作描述。完整响应内峰值的核心窗为 [10,40) GHz、峰化 [3,10) dB，扩展窗为 [40,60) GHz、峰化 ≥3 dB。
- predictions.csv 每行一个 UID 的一个参数，含真值、原始及处理后预测、误差、范围与量化标志。high_error.csv 保存最高的 25 个参数相对误差。recovery.png 含 SI 散点、RE 分布、CDF，r2.png 按参数比较。
- 训练 `all` 全部结束后会在同一实验的 summary/run_*/ 下保存 comparison.csv、comparison.png 和 registry.json。临时结果与正式结果分开。

## 目标频响、推理与 Spectre 回填

[示例 JSON](reports/implementation/response.json) 是一条 ABC 验证样本。输入必须声明 `quantity="magnitude_db"`、`frequency_unit="Hz"`、`normalized=false`，`frequency_hz` 与 `magnitude_db` 分别为 200 个有限数字。频率须逐点一致（相对容差 1e-10）。请确认数据物理单位，程序不能识别被错误标成 dB 的线性数值。仅接收 200 点格式。

本机可直接复核临时模型。注册表键为拓扑全名，值为该拓扑的 best.pt 路径。迁移项目未携带 results 时，先运行统一验收，改用新验收目录内的 registry.json 和 response.json。

```powershell
& $py predict_unisize.py --input reports/implementation/response.json --registry reports/implementation/registry.json --top-k 4 --smoke-test --device cuda
```

正式训练完成后显式选取汇总目录，也可按[验收注册表示例](reports/implementation/registry.json)手工登记已确认的正式 best.pt。多拓扑恢复后可分别更新相应路径。未登记候选会报错，不会自动查找最新权重。

```powershell
$reg = 'results/unisize/UNISIZE-ABC-01/summary/RUN/registry.json'
& $py predict_unisize.py --registry $reg --input reports/implementation/response.json --top-k 2 --device cuda
& $py predict_unisize.py --registry $reg --input reports/implementation/response.json --topology CTLE-IND --device cuda --postprocess
```

默认 Top-1，可选 1 至 4。指定拓扑时分类结果及置信度为空。predictions/run_*/prediction.json 保留目标、MLP logits、概率、排名、原始及处理后 SI 参数、检查结果、网表变量字典 spectre_parameters_si、绑定、固定值、模板及来源哈希。parameters.csv 适合逐变量回填。各候选单独处理。

默认保留原始预测。`--postprocess` 选择按 design.json 的默认区间裁剪并将明确的 step 就近量化，同时保留处理前结果。out_of_range 指超出默认采样区间，outside_sampling 指连单参数的扩展采样区间也未覆盖。另有联合采样框及步长通过率。CTLE-RC 的 low_rlf 和 high_clf 包含默认范围外的有效样本。训练观测、默认范围和各组采样范围都不等于 PDK 规则。

后续应先复核设计及工艺约束，再把每个候选的 SI 字典填入对应完整 Spectre 网表副本，保持 W/Ws 单指宽度、共享实例、固定条件和端口极性。template.scs 仅是实例片段。须检查 OP 与可靠性，并在相同频率轴比较目标与实际差分频响。逆映射可能一对多，参数恢复分数不能直接给出电路成功率。
