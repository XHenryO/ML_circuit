# CTLE × FALCON · Step 3A / 3B / 3C

**Step 3A/B 已有正式运行记录。Step 3C 仅完成代码与静态检查，学习曲线为 NOT_RUN。** 参阅[基线实现报告](reports/step3_implementation_report.md)、[架构与配置速查表](reports/step3_configuration.md)和[学习曲线说明](reports/learning_curve_implementation.md)。下列命令工作目录为 demo，python 指已安装 requirements.txt 的环境。已有正式包可直接使用，无需执行下方 Step 2.5 重建命令。

### 基线入口

```sh
python train_mlp.py --config configs/mlp_01.yaml
python train_gnn.py --config configs/gnn_01.yaml
```

两个入口都默认使用正式 200 点幅度包。模型在训练集更新，仅按验证损失选模。常规训练结束会加载验证最优权重，分别输出 validation 和 development_test。后者只能用于冻结方案的开发评价。学习曲线默认仅报告 validation。

- 设备可用 `--device auto`、`--device cpu` 或 `--device cuda`。默认 auto，显式 cuda 需要支持 CUDA 的 PyTorch。没有检查或测试本机 GPU。
- 调整配置的 training.batch_size、training.epochs，或传 `--batch-size 128 --epochs 200`。GNN 使用 BatchNorm，不能留下只有一图的训练批。更改基线请另记实验。
- 配置中的 dataset_root、results_root 相对 demo 解析，显式命令行文件路径相对启动目录。默认输出 results/模型名/实验编号/run_时间_随机后缀/。新训练、恢复和单独评价均另建目录。

### 单独评价和恢复

把 RUN 换成实际运行目录名。仅使用可信的本地检查点和数据包，保留完整运行目录，包括 config.yaml、samples.csv、scaler.pkl、best.pt 和 last.pt。评价与恢复默认从检查点旁读取配置，支持显式指定同一实验配置。以下示例用验证集评价 MLP，用开发测试集评价 GNN，均可通过 `--split val` 或 `--split test` 切换。

```sh
python train_mlp.py --evaluate results/mlp/MLP-01/RUN/best.pt --split val
python train_gnn.py --evaluate results/gnn/GNN-01/RUN/best.pt --split test
python train_mlp.py --resume results/mlp/MLP-01/RUN/last.pt --epochs 200
python train_gnn.py --resume results/gnn/GNN-01/RUN/last.pt --epochs 1000
```

恢复按完整 epoch 继续，epochs 指目标总轮数，须高于已保存轮数。训练超参数除设备和总轮数外须一致。恢复还会校验源码、标签、Scaler、样本、图模板和频率配置。若源码发生变化，需使用对应版本或新开实验。

### Step 3C 学习曲线

以下两条默认共训练 10 次。各追加 `--training-seeds 42 43 44` 则共训练 30 次。用 `--sizes 500 1000` 限定每拓扑规模，用 `--device cpu` 或 `--device cuda` 选择设备。

```sh
python learning_curve.py mlp --config configs/mlp_01.yaml
python learning_curve.py gnn --config configs/gnn_01.yaml
```

每拓扑依次取 500、1000、2000、3000、4000 个训练样本。可追加 `--subset-seeds 42 43 --training-seeds 42 43`，对两类种子取笛卡尔积，每个模型共 20 次训练。各规模使用独立训练子集 Scaler。固定划分的 seed 仍为 42。每个子运行的 samples.csv 中筛选 split=train 即本次训练 UID。

结果写入 `results/<模型>/<编号>/curves/run_*/`。以包含 plan.yaml 的父目录为参数，`python learning_curve.py mlp --summarize <父目录>` 仅刷新汇总表与图，`--retry-missing <父目录>` 按原计划补跑。GNN 将 mlp 换为 gnn。详见[指标、统计口径与 PowerShell 命令](reports/learning_curve_implementation.md)。

### 更换表示

configs 中 MLP-02 至 06、GNN-02 至 05 仅提供配置。每份配置可同时给 Step 2.5 preprocess.py 和对应训练入口使用。先将整个原始 dataset 复制到一个尚不存在的实验目录，再在副本中构建目标包。以 MLP-03 和 GNN-02 为例，以下命令只用于未来的其他表示实验。

```sh
python -c "import shutil; shutil.copytree('dataset','bundles/MLP-03')"
python preprocess.py mlp --config configs/mlp_03.yaml --dataset-root bundles/MLP-03 --replace
python train_mlp.py --config configs/mlp_03.yaml
python -c "import shutil; shutil.copytree('dataset','bundles/GNN-02')"
python preprocess.py gnn --config configs/gnn_02.yaml --dataset-root bundles/GNN-02 --replace
python train_gnn.py --config configs/gnn_02.yaml
```

保留已验收的 data_splits.npz 字节不变。切换时一并核对 mode、points、min_hz、max_hz、dimension 和 dataset_root。MLP-06 暂设 10–40 GHz 内 121 点幅度，可调整。GNN-03 暂用原始相位。不同表示不会自动生成，缺包或签名不一致会停止。以下为原有 Step 2.5 数据工程说明。

## CTLE × FALCON · Step 2.5

本目录已有四拓扑 Stage 4A+B 数据、两套默认模型输入、FALCON 模型和验收代码。日常加载只需本目录。默认 200 点幅度，4 类，训练 / 验证 / 开发测试为 16,000 / 2,000 / 2,000。当前 test 曾参与联合分析，只用于开发。

## 快速检查

在 demo 下执行。当前 Windows 已建 .venv，复用系统的 CPU PyTorch 和科学计算包，额外依赖装在此环境内。

```powershell
.\.venv\Scripts\python.exe tests/validate.py --models-only
```

迁移时复制 demo，排除 .venv 和缓存。请以二进制方式保留 dataset 所有文件，包括 CSV 和 YAML 的换行符。建议在目标机重建 Python 3.13 环境。以下示例的 python 均指已激活环境的解释器。

```sh
python -m venv .venv
# PowerShell 执行 .\.venv\Scripts\Activate.ps1
# Linux 执行 source .venv/bin/activate
python -m pip install -r requirements.txt
python tests/validate.py --models-only
```

## 项目与数据

| 路径 | 内容 |
|---|---|
| prepare_dataset.py、ctle_dataset_loader.py | 只读加载、核对历史审计、以 UID 合并原始表 |
| preprocess.py、config.yaml | 划分、频响选择、分列标准化、打包和校验加载 |
| data_modules/ | Spectre 实例转换、多重图、PyG Dataset、可微边参数重建 |
| models/、utils/ | FALCON 两个模型、EdgeEncoder、Scaler、Dataset 包装和掩码损失 |
| dataset/manifest.json、sample_index.csv | 原始整合报告、版本、SHA-256、全局行号与来源 |
| dataset/各拓扑/ | dataset.csv、ac_response.npz、op_data.csv、mos_op.csv、design.json、template.scs、values.yaml、netlist、graph.json |
| dataset/data_splits.npz、splits.csv | 全局索引与每一划分内的位置，均从 0 开始 |
| dataset/*_config.json | 该模型实际频率、列顺序、输出维度、配置及产物校验和 |
| tests/、reports/ | 全量回查、独立重建测试和[验收结果](reports/dataset_preparation_report.md) |

**追溯方法**　MLP 的 sets[split][i] 与 GNN 的 sets[split][i] 对应 splits.csv 中 split 相同且 position 等于 i 的行。也可取 data_splits.npz 的对应数组第 i 项作为 sample_index.csv 的 global_row。uid 是全局 ID，与 Step 1 保持一致。sample_id 是原始 ID。source 相对 Inverse-main，npz_row 为原 NPZ 行，merged_row 为该拓扑合并后 CSV 和 NPZ 行。设备 OP 用 uid 和 device_name 联查。空的 3 dB 频率要看 post_peak_3db_status。标签、OP、采样组、峰值摘要均不进入响应特征。

**原始响应**　每拓扑 NPZ 含 sample_ids（全局 UID）、frequency（Hz）、H_real、H_imag、magnitude_db 和 phase_deg。后四项为 float64 矩阵，形状 [5000,1201]。源仅存实部和虚部，幅相由 Step 1 Loader 按 20 log10(hypot) 和 atan2 导出。H = (Vout+ − Vout−)/(Vinp − Vinn)。未翻转 Path 输出或相位。

## 重建流程

```sh
python prepare_dataset.py
python preprocess.py splits
python preprocess.py mlp
python preprocess.py gnn
python tests/validate.py
python tests/rebuild.py
```

后三个预处理子命令可合为 `python preprocess.py all`。首次整合和全量验收默认使用同级 Inverse-main，包括 dataset/setup/stage4 及 dataset/analysis/stage4ab 下的 validation/dataset_index.csv 和 joint_analysis/input_audit.csv。通过 `--source-root ../Inverse-main` 切换同结构数据源。prepare_dataset.py、preprocess.py、tests/validate.py 均支持 `--dataset-root`。默认路径以脚本为基准，显式相对参数以调用目录为基准。可从仓库根执行 `python demo/preprocess.py mlp`。

整合会在目标旁临时重建并比较指纹，相同就保留原文件，输入或版本变化请用新目录。生成划分后可独立运行 mlp 或 gnn。gnn 自动从每拓扑 template.scs、design.json 和 values.yaml 重新生成 netlist、graph.json 与两份公共模板。现有四套资料齐全，补件格式见[资料清单](reports/missing_inputs.md)。禁止将图用实例片段当作可直接仿真的完整电路。

## 更换输入或目标

分别修改 config.yaml 的 mlp 或 gnn 节。points 为点数，null 表示区间内全部点。min_hz、max_hz 为包含端点的 Hz 数值。先选原始频带，再将等间距索引四舍五入到原始对数网格。无插值。同一模型的所有拓扑共享索引。

| mode | 列顺序 | N 点维度 |
|---|---|---|
| magnitude | dB | N |
| raw | dB 后接原始相位 ° | 2N |
| unwrapped | dB 后接全轴展开相位 ° | 2N |
| relative | dB 后接展开相位减本样本 100 kHz 展开相位 ° | 2N |
| complex（仅 GNN） | H_real 后接 H_imag | 2N |

相位在完整轴按 360° 周期展开后才取子集。400 点 relative 得 800 维，1201 点 raw 得 2402 维。调整后只重建对应模型。以下命令会替换上次生成且未被手改的同名模型产物。

```sh
python preprocess.py mlp --replace
python preprocess.py gnn --replace
python tests/validate.py --models-only
```

可传 `--config experiment.yaml`，并在加载时把同一份解析后的字典传给 load_bundle 的 config 参数。修改 seed 应另建数据目录。tests/rebuild.py 在 demo 临时副本上测试两种替代表示、划分重现和错配拒绝。

## 对接下一阶段

在 demo 下使用下列接口。仅加载可信本地 PT 和 joblib。GNN 的自定义类依赖本目录的模块名，请勿把 falcon_code 放在导入搜索路径前面。

```python
import yaml
from torch_geometric.loader import DataLoader
from preprocess import DATA, load_bundle
from models.mlp_classifier import MLPClassifier
from models.circuit_gnn import CircuitGNN
from utils.data_utils import masked_mse_loss, scale

mlp, sx, mx = load_bundle("mlp")
classifier = MLPClassifier(mx["dimension"], 256, len(mx["classes"]))
x, labels = next(iter(DataLoader(mlp["train"], batch_size=32, shuffle=True)))

gnn, sy, my = load_bundle("gnn")
pt, st = [yaml.safe_load((DATA / f).read_text(encoding="utf8"))
          for f in ("param_templates.yaml", "str_params_templates.yaml")]
forward = CircuitGNN(256, my["dimension"], pt, st)
batch = next(iter(DataLoader(gnn["train"], batch_size=32, shuffle=True)))
```

MLP 可接原 train_eval_mlp 的分类流程，使用交叉熵。GNN 以 batch.y_normalized 为目标、batch.performance_mask 为有效位，使用本目录 masked_mse_loss。模型输出转为二维 CPU NumPy 后用 `scale(pred, sy, inverse=True)` 恢复物理量。不要沿用原代码对零值的过滤。详细对照见 [FALCON 适配报告](reports/falcon_adaptation.md)。

## 未来 Stage 4C

假设每拓扑 5,000 条，同样保存 stage4c/data 或 _checkpoints/batch_*/data、config.json、topology.json、sampling_plan.json 和一致的 template.scs。更换拓扑或字段时需要重新核对设计定义。建议在查看新响应前冻结独立测试方案。以下命令预留整个 4C，数据仅进整合层与 reserved 索引，不进入两个模型的 train/val/test 和 Scaler。若跨阶段存在相同设计，程序拒绝此预留。省略 --reserve-4c 会按阶段纳入开发划分。

```sh
python prepare_dataset.py --include-4c --dataset-root dataset_4abc
python preprocess.py all --reserve-4c --dataset-root dataset_4abc
```

当前未生成或仿真 Stage 4C，未训练模型。
