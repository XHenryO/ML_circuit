# CTLE-Add-RC Stage 3B 仿真脚本说明（v0.3）

## 1. 文件及运行方式

将三个配套文件复制到原 `Inverse-main/script/` 目录（不覆盖原 Stage 3 文件）：

- `ctle_add_rc_stage3b.py`：生成统一扫描计划、网表预检、Spectre 执行、OP/AC 后处理、数据集发布。
- `ctle_add_rc_stage3b.ocn`：统一 OCEAN 入口及 PSF 提取，依次执行所有三项实验。
- `ctle_add_rc_stage3b_v03.json`：固定配置、原始参数边界、定向采样设置、二维网格设置。

在原可运行 Spectre、OCEAN 和 Python 3 + NumPy 的 Linux/CentOS 环境中，从 `Inverse-main` 根目录执行。无需 SciPy。

```bash
cd /你的路径/Inverse-main
# 如果旧批次不在默认目录，指定它的实际路径（批次根目录、CTLE_Dataset 或 04_CTLE_ADD_RC 目录皆可）：
# export CTLE_ADD_RC_STAGE3_DIR=/实际路径/lhs500_v03_urc2h5t2
unset CTLE_ADD_RC_STAGE3B_BATCH CTLE_REEXTRACT
# 仅检查计划及参考样本，不运行 Cadence：
python3 script/ctle_add_rc_stage3b.py plan
# 执行全部 592 次仿真：
ocean -nograph -restore script/ctle_add_rc_stage3b.ocn
```

默认旧数据目录为 `dataset/setup/add_rc/lhs500_v03_urc2h5t2/CTLE_Dataset/04_CTLE_ADD_RC/`。必需文件：该目录的 `parameters.csv`、`validation.csv`、`ac_response.npz`，及上一级 `frequency.npy`。若上一级存在 `config.json`，还会对固定仿真条件进行一致性检查。必须使用完整 500 组数据；缺失或 anchor 不合规会在预检时中止，不以 baseline 或任意参数替代。

原 ADE 网表路径保持为 `/home/minlei/simulation/4-ctle-add-RC/spectre/schematic/netlist/netlist`；必要时通过 `export CTLE_NETLIST=/实际/netlist` 指定。Spectre/OCEAN 路径及 PDK 使用原已验证环境。`CTLE_ADD_RC_OUTPUT` 可覆盖默认结果父目录 `dataset/setup/add_rc/`。`CTLE_PYTHON` 可设置 Python 可执行文件路径（默认 python3）。

## 2. 扫描设计

| 变量 | 原始 Stage 3 范围 | Step 1 定向范围 |
|---|---|---|
| W (µm) | 0.30–2.70 | 原范围，10 nm 网格 |
| L (nm) | 30–216 | 30–90，1 nm 网格 |
| RL (Ω) | 100–600 | 100–300 |
| Rs (Ω) | 50–1000 | 600–1000 |
| CS (fF) | 10–300 | 50–300 |
| Ibias (mA) | 0.10–1.50 | 原范围 |
| RLF (Ω) | 250–1000 | 250–500：140 组；500–1000：60 组 |
| CLF (fF) | 20–80 | 原范围 |

Step 1：两组 LHS 共 200 组；seed=42，W/L 线性，其他变量对数采样。新样本不按 OP 或 Peaking 预筛、不丢弃低 Peaking；重复定向参数组合在同一 LHS 分层内重试。

参考电路：从原 500 组中筛出 `dc_operating_valid=pass` 且 `ac_data_pass=pass`，选择 ARC_000347 和分别最接近 0、3、6 dB 的三个不同电路。Peaking 定义为全扫频最大幅度相对 100 kHz 幅度的 dB 增量；不把目标值当作实际参考样本的实测值。参考电路的实际参数和计算结果保存在 `reference_circuits.json`。

Step 2：RLF = 125、175、250、350、500、1000、1500 Ω；CLF = 10、15、20、40、60、80、120 fF。每参考电路 49 组，四个共 196 组；其余六参数固定。

Step 3：Rs = 500、750、1000、1200、1500、1750、2000 Ω；CS = 50、100、150、300、400、500、600 fF。每参考电路 49 组，四个共 196 组；其余六参数（尤其 RLF、CLF）固定为原参考电路值，不取 Step 2 的最佳点。

默认共 592 次尝试。扫描类型为：`step1_targeted_lhs`、`step2_rlf_clf_grid`、`step3_rs_cs_grid`。两个网格按实验独立保留所有组合（即使跨实验存在相同设计点）。原始参数范围仍记录于 topology.json；网格的探索范围记录在 sweep.grids_si 中，`outside_original_bounds` 标记超出原 Stage 3 范围的字段。扩展仅限对应步骤的两项无源参数，不改变 MOS 边界。

## 3. 固定外部条件

TSMC CRN28HPC / nmos_rf_ulvt_nw / TT / 27°C；VDD=0.9 V；输入共模 0.5 V；每侧 AC 0.5 V，0°/180°；每输出 CL=40 fF；nr=8、multi=1。100 kHz–100 GHz，dec=200，1201 点。H=(Voutp−Voutn)/(Vinp−Vinn)。保留原 v0.3 OP 判定、PSF 提取和 DC/AC 独立保存逻辑。暂定 OP 合规不等于 PDK SOA/可靠性验证完成。

## 4. 输出目录

```text
dataset/setup/add_rc/stage3b592_v03_<随机后缀>/
├── CTLE_Work/
│   ├── config.json
│   ├── topology.json
│   ├── template.scs
│   ├── mapping.il
│   ├── scan_plan.json
│   └── 04_CTLE_ADD_RC/ARC_000001 ... ARC_000592/
│       └── 单样本输入网表、PSF、日志、OP/AC 提取文件
└── CTLE_Dataset/
    ├── config.json
    ├── frequency.npy
    └── 04_CTLE_ADD_RC/
        ├── template.scs
        ├── topology.json
        ├── parameters.csv
        ├── mos_op.csv
        ├── circuit_op.csv
        ├── validation.csv
        ├── ac_response.npz
        ├── scan_manifest.csv
        └── reference_circuits.json
```

原 CSV 字段与 NPZ 键（sample_ids、H_real、H_imag）不变；幅值 dB 和相位可从复数频响派生。`parameters.csv`、`validation.csv` 保留全部尝试样本；NPZ 仅保存完整 AC。OP 失败但 AC 完整的样本同样保留。`scan_manifest.csv` 以 sample_id 关联扫描步骤、参考旧样本、两轴 SI 值及超出旧边界字段。旧 Stage 3 与 Stage 3B 的 ARC ID 均为各自批次内唯一，跨批次合并时必须增加 batch 标识，不能只按 ARC ID 连接。

## 5. 验收与注意事项

- 默认 ID 分配：ARC_000001–ARC_000200 为 Step 1；ARC_000201–ARC_000396 为 Step 2；ARC_000397–ARC_000592 为 Step 3。
- 计划预览只输出数量和 4 个参考电路；完整计划写入 CTLE_Work，避免终端打印大数据。
- 预检、每次仿真超时 120 秒、结果提取和最终发布沿用原脚本。最终退出码非零可能代表部分 AC 或仿真失败；应检查 validation.csv，不能直接删除批次。
- Python 3.6 语法检查及模拟 Stage 3 文件的离线测试已通过：592 组、140/60 分层、8 个完整 7×7 网格、固定参数不变、定向边界正确、可重复计划。测试使用合成 OP/AC，仅验证程序逻辑，不代表实际电路性能。未在真实 Cadence/PDK 环境执行；建议正式运行前先执行 plan 并核对参考电路。
