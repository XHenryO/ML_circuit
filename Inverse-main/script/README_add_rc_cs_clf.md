# CTLE-Add-RC：Stage 4 前 Cs × CLF 控制变量扫描（v0.3）

## 1. 文件及启动方式

将 `ctle_add_rc_cs_clf.py`、`ctle_add_rc_cs_clf.ocn`、`ctle_add_rc_cs_clf_v03.json` 放入原 `Inverse-main/script/`。不覆盖旧脚本。沿用原 CentOS/Cadence 环境及 Python 3 + NumPy，无需 SciPy。

从项目根目录执行：

```bash
cd /你的路径/Inverse-main
unset CTLE_ADD_RC_CS_CLF_BATCH CTLE_REEXTRACT
python3 script/ctle_add_rc_cs_clf.py plan
ocean -nograph -restore script/ctle_add_rc_cs_clf.ocn
```

`plan` 只读取和验证历史数据及生成计划，不执行 Cadence、不写入旧数据。检查参考身份、实际峰值指标、AC/暂定 OP 状态和 count=52 后，再运行 OCEAN。

默认历史数据位置（两批都必须完整存在于 Linux）：

```text
dataset/setup/add_rc/lhs500_v03_urc2h5t2/CTLE_Dataset/04_CTLE_ADD_RC/
dataset/setup/add_rc/stage3b592_v03_3bb9c0ku/CTLE_Dataset/04_CTLE_ADD_RC/
```

每批 `04_CTLE_ADD_RC` 必须包含 `parameters.csv`、`validation.csv`、`ac_response.npz`，上一级 `CTLE_Dataset` 必须包含 `frequency.npy`、`config.json`。若路径不同，设置以下环境变量，保留原批次目录名；支持批次根目录、CTLE_Dataset 或 04_CTLE_ADD_RC 三种层级：

```bash
export CTLE_ADD_RC_STAGE3_DIR=/实际路径/lhs500_v03_urc2h5t2
export CTLE_ADD_RC_STAGE3B_DIR=/实际路径/stage3b592_v03_3bb9c0ku
```

原 ADE 网表：`/home/minlei/simulation/4-ctle-add-RC/spectre/schematic/netlist/netlist`；只有实际路径不同时才设置 `CTLE_NETLIST`。可使用 `CTLE_PYTHON` 指定 Python 解释器，`CTLE_ADD_RC_OUTPUT` 指定结果父目录。默认不改变这些配置。

## 2. 参考与实验计划

| 参考 | 来源批次 | Sample ID | Peak Frequency (GHz) | Peaking (dB) | Peak gain (dB) |
|---|---|---|---:|---:|---:|
| A | lhs500_v03_urc2h5t2 | ARC_000476 | 34.277 | 5.456 | -9.071 |
| B | stage3b592_v03_3bb9c0ku | ARC_000198 | 12.445 | 9.394 | +1.184 |

参考指标为指定报告值。GitHub 的原始 parameters.csv 和 validation.csv 已核对：两组 `ac_data_pass=pass`、`dc_operating_valid=pass`，但 `reliability_status=unknown`、`final_valid=false`。这不是完整可靠性认证。运行时从对应批次 CSV 直接读取 8 个设计变量，并用已核对的完整精度字段检查身份；不使用报告四舍五入的参数。通过历史 NPZ 重新计算全频段最大幅值、相对于 100 kHz 的 Peaking、峰频，与报告值比较（容差 0.002 GHz/dB，用于报告舍入差异）。若历史数据、参考参数、固定配置或指标不符，停止，不自动替换参考电路。参考来源文件 SHA-256 和原始 CSV 参数字符串写入 reference_circuits.json。

- Cs = 20、40、75、110、150 fF；CLF = 10、20、40、80、120 fF。
- 每参考 25 网格点；另各复现 1 次原配置；总计 52 次尝试。
- W、L、RL、Rs、Ibias、RLF 在各自参考组中保持原值；仅网格样本的 Cs、CLF 改变。
- 原 CLF 范围 20–80 fF；10、120 fF 属此前已探索边界。两组共 20 个网格点标记 `outside_original_bounds=clf_f`。不扩大其他参数边界，不随机采样、不去重、不额外注入 baseline。

| 新批次 Sample ID | 实验 | 数量 |
|---|---|---:|
| ARC_000001 | A 原始配置复现 | 1 |
| ARC_000002 | B 原始配置复现 | 1 |
| ARC_000003–ARC_000027 | A 5×5 网格 | 25 |
| ARC_000028–ARC_000052 | B 5×5 网格 | 25 |

复现对照排在前两次，但新样本仍遵循旧流程独立保存 AC/OP，不按新 Peaking 或 OP 结果删点。对照的实际响应应在分析阶段和各自原始响应核对；并非保证重新仿真的结果完全一致。

## 3. 仿真与输出配置

保持 PDK tsmcN28 / nmos_rf_ulvt_nw / top_tt / 27°C；VDD=0.9 V；输入共模 0.5 V；每侧 AC 0.5 V、0°/180°；每输出 CL=40 fF；nr=8、multi=1。100 kHz–100 GHz、dec=200、1201 点。H=(Voutp−Voutn)/(Vinp−Vinn)。原网表预检、参数绑定、Spectre 执行（120 s 超时）、OCEAN PSF 提取、AC/OP 验证函数保持不变。原拓扑、共享变量和模型不变。

```text
dataset/setup/add_rc/cs_clf52_v03_<随机后缀>/
├── CTLE_Work/
│   ├── config.json
│   ├── topology.json
│   ├── template.scs
│   ├── mapping.il
│   ├── scan_plan.json
│   └── 04_CTLE_ADD_RC/ARC_000001 ... ARC_000052/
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

保留原 v0.3 CSV 字段和 NPZ 的 sample_ids、H_real、H_imag；magnitude dB 和 phase deg 由复数频响计算。parameters.csv/validation.csv 保留全部尝试；NPZ 仅保存有效 AC，包括暂定 OP 失败但 AC 完整的样本。scan_manifest.csv 增加 reference_batch、scan_group、reference_sample_id、is_reference_control、原始峰值指标、扫描轴 SI 数值和原始边界标记。不同批次 ARC ID 可重复，跨批次必须以 batch + sample_id 为连接键。新批次不覆盖旧数据。

## 4. 验收与测试

预期计划 52 组，A/B 各 25 网格、各 1 对照，20 个 CLF 扩展标记。若最终 AC 全部有效，NPZ 应为 52×1201（H_real 和 H_imag 各一份）；若失败，保留全部尝试记录，检查 validation.csv 和 CTLE_Work 日志。退出码非零不应直接删除批次。实际有效 AC、OP 数量以运行结果为准。

已完成 Python 3.6 语法兼容解析、合成历史 NPZ/CSV 的离线计划测试（使用 GitHub 核对的真实参考参数、合成 AC/OP）：52 组、两组完整 5×5、20 边界标记、对照精确复现参数、六个固定变量不变、修改参考参数会被拒绝。对比旧脚本确认核心预检、render、simulate、extract_ac、collect 函数一致；OCEAN 提取程序未修改。未在实际 Cadence/Spectre 环境执行，未读取真实历史 NPZ 二进制重新核算峰值指标；实际 `plan` 会执行此检查。未向 GitHub 写入文件。
