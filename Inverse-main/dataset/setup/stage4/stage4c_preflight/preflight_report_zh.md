# 四拓扑 CTLE Stage 4C 正式仿真前离线预检

状态：**候选生成及离线静态预检通过；盲测组成与 reserve 身份分配待审查；Spectre 尚未验证。** 本轮未运行 Spectre、Ocean、模型训练或 Stage 4C 正式仿真。配置 `approval_status=pending_review`。

## 目录与修订

遵循现有工程结构：采样代码位于 `Inverse-main/script/`，候选及报告位于 `Inverse-main/dataset/setup/stage4/stage4c_preflight/`。`demo/reports/stage4c_sampling_proposal/` 九个原文件保持原样。输入还包括四拓扑正式 Stage 4A/B 参数、manifest、脚本、JSON、模板与拓扑映射，Step 2 联合分析及 Step 3D 报告。所有运行路径由脚本相对其所在仓库位置解析。

修订相对 demo 旧版：SD `high_peaking` 900→600、`global_lhs` 2200→2500；RC `high_clf` 400→200、`global_lhs` 1800→2000；Path `transition_B` 和 `mid_high_frequency` 各 350→250、`global_lhs` 2200→2400；IND 不变。其余组边界与旧版一致。修订配置保留来源 SHA-256，不公开本轮实际盲测 seed。

| 拓扑 | 各组总数（组顺序沿 Stage 4B） | 开发 | 盲测 | 总数 |
| --- | --- | ---: | ---: | ---: |
| SD-CTLE | global 2500；high_frequency_tradeoff 1350；high_frequency_extension 100；high_frequency_long_channel 450；high_peaking 600 | 4500 | 500 | 5000 |
| CTLE-IND | global 1900；high_frequency_extension 400；high_frequency_tradeoff 650；high_frequency_transition 900；high_peaking 100；midband_gain_tradeoff 1050 | 4500 | 500 | 5000 |
| CTLE-RC | global 2000；moderate_peaking 850；high_frequency 450；dual_objective 650；high_peaking 350；low_rlf 250；low_clf 250；high_clf 200 | 4500 | 500 | 5000 |
| CTLE-Path | global 2400；high_frequency_A 1050；moderate_peaking 1050；transition_B 250；mid_high_frequency 250 | 4500 | 500 | 5000 |

盲测组成单独预设：SD 目标导向 300（tradeoff 200、extension 20、long_channel 80）/宽覆盖 200（global）；IND 目标导向 300（tradeoff 50、transition 120、midband 130）/宽覆盖 200（global 160、extension 30、high_peaking 10）；RC 目标导向 300（moderate 120、high_frequency 80、dual_objective 100）/宽覆盖 200（global 150、high_peaking 20、low_rlf/low_clf/high_clf 各 10）。这只是**参数区域组成**，不能保证任何盲测样本仿真后满足频响目标。

Path 的组历史核心命中仅约 7%（global）、18%（high_frequency_A 与 moderate_peaking）、22%（transition_B）、24%（mid_high_frequency），没有足够证据把 300 个称为高可信目标区。因此提出替代组成：增强方向 260（high_frequency_A 105、moderate_peaking 105、transition_B 25、mid_high_frequency 25）/宽覆盖 240（global）。这 260 也仅是参数分层，不是命中承诺；组成仍待研究审查。

## 实际生成与算法

实际生成 20,000 个候选：开发 18,000，盲测 2,000；另生成 1,536 个未排程私有 reserve。每拓扑开发 9 个 500 组批次，盲测 1 个 500 组批次。开发清单不包含盲测参数。每行记录 UID、candidate_id、拓扑、组、身份、批次、全部 SI 参数、量化前值、归一化坐标、LHS 层号、随机流标识、配置哈希、生成器版本、重采次数及原因。

采样器固定 NumPy `RandomState(MT19937)`，版本见结果 JSON。每组每身份使用独立流；按配置中固定字段顺序，对每维执行 `rng.permutation(n)`，逐行调用 `rng.random_sample(d)`，得到 `(stratum+u)/n`。几何采用线性映射，其他参数依 Stage 4B 原尺度做线性或对数映射。W 每指 10 nm、L 1 nm，以组下界为格点原点，四舍五入后夹在组边界内；其他连续变量保留浮点 SI 值。去重键为完整参数元组：几何整数格点，其余 15 位有效数字。碰撞在原 LHS 层内重采，最多 256 次，保留原因；不改变组配额或看响应。批次在各身份内部用独立固定流洗牌。SD/IND 4B 曾整组重建，RC/Path 曾在原层单点重采；本轮采用后者的可复现方式，未声称与 4B 候选逐位相同。

首次执行的静态映射检查曾误报 IND/RC 所有参数未声明：其 `template.scs` 仅保留电路体，正式 Stage 4B Python 在生成 input deck 时注入参数声明。修正检查器后重新生成并复核；历史模板未修改。当前交付清单实际碰撞 0；另向临时历史集合注入一个已知设计做重采测试，触发历史碰撞且两次生成哈希一致，原组配额保持不变。

## 检查结果

`validation_report.json` 提供每类通过、失败计数和失败 UID 列表。结果：48 个组/身份配额检查、20,376 个 LHS 点或维度分层检查、20,000 个变换/边界/几何/重复/历史比对、8 个批次集合、4 个拓扑映射均 **0 失败**；独立空临时目录再生开发、盲测与 reserve 清单，SHA-256 一致。正式候选与同拓扑 4A+B 的实际参数无重复；同组、跨组及开发/盲测之间无重复。未发现需列出的失败 UID。

参数边界检查使用 Stage 4B 已运行组边界；MOS W/L 另与 Stage 4B topology 几何范围比对。RC `low_rlf`、`high_clf` 历史组允许超出一般全局组边界，仍处于其已运行组边界。非 MOS 元件的 PDK 可制造性、IND 理想电感实现及 Path 三个试验性参数的工艺签核**不能靠此离线检查证明**，属正式审查事项。

`netlist_mapping_review.csv` 按参数列出符号、模板声明或 Stage 4B 脚本注入方式、实例使用和单位。静态确认 IND `L0/L1` 共用 `IND`；RC `RLF/CLF` 元件和附加支路；Path 11 变量及 `I8/I9` 共用 `ibias`、`I14` 使用 `ibiass`；四拓扑差分负输入 180°、MOS `nr=8,multi=1`。这是网表映射离线检查通过，不表示 Spectre 已成功。

## 隔离、补位与下一步

`private_blind/` 中仅保留本地盲测清单、私有种子与 reserve 清单，不进入普通开发清单。`.gitignore` 将整个私有目录忽略；`git check-ignore -v` 命中三项，`git ls-files` 返回空，见 `git_isolation_check.json`。可共享结果只含数量、组分布与清单哈希。私有随机流不同于 demo 旧配置中已公开的盲测 seed。未执行 Git add 或提交。

Stage 4A/B 最终正式 manifest 的 20,000 行 AC 全部有效，但它们不能揭示生成/执行中的所有历史尝试。按每拓扑预留约 50 次额外仿真的操作估计暂备共 200 次；非保证值，详情见 `failure_replacement_protocol.md`。Numeric OP 未通过保留，不补位。

目前可据此编写正式 Stage 4C OCN/Python/JSON 脚本，但应先审查 Path 盲测 260/240 组成、绝对增益与 OP 设计价值判据、非 MOS 物理边界和可访问私有清单的权限。reserve 开发/盲测奇偶序号已在本轮冻结。配置仍为 `pending_review`，没有 Spectre 结果，不应直接启动仿真。

## 本轮新增文件

- `Inverse-main/script/stage4c_preflight_generate.py`
- `Inverse-main/script/stage4c_preflight_validate.py`
- `Inverse-main/dataset/setup/stage4/stage4c_preflight/.gitignore`
- `Inverse-main/dataset/setup/stage4/stage4c_preflight/stage4c_preflight_config.json`
- `Inverse-main/dataset/setup/stage4/stage4c_preflight/development_manifest.jsonl`
- `Inverse-main/dataset/setup/stage4/stage4c_preflight/private_blind/private_seeds.json`（本地忽略）
- `Inverse-main/dataset/setup/stage4/stage4c_preflight/private_blind/blind_manifest.jsonl`（本地忽略）
- `Inverse-main/dataset/setup/stage4/stage4c_preflight/private_blind/reserve_manifest.jsonl`（本地忽略）
- `Inverse-main/dataset/setup/stage4/stage4c_preflight/preflight_results.json`
- `Inverse-main/dataset/setup/stage4/stage4c_preflight/validation_report.json`
- `Inverse-main/dataset/setup/stage4/stage4c_preflight/netlist_mapping_review.json`
- `Inverse-main/dataset/setup/stage4/stage4c_preflight/netlist_mapping_review.csv`
- `Inverse-main/dataset/setup/stage4/stage4c_preflight/git_isolation_check.json`
- `Inverse-main/dataset/setup/stage4/stage4c_preflight/failure_replacement_protocol.md`
- `Inverse-main/dataset/setup/stage4/stage4c_preflight/preflight_report_zh.md`

本轮无已有文件修改。仓库原有其他已暂存、未跟踪或修改内容保持原状态；本轮没有改动 demo 正式模型、训练文件、Scaler、split、Stage 4A/B 成果及历史数据。
