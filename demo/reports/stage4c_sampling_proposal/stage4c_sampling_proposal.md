# 四拓扑 CTLE Stage 4C 候选采样方案（待研究审查）

## 结论与版本

每拓扑新增计划候选 5,000 组，其中开发 4,500、独立盲测 500；四拓扑共 20,000。原 Stage 4A 每拓扑 1,000、4B 每拓扑 4,000，合计 20,000。Stage 4C 后计划总计 40,000，前提是候选成功生成和仿真完成。数量不代表 AC 有效或 Numeric OP Pass 数量。方案 `pending_review`，尚未启动仿真或正式脚本。

本方案直接使用四拓扑 Stage 4B 正式 `sampling_manifest.csv`、`response_metrics.csv`、`sampling_plan.json`、Stage 4A/4B OCN/Python/JSON、Stage 4B 已运行参数边界表、Step 1/2 联合分析与 Step 2.5 审查、Step 3C/3D 报告。来源路径和哈希见 JSON 配置。正式 4B manifest 每拓扑 4,000 行，已与证据表逐组对数；Step 2.5 独立审查记录四拓扑 4A+B Numeric OP Pass 14,713/20,000。未使用历史 test 文件作候选依据。

## 为什么增加样本

现有数据在 10–40 GHz、3–10 dB 的核心区域命中不均衡，部分全局组虽有参数新颖性但目标命中低。新增样本同时服务实际设计目标、参数覆盖、响应多样性与逆向设计空间。Stage 4C 不能只按模型全带 RMSE 分配。Step 3D 扩展预算后 Path 的全带、100 kHz–100 MHz、5–60 GHz、10–40 GHz RMSE 分别约为 1.321、1.735、0.529、0.488 dB；全带 P95 样本 RMSE 约 2.262 dB。低频尾部仍需结合真实 OP 与增益分析，不能直接推导某组补样收益。Step 3D 属联合模型与固定验证集，不能归因于单个 Stage 4B 组。

## 整数配额

具体每组开发、盲测和比例见 `stage4c_quota_proposal.csv`。下表顺序与文件相同，每个数字为“开发/盲测”。

| 拓扑 | 组与数量 | 合计 |
| --- | --- | ---: |
| SD-CTLE | global_lhs 1980/220；high_frequency_tradeoff 1215/135；high_frequency_extension 90/10；high_frequency_long_channel 405/45；high_peaking 810/90 | 4500/500 |
| CTLE-IND | global_lhs 1710/190；high_frequency_extension 360/40；high_frequency_tradeoff 585/65；high_frequency_transition 810/90；high_peaking 90/10；midband_gain_tradeoff 945/105 | 4500/500 |
| CTLE-RC | global_lhs 1620/180；moderate_peaking 765/85；high_frequency 405/45；dual_objective 585/65；high_peaking 315/35；low_rlf 225/25；low_clf 225/25；high_clf 360/40 | 4500/500 |
| CTLE-Path | global_lhs 1980/220；high_frequency_A 945/105；moderate_peaking 945/105；transition_B 315/35；mid_high_frequency 315/35 | 4500/500 |

SD 的 `high_frequency_tradeoff` 历史核心命中 88.4%、OP Pass 85.2%，但参数新颖率接近 0，故只适度增加；`high_frequency_long_channel` 组核心命中 29%、参数新颖率 62.5%，从 200 增至 450，属于中等强度证据。`high_peaking` 核心命中仅 0.75%，虽响应多样，900 的配额是探索性假设，审查时可压回 500，并把 400 移至 global_lhs。

IND 的 `high_frequency_transition` 核心命中约 73%、参数新颖率约 51%；`midband_gain_tradeoff` OP Pass 约 91%、核心命中约 56%、参数新颖率约 68%，是较强优先区。`high_peaking` 样本仅 80 且核心命中约 1%，维持小额诊断。IND 的电感低值与 RL 耦合按 4B 实际组边界，不外扩。

RC 的 `dual_objective` OP Pass 约 93%、核心命中约 82%；`moderate_peaking` OP Pass 约 92%、核心命中约 22%，分别用于高价值目标与边界多样性。`high_clf`、`low_clf`、`low_rlf` 在 4B 分别仅 60、60、80 组，增加配额仍是检验性假设。替代方案：`high_clf` 从 400 降为 200，释放 200 给 global_lhs；冻结前需检查其绝对增益与 OP 失败机制。

Path 的 `high_frequency_A` OP Pass 接近 100%，但核心目标命中约 18%；`moderate_peaking` OP Pass 约 91%，核心命中约 18%；两者增加旨在覆盖不同响应机制，不能解释为 3D 误差的独立补救。`global_lhs` 仍保留 44% 总配额，避免 11 维空间缩成少数参考点。`mid_high_frequency` 和 `transition_B` 在 4B 各仅 100 组，350 配额不确定；可将二者各减 150，300 转给 global_lhs 作为保守替代。

## 参数与算法

逐拓扑、逐组、逐变量的 SI 上下限、采样尺度、量化步长详见 `stage4c_parameter_bounds.csv`，机器可读结构见 `stage4c_sampling_plan.json`。所有边界与 4B 已成功运行的实际组边界相同，没有扩张未经验证的物理范围。SD 独立变量为 `w_finger_m,l_m,rl_ohm,rs_ohm,cs_f,ibias_a`；IND 增加 `ind_h`；RC 增加 `rlf_ohm,clf_f`；Path 为 `w_finger_m,l_m,ws_finger_m,ls_m,rl_ohm,rs_ohm,cs_f,ibias_a,rmul_ohm,cmul_f,ibiass_a`，共 11 个。Path 的 `rmul_ohm` 在正式参数文件为欧姆值，不应把显示用 kΩ 数字直接送入仿真。

每组独立运行多维 LHS；几何变量线性，其他变量使用 4B 表内的线性或对数尺度。先在归一化 LHS 层取样，再转换 SI、按几何格点量化，检查边界，按完整参数元组去重。每个候选只属于其生成组；重叠区域不按目标响应事后重新分组。组名仅表示历史参数区与预期方向，不保证输出频段、Peaking、绝对增益或 OP Pass。不得用预测目标或仿真结果筛除固定盲测样本。无需参考电路邻域采样，因此不存在单一参考设计占比问题。

几何栅格为 W 每指 10 nm、L 1 nm；其他连续变量不额外物理量化，去重键统一格式化到 15 位有效数字。正式网表 MOS `nr=8,multi=1`。IND 两只电感绑定同一个 `ind_h`，RL 按相应组联合边界采样。RC 的 RLF/CLF 支路必须保留。Path 主辅路径宽长独立，辅助偏置是单个共享源，输入两侧 AC 极性 0°/180°。这些约束须在正式脚本映射预检中重新验证，不能只凭本轮静态配置视为完成电路签核。

## 统计口径与证据边界

`stage4c_group_evidence.csv` 逐组保留来源 Step 3D 证据、4B manifest 的 AC 与 OP 实际计数、峰频/Peaking/峰值绝对增益的 P05/中位/P95、同拓扑与跨拓扑频响新颖率。AC 有效率和 Numeric OP Pass 以该组 manifest 总数为分母。main 命中：内点峰值 5≤f<60 GHz 且 3≤Peaking<10 dB；core：10≤f<40 GHz、同一 Peaking 窗。命中率沿用联合分析的组样本分母，不等于 OP 通过后的设计成功率。

参数新颖率：相对同拓扑 4A 的归一化参数最近邻距离 >0.1；频响新颖率：相对指定 A/B 或其他拓扑 A+B 参考集的全带幅度最近邻 RMSE >1 dB。OP 后缀使用 Numeric OP Pass 子集，分母随子集变化。历史频响新颖性不是模型误差。分组 Step 3D 预测误差没有经可靠 UID 对齐复算，CSV 明确标记不可计算。若后续补做，需锁定 UID、训练种子、频段及分母，不能把联合模型改进归于某一采样组。

## 实施与可靠性

生成时先冻结盲测分布和种子，再生成开发候选。每拓扑分别输出 9 个开发批次和 1 个盲测批次，每批 500；各批按组配额确定性洗牌并保存组、UID、参数、种子、批次、生成器版本、配置哈希、完整候选哈希。由于某组配额不足 500，按组产生候选再混合分批。生成必须先与正式 4A/B 同拓扑全参数去重，再在 Stage 4C 开发与盲测之间去重；碰撞在原组原 LHS 层重采，记录尝试，256 次仍失败则停机审查。

正式仿真若技术失败，保留失败行与原因；如要求 5,000 个完成的 AC 记录，需额外运行补位，次数为 20,000 加技术失败数及重试数，不可预先当作 20,000 恰好完成。参数重复在仿真前替换，不计为已仿真。Numeric OP 未通过只做标签，保留在开发或盲测中，不是技术失败，也不触发补位。若最终需要每拓扑 5,000 个 OP Pass，此配额完全不足以保证，须另立预算。原 4B 实际记录 AC 率及 OP 率见证据表。

本轮离线检查验证四拓扑组别与证据一致、4B 各有 4,000 manifest 行、组实际数匹配、24 个组全部使用已有边界、独立变量数为 6/7/8/11、边界正且有序、几何量化端点合法、每拓扑 4,500+500=5,000、全局 18,000+2,000=20,000。检查记录见 `stage4c_plan_validation.json`。没有生成实际 4C 候选，因此新的量化碰撞、历史重合率、候选分布及网表映射尚未运行验证；这些是批准后正式脚本前的预检门槛。

## 是否可编写正式脚本

已有足够的参数边界和批次结构，可进入正式 OCN/Python/JSON 脚本设计；当前方案尚不应作为执行配置。先由研究负责人确认配额、绝对增益/功耗可接受判据、探索组上限及盲测补位预算；再实现候选生成与历史碰撞预检、网表绑定验证，冻结盲测清单。正式仿真脚本在研究审查后编写。
