from official import *
from generate import table,sha,STEMS
import pandas as pd,numpy as np,hashlib
def loadcsv(n):return pd.read_csv(out/(n+'.csv'),float_precision='round_trip',keep_default_na=False)
x=loadcsv('per_candidate');x['id']=x.model+'-'+x.group
s=loadcsv('summary');t=loadcsv('thresholds');p=loadcsv('paired_summary');u=loadcsv('paired');loo=loadcsv('sensitivity')
W='true_200_weighted';F='true_200_full';K='true_200_core';P='power_mW'
text=[]
def say(v):text.append(v.strip()+'\n')
def tab(header,rows,tag=''):
    names=header.split()
    def cell(v):return f'{v:.5f}' if isinstance(v,(float,np.floating)) else str(v)
    def fmt(r):
        assert len(r)==len(names),r
        return '|'+'|'.join(cell(v) for v in r)+'|'
    say(('<!-- '+tag+' -->\n' if tag else '')+'\n'.join([fmt(names),fmt(['---']*len(names))]+[fmt(r) for r in rows]))
say("""# COMPLETE · Model C Step C3B 与 GNN Step 4A.3 真实仿真对照

四拓扑均已发布。原版检查 READY，原版评价 COMPLETE。C 的 177/177 和 GNN 的 160/160 次物理任务均有可验证的 1201 点差分复响应、OP 记录和输入网表。共 360 条逻辑记录，缺失、冲突、仅 AC、仅检查点、仅日志或 PSF、技术失败、OP 未知均为 0。COMPLETE 描述证据覆盖，数值 OP 仍有失败。

**决策摘要**　40 个冻结目标、A–D 四个条件上，Model C 的 200 点加权真实 RMSE 均值从 GNN 的 0.37620 降至 0.05519 dB，降低 85.33%。156 胜、0 平、4 负。按目标整簇重采样，均差的 95% 区间为 [−0.47159, −0.20629] dB。若看重均值，选 D。若要求本批 40 个设计全部通过数值 OP，优先 B，500 步已是有竞争力的预算。结论限于这组历史验证目标和 TT 工况。

## 1　证据、身份与边界

本地快照 2026-12-22，Git HEAD d00665cd1c11bc5df1fa93ac65c30b7cf061362e。工作树含未跟踪及忽略文件，版本依据为实际字节摘要。Python 3.13.13、NumPy 2.5.4。VMware 共享 Inverse-main 直接映射本仓库同名目录。检索 C、D、E 可读盘未发现另一个回传包或校验副本，直接使用共享目录。未使用旧 availability 推断覆盖。未执行仿真、提取、恢复、训练、优化、重选或量化。

- C 来源为 demo-Fitting 的 STEP_C3A/FITTING-C3A-01、STEP_C3B/FITTING-C3B-01 和 Inverse-main/dataset/setup/inverse/step_c3b/FITTING-C3B-01。清单 SHA-256 为 d9d5a1248a27432a36249f040316db298945dcbbd21b77cf37dad59a802e7319。仅读取 generate.build 在内存校验 640 条冻结胜者、1920 个起点记录及生产配置，结果与冻结 JSON 完全一致。
- GNN 来源为 demo 的 STEP4A_2/run_20261220T160139Z 及 step4a3 同名实测目录。清单 SHA-256 为 060825994108d109a71623dbdb5d8147f7259cf74712c664d114b0fd3c96e13d。历史协议没有独立 candidate_mapping.json，由签名清单的 candidate_uid 直接关联 sample_ids。C 由 target_uid、方法、边界、预算查 candidate_uid，再经发布映射和 simulation_uid 查 sample_ids。曲线按各自预测 UID 关联。
- C 用 SD 的 C8 和 IND、RC、Path 的 C6 拓扑专用模型，按 C3A 训练记录各拟合 4000 个 4A/4B 设计。GNN-ABC-01 使用 4A/B/C 共 30400 条，最佳 epoch 51。验证冻结系数、GNN 检查点字节、运行和电路签名。此处比较整套反向设计流程，无法单独识别模型结构或训练集影响。
- 逐拓扑重新核对 identity、两层 summary、发布表 SHA-256、非空与 LFS、MOS 顺序、SI 字段与网表、每份 fixed 嵌套记录的签名、执行状态及响应。无 retry。337 条检查点复响应与对应发布数组精确相等。配置和网表均为 TT/top_tt、Vdd 0.9 V、Vin/Vdc 0.5 V、CL 40 fF、温度及 tnom 27 °C、每十倍频 200 间隔，器件 nr 8、multi 1。参考模型路径、冻结 PDK 摘要与 include 经过比对，未直接访问 Linux PDK 或重放 PSF。逐项证据见 integrity.csv。
""")
tab('拓扑 C逻辑 C物理 单例 B/E共享 C技术通过 C_OP通过 GNN技术通过 GNN_OP通过',[[k,50,n,2*n-50,50-n,n,int(x[(x.model=='C')&(x.topology==k)].drop_duplicates('simulation_uid').numeric_op_pass.sum()),40,int(x[(x.model=='GNN')&(x.topology==k)].numeric_op_pass.sum())] for k,n in zip(STEMS,[40,44,48,45])])
say("""C 有 154 个单例、23 对同目标 B/E，已按物理任务复用真实响应。物理 OP 169/177，逻辑 OP 192/200。GNN 141/160 通过，有 159 组不同 SI 参数，MP_4A_000767 的 A、B 保留两次历史任务，参数与复响应相同。无重复独立性假设。067–084、119–132、167–177 全部在内。C3B_067、119、167 各有一次提取中断、一次人工提取，均已提交、发布、通过 OP。C 共 177 次启动、180 次提取尝试，仿真重试为零。没有待补齐任务。

**条件**　每组四拓扑各 10 个目标，各含 6 core、2 ordinary、2 difficult。Regular 合并前两类。NN 复用历史近邻初始化，Random 复用冻结随机起点，三个起点的入选者由历史实验确定。A 为 NN/B1/200，B 为 NN/B1/500，C 为 Random/B2/2000，D 为 NN/B2/2000，E 为 NN/B2/500。下文 C-C 表示 Model C 的 C 组。GNN 仅有 A–D。

**边界**　两项目 B1_bounds.csv 和 B2_bounds.csv 各自逐字节相同。按目标、方法、起点、参数比对 2 × 1920 行上下限，差异 0。C3A run.py 的 Batch.decode、clamp_ 与 GNN boundary41、budget42 的坐标解码及投影相符。B1 是初始化阶段和采样组配置与同组 OP-pass Train 逐维极值的交集，组内坐标 0–1。B2 沿用线性或对数坐标，扩大到拓扑统一设计盒。均无局部 ±0.12 限制。相同目标的入选起点可不同，故同为 B1 的最终个体盒也可不同。边界序列化容差为相对 10⁻¹²，SI 与网表回读、共享判断均用精确值。RC 的 B2 允许 RLF 125–1000 Ω、CLF 10–120 fF。

## 2　定义与异常检查

差分 H = (Vout+ − Vout−)/(net3 − net4)。检查有限、模非零，按 20 log10 |H| 转 dB。目标与两套仿真的 1201 点 Hz 网格逐元素一致。用 frequency.csv 与 targets.npz 的相同零基索引抽 200 点，端点 100 kHz、100 GHz。10–40 GHz 闭区间分别含 20 和 121 点。无插值。C 冻结系数 1201 点前向抽样与归档最大差 0 dB。GNN 仅有 200 点预测，1201 点只给真实误差。

每条先计算预测减目标、Spectre 减目标、预测减 Spectre，分别称预测、真实、代理误差。全频与核心 RMSE 为差值平方均值开根，加权 W = √[(全频² + 核心²)/2]。组内取各目标 RMSE 的算术平均。最大绝对差取首个最大点，端点保留差值方向。功耗取 1000 × p_vdd_w，以 mW 表示。下表误差均为 dB，主指标是 200 点真实 W。

先按各方法、全体与各拓扑检查箱线图和留一结果。异常规则为超出 Q1−1.5 IQR 或 Q3+1.5 IQR，或偏离中位数超过 3.5 × 1.4826 MAD。MAD 为零时停用后者。平方份额为 W²/ΣW²。每次所有方法同步删除同一 UID 后重新排名。以下保留全部样本，异常只作诊断。""")
def dist():
 for m,g in x.groupby('id'):
    v=g[W];j=g.loc[v.idxmax()];a=loo[(loo.method==m)&(loo.topology=='All')&(loo.metric==W)]
    yield [m,v.quantile(.75)-v.quantile(.25),abs(v-v.median()).median(),g.all_iqr.sum(),g.all_mad.sum(),j.short,f'{100*j.all_share:.1f}%',a.loo.min(),a.loo.max(),f'{a.new_rank.min()}–{a.new_rank.max()}']
tab('方法 IQR MAD 箱外数 MAD异常数 最大影响目标 平方份额 留一最小均值 最大均值 名次',dist())
say("""D 在 40 次留一中均排第一。GNN 的 A/B 次序会变。同步去掉三个预先关注目标，A–D 余 37 个目标的 Model C/GNN 均值为 0.05076/0.28473。排除整个 Path，余 30 个目标为 0.05018/0.22580。极值和 Path 放大差距，其他拓扑也有优势。

## 3　完整基线与分层

计划数等于 AC 有效数。OP 失败数为计划减通过数，未知均 0。W1201 是原始密网格真实加权值。预测和代理列为 200 点加权值。""")
def means():
 for m,g in x.groupby('id'):
    yield [m,len(g),g.numeric_op_pass.sum(),g[F].mean(),g[K].mean(),g[W].mean(),g.predicted_200_weighted.mean(),g.proxy_200_weighted.mean(),g.true_1201_weighted.mean(),g[P].mean(),g.quant_hit.sum()]
tab('方法 计划 OP通过 全频 核心 W 预测 代理 W1201 mW 撞边数',means(),'means')
tab('方法 分层 n OP通过 均值 中位 P90 P95 最大',[[r.method,r.subset,r.n,r.op_pass,*map(float,[r.mean,r.median,r.p90,r.p95,r.maximum])] for r in s.itertuples() if r.metric==W and r.topology=='All' and r.subset in ('Full','Regular','Difficult')])
say('各拓扑每格为真实 W 均值，均为 10 个目标。困难标签来自历史 GNN 验证误差筛选，可能不利于 GNN。阶段和拓扑构成未随机化，尤其困难层每拓扑仅两条。')
tab('方法 '+' '.join(STEMS),[[m]+[g[g.topology==a][W].mean() for a in STEMS] for m,g in x.groupby('id')])
say("""## 4　同目标配对

A–D 的同组对照均以相同条件的 AC 交集为主，E 无同条件 GNN。五组共同目标也是全部 40 个。all 为全交集，both_OP 为双方数值 OP 通过交集。Δ = 左减右，绝差为逐目标 |Δ| 的均值，降幅为 −均差/右均值。平局容差 10⁻¹² dB。区间为均差的目标级 bootstrap 百分位区间，NumPy default_rng 种子 20261222，每层 10000 次等概率有放回抽样。AD_cluster 对同 UID 下所有可用组整簇抽样，均差按抽到的配对记录计算。160 项按 40 个目标聚类，区间是样本内敏感度，未校正多重比较。""")
def pairrow(r):
 return [r.pair,r.scope,r.n,r.left,r.right,r.delta,r.abs_mean,r.reduction_pct,r.win,r.tie,r.loss,r.median,r.lo,r.hi,r.shared,r.changed]
tab('左/右 范围 n 左均 右均 Δ 绝差 降幅% 胜 平 负 Δ中位 下限 上限 同参 改变',[pairrow(r) for r in p.itertuples() if r.topology=='All' and r.subset=='Full' and r.metric==W],'pairs')
say('A–D 合并后的分层与频段检查。每行给出目标簇数及配对记录数。')
tab('分层 指标 簇 n C GNN Δ 胜 平 负 下限 上限',[[r.subset if r.topology=='All' else r.topology,r.metric[5:],r.targets,r.n,r.left,r.right,r.delta,r.win,r.tie,r.loss,r.lo,r.hi] for r in p.itertuples() if r.scope=='all' and r.pair=='AD_cluster' and ((r.metric==W and (r.topology=='All' or r.subset=='Full')) or (r.metric in [F,K,'true_1201_weighted'] and r.topology=='All' and r.subset=='Full'))])
say('全部四个 W 反例均通过双方 OP。IND_4A_000731 在 C 的 B/C 组 100 GHz 偏差约 −0.422 dB，D 虽将端点偏差减至 −0.108 dB，整体仍输。端点不能替代频带误差。')
tab('条件 目标 C真实 GNN真实 C核心 GNN核心',[[r['pair'],r['short'],r[W+'_left'],r[W+'_right'],r[K+'_left'],r[K+'_right']] for _,r in u.iterrows() if 'GNN' in r['pair'] and r[W+'_delta']>0])
say('**D 相对 E**　下表按拓扑列出改善与退化最大的实例。40 个设计全部改变，26 胜 14 负。平均仅降低 0.00302 dB，区间跨零。两组 OP 各 39/40，但失败 UID 不同。D 的 P90 较好，E 的 P95 较好。')
def de():
 for top,g in u[u.pair=='C-D/C-E'].groupby('topology'):
    a=g[W+'_delta'];l=g.loc[a.idxmin()];r=g.loc[a.idxmax()]
    yield [top,(a<0).sum(),(a>0).sum(),a.mean(),l.short,a.min(),r.short,a.max()]
tab('拓扑 改善 退化 Δ均值 改善实例 Δ 退化实例 Δ',de())
say("""D 对 C 的近邻初始化平均改善 23.12%，同时减少 OP 失败。E 对 B 有 23 个相同设计，仅 17 个不同，平均改善 0.00082 dB，并新增一次 OP 失败。B 对 A 的平均改善为 0.00203 dB，尾部 P95 反而升高。历史胜者可跨起点改变，这些差异反映整个搜索条件。

## 5　门槛与 OP

成功为真实 RMSE ≤ 阈值。双达标要求全频、核心均通过。最后一列同时要求 numeric_op_pass。原 evaluate.py 的 end_to_end 是 AC 达标数除计划数，不含 OP。conditional_ac 除 AC 有效数。本次各组两个分母均为 40，下表为计数/百分比。""")
rt=t[(t.topology=='All')&(t.subset=='Full')&(t.kind_grid=='true_200')]
tab('方法 阈值 全频 核心 双达标 双达标且OP',[[m,str(th)]+[f'{a.hits}/{a.plan_pct:.1f}%' for a in z.itertuples()] for (m,th),z in rt.groupby(['method','threshold'])],'hits')

say("""按四套 Stage 4B 规则，用已发布的判据字段重算数值 OP。要求运行完成、参数、DC、OP 数据、饱和、电压、偏置、节点、对称性、功耗、体结检查全通过、region 为 pass 或 unknown、没有 MODEL_RANGE。另由电源电流复算功耗，按源节点值核对失败原因。未重新提取器件 OP。数值通过不能证明可靠性、版图或 SOA 通过。

C 的 8 个物理失败都有 NODE_RANGE，6 个兼有 BIAS_HEADROOM。GNN 的 19 个失败中 18 个 NODE_RANGE、18 个 BIAS_HEADROOM、3 个兼有 VOLTAGE_PROVISIONAL。节点范围为 −1 至 901 mV，非 Path 还单独检查偏置源端不得低于零。GNN-A 的 SD_4B_003732 最低源电压 −0.43 mV，只触发余量检查。Path 沿用自己的判据。0.1 dB 下 C-C 的 32 个双达标有 5 个未过 OP，D、E 各少 1 个。""")
tab('物理ID 组 目标 W 最低源电压mV 功耗mW 失败项',[[r.simulation_uid,r.group,r.short,r.true_200_weighted,1000*r.min_source_V,r.power_mW,r.op_failure.replace('|','+')] for r in x.itertuples() if r.model=='C' and not r.numeric_op_pass])
say("""## 6　同设计交叉预测与高影响实例

从 C3A 已签名 combined.npz 按 UID 取两模型的 200 点预测，并核对各自原始预测及 C 参数上的 cross_gnn 存档。以下每一行的两个代理 W 都与该行参数的同一条 Spectre 相减。分阶段按目标来源，保留逻辑分母，另列精确参数去重结果。跨模型的曲线差不作为实测误差。""")
def cross():
 for src,g in x.groupby('model'):
    for label,h in [('全部',g),('4A+4B',g[g.stage!='4C']),('4C',g[g.stage=='4C']),('SI去重',g.drop_duplicates('parameter_sha256'))]:
        a=h.C_same_design_proxy;b=h.GNN_same_design_proxy
        yield [src,label,len(h),a.mean(),b.mean(),sum(a<b)]
tab('参数来源 范围 n C代理 GNN代理 C较低',cross())
say("""4A、4B、4C 分别有 5、15、20 个目标。A–D 在 4A 上均值为 0.10201 对 0.64591，在 4B 上为 0.04423 对 0.31698，在 4C 上为 0.05171 对 0.35319。优势跨阶段，不能据此推断全部 4C 的泛化表现。

三个指定目标均覆盖 C 五组及 GNN 四组。表内预测、真实、代理均按本组自己的设计计算。峰频为真实绝对误差最大处，端偏为 100 GHz 真实减目标。每项数值 OP 均通过。""")
tab('目标 方法 预测W 真实W 代理W 峰频GHz 端偏 mW 撞边',[[r.short,r.id,r.predicted_200_weighted,r.true_200_weighted,r.proxy_200_weighted,r.true_200_max_hz/1e9,r.true_200_endpoint_db,r.power_mW,'是' if r.quant_hit else '否'] for r in x.sort_values(['short','id']).itertuples() if r.short in ev.FOCUS])
say("""- **Path 低频**　MP_4A_000767 的 100 kHz 目标为 −29.117 dB。随机 C 的预测 −29.104、实测 −30.117，代理 W 达 0.32651。此时辅助偏置 100 µA 撞上限，C3A 的低频抵消指标 |b−c|/(b+c) 约 0.043，b、c 为冻结模型主支路与辅助支路低频项。D 约 85 µA，实测 −29.618 dB。GNN-C 自己的设计在该点预测 −25.435、实测 −19.033 dB。低频抵消可能放大支路误差，偏置与其余参数共同变化，不能认定辅助偏置单独致因。
- **高频与端点**　PATH_4C_D_001218 的 GNN-C 低频预测 −20.793、实测 −13.700 dB，100 GHz 端偏又达到 +3.244 dB。C 的五个方案辅助偏置约 99–100 µA，W 仍在 0.034–0.065 dB。A–D 的 100 GHz 绝对端偏均值为 C 0.10217、GNN 0.33912 dB。D 的最大绝对端偏 0.25686 dB，B 为 0.57500 dB。双频带 RMSE 通过不保证逐点达标。
- **RC 扩展**　按 RLF < 250 Ω 或 CLF > 80 fF 判定，C 的 C/D/E 各 4/3/4 个，GNN 的 C/D 各 1/2 个，均通过数值 OP。实测参数中出现 125 Ω 和 120 fF。RC_4C_D_001651 的 D 为 163.868 Ω、120 fF，W 0.05411；B 为 291.808 Ω、79.990 fF，W 0.05458。随机 C 也达 120 fF，端偏却达 +0.740 dB。扩展设计未被缩回，放宽边界的收益随目标而变。

## 7　建议与复核范围

1. **平均精度优先选 D**。均值和 P90 最低，保留 OP 门槛。D 的 IND_4C_D_003195 不应仅凭低误差放行。按全部计划，A–D 的 C 有 153/160 通过 OP，GNN 有 141/160。只取双方 OP 通过的 138 对，C 仍有 134 胜。
2. **预算或 OP 优先选 B**。500 步下 B 平均功耗 1.16147 mW，0.1 dB 双达标且 OP 通过 36/40，高于 D 的 35/40。若必须用 B2，E 在该门槛同样达到 35/40。若优先最低平均功耗、加权真实 RMSE 的 P95 或最大值，A 在 C 五组中均最低。500 步足以作为首轮预算，未证明与 2000 步等效。步数不能直接折算成端到端时间。
3. **下一阶段**　优先由用户对独立、未按 GNN 误差挑选的分层目标做盲测，预先固定 B/D/E、OP 与双频段门槛。重点覆盖 IND_4A_000731 类型的核心与端点偏差、Path 深抵消和近零源极余量，增加跨工艺角、供电与温度验证。先验证偏置余量和器件可靠性，再考虑缩小搜索域或延长预算。本次未执行这些后续操作。

## 8　独立复核

在五个文件所在位置运行 python -B verify.py。仅需标准库与 NumPy。脚本从 1080 行曲线重算 360 × 3 × 6 项，核对目标、复用、参数签名、OP、功耗、分组分母、各层均值、阈值和配对，直接核对上文主表和配对区间。Hz 列由冻结频点生成，频率索引由对数网格反推。原版与补充计算的 1840 行误差明细绝对差均小于 10⁻¹⁰，原版 C 的 8100 行阈值计数和分母均一致。原版仅对 C 输出分组阈值，GNN 由本分析补齐。全表摘要按键排序并保留八位小数。五文件复核范围为 200 点幅值与已发布的判据，不能凭摘要重建原始复相位、模型或 PSF。""".replace('；','，'))
groups={};rates={};pairs={}
for r in s.itertuples():
 if r.metric.endswith('_200_full'):
    kind=r.metric.split('_')[0];groups[r.method,r.topology,r.subset,kind]=[r.n,r.op_pass]
for r in s.itertuples():
 if '_200_' in r.metric:groups[r.method,r.topology,r.subset,r.metric.split('_')[0]].append(float(r.mean))
for r in t.itertuples():
 if r.kind_grid.endswith('_200'):rates.setdefault((r.method,r.topology,r.subset,r.kind_grid.split('_')[0],r.threshold),[]).append(r.hits)
for r in p.itertuples():
 if r.metric.startswith('true_200_'):pairs[r.pair,r.topology,r.subset,r.scope,r.metric.split('_')[2]]=[r.n,r.left,r.right,r.delta,r.abs_mean,r.reduction_pct,r.win,r.tie,r.loss,r.median]
def fingerprint(data):
    return hashlib.sha256('\n'.join(','.join(map(str,k))+','+','.join('%.8f'%x for x in data[k]) for k in sorted(data)).encode()).hexdigest()
say('~~~text\n'+'\n'.join([n+' '+sha(out/n) for n in ['per_candidate.csv','curves_200.csv','integrity.csv','verify.py']]+[n+' '+fingerprint(d) for n,d in [('groups',groups),('rates',rates),('pairs',pairs)]])+'\n~~~')
(out/'report.md').write_text('\n'.join(text),encoding='utf8')

