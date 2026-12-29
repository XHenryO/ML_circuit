"""Narrative for a single identified run with tables sourced from sealed measurements."""
from .common import *
from .figures import LABELS,DATA,plot
from .validation import collect
from .recompute import OPTIONAL
from ..e1b04b.report import table
import markdown

def narrative(v):
    assert read(v/'experiment_manifest.json')['run_id']=='E1B04C_20261229T035351Z_44cd8'
    t=csv(v/'iteration_improvement.csv')
    m=t[t.cohort=='test']
    f=m[m['mode']=='F']
    last=f[f.iteration==50]
    s=csv(v/'summary_regular_difficult_full.csv')
    full=s.query("scope=='intact' and group=='Full' and cohort=='test' and mode=='F'")
    assert len(last)==6 and (last.P3_vs20=='improved').sum()==5 and not (f.P3_delta>0).any()
    assert len(m.query("P3_change=='worse'"))==8
    def matrix(path):
        return table(['起点','样本',*[str(k) for k in SHARED]],
           [[f'{i:03}',g.sample_id.iloc[0],*[f'{x:.6f}' for x in g[g.iteration.isin(SHARED)][path]]] for i,g in f.groupby('slot')])
    res=[]
    add=res.append
    add(f"""# 50 步优化，哪些电路值得继续？

**E1-B-04C　·　CTLE-IND　·　E1B04C_20261229T035351Z_44cd8**

**技术验收通过。** 16 个新增真实 AC/DC 任务全部成功，与 30 个历史点合为 46 点。固定接收机 F 下，六个起点从第 0 步到第 50 步的判决 MSE 平均降低 **59.22%**。从第 20 步再优化 30 步，按各自第 20 步为分母，平均再降 **23.86%**。001、002 收益最大，也付出了显著功耗代价。006 进入平台。005 的逐点重校准结果在第 15 步以后反向变化。

![图 1　完整轨迹](figures/01.png)

蓝线表示 306 个模型状态，圆点才是晶体管级 Spectre AC 数据经离线链路得到的通信参考。每个起点的信号条件始终相同。46 个点来自 6 条轨迹。正式测试与确认组是重复测量，统计单位为六个起始电路。

## 01　可信度与异常检查

|检查|结果|
|---|---|
|父批次|0–20 步的 126 个状态、226 个试探、540 条通信回放完全一致|
|续跑|第 20 步 SI 与第 0 步 F 逐起点恢复。第 21 步从 0.01 试探。第 50 步只做梯度诊断|
|新增任务|16 计划、16 受理、16 启动、16 成功，失败和未决均为 0，没有重复提交|
|电路状态|46/46 数值 OP 通过，编码均未切换。005 在第 21–50 步单指 W 持续处于 2.70 µm 上界|
|数值检查|006 的 RL 和电感在较粗差分下超差。两档细差分与外推通过，保留两项超差记录|
|仿真警告|每点 8 条。只能读到警告代码，无法核定每条警告的实际影响|
|复算|1,656 条 P2/P3 结果独立复算，最大 MSE 差 5.11×10⁻¹⁵，误码数与离散眼宽一致|

先按各共同检查点做 IQR、MAD 稳健 Z、平方贡献和逐起点留一。005 在第 20 步贡献了 F 变化量误差平方和的 95.93%，到第 50 步仍贡献 92.14%。它的初始偏差大，优化后采样时刻和参数边界又与其他起点不同。仅留出 005 时，第 50 步相对起点的变化量 MAE 从 0.007822 降到 0.003023。002 的预测偏差和 006 的变化量误差也在部分时刻被标记。

F 的误差标记并集为 002、005、006。排除后余 3 个，平均总降幅 52.40%，预测 MAE 为 0.000445，困难组为空。主分析不删样本。其余模式分别执行异常检查，详见 [异常明细](outlier_analysis.csv)、[逐一留出](leave_one_out.csv)、[完整验收](validation.md)。

## 02　从第 20 步自然续算

Model C V2、C6、A4、seed 42、epoch 3，双精度。56 GBd Gray PAM4、20 GHz 二阶 Butterworth、周期矩形保持、8 SPS。接收机每 UI 判决一次。目标仅为 F 下的判决 MSE，未指定目标频响，未加入功耗或 OP 损失。40401 只校准，40402 只优化，40511–13 为正式组，40611–13 为矩阵冻结后生成的确认组。见 [事前协议](protocol.md) 和 [输入核查](input_audit.md)。

### Model C V2 的 P1 判决 MSE · F

{matrix('P1')}

### Spectre AC 的 P3 判决 MSE · F

{matrix('P3')}

### 新增 30 步的价值

{table(['起点','P1 20→50','P3 20→50','P3 0→50','工程判定','新增接受/试探','回退次数'],
 [[f'{q.slot:03}',f'{q.P1_pct20:.3f}%',f'{q.P3_pct20:.3f}%',f'{q.P3_pct0:.2f}%','持平' if q.P3_vs20=='tie' else '改善',f'{a.accepted}/{a.trials}',a.backtracks] for q,a in zip(last.itertuples(),csv(v/'optimization_summary.csv').itertuples())])}

六条轨迹的模型优化损失均下降，测试组 P1 平均额外改善 23.31%。P3 六条轨迹的严格数值最小值均在第 50 步。按工程容差 max(10⁻⁶, 参考 MSE × 0.1%)，20→50 有 5 个改善、1 个持平。40 个相邻区间有 38 个改善、2 个持平、0 个退化，后 2 个为 006 的 20→30 和 30→50。P1 与 P3 方向相符 39/40，唯一不同是 006 的 10→20，P1 判持平而 P3 改善。第 20 步之后的 15 个区间方向全部一致。

六起点的 P3 平均 MSE 从 0.220975 降到 0.085844，均值之比降幅 61.15%。先算各电路改善率再平均为 59.22%，中位数 60.76%。第 20 步的均值为 0.122556，20→50 均值之比降幅 29.96%。第 40 步严格使用 001、002、005 三个配对起点，该子集 20、30、40、50 步均值依次为 0.235177、0.202799、0.179906、0.162026。第 15 步只有 005。

## 03　代理误差、梯度和分组

{table(['步','P3 均值','P1–P3 MAE','P1–P2 MAE','P2–P3 MAE','相对起点变化量 MAE','相对 20 步变化量 MAE'],
 [[q.iteration,f'{q.mean_mse:.6f}',f'{q.mae:.6f}',f'{q.mae12:.6f}',f'{q.mae23:.6f}',f'{q.transfer_mae:.6f}',f'{q.transfer20_mae:.6f}' if q.iteration>=20 else '—'] for q in full.itertuples()])}

P1 为连续时间状态空间，P2 为模型的同带宽重建，P3 为真实差分 AC 重建。P2 与 P3 使用相同的公共频率网格、三次插值、实 DC、80–100 GHz 渐消和共轭补全。P1−P2 能反映带宽及重建影响。变化量误差为当前 P1−P3 减去对应基准的 P1−P3。

F 的绝对预测误差在第 20 步之后收敛，相对起点的变化量误差没有继续扩大，但相对第 20 步的新增变化量 MAE 由第 30 步的 0.000863 增至第 50 步的 0.001919。对这 15 个重复观测点，距起点的参数距离与绝对预测误差相关系数 0.011，与新增变化量绝对误差为 0.689。上一检查点的梯度范数与下一段实际 MSE 降幅的相关系数 0.919，量化残差与该降幅为 0.284，边界距离与当前绝对误差为 −0.311。区间长度有别，只有 005 连续触边，不能分离电路个体差异和边界因果效应。

没有同一接收模式下 P1 预测改善而 P3 退化的区间。F 的 P1 在第 1、30 步选错起点间的第一名，R 在第 1、20、30 步选错，F_AC0 在第 1、20、30、50 步选错。轨迹内按各模式 P1 的已验证点最小值与 P3 相符。若一律采用 F 训练损失选择最后一步，005 在 R、F_AC0 下分别多损失 0.014390、0.022387。这里的事后比较只用于诊断。

{table(['起点组','n','第 50 步 MSE','总降幅均值','总降幅中位数','均值之比降幅','额外降幅','预测 MAE'],
 [[q.group,q.anchors,f'{q.mean_mse:.6f}',f'{q.mean_pct:.2f}%',f'{q.median_pct:.2f}%',f'{q.pooled_pct:.2f}%',f'{q.mean_pct20:.2f}%',f'{q.mae:.6f}'] for q in s.query("scope=='intact' and mode=='F' and cohort=='test' and iteration==50 and group!='matched_125'").itertuples()])}

正式组和确认组分别计算。确认组 F 末态 MSE 均值 0.084780，总降幅均值 59.28%，额外降幅 23.87%。两组的反转方向一致。两个组各自只含六个起点。详见 [分组表](summary_regular_difficult_full.csv) 和 [独立码型对照](independent_seed_comparison.csv)。

## 04　接收机与 005 的反转

F 将模型起点的判决时刻与仿射参数固定，R 逐点重选，F_AC0 将 Spectre 起点校准参数固定。三者沿用相同的 306 个设计状态，只有 F 影响优化。

{table(['模式','正式末态均值','正式总降幅','20→50 平均降幅','确认末态均值','确认总降幅','退化区间数'],
 [[mode,f'{a.mean_mse:.6f}',f'{a.mean_pct:.2f}%',f'{a.mean_pct20:.2f}%',f'{b.mean_mse:.6f}',f'{b.mean_pct:.2f}%',sum((m['mode']==mode)&(m.P3_change=='worse'))] for mode in MODES for u in [s[(s.group=='Full')&(s['mode']==mode)&(s.iteration==50)&(s.scope=='intact')].set_index('cohort')] for a,b in [(u.loc['test'],u.loc['confirm'])]])}

### 005 的最佳已验证步数依赖接收机

![005 局部反转](figures/13.png)

{table(['步','模型 R','P3 F','P3 R','P3 F_AC0','P3 R 确认组','功耗 mW','上侧压差 mV'],
 [[k,f'{z.loc["R","P1"]:.6f}',*[f'{z.loc[mode,"P3"]:.6f}' for mode in MODES],f'{t.query("cohort==\'confirm\' and slot==5 and iteration==@k and mode==\'R\'").P3.iloc[0]:.6f}',f'{z.power_mW.iloc[0]:.4f}',f'{z.upper_mV.iloc[0]:.2f}'] for k,w in m.query("slot==5 and iteration>=10").groupby('iteration') for z in [w.set_index('mode')]])}

在 R 下，005 的 P3 从第 10 步降至第 15 步，随后连续四个已验证区间退化，第 50 步比第 15 步高 5.09%。6 个测试种子的每个后续区间都呈相同方向。P1 的 R 在全部 51 步中也以第 15 步最低。该点优于第 20 步，支持存在内部最优点的判断。第 14、16 步没有 AC，无法精确定位真正最小值。

P3 的 R 在所有已验证步均为 1.500 UI。P1 的 R 在第 0、1 步为 1.625 UI，随后从第 2 步起为 1.500 UI。P3 初始校准后冻结能够改善相对 F 的绝对结果，却无法消除 15 步后的反向变化。这里的分歧来自评价目标，模型本身也预见了 R 退化。

### 分离采样时刻、增益和偏置

{table(['步','A 原始 F','B 仅仿射','C 仅时刻','D 完整 R','E 起点 AC','时刻贡献','再改增益','再改偏置'],
 [[q.iteration,*[f'{x:.6f}' for x in (q.A_fixed,q.B_affine_only,q.C_time_only,q.D_refit,q.E_AC0,q.time_effect,q.gain_after_time,q.bias_after_gain)]] for q in csv(v/'case005_analysis.csv').query("cohort=='test' and mode=='F' and iteration in [0,15,20,30,40,50]").itertuples()])}

贡献按先改时刻、再换增益、最后换偏置的顺序计算，正数为改善。第 20 步仅改变时刻贡献 0.124947，占 F 与 R 差值约 96.5%。第 50 步仍主要由时刻解释。单独重新拟合增益和偏置效果很小。

F 的 ISI 从 0.140593 降至 0.076928。以等概独立 PAM4 的符号方差 5 做近似分解，前后游标干扰引起的均方项从 0.562351 降至 0.320470，主抽头失配项从 0.055747 降至 0.038036。第 20 步以后干扰项继续降低，主抽头失配反而增加。F 的改善主要来自减轻干扰。R 的 ISI 从第 15 步 0.059711 升至第 50 步 0.062947。末态三种模式下三个子眼的离散宽度都为零。

![005 接收机全程对照](figures/14.png)""")

    add(f"""## 05　004 与 006 应当同时保留

{table(['电路','步','P3 F','P3 R','P3 F_AC0','功耗 mW','上侧压差 mV','复数 NRMSE','28 GHz 增益 dB','群时延 ps'],
 [[f'{i:03}',k,*[f'{a.loc[mode,"P3"]:.6f}' for mode in MODES],f'{q.power_mW:.4f}',f'{q.upper_mV:.2f}',f'{q.complex_nrmse:.5f}',f'{q.gain28_db:.3f}',f'{q.gd28_ps:.3f}'] for (i,k),w in m[m.slot.isin([4,6])].groupby(['slot','iteration']) for a in [w.set_index('mode')] for q in [a.loc['F']]])}

第 20 步 F 倾向 006，R 和 F_AC0 倾向 004。第 30、50 步的三种 P3 口径均为 004 领先，独立确认组第 50 步也一致。004 的末态 F 比 006 低约 0.000284。006 的功耗约低 9.7%。两者在三种模式的第 50 步均为非支配候选。F_AC0 的末态 P1 仍把 006 排在前面，不能仅按代理排序淘汰候选。

两者末态峰值频率约 39.36 和 38.46 GHz，峰值增益 −7.55 和 −7.59 dB，低频增益 −13.33 和 −13.99 dB。幅频峰值接近，28 GHz 群时延相差约 0.84 ps。七维归一化距离从 0.522 变到 0.511，沟道长度分别为 109 和 172 nm，CS 为 69.03 和 18.23 fF。两条路线达到了接近的通信质量，参数并未趋于同一电路。004 复频响误差较小，但在第 20 步 F 仍落后于 006，传统频响指标无法单独确定通信排名。

![两种优秀电路的相对排名](figures/15.png)

[004 与 006 参数、主器件 OP 和各通信指标全表](case004_006_comparison.csv)

## 06　眼图与物理代价

{table(['电路','眼高 20→50','眼宽 UI 20→50','插值眼宽 20→50','ISI 20→50','误比特数 20→50','末态 BER'],
 [[f'{q.slot:03}',f'{q.eh_20:.3f} → {q.eh:.3f}',f'{q.ew_20:.3f} → {q.ew:.3f}',f'{w.ew_interp:.4f} → {q.ew_interp:.4f}',f'{q.isi_20:.6f} → {q.isi:.6f}',f'{int(w.total_errors)} → {int(q.total_errors)}',f'{q.ber:.6f}'] for q,w in zip(last.itertuples(),f.query("iteration==20").itertuples())])}

正式 F 每点 98304 bit。没有增加噪声和抖动。零计数表示在本测试长度内未观察到误码。005 末态在正式组有 4434 个误比特，确认组有 4341 个。正式 R 和 F_AC0 分别有 2899 和 3289 个。眼高按仿射校正后符号尺度，宽度使用 8 SPS 正式离散定义。插值只用于辅助。003 的眼高和 MSE 变好，但插值眼宽略降。通信指标不会同步改善。

![典型眼图](figures/24.png)

{table(['起点','功耗 mW 0→20→50','相对 0','相对 20','末态共模 V','上侧 mV','最小 VDS−VDSAT mV','M2/M3 原码'],
 [[f'{q.slot:03}',f'{q.power_mW_0:.4f} → {q.power_mW_20:.4f} → {q.power_mW:.4f}',f'{q.power_pct0:+.2f}%',f'{q.power_pct20:+.2f}%',f'{q.vout_cm_v:.4f}',f'{q.upper_mV:.2f}',f'{q.min_margin_mV:.2f}',q.region] for q in last.itertuples()])}

40 个非基准点中，功耗相对起点增幅超过 5%、10%、20%、30%、50% 的分别为 19、9、8、7、5 个。001、002 明显依赖增加偏置电流，003、005 同时降功耗和 F 误差。005 从第 21 步开始受 W 上界限制，功耗降幅最大，但末态通信误差仍为六个中最高。

VSS 为 0，VDD 为 0.9 V。第 50 步 004 和 006 的上侧静态压差仅 12.73 和 14.10 mV，低于 20 mV 关注线。全程最小 VDS−VDSAT 为 104.96 mV。region 原码无变化，无可靠语义时不做反型区解释。Worker 对电气可行性返回 NOT_ASSESSED。静态压差无法证明动态摆幅和线性度。尚无非线性瞬态、噪声、PVT 或版图寄生验收，不能给出流片结论。

[功耗与 OP](power_op_summary.csv)　·　[按起点、第 20 步、第 50 步和全部 46 点分池的 Pareto 候选](pareto_candidates.csv)

## 07　平台和提前停止

{table(['策略','判据','平均节约步数','有 P3 的起点','有验证点的平均 MSE 差','平均节约前向','平均节约回退'],
 [[q.rule,dict(A='10 步',B='20 步',C='30 步',D='50 步',E='损失窗口',F='联合判据')[q.rule],f'{q.avg_saved:.2f}',int(q.verified),f'{q.delta50:.6f}' if q.verified==6 else '仅未停的 4 点为 0',f'{q.saved_forwards:.2f}',f'{q.saved_backtracks:.2f}'] for q in csv(v/'early_stopping_summary.csv').query("cohort=='test' and mode=='F' and threshold_pct in [0,0.5]").itertuples()])}

E 与联合规则 F 都只使用当前和过去的模型训练信息。0.5% 判据要求最近 5 步累计改善率连续三次低于阈值，联合规则还要求回退频繁、梯度衰减。两种规则在 006 第 16 步和 004 第 44 步触发，P1 测试 MSE 分别为 0.007988 和 0.007986。两处均没有真实 AC，不能把未提前停的另外 4 个起点的零差值推广至这两个点。

006 的相邻实测为 10 步 0.008537、20 步 0.008499，额外 30 步仅再改善 0.038%。004 的相邻实测为 30 步 0.008368、50 步 0.008212。003 已处于缓慢改善区间，但在 0.5% 判据下直到 50 步仍未触发。001、002、005 均未触发。005 的 R 反转不能靠单独监测 F 损失识别。

阈值改为 0.1%、0.25%、0.5%、1%、2% 时，E 平均节约 5.50、5.50、6.67、17.00、18.83 步。较松的 1% 判据会让 003 在第 12 步即停止。该敏感性说明应在新起点上验收停止策略。前向次数按损失调用计算，另列梯度前向。完整轨迹都已执行，无实际节省或追加仿真。

[逐起点策略、实际区间及未验证标记](early_stopping_analysis.csv)　·　[逐区间比较](convergence_summary.csv)　·　[模型选点与真实最优](checkpoint_selection.csv)

## 08　结论和研究优先级

**真实 AC 支持的结论**　额外 30 步对 001、002 有明显价值。003、004 仍有约 4% 改善，006 工程上已持平。005 的固定接收机改善与逐点校准退化同时成立，说明部署时需要先定义接收机能否重校准。虽然 004、006 性能接近，六个终点整体仍相差很大。当前 Model C V2 可以继续用于这一拓扑的端到端优化，同时保留 AC 检查点核验微小差异。

**仅有模型证据**　未验证步骤的连续曲线、006 第 16 步和 004 第 44 步的平台判断属于模型结果。现有数据无法证明第 15 步是 005 连续参数空间的精确最优，也不支持将六起点成功率外推到新拓扑。

**下一阶段**　优先对 004 和 006 做实际输入幅度扫描与瞬态线性度验证，对 005 的第 15、50 步做接收时刻对照。随后扩大起点样本，预注册功耗及动态范围约束和停止策略，再评估是否延长迭代或迁移拓扑。以上均未在本轮执行。

## 09　图表与数据

点击图名打开原图。数据链接指向检查点或相关汇总。图 1–3 的全部预测在本地 trajectory_prediction_metrics.csv 中，图 7–10 的逐步源表为 gradient_history.csv、optimization_trajectory.csv 和 parameter_history.csv。模型曲线未进行平滑，AC 仅在真实验证处放置标记。""")
    add('\n'.join(f'- [图 {i:02}　{title}](figures/{i:02}.png)　[对应数据]({file}.csv)' for i,(title,file) in enumerate(zip(LABELS,DATA),1)))
    doc='\n\n'.join(res)+'\n'
    (v/'final_report.md').write_text(doc,'utf8')
    return doc,t


def webpage(v,doc,t):
    html=markdown.markdown(doc,extensions=['tables','toc'])
    html=html.replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>')
    fields=['slot','mode','iteration','cohort','candidate_uid']
    obs=t[fields+['P2','P3','P3_pct0','eh','ew','isi','total_errors','power_mW','upper_mV','time','source']]
    model=csv(v/'trajectory_prediction_metrics.csv').groupby(fields,as_index=False).mse.mean().rename(columns={'mse':'P1'})
    z=model.merge(obs,on=fields,how='left',validate='1:1')
    assert len(z)==1836 and z.P3.notna().sum()==276
    options=''.join(f'<option value="{i:02}">{i:02}　{title}</option>' for i,title in enumerate(LABELS,1))
    widgets="""<section id="explore"><h2 id="query">逐点查验</h2>
<div class="controls"><label>接收机 <select id="mode"><option>F</option><option>R</option><option>F_AC0</option></select></label>
<label>序列 <select id="cohort"><option value="test">正式组 40511–13</option><option value="confirm">确认组 40611–13</option></select></label>
<label>绝对步数 <input id="step" type="number" min="0" max="50" value="50"></label>
<input type="range" id="slider" value="50" min="0" max="50" aria-label="选择优化步"></div>
<div class="scroll" id="overview"></div><p id="count"></p>
<small>展开各样本查看 51 步完整预测。仅已验证处有 P2、P3、眼图和 DC 指标。点击候选查看回执。下方正文保持正式口径。</small>
<div id="paths"></div></section>
<section id="figures"><h2 id="gallery">图表浏览</h2>
<div class="controls"><button id="prev" aria-label="上一图">←</button><select id="view" aria-label="图名">"""+options+"""</select>
<button id="next" aria-label="下一图">→</button><a id="original" href="figures/01.png">原图</a>
<a id="datafile" href="spectre_mse_matrix.csv">对应数据</a></div><img id="plot" src="figures/01.png" alt="完整优化轨迹"></section>"""
    html=html.replace('<p><img alt="图 1　完整轨迹" src="figures/01.png" /></p>',widgets)
    assert 'id="explore"' in html
    nav=''.join(f'<a href="#{k}">{name}</a>' for k,name in re.findall('<h2 id="([^"]+)">([^<]+)</h2>',html))
    js='const points='+z.to_json(orient='records',double_precision=15)+';\nconst anchors='+json.dumps(B['anchors'])+';\nconst files='+json.dumps(DATA)+""";
const el=id=>document.getElementById(id);
const fmt=(x,k=6)=>x==null?'—':x.toFixed(k);
const columns=['候选','P1','P2','P3','P3 降幅 %','眼高','眼宽 UI','ISI','误码 bit','功耗 mW','距 VDD mV','时刻 UI'];
function grid(rows){
return '<table><thead><tr>'+columns.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.map(p=>{
const link=p.P3==null?p.candidate_uid:'<a href="spectre_receipts/'+p.candidate_uid+'.json">'+p.candidate_uid+'</a>';
return '<tr>'+[link,fmt(p.P1,8),fmt(p.P2,8),fmt(p.P3,8),fmt(p.P3_pct0,3),fmt(p.eh,3),fmt(p.ew,3),fmt(p.isi),fmt(p.total_errors,0),fmt(p.power_mW,4),fmt(p.upper_mV,2),fmt(p.time,3)].map(k=>'<td>'+k+'</td>').join('')+'</tr>';
}).join('')+'</tbody></table>';}
function refresh(){
 const n=Math.min(50,Math.max(0,Math.round(Number(el('step').value)||0)));
 el('slider').value=n;el('step').value=n;
 const sel=points.filter(p=>p.mode===el('mode').value&&p.cohort===el('cohort').value);
 const curr=sel.filter(p=>p.iteration===n);
 el('overview').innerHTML=grid(curr);
 el('count').textContent='第 '+n+' 步有 '+curr.filter(x=>x.P3!=null).length+' 个 AC 参考点。空白以横线表示，未补值。';
 anchors.forEach((name,index)=>{
 let node=el('path'+index);
 if(!node){
  node=document.createElement('details');node.id='path'+index;el('paths').appendChild(node);
  node.innerHTML='<summary>00'+(index+1)+'　'+name+'</summary><div class="scroll"></div>';
 }
 node.lastElementChild.innerHTML=grid(sel.filter(p=>p.slot===index+1).sort((a,b)=>a.iteration-b.iteration));
 });
}
for(let id of ['mode','cohort','step'])el(id).onchange=refresh;
el('slider').oninput=()=>{el('step').value=el('slider').value;refresh()};
refresh();
function gallery(d){
 const x=el('view');x.selectedIndex=(x.selectedIndex+x.length+d)%x.length;
 el('plot').src=el('original').href='figures/'+x.value+'.png';
 el('plot').alt=x.selectedOptions[0].textContent;
 el('datafile').href=files[x.selectedIndex]+'.csv';
}
el('view').onchange=()=>gallery(0);el('prev').onclick=()=>gallery(-1);el('next').onclick=()=>gallery(1);
"""
    page="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>E1-B-04C · 50 步 CTLE-IND 优化与 AC 验证</title>
<style>
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f0f5f7;color:#19354d;font:16px/1.86 "Microsoft YaHei",sans-serif}
main{max-width:1520px;display:grid;grid-template-columns:244px minmax(0,1fr);margin:auto}
nav{position:sticky;top:0;padding:34px 14px 20px;max-height:100vh;overflow:auto;font-size:14px}
nav a{display:block;margin-bottom:7px;color:#315570}a{color:#007368;text-decoration:none}a:hover{text-decoration:underline}
article{padding:3vw;background:#fff;min-width:0}h1{font-size:clamp(24px,3.1vw,40px);line-height:1.38;margin:0 0 18px}
h2{font-size:24px;border-top:2px solid #dbe5ec;padding-top:23px;margin-top:40px}h3{font-size:19px}
strong,nav b{color:#076c62}img{width:100%;display:block;height:auto}section{padding-bottom:6px}
.controls{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:14px}details{padding:4px;border-bottom:1px solid #dde7ef}
summary{font-size:15px;color:#145391;font-weight:600;cursor:pointer;padding:5px}details div{max-height:410px}
select,input,button{font:inherit;color:#174864;padding:4px 10px;border:1px solid #c3d3dd;background:#f6fafb;border-radius:5px;cursor:pointer;max-width:100%}
input[type=range]{accent-color:#107865;flex:1;min-width:110px}
button{font-weight:bold}.scroll{overflow:auto}table{font-size:14px;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:9px;border-bottom:1px solid #dce6ed;white-space:nowrap}
td:first-child,th:first-child{text-align:left}article>div.scroll:first-of-type td{white-space:normal;text-align:left}
th{position:sticky;top:0;background:#164564;color:white}tr:nth-child(even){background:#f3f7fa}tr:hover{background:#ddf2ed}
small{color:#52677a}li{margin:5px auto}
@media(max-width:990px){main{display:block}nav{display:none}article{padding:5vw}}
@media print{main{display:block}nav,.controls,#explore{display:none}article{padding:0}table{font-size:10px}th,td{padding:3px;white-space:normal}tr,img{break-inside:avoid}h2,h3{break-after:avoid}}
</style></head><body><main><nav><b>CTLE-IND　/　04C</b><br><br>"""+nav+"""<br><a href="README.md">独立复算</a><a href="FILES.csv">逐文件索引</a><a href="UPLOAD_GUIDE.md">GitHub 审查清单</a></nav><article>"""+html+"""</article></main><script>"""+js+'</script></body></html>'
    (v/'final_report.html').write_text(page,encoding='utf8')

def check_links(v):
    html=(v/'final_report.html').read_text('utf8').split('<script>')[0]
    for link in re.findall(r'(?:href|src)="([^"]+)"',html):
        if link.startswith('#'):assert 'id="'+link[1:]+'"' in html,link
        else:assert (v/link).is_file(),link
    for q in read(v/'checkpoint_manifest.json')['jobs']:
        assert (v/'spectre_receipts'/(q['candidate_uid']+'.json')).is_file()
    assert len(list((v/'figures').glob('*.png')))==28
    for data in DATA:assert (v/(data+'.csv')).is_file()


def support(r,v):
    for name in ('validation.md','review_readme.md','automation.md','input_audit.md'):
        shutil.copyfile(DOC/name,v/('README.md' if name=='review_readme.md' else name))
    for name in ('pytest_final.log','independent_recheck.csv','recheck.json'):
        shutil.copyfile(r/'validation'/name,v/name)
    assert sha(v/'recompute.py')==read(v/'recheck.json')['script']
    shutil.copyfile(r/'commands.log',v/'commands.log')
    script=ROOT/'tests/check_04c_report.js'
    files=[ROOT/'e1b04c.py',CFG,*sorted((ROOT/'tests').glob('test_e1b04c*.py')),script,
           *sorted(SRC.glob('*.py')),*sorted(DOC.glob('*.md'))]
    for k in ['e1b04a','e1b04b','physical','e1b03']:files.extend(sorted((SRC.parent/k).glob('*.py')))
    approved=read(r/'preflight/approved.json')['code']
    save([dict(path=p.relative_to(ROOT).as_posix(),size=p.stat().st_size,sha256=sha(p),
        preflight_sha256=approved.get(p.relative_to(ROOT).as_posix(),'')) for p in files],v/'source_manifest.csv')
    log=[]
    for rec in read(r/'returns/verified.json'):
        c=rec['result']['candidate_id']
        plan=read(r/'checkpoints/plans'/(c+'.json'))
        cli=[json.loads(s) for s in (r/rec['log']).read_text('utf8').splitlines()]
        accepted=[x for x in cli if isinstance(x['data'],dict) and x['data'].get('action')=='accepted']
        assert len(accepted)==1 and accepted[0]['data']['job_id']==rec['job_id']
        log.append(dict(candidate_uid=c,job_id=rec['job_id'],plan=plan['args'],run=cli[0],accepted=accepted[0],
             completed=cli[-2]['utc'],receipt=sha(v/'spectre_receipts'/(c+'.json'))))
    write(v/'client_commands.json',log)
    (v/'.gitattributes').write_text('* -text\n','utf8')

def tag(p):
    if p.name in OPTIONAL:return 'C_local_trace'
    if p.name in ['client_commands.json','commands.log','evidence.json','source_manifest.csv','initial_health.json',
                  'final_health.json','approved.json','health.json','history_differences.csv','pytest_preflight.log',
                  'pytest_final.log','browser_test.log','recheck.json','inputs.json']:return 'B_support'
    return 'A_review'

def guide(v):
    def names(k):
        return '\n'.join('- '+p.name for p in sorted(v.iterdir()) if p.is_file() and tag(p).startswith(k))
    text=f"""# E1-B-04C GitHub 后续审查清单

本轮未运行 git add、commit 或 push。以下文件名以本复核目录为根。保持目录结构和原始字节。FILES.csv 提供逐文件分类。请不要把整个 runs 或工作区提交。

## A　本轮建议必须提交

相对于仓库根，包括 E2E/e1b04c.py、E2E/configs/e1b04c/、E2E/docs/e1b04c/、E2E/src/e2e/e1b04c/ 中的源码、E2E/tests/test_e1b04c.py、E2E/tests/test_e1b04c_results.py 和 E2E/tests/check_04c_report.js。复用的父阶段代码在 source_manifest.csv 中列出。若远端没有相应依赖，可按文件内容补充前序源代码和配置，不上传模型和训练过程。

本复核目录全部 figures/*.png 和 spectre_receipts/*.json，以及 UPLOAD_GUIDE.md、FILES.csv、checksums.sha256 与下列文件。务必保留两份 17 位精度复频响 CSV 及独立复算入口。无需 NPZ 或 NPY。

{names('A')}

## B　建议配套提交

{names('B')}

这些小型文件用于审计、复现及原始指纹比对。A 与 B 一并保留可直接核对本地清单。命令日志可能涉及本机路径，发布前检查路径信息。如需去标识化或裁减辅助记录，制作单独的发布副本并重建对应校验清单，不得覆盖本地原件。

## C　默认仅本地保留

{names('C')}

这些逐轮明细用于本地完整审查。省略时独立 recompute.py 仍可从全部 46 点复算。HTML 的逐步模式预测是报告显示数据。仅当专项审查需要且用户专门确认时再加入逐轮明细。真实原始端口、每任务完整导出、CLI 日志、模型权重、大型中间结果、临时目录和缓存留在本机。

## D　不得发布的材料

不发布 PDK、授权文件、凭据、虚拟机账户信息、共享队列与任何包含这些内容的归档。遵守根目录和 E2E 的 AGENTS.md。以后提交前审查已跟踪、暂存文件、历史待推送提交与压缩包，避免带入无关项目或被排除内容。
"""
    (v/'UPLOAD_GUIDE.md').write_text(text,'utf8')

def report(r):
    dest=ROOT/'review/e1b04c'/r.name
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() or (r/'review_receipt.json').exists():raise FileExistsError(dest)
    v=r/('release_'+uuid.uuid4().hex[:6])
    v.mkdir()
    collect(r,v)
    support(r,v)
    plot(v)
    webpage(v,*narrative(v))
    cmd=['node',str(ROOT/'tests/check_04c_report.js'),str(v)]
    result=subprocess.run(cmd,text=True,capture_output=True)
    (v/'browser_test.log').write_text(' '.join(cmd)+'\n'+result.stdout+result.stderr,'utf8')
    print(result.stdout,result.stderr,flush=True)
    result.check_returncode()
    guide(v)
    save([dict(path=p.relative_to(v).as_posix(),size=p.stat().st_size,sha256=sha(p),category=tag(p))
          for p in sorted(v.rglob('*')) if p.is_file()],v/'FILES.csv')
    check_links(v)
    seal(v)
    verify(v)
    reduced=r/('review_test_'+uuid.uuid4().hex[:6])
    shutil.copytree(v,reduced,ignore=shutil.ignore_patterns(*OPTIONAL))
    check_links(reduced)
    subprocess.run([sys.executable,'-B',str(reduced/'recompute.py')],check=True)
    v.rename(dest)
    verify(dest)
    entries=[dict(path=p.relative_to(dest).as_posix(),size=p.stat().st_size,sha256=sha(p)) for p in sorted(dest.rglob('*')) if p.is_file()]
    write(r/'review_receipt.json',dict(run_id=r.name,created=now(),reduced_test=True,files=entries))
    print('Sealed',dest,len(entries),sum(q['size'] for q in entries))

