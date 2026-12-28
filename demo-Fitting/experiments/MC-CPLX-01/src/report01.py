from stats01 import *
def fmt(v):
    if isinstance(v,(float,np.floating)):return f'{v:.6g}'
    return str(v)
def tab(head,rows):
    def line(r):return '| '+' | '.join(fmt(x).replace('|','&#124;') for x in r)+' |'
    return '\n'.join([line(head.split()),line(['---']*len(head.split())),*[line(r) for r in rows]])
def show(df,cols,head):return tab(head,df[cols.split()].itertuples(index=False,name=None))
def pivot(d,ix,keys,head):
    return show(d.pivot(index=ix.split(),columns='metric',values='mean').reset_index(),ix+' '+keys,head)
def report(R,Q):
    def q(k):return csv(Q/(k+'.csv'))
    m=read(R/'frozen.json')
    audit=read(R/'audit.json')
    choice=m['chosen']
    assert all(v['group']=='A4' for v in choice.values()),'This report discusses the frozen 4A/4B study only'
    def pair(k,scope='test'):
        v=q(k)
        return v[v.group.isin(['V1','A4'])&(v.scope==scope)]
    def both(v):return v[v.group.isin(['V1','A4'])]
    def test(k):return q(k).query('scope=="test"')
    score=q('summary_by_split')
    key=' '.join(MAIN)
    hdr='幅频/dB 相位/° 复数/% 时延/ps'
    dt=score[(score.scope=='test')&score.metric.isin(MAIN)]
    def tail(k):
        return show(both(dt[dt.metric==k]),'topology group mean median std p90 p95 p99 worst pooled outlier','拓扑 组 均值 中位 σ P90 P95 P99 最差 合并 异常数')
    s=q('training_summary').query("seed==42")
    ss=s[s.group=='A4'].copy()
    ss['delta_mag']=100*(ss.val_mag/ss.init_val_mag-1)
    pr=pair('v1_v2_comparison')
    ds=q('dataset_summary')
    band=pair('summary_by_band')
    st=q('stability_summary').query('scope=="All"')
    rows=[];sel=[];ab=[]
    for t in REG:
        v=pr[pr.topology==t].set_index('metric')
        rows.append([t,*[z for k in MAIN[:3] for z in [v.loc[k,'old'],v.loc[k,'new']]],v.loc['complex_pct','improvement_pct']])
        c=choice[t]
        sel.append([t,REG[t]['model'],'A4',c['epoch'],c['val_link_pass'],pair('v1_v2_comparison','test_Pass').query('topology==@t and metric=="link_complex_pct"').new.item(),'限域验证' if t=='CTLE-Path' else '优先验证'])
        for g,y in dt[dt.topology==t].groupby('group',sort=False):
            ab.append([t,g,*y.set_index('metric').loc[MAIN,'mean'],st[(st.topology==t)&(st.group==g)].stable_pct.item()])
    checks=pd.DataFrame(audit['checks'])
    details=[]
    for a in audit['checks']:
        t=a['topology']
        fields=' → '.join(k+' ('+u+')' for k,u in zip(a['order'],a['units']))
        details.append(f"""### {t} / {a['model']}

{fields}

- V1 系数 SHA256 为 {REG[t]['sha256']}。{REG[t]['count']} 个原系数全部允许更新。未发现额外系数盒约束。等效量继续使用原有指数和 sigmoid 映射。
- 先验从 results/forward/{t}/logs/{priorlog(t).name} 的 prior 读取，已核验日志 theta 与正式文件逐值相等。
- 所有 SI 边界、各组采样范围和固定量见 [input_schema.json](selected_models/{t}/input_schema.json)。训练中不改变电路输入。
- 非必需空值计数为 {json.dumps(a['optional_missing'])}。""")
    (Q/'input_audit.md').write_text(f"""# MC-CPLX-01 · 只读输入审计

核查通过。基准来自 E1-B-01 索引 {BID}。执行 E1 原审计、核对历史清单和 E1 审核包 SHA256。数据为 demo/dataset 的 ctle-2.5.1、4A 和 4B。真实 AC 二进制可解压，各数组 5000×1201，全有限，频率向量相同且严格递增。核对 dataset.csv、sample_index.csv、splits.csv、data_splits.npz、manifest、design、模板、网表和 values。以 sample_ids 中的完整 UID 关联参数、分组、数据划分与 OP，复核来源、行标与历史 identity。MOS 按 UID 和器件名联合去重，复核支路电流及输出压降。无关键文件缺失、LFS 指针、UID 重复或错位。四拓扑分别计算，未使用扩容数据或其他模型标签。

{show(ds,'topology n train val test pass_n theta steps db_error deg_error reconstruction','拓扑 n 训练 验证 历史测试 OP通过 系数 V1迭代 最大幅差/dB 最大圆周差/° 复数实现差')}

OP 标签只作分组。保留未通过样本。历史辅助元数据、region_label、未观测到的截止频率和 Path 第二辅助电流空字段未作为输入。原表已经采用 SI。Vdd 0.9 V、Vin/Vdc 0.5 V、CL 40 fF 固定。四个 netlist 与提取约定均使用差分输出除以差分输入，H_real+j H_imag，未做极性选择。

原训练先以训练 OP 对数尺度做岭回归（10⁻⁴），然后做全带 dB² 加 10⁻⁵ 先验偏移平方和，float64 阻尼 Gauss–Newton。SD、IND、RC 最多 65 步，Path 曾采用 0.04、0.005、0 平滑幅度的分段热启动。原先按验证集平均全带幅频 RMSE 选模，落在最小值 0.001 dB 内先取较少系数，再看核心段和尾部。本次从已收敛 V1 继续，全部组都用精确 dB，不重复 Path 初始平滑阶段。

"""+'\n\n'.join(details)+'\n','utf8')
    protocol=f"""# 选择协议与时间顺序

在 {read(R/'lock.json')['at']} 锁定训练、损失、停止规则和代码摘要，详见 [lock.json](lock.json)。在 {m['time']} 冻结验证选择，随后于 {read(R/'scored.json')['at']} 完成正式评价。以上为机器 UTC 记录，阶段之间可能有时间间隔，训练耗时用单调计时记录。预检单独复现 V1。V2 的测试指标未用于分类、训练或选择。

- 训练仅取 4000 条原始 Train。A0–A5 全部从同一拓扑 V1 初始化。每次 LM 更新覆盖全部 1201 点，固定顺序分块累加，chunk=1000。确定性算法，无随机采样，主种子 42，A2 种子 43 独立重复。重复不增加 UID 数。
- 第 0 轮只作参照。每组在更新后的检查点中，先要求 Train/Val 输出有限、τ 正、基础分母 Hurwitz。对二次项要求系数正，对三次项再要求 d1·d2>d0·d3。V1 正值映射和拓扑保持。验证全带平均幅频 RMSE 不高于 V1 的 110%。若全部超限保留该组研究点，不能冒充合格。另以 105%、120% 重新选轮并重排。
- 主排序为验证 OP Pass 的 1–60 GHz 逐设计复数 NRMSE 均值升序。相等时依次比较 OP Pass 相位、全体复数 P95、P99、Worst、轮次与组名。主候选来自 A1–A5，需超过 V1 和 A0 才推荐。最终用 5000 条根检查、梯度和重载作交付核验。历史测试只用于描述。
- 若验证主指标仍高于 1%，按主选权重额外做 W1，三项数据损失均按全带与通信段各 50% 独立归一，正则只计一次。预先规定不参加主排名。5%、10%、20% 和 1% 均为本研究的对照规则。
- 逐轮 history 中 gradient_norm 是产生本轮更新的上一步梯度范数，首行的 0 表示未执行更新。learning_rate 为 LM 试步系数，实际步长由 damping 和回退次数决定。attempts 为线性求解尝试数。L_mag、L_phase、L_complex、L_regularization 是未归一值，L_total 已归一。时间含每轮统计及前序记录开销。"""
    (Q/'model_selection_protocol.md').write_text(protocol+'\n','utf8')
    g=q('gradient_validation')
    dec=pair('complex_error_decomposition')
    diag=pair('diagnostics')
    case=pair('case_comparison')
    cases=case[case.sample_id.isin(['MP_4B_001097','MP_4A_000653'])]
    txt=[f"""# MC-CPLX-01 · 四拓扑 Model C 幅相联合拟合

**{R.name}**　24 组主消融、4 组确定性复跑、2 组加权对照。A4 在四个拓扑上均胜出。IND 收益最大，Path 的低频群时延仍有风险。

### 表一　V1 → V2 全带均值

{tab('拓扑 V1幅/dB V2幅/dB V1相/° V2相/° V1复/% V2复/% 复数改善/%',rows)}

### 表二　消融全表

{tab('拓扑 组 '+hdr+' 稳定率/%',ab)}

表一与表二使用各 500 个历史开发测试样本，含 OP Fail，100 kHz–100 GHz，逐设计等权。稳定率使用各 5000 个输入。幅频、相位和群时延为 RMSE，复数为 NRMSE。

### 表三　由验证集选定的 V2

{tab('拓扑 原架构 组 轮次 验证主指标/% 测试同口径/% M3建议',sel)}

主指标限定 OP Pass、1–60 GHz。所有模型仅作候选，V1 默认不变。可直接查看[选择协议](model_selection_protocol.md)、[模型接口](model_contract.md)、[输入审计](input_audit.md)。

![全带误差](figures/overview.png)

## 1. 实验背景与研究目标

面向可微接收机设计，需要预测保留极性和非最小相位零点的复数传递函数。研究重点是冻结结构下的幅相取舍，以及继续优化、显式相位和复数监督分别带来的影响。本轮只做正向模型。没有运行 Spectre、OCEAN、通信仿真、逆向优化或神经网络训练。

## 2. 原始 Model C 结构

复用原 sd.devices、sd.poly、sd.tau 以及 three.parts、three.poly。电流密度、沟道长度、压降、器件边缘和短沟道特征通过原来的正值及比例变换得到等效跨导、电导、寄生、转移量及时间常数。SD C8 有 68 个系数，IND、RC、Path C6 各有 91、91、168 个。没有共享系数或增加阶数。IND 含 RL+sL，RC 含 sCLF/(1+sRLFCLF) 支路，Path 保留反向主路、辅助低通、共享负载反馈。输入维度依次为 6、7、8、11。

## 3. E1-B-01 历史结果复现

对 20000 条完整 UID 重新求 V1，逐条比较四项指标，并核对测试 OP Pass 通信段。逐拓扑历史值及差异见[回归表](historical_regression.csv)。重建复数响应与 E1 实现的最大差 {ds.reconstruction.max():.3g}，各组均值最大绝对差 {q('historical_regression').delta.abs().max():.3g}（各自单位）。V1 始终只读。

## 4. 数据完整性及训练集划分

{show(checks,'topology n op_pass difficult cut','拓扑 总数 OP通过 Difficult C0阈值/dB')}

严格沿用 seed 42 的 Stage 4A 和 4B 分配，分别贡献 800/100/100、3200/400/400。每拓扑各 4000 训练、500 验证、500 历史测试。14713 个 OP Pass 和 5287 个 OP Fail 全部保留。这些数据曾用于研究，不能视为新盲测。四拓扑之间不做跨电路 UID 配对。

## 5. 复数传递函数计算方法

s=j2πf，f 单位 Hz。H=N(s)/[D(s)(1+sτ)]。SD 的 N、D 各二阶，完整分母三阶。其他三个拓扑的 N、D 各三阶，完整分母四阶。按升幂保存，用 Horner 计算。主路符号及附加极点只计算一次，推理输入仅为设计参数和频率。实部、虚部直接来自解析式。用 Spectre 实部加 j 倍虚部构造监督，核对保存的 dB 和相位。没有对齐参考、翻转极性或拟合自由延迟。

## 6. 幅频、相频及复数损失函数

令 p 和 r 为预测和参考，频点等权。每条设计分别计算，再跨设计取均值。

- M 为 [20log₁₀(|p|/|r|)]² 的均值。未平滑或删除难点。
- P 为单位复向量差模平方的加权均值，等于 2(1−cos Δφ) 的加权均值。角度用弧度。频点权重为 |r|²/(|r|²+0.0001·峰值²)，每条独立归一，低于参考峰值 40 dB 时权重低于一半。没有用预测误差决定权重。最小允许非零模 10⁻¹⁵，越界拒绝整步。全部已评模型没有 ≥170° 的相位差，未见反极性驻点。
- C 为 Σ|p−r|²/(Σ|r|²+10⁻³⁰)。常数仅防除零，最小参考模为 {ds.min_reference.min():.4g}，分母远大于该值。归一化后每个电路等权，不按总增益分配训练权重。
- 总目标为 (M+R)/0.1² + αP/(π/180)² + βC/0.01²。相位显式或通过复数向量进入更新。不同组总损失不能直接排名。

## 7. 正则化及物理约束

R=10⁻⁵ Σ(θ−θ₀)²。θ₀ 为原 OP 初始化先验，V1 只作为起点。M 和 R 同时放大 100 倍，保持原相对强度。未使用样本级校正。训练前检查单位、边界和所有系数掩码。每个更新候选检查训练输出及 Hurwitz 条件，已接受轮同时检查验证集。没有进行事后根修正。

## 8. 消融实验配置

|组|α|β|用途|
|---|---|---|---|
|V1|—|—|不更新|
|A0|0|0|继续原幅频目标|
|A1|0.1|0|弱圆周相位|
|A2|1|0|等尺度相位|
|A3|10|0|强相位|
|A4|0|1|幅频加复数|
|A5|1|1|显式相位与复数同时加入|
|W1|0|1|仅 SD、IND，独立频段加权|

主实验不训练群时延。四组 A2 独立复跑，种子 42 与 43 的系数轨迹和验证主指标最大差均为 0。确定性来源为全批量、固定分块顺序、同一 V1 起点与确定性算子。每个 UID 只计一次。CPU、GPU 共 56 项真实小样本检查通过。首次末尾合成近零测试设备混用，修正后整套重跑通过。

## 9. 优化器与收敛情况

沿用双精度阻尼 Gauss–Newton。自动微分给出多项式系数对 θ 的导数，复数对数导数的实部和虚部分别描述径向与切向变化。加入幅度、相位及复数残差对应的正规方程，再累加原正则，未显式构造全频点对全部 θ 的大矩阵。每步最多回退 14 次，阻尼起始 0.001，成功乘 0.35，失败乘 6。最多 65 步，未归一目标下降低于 10⁻¹⁰ 停止。全部 30 次以该条件停止，不能由此证明全局最优。每次的迭代数与秒数见 [training_summary.csv](training_summary.csv)。

{show(ss,'topology epoch epochs seconds val_link_pass last_link min_val_epoch','拓扑 入选轮 总轮数 秒 选中主指标/% 末轮主指标/% 最小验证总损失轮')}

## 10. Train / Validation 曲线分析

下表为选中轮次的全带均值。

{pivot(both(score[score.metric.isin(MAIN)]),'topology group scope',key,'拓扑 组 数据 '+hdr)}

训练误差收敛后主指标可能回升。SD 和 IND 的 A4 末轮主指标较选中轮分别上升约 0.00004 和 0.00032 个百分点，RC 与 Path 也很小。Path 验证总目标第 2 轮最低，选中轮至末轮从 4.116 回升到 4.123，且复数训练与验证均值差约 0.148 个百分点，存在尾部敏感和局部过拟合风险。其余三组没有持续性大幅验证反弹的明显证据。目标下降仅说明 LM 接受步骤降低了训练目标。

![Path 训练轨迹](figures/CTLE-Path/fit_A4.png)
"""]
    op=both(q('summary_by_op'))
    sub=pair('summary_regular_difficult_full')
    gcheck=g.groupby(['topology','group']).scaled_error.agg(['max','size']).reset_index()
    txt.append(f"""## 11. 四拓扑幅频预测结果

以下四表为历史测试集逐设计统计，σ 为总体标准差。异常为组内 IQR 或 MAD 上尾并集。合并 RMSE 对所有点的平方误差先平均，合并复数 NRMSE 按总残差与总参考能量之比开方。幅频单位 dB。

{tail('mag_rmse')}

四种 A4 均付出幅频代价，测试集依次增加 4.93%、10.00%、6.32%、1.51%。保护线适用于验证集。Path 的均值差 95% 配对区间跨零。峰频按原网格，峰后首次下降 3 dB 的交点在相邻频率间按 dB 线性插值，任一方未跨越时只在该项统计中排除并记录 n。[辅助指标](summary_by_split.csv)还包括 MAE、峰频差及截止频率差。

## 12. 四拓扑相频预测结果

采用 arg(p·conj(r)) 圆周相位差，单位度，避免跨越 ±π 的假跳变。

{tail('phase_rmse')}

{show(diag,'topology group phase28 positive28_pct interp_bias slope_ps r2 tau28','拓扑 组 近28G偏差/° 正差/% 插值偏差/° 等效延迟/ps R²中位 附加极点相位中位/°')}

近 28 GHz 指 27.8612116863 GHz。1–60 GHz 上展开每条曲线的相位残差，估计相对角频率的线性负斜率，表中取中位数。IND 的正差比例从 97.6% 降到 48.4%，等效延迟从 −0.190 到 +0.013 ps，偏差明显减弱，个体残差仍存在。SD 附加极点相位中位从 −4.315° 到 −4.025°，仍不可省略。没有把斜率反馈到模型。

## 13. 四拓扑复数预测结果

复数 NRMSE 为 √(Σ|p−r|²/Σ|r|²)，本表乘 100。实部和虚部分别用整条参考总能量归一化。

{tail('complex_pct')}

下表为同一 UID 的旧减新。对 500 条设计按配对差有放回抽样 2000 次，给出均值百分位区间，单位百分点。训练复跑未扩充样本量。

{show(pr[pr.metric=='complex_pct'],'topology mean_improvement median_improvement better_pct worse_pct large_worse ci_lo ci_hi','拓扑 均值差 中位差 变好/% 变差/% 明显退化数 95%下限 95%上限')}

四个区间均为正。Path 的 P99 从 3.081% 增至 3.267%，最差仍达 29.4%。典型设计的进步不能代表整个尾部。[配对明细](paired_improvement.csv)含 V1 与 A0 两种参照、所有主要组和 W1。

逐点拆为 (|p|−|r|)² + 4|p||r|sin²(Δφ/2)，并对照直接计算的平方和。合并占比按全部误差能量加权，样本占比先按设计归一再平均。

{show(dec,'topology group amplitude_sse phase_sse phase_share sample_phase_share phase_dominant','拓扑 组 幅度平方和 相位平方和 合并相位占比 相位占比均值 相位主导数')}

SD、IND、RC 的幅度平方和略有增加，相位平方和大幅下降。IND 的相位项从 102.12 到 8.40，RC 从 30.69 到 4.40。Path 两项均下降。线性幅值平方和、dB 误差与按设计归一的 NRMSE 各自权重不同。

## 14. 群时延预测结果

分别展开两条曲线弧度相位，以非均匀 ω 网格三点求导，边界二阶，取负并换算 ps。先求导再取频段。全量无相邻圆周步进 ≥90° 或模长低于 10⁻⁸，100 kHz 实部极性全部一致。

{tail('delay_rmse')}

Path 的全带均值上升 14.22%，56% 的样本改善，34 条明显变差。旧减新均值的 95% 配对区间约 [−21.77, 0.24] ps，方向存在不确定性。采用解析模型导数 Re(D′/D−N′/N)，完整分母含 τ，A4 均值为 62.267 ps，双方隔点重算为 62.457 ps。大误差难以只用差分实现解释。参考端边界求导和原网格分辨率仍是限制。

以参考曲线峰值决定有效点。Path 测试集的 −30、−40、−50 dB 结果依次为 V1 的 35.76、45.85、54.52 ps 和 A4 的 37.80、48.95、62.27 ps。被排除频点和设计数见[掩码敏感性](mask_sensitivity.csv)。全带均值没有使用掩码。

## 15. 分频段预测结果

low 为 100 kHz–1 GHz，mid 为 1–10 GHz，core 为 10–40 GHz，high 为 40–100 GHz，link 为 1–60 GHz。按网格闭区间等权。near28 为最近网格单点，单点 RMSE 即绝对差。详见[完整频段表](summary_by_band.csv)。

{pivot(band[band.band.isin(BANDS[:7])],'topology group band',key,'拓扑 组 频段 '+hdr)}

在相邻两个原始频点间按 Hz 对双方的实部与虚部分别插值到 28 GHz。另直接计算模型精确 28 GHz 与插值参考对比。该参考未在精确频率单独仿真。

{pivot(pair('summary_by_split'),'topology group','complex28_pct interp28_pct pred28_pct_vs_interp interp28_mag interp28_phase','拓扑 组 最近点/% 双方插值/% 模型直算/% 插值幅差/dB 插值相差/°')}

IND 高频复数误差由 7.591% 下降至 2.024%。RC 由 4.712% 降至 1.756%，但低频幅频均值从 0.02314 增至 0.02453 dB。SD 的 1–60 GHz 复数误差降至 0.994%。Path 这一段群时延降至 0.106 ps。

## 16. Regular / Difficult / Full

训练 C0 五折折外误差 P90 作阈值。训练按折外结果分类，验证与测试用原全训练 C0，严格超过阈值为困难。沿用冻结标签，所有对照用同一 UID。

{pivot(sub,'topology group category n',key,'拓扑 组 分类 n '+hdr)}

## 17. OP Pass / OP Fail

{pivot(op[op.scope.isin(['test_Pass','test_Fail'])],'topology group scope n',key,'拓扑 组 OP分组 n '+hdr)}

OP Pass 测试的通信频段复数均值四组均改善。OP 与器件尺寸及偏置同时变化，仅作条件分层。按划分、难度与 OP 的交叉统计见[完整分层表](summary_regular_difficult_full.csv)。

## 18. 极端异常样本专项分析

上尾判据为 Q3+1.5 IQR 或 0.67449·(x−中位数)/MAD>3.5。明显退化要求超过旧值 1.5 倍，且差额分别超过 0.05 dB、1°、1 个百分点或 1 ps。另标识超过 V1 同组最大值或贡献至少 25% 指标平方和的极端点。均只作诊断。表中留一均值均来自同一历史测试集。

{show(cases,'sample_id group numeric_op_pass boundary_margin mag_rmse phase_rmse complex_pct delay_rmse complex_pct_loo delay_rmse_loo complex_pct_share raw_share','样本 组 OP 边界裕量 '+hdr+' 去一复/% 去一时延/ps 归一平方占比 原始能量占比')}

- MP_4B_001097 的负载压降约 0.841 V，OP Fail。V1 到 A4 虽有进步，仍占 A4 复数 NRMSE 平方和 64.38%，只占原始复数 SSE 1.21%。该样本属于高压降困难区。
- MP_4A_000653 的最大时延误差在 100 kHz，距分组边界最近约为区间宽度 0.75%。全带均值去掉该例从 62.27 降至 42.66 ps。其衰减常数约 384 UI，变化很小。主辅抵消处微小相位误差会被低频求导放大，不能仅凭慢极点解释恶化。
- 历史抵消比低于 0.1 的 9 个测试设计，时延均值 1876 → 2304 ps，而复数误差 1.563% → 1.191%。全体中 OP Pass 的 MP_4A_000300 也从 9941 升至 13557 ps，MP_4B_003303 从 6463 升至 10007 ps。OP 筛选不足以解决抵消问题。
- 超过旧测试极值的还有 IND_4A_000207、IND_4B_000980 的幅频（约 0.214、0.225 dB，均为低压降、接近参数边界），IND_4A_000243 的时延（0.242 → 0.947 ps）和 RC 的 ARC_4B_001965（1.610 → 2.164 ps，OP Fail）。全量 SD_4B_003580 在高压降 0.829 V 条件下幅频从 0.609 增至 0.681 dB。新极值包含旧困难设计进一步退化。四个 A4 均未超过相应 V1 的全带复数最差值。
- 后续应单列低压降、高压降和抵消区域，增加独立边界样本，重点测低频相位斜率。未经复验不建议单纯加大群时延损失。

[病例全组比较](case_comparison.csv)含原参数、边界裕量、逐项留一和根信息。裕量取所有输入与最近上下界的相对距离最小值。[贡献汇总](outlier_summary.csv)分别计算 Top 1/5/10 归一和原始贡献，各自独立排序。[最差样本](worst_samples.csv)列出逐指标头十例。

![Path 低频案例](figures/CTLE-Path/MP_4A_000653.png)
""")
    txt.append(f"""## 19. 物理系数变化分析

{show(ss,'topology shift_v1 shift_prior delta_mag','拓扑 与V1距离 与OP先验距离 验证幅频上升/%')}

各系数的欧氏偏移见[系数变化](parameter_changes.csv)。在相同 5000 个输入上计算器件量比值，主路 gm 中位比均在 0.997–1.001，变化主要体现在动态项。IND 的 τ 中位比为 1.532、转移项为 1.147，附加极点相位贡献增大，与正偏差减弱一致。RC 的 τ 中位比约 1.198。Path 等效 db 项中位比约 0.782。多个系数同时变化，不能由此推断真实器件寄生。[器件量分布](device_changes.csv)列出 P05 与 P95。

## 20. 极点零点与稳定性

{show(both(st),'topology group stable rhp_poles rhp_zeros min_damping pairs high conjugate ui_median ui_p95 ui_max','拓扑 组 稳定数 右半极点 右半零点 最小ζ 近消数 超高频数 有共轭极点数 衰减中位/UI P95/UI 最大/UI')}

30 套组与拓扑组合共 15 万次检查均稳定、严格真有理、τ 有限且正。根以 10 GHz 归一化求伴随矩阵特征值，再用 1 GHz 尺度分离 τ 交叉检查。最大归一残差 {st.root_res.max():.3g}，相对根差 {st.root_diff.max():.3g}。无 |ζ|<10⁻⁴ 的近虚轴极点。以相对间距 <0.001 标记近消，极点模超过 2π·1 THz 标记超高频。右半平面零点是非最小相位特征，未消除。超带宽极点的真实性仍不确定。

IND 仍有大量共轭极点，最小阻尼约 0.138，需检查谐振邻域。RC 以 V1 近消的 26 个测试样本固定比较，复数误差从 0.943% 降至 0.631%。最慢衰减时间 1/|最大极点实部|，乘 56×10⁹ 得 UI。Path 中位约 273 UI，最大约 712 UI，需为后续时域稳态预留足够历史。样本内稳定不等于整个连续域的稳定证明。

## 21. 梯度正确性与可微性

{show(gcheck[gcheck.group=='A4'],'topology size max','拓扑 对照项 最大缩放差')}

每拓扑在验证集中取常规、困难、近边界和 OP Pass 代表点。输入按相对 10⁻⁵ 中心差分，受合法边界距离的 40% 限制。比较实部、虚部、dB 的七频均值及每个传函系数。输入对数导数对传函系数另按该系数绝对值归一。每个 θ 用 10⁻⁶·max(1,|θ|) 扰动，逐样本全频验证对应目标含正则，V1 验证 A5。差值除以 max(1,|自动微分|)。共 {len(g)} 项，最大差 {g.scaled_error.max():.3g}，无非有限或整项梯度消失。单样本最大系数梯度约 {g.auto.abs().max():.3g}，需注意尺度，未据此推断真实电路灵敏度。独立重载与批量对照均通过。

## 22. 各损失权重消融分析

![各组相对 V1 的变化](figures/ablation.png)

{show(s,'topology group epoch epochs seconds val_mag val_phase val_complex_pct val_link_pass accepted','拓扑 组 选轮 迭代 秒 验证幅/dB 验证相/° 全带复/% 主指标/% 过保护线')}

- A0 的测试复数均值与 V1 的绝对差均不到 0.001 个百分点。新增监督提供了主要改善。A1 的弱显式相位项已经对四个拓扑有效。
- A3 进一步压低相位，但四组都越过 10% 幅频保护线。只看显式相位组 A1–A3，主保护线下 A2 在四个拓扑都优于 A1 的验证主指标。若收紧到 5%，IND 与 RC 更适合 A1。
- A4 在验证主指标上优于 A2 和 A5。A5 对若干拓扑全带相位更好，SD、IND、RC 测试复数均值也略优于 A4，但差距很小，不能用这些测试差异改选。相位监督有重叠，未见三项联合的稳定额外优势。
- W1 把 SD 主指标从 1.006% 降至 0.968%，IND 从 1.083% 降至 1.046%。IND 的幅频已超主线。SD W1 值得后续独立研究。W1 按事先约定不改变主实验推荐。

## 23. V1 与 V2 综合对比

IND、RC、SD、Path 的复数均值相对降幅约为 61.6%、49.1%、29.4%、15.9%。相位改善覆盖率分别为 97.2%、89.8%、75.0%、73.4%。A4 的优势跨越大多数样本，但幅频均值四组均有代价。原物理结构足以明显降低当前域内的复数误差。Path 仍有高压降、低频抵消和长尾瓶颈，不能据此声称已达到该结构的理论精度上限。

## 24. 四拓扑最终候选选择

{show(q('validation_selection').query('selected'),'topology guard group epoch val_mag val_link_pass eligible','拓扑 幅频倍数 候选 轮次 验证幅/dB 主指标/% 合格')}

四组均满足 10% 验证幅频保护并胜过 V1 和 A0。四份独立候选见[选定模型目录](selected_models/registry.json)。A4 的 α=0、β=1，利用复数差对相位提供监督，没有独立圆周损失项。只要任务以幅频为首要目标，V1 仍是重要对照。Path 在未处理低频风险前建议继续保留 V1 做并行对照。

## 25. 后续 M3 接入兼容性

推荐以 IND、RC、SD 的 A4 优先开展独立链路对照，Path A4 限域试验。接口已提供升幂系数、批量与输入自动微分，需注意 τ 只计一次、统一时间尺度、保留非最小相位以及处理长尾。使用显式版本和运行编号，详见[接入说明](model_contract.md)。本实验没有接入 M3。

## 26. 当前局限性及下一步建议

验证主指标强调 OP Pass 与通信频段，结果会受目标和保护线影响。重复试验只验证确定性，未评估不同初始化的局部最优。建议先预留新的独立样本，复查 IND 谐振及 RC 高频，再针对 Path 区分高压降工作区和低频抵消，验证参考相位与慢动态。若误差仍集中在这些区域，可在下一轮对等效寄生或路径耦合结构做单独研究。Vector Fitting 可作为将来的逐样本精度对照，目前没有证据要求替换现有结构。本轮没有测量眼高、眼宽、BER、瞬态、非线性或芯片性能，不能从 AC 改善推断它们的变化。

### 图表导航
""")
    for t in REG:
        links=[(name,name) for name in ['tradeoff','cdf','pairs','groups','bands','physics']]+[('fit_'+k,k+' 训练') for k in s[s.topology==t].group]
        txt.append('**'+t+'**　'+' · '.join(f'[{lab}](figures/{t}/{k}.png)' for k,lab in links))
    ix=q('representative_index')
    txt.append(tab('拓扑 划分 选择理由 六联图',[[v.topology,v.split,v.reason,f'[{v.sample_id}](figures/{v.topology}/{v.sample_id}.png)'] for v in ix.itertuples()]))
    md='\n\n'.join(txt)+'\n'
    (Q/'report.md').write_text(md,'utf8')
    import markdown
    html=markdown.markdown(md,extensions=['tables','sane_lists','toc'])
    css="""body{max-width:1210px;margin:50px auto;padding:0 3%;font:16px/1.8 'Microsoft YaHei',sans-serif;color:#203848}h1,h2{color:#123d5d}h2{border-top:2px solid #c8dfe8;margin-top:2em;padding-top:.9em}table{display:block;max-width:100%;overflow:auto;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}td,th{text-align:right;white-space:nowrap;padding:6px 11px;border-bottom:1px solid #e0eaf1}th{background:#144361;color:white}tr:nth-child(even){background:#f0f6f9}a{color:#007470}img{max-width:100%;height:auto}"""
    (Q/'report.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>MC-CPLX-01 联合拟合</title><style>'+css+'</style><body>'+html+'</body></html>','utf8')
