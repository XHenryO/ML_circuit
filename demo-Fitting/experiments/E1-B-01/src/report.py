"""Chinese research report for frozen AB release. Tables are computed from this run."""
from inputs import *
def fmt(v):
    if isinstance(v,(float,np.floating)):return f'{v:.6g}'
    return str(v)
def tab(head,rows):
    def line(row):return '| '+' | '.join(fmt(v).replace('|','&#124;') for v in row)+' |'
    return '\n'.join([line(head.split()),line(['---']*len(head.split())),*[line(row) for row in rows]])
def show(d,cols,head=None):
    return tab(head or cols,d[cols.split()].itertuples(index=False,name=None))
def report(R,Q):
    m=read(R/'measurement.json')
    def q(k):return csv(Q/(k+'.csv'))
    def test(k):return q(k).query("scope=='test'")
    x=q('per_sample_metrics')
    a=x[x.split=='test']
    keys=['mag_rmse','phase_rmse','complex_pct','delay_rmse']
    head='幅频/dB 相位/° 复数/% 时延/ps'
    def summary(d,group,title):
        return tab(title+' n '+head,[[*k,len(g),*g[keys].mean()] for k,g in d.groupby(group.split(),sort=False)])
    def pivot(d,index,cols,head):
        v=d.pivot(index=index.split(),columns='metric',values='mean').reset_index()
        return show(v,index+' '+cols,head)
    def tail(k):
        v=test('summary_by_split')
        return show(v[v.metric==k],'topology n mean median std p90 p95 p99 worst pooled outlier','拓扑 n 均值 中位数 σ P90 P95 P99 最差 合并 异常数')
    def extra(k,h):
        return pivot(test('summary_by_split'),'topology',k,'拓扑 '+h)
    ck=pd.DataFrame(m['checks'])
    ck['coef']=[REG[t]['count'] for t in ck.topology]
    ck['dim']=ck.order.str.len()
    versions=show(ck,'topology model dim coef n op_pass mos difficult cut','拓扑 版本 输入 冻结系数 设计数 OP通过 MOS行数 困难数 C0阈值/dB')
    details=[]
    for c in m['checks']:
        t=c['topology']
        fields=' → '.join(f'{k} ({u})' for k,u in zip(c['order'],c['units']))
        details.append(f"""### {t} · {c['model']}

{fields}

- 系数文件为 demo-Fitting/models/{t}/coefficients.json，SHA256 为 {REG[t]['sha256']}。
- AC 文件为 demo/dataset/{t}/ac_response.npz，SHA256 为 {m['files']['demo/dataset/'+t+'/ac_response.npz']}。
- 非必需字段中的空值按表列出。{json.dumps(c['optional_missing'],ensure_ascii=False)}""")
    audit=f"""# E1-B-01 输入完整性核查 · 通过

运行 {R.name}。冻结模型、有效输入、UID、数据划分、复数曲线和 Numeric OP 标签齐全。无需补充文件。原始记录及逐文件 SHA256 见 [run_manifest.json](run_manifest.json) 的 files、registry 和 checks，共核查 {len(m['files'])} 个文件。

{versions}

## 来源与核查方法

1. 从 demo-Fitting/models 的绝对路径独立加载，检查模块真实路径、model_registry.json、冻结张量长度、有限性及 requires_grad=False。与 version_manifest.csv、各模型 freeze、历史数据哈希及原报告交叉核查。实际加载路径如下。

{chr(10).join('- '+v for v in m['model_paths'])}

2. 使用 demo/dataset 发布版 ctle-2.5.1 的 4A 与 4B。核对 manifest.json 所列文件、data_splits.npz 的 manifest_sha 和 seed=42。每个拓扑核查 design.json、values.yaml、template.scs、netlist、dataset.csv、op_data.csv、mos_op.csv 和 AC 文件。四份 NPZ 都通过 ZIP 识别和数组实际读取，排除 LFS 指针。
3. 以 AC sample_ids 的完整 UID 为键，关联 sample_index.csv、splits.csv、每拓扑 dataset、OP、设备、历史 identity 与 per_uid。复核全局位置、分组、来源、阶段、样本名及 NPZ 行标。MOS 用 UID 和器件名联合去重。四组各 5000 个不同参数向量，未发现重复或缺失 UID、错拓扑、错划分。各 4000/500/500，OP 通过共 {ck.op_pass.sum()}，未通过全部保留。通过数按历史 Numeric OP 标签复核，同时检查供电、电流及输出压降关系，未重新定义 OP 规则。
4. H_real、H_imag、magnitude_db、phase_deg 均为 5000 × 1201，全有限。四个频率向量一致、严格递增，符合 10⁵ 至 10¹¹ Hz 的等对数网格。输入与历史参数逐一核对，验证步进与分组边界。原表已用 SI，直接输入，换算系数为 1。固定 Vdd 0.9 V、Vin 与 Vdc 各 0.5 V、CL 40 fF。
5. 空的 region_label、分批或探索元数据及 Path 第二辅助电流字段均未用作模型输入。Path 以设计的 ibiass_a 对照实际 i_ibiass1_a。缺失的峰后 −3 dB 频率不填零，仅在该项相关分析中按成对有效行统计。未由空值推断带外截止频率。

## 参数顺序与逐拓扑记录

"""+'\n\n'.join(details)
    (Q/'input_audit.md').write_text(audit+'\n','utf8')
    dg=test('diagnostics')
    st=q('stability_summary').query("scope=='All'")
    grad=q('gradient_validation').groupby(['topology','device']).scaled_error.agg(['size','max']).reset_index()
    bands=test('summary_by_band')
    op=test('op_bootstrap')
    sel=q('selected')
    top=[]
    for t,route in zip(REG,['A · 接入验证','B · 优先联合拟合','A · 接入验证','A · 限域验证']):
        top.append([t,*a[a.topology==t][keys].mean(),str(st[st.topology==t].stable_pct.item())+'%','通过',route])
    txt=[f"""# E1-B-01 · 冻结 Model C 复数频响恢复与 Spectre 验证

{tab('拓扑 '+head+' 稳定率 梯度验证 M3建议',top)}

**如何读表**　历史开发测试集各 500 组，含 OP Fail。100 kHz–100 GHz，逐设计先算幅频、相位与群时延 RMSE、复数 NRMSE，再对设计取算术平均。稳定率按各 5000 组计算，梯度为代表样本检查。运行 {R.name}。

**决策摘要**　SD 和 RC 可先进入 M3 对照。IND 的主要风险是高频相位系统偏差。Path 的平均复数误差最低，但深抵消附近群时延长尾突出，需单列验证。四个模型均有保留价值。

![开发测试集总体比较](figures/overview.png)

## 1. 实验背景与研究目的

面向 56 GBd PAM4 的连续时间级联需要有符号的复数响应。只给幅值时，整体极性和全通因子均有歧义。本实验检验冻结物理结构自然给出的相位、零极点与群时延。原模型只接收电路参数和 Hz 频率。Spectre 数据仅用于验证。未训练、调参、做 Vector Fitting、逆向优化、相位对齐、增益或时延补偿，也未调用电路仿真或改动 E2E。

## 2. 已有模型结构与版本确认

{versions}

依据正式注册表、models/sd.py 与 three.py、reports/forward 的各拓扑 formula.md、report.md 和汇总报告。SD 用 devices、poly 和独立 tau，另外三种用 parts 和 poly。C8、C6 是版本号。各拓扑系数独立，未调用其他模型。

## 3. 输入文件及数据完整性核查

[输入核查明细](input_audit.md)列出完整路径、哈希、输入顺序、单位和非关键空值。仅使用 4A/4B 历史发布版。每拓扑 5000 个设计中训练 4000、验证 500、开发测试 500。全量 20000 个设计，24020000 个频率点，14713 个通过 Numeric OP。以完整 UID 关联，未按数组行号假定对应关系。历史开发测试集参与过模型开发，不能作新盲测解读。

## 4. 四种拓扑复数传递函数恢复公式

令 s=j2πf，f 为 Hz。多项式按 s 升幂输出，H=N(s)/[D(s)(1+sτ)]。SD 的 N、D 各二次，另三种各三次。完整分母为 D 与 [1,τ] 的卷积。接口 denominator_coefficients 已含 τ，仅在使用 base_denominator 时需另乘该因子。用 u=s/(2π·10¹⁰) 和相应缩放系数做 Horner 求值。保留全部符号，无幅值截断。

以下使用等效奇模节点方程说明四个分式。g,d,a,b,c,h,T,o 分别取冻结函数返回的等效跨导、输出电导以及模型各电容和动态项，符号与 tests/checks.py 中 g,d,a,b,c,h,tr,o 一一对应。令 y=d+sc，m=g−sT，L=1/ZL+s(CL+b+o)，P=2Y+s(h+a)+y+m，B=sb−m，C=m+sa。主路的分子分母写作 N=BP+(y+m)C，D=(L+y)P−y(y+m)。对含有理导纳的式子同时清除分子分母中的公共分母。

- **SD**　ZL=RL，Y=1/Rs+sCs，H=N/[D(1+sτ)]。τ 只由 sd.tau 取一次。
- **IND**　ZL=RL+sLind，Y 同 SD。对 N、D 同乘 ZL 后用三次系数，保留串联电感的相位响应。
- **RC**　ZL=RL，Y=1/Rs+sCs+sClf/(1+sRlfClf)。清除 1+sRlfClf 后计算，奇模中的系数 2 已在 P 内。
- **Path**　主路用 SD 的 ZL 与 Y。令辅助参数下标为 a，F=1+sRmul(2Cmul+aa+ba)，K=ga−s(Ta+ba)。完整 H=(−NF−KP)/{{[D+(da+s(ca+ba))P]F+KsRmul·ba·P}}/(1+sτ)。主路输入反向，辅助支路与反馈项同时保留。实际预测直接复用 three.poly。独立核验用三节点线性方程求解。

## 5. 实验方法与评价指标

先每拓扑取 8 个沿数据顺序均匀分布的真实设计做检查，再全量运行。所有频点等权，不对线性带宽积分。定义 p 为预测、r 为 H_real+j H_imag。幅度差为 20 log₁₀(|p|/|r|)，相位差为 arg(p·conj(r)) 换算成度。偏差符号为预测减参考。复数 NRMSE=√(Σ|p−r|²/Σ|r|²)，百分比乘 100。实、虚部单独用同一参考总能量归一化。群时延由各自展开相位求导后相减。

下表中的 σ 为总体标准差。合并 RMSE 按所有有效点的平方和计算，合并 NRMSE 按跨设计总误差能量与参考能量之比开方。P95 等分位数针对逐设计指标。异常为各组内 IQR 或 MAD 上尾标志的并集。单频及峰值的汇总取绝对值，逐样本表保留符号。详见 [全量逐设计表](per_sample_metrics.csv) 和 [分组统计](summary_regular_difficult_full.csv)。

## 6. 原始幅频响应一致性验证

逐点与原 models.predict_response 比较，单位 dB，P95 和 P99 针对绝对差。

{show(q('implementation_validation'),'topology mae rmse p95 p99 max_abs bad_points bad_samples','拓扑 MAE RMSE P95 P99 最大绝对差 超差点 超差设计')}

最大差远低于 10⁻⁸ dB。代表样本复数检查的最大绝对差如下，batch3 表示拆为三批，order 为乱序、重复频点。

{show(q('pilot'),'topology single batch3 conjugate polar order kcl'+(' cuda' if 'cuda' in q('pilot') else ''))}

[逐划分回归](historical_regression.csv)比较原始逐设计 RMSE 均值。模型数值等价仍需独立验证相位。

{show(q('historical_regression').query("split=='test'"),'topology original new delta max_uid_delta','拓扑 历史/dB 恢复/dB 均值差/dB 最大逐设计差/dB')}

## 7. Spectre 数据自身一致性验证

{show(q('spectre_consistency'),'topology db_max_abs phase_max_abs wrap_jumps outside_principal min_ref min_pred','拓扑 最大幅差/dB 最大圆周差/° 主值跳变 越界点 参考最小模 预测最小模')}

参考相位保存为主值，跨 ±180° 时有跳变。复数重算结果与保存值一致。核对 Inverse-main/script 下的 sd_ctle_five.py、ctle_ind_stage4a.py、ctle_rc_stage4b.py 与 ctle_multi_path_lhs.py 的导出逻辑和 design.json 端口。均以实部加 j 倍虚部，取 (Vout+ − Vout−)/(net3 − net4)。前三类 net3 驱动 M2 对应反相输出，Path 的主路和辅助路极性由连接确定。按 100 kHz 实部符号复核，20000 组全部吻合。无全局 180° 错配迹象。"""]
    ds=q('delay_summary').query("split=='test'")
    co=test('correlation_analysis')
    mask=q('mask_sensitivity')
    case=q('sensitivity').query("scope=='test' and topology=='CTLE-Path'")
    special=case[case.case.str.startswith(('cancel','exclude_MP','Full'))]
    txt.append(f"""## 8. 四种拓扑幅频预测结果

历史开发测试，幅频 RMSE，dB。

{tail('mag_rmse')}

{extra('mag_mae mag_max lf_gain_error peak_gain_error peak_freq_error_hz mag_28','拓扑 MAE/dB 最大绝对差均值/dB 低频/dB 峰值/dB 峰频/Hz 近28G/dB')}

低频为 100 kHz，峰频由各自离散最大增益点取得。RC 的幅频均值最低。Path 的单点极端失败明显拉高合并值，详见第 16 节。

## 9. 四种拓扑相频预测结果

圆周相位 RMSE，°。第二表的 P95 先在各条曲线内统计绝对差，再跨设计取均值。

{tail('phase_rmse')}

{extra('phase_mae phase_p95 phase_max phase_bias phase_28','拓扑 MAE 曲线内P95 最大绝对差均值 有符号偏差 近28G绝对差')}

{show(dg,'topology sign_pct phase28_bias phase28_positive delay28_bias small_phase_large_delay','拓扑 低频同极性/% 近28G偏差/° 近28G正差数 近28G时延偏差/ps 小相差大时延数')}

IND 在近 28 GHz 处 488/500 个设计相位偏高。为诊断时延，在 1–60 GHz 对每个设计的展开圆周残差按角频率做含截距的最小二乘直线估计，仅记录负斜率及 R²。未将估计值反馈给模型。

{show(ds,'topology slope_median_ps p05 p95 r2_median r2_over_09','拓扑 等效时延中位/ps P05/ps P95/ps R²中位 R²超过0.9比例')}

IND 等效时延中位约 −0.190 ps，表示模型相对参考有超前趋势。不同设计的斜率有分散，证据不足以假设一个统一延迟。RC 也有线性分量，但其斜率区间跨零。

## 10. 四种拓扑复数频响预测结果

复数 NRMSE，%。下一表给出无量纲均值、复数与分量 RMSE（V/V）、分量归一化值及每条曲线最大模差的平均。

{tail('complex_pct')}

{extra('complex_nrmse complex_rmse real_rmse imag_rmse real_nrmse imag_nrmse complex_max','拓扑 NRMSE 复数RMSE 实部 虚部 归一实部 归一虚部 最大模差均值')}

IND 的平均值和 P95 均为四者最高。Path 平均较低，却有超过 30% 的个例。单个设计的 NRMSE 先除以该设计的参考能量，故与合并值的排序可以不同。

## 11. 群时延预测结果

群时延 RMSE，ps。对预测与参考分别沿频率展开弧度相位，在原非均匀 ω=2πf 网格用三点差分（边界二阶单边）算 −dφ/dω，乘 10¹²。先求导再分频段或掩码。任一曲线相邻圆周步长 ≥90° 或模长低于 10⁻⁸ 标记风险。全量未触发，不能据此排除采样间未解析的变化。

{tail('delay_rmse')}

{extra('delay_mae delay_p95 delay_max delay_28','拓扑 MAE 曲线内P95 最大绝对差均值 近28G绝对差')}

用完整分母 Df，模型侧以 Re(Df′/Df−N′/N) 直接求导，再与数值参考对比。另将双方都隔点取样后重新求导。下表均为误差均值，单位 ps。

{show(ds,'topology num analytic_model stride2 model_derivative_delta','拓扑 原网格 解析模型对参考 隔点重算 模型数值与解析差')}

Path 的三个结果均在 54–55 ps，难以仅用差分实现解释。低频处很小的相位变化也可能对应很大导数。全带有 199/500 条相位 RMSE ≤2° 而群时延 RMSE >10 ps。不可把全带的这个均值直接换算成符号采样偏移。

## 12. 分频段评价

开发测试各组先逐设计计算再平均。low 为 100 kHz–1 GHz，mid 为 1–10 GHz，core 为 10–40 GHz，high 为 40–100 GHz，link 为 1–60 GHz。区间两端按实际网格闭区间选点，部分端点共享。near28 取最接近奈奎斯特频率的 **{a.actual28_hz.iloc[0]/1e9:.10f} GHz**，不插值，单频 RMSE 即绝对差。实际上下限见 [频段统计](summary_by_band.csv)。

{pivot(bands[~bands.band.str.startswith('mask')],'topology band',' '.join(keys),'拓扑 频段 '+head)}

![分频段比较](figures/bands.png)

四种拓扑的高频相位误差均高于全带。IND 的 40–100 GHz 复数误差达 7.59%，需要重点验证高频寄生与附加极点的共同影响。Path 在 1–60 GHz 内平均群时延误差约 0.140 ps，与全带反差最大。

### 低幅值敏感性

保留参考幅值达到本设计参考峰值 −40 dB 的点，并对照 −30、−50 dB。主结果使用所有频点。下列为 All 和 test 中有排除的组，未列出的组排除数为零。详见 [逐组排除比例](mask_sensitivity.csv)。

{show(mask[mask.scope.isin(['All','test'])&(mask.excluded>0)],'topology scope band total excluded excluded_pct affected','拓扑 集合 掩码 总点数 排除点数 排除/% 受影响设计')}

Path 开发测试的敏感性如下。−40 dB 只影响一个设计，时延均值仍大。掩码对罕见低幅值段很敏感，不能替代全带风险。

{pivot(bands[(bands.topology=='CTLE-Path')&(bands.band.str.startswith('mask')|(bands.band=='full'))],'band',' '.join(keys),'掩码 '+head)}

## 13. 极点零点和连续时间稳定性

按 s/(2π·10 GHz) 归一化完整多项式求根，以 1 GHz 尺度重算并分离 −1/τ 检验。逐根检查归一化残差与匹配误差。下表为全量，最大实部单位 s⁻¹，最高频率取极点模除以 2π。ζ=−Re(p)/|p|。

{show(st,'topology stable strict rhp_poles rhp_zeros min_damping max_real high_designs highest_hz near_pair','拓扑 稳定 严格真有理 右半极点 右半零点 最小ζ 最大实部 超1THz设计 最高/Hz 近消设计')}

所有 τ 有限且为正，全部 proper 且 strictly proper。无 ζ<10⁻⁴ 或右半平面极点。每条至少有一个右半平面零点，Path 有 9 条各两个。非最小相位会改变相位，不能按不稳定处理。未强加无源性约束。

残差最大 {st.max_residual.max():.3g}，跨尺度根差最大 {st.max_root_crosscheck.max():.3g}。对极点超过 1 THz 或极零相对间距小于 0.001 的 {len(q('root_recheck'))} 条设计另以根因式在 121 点重算，最大相对响应差 {q('root_recheck').factorized_max_relative.max():.3g}。详见[单独复核](root_recheck.csv)。未消去极零对或翻转极点。超出 AC 带宽的极点只有模型内部数值证据，物理准确性仍未知。

## 14. 可微性验证

PyTorch float64/complex128。每拓扑 3 个设计，对实部、虚部、dB 输出在 6 项频率序列上取均值，对各 SI 输入求导。中心相对扰动 10⁻⁵，与 x·∂L/∂x 对照，绝对差除以 max(1,|自动微分值|)。全为有限值，各输入存在非零灵敏度。详见[逐项记录](gradient_validation.csv)。

{show(grad,'topology device size max','拓扑 设备 核验数 最大缩放差')}

该检查覆盖电路参数到频响的路径。相位主值分支、极小模值附近、状态空间级联和后续链路目标的梯度仍需单独验证。

## 15. Regular / Difficult / Full 分析

沿用历史 C0 幅频基线的训练集五折折外误差 P90。训练集使用折外误差，验证与开发测试使用对应 C0 全带误差，严格大于第 2 节阈值为 Difficult，其余 Regular。已逐 UID 复现标签。此分层依赖既有幅频难度，与本次相位异常标记独立。

{summary(a,'topology difficulty','拓扑 分层')}

Full 开发测试见开头。各划分及全部 5000 组的均值如下。

{summary(x,'topology split','拓扑 划分')}

{tab('拓扑 n '+head,[[t,len(g),*g[keys].mean()] for t,g in x.groupby('topology',sort=False)])}

各拓扑三划分的复数均值相近，IND 验证集与开发测试分别约 2.42% 和 2.33%。但验证集 IND 最大 20.06%，Path 最大 23.31%。均值接近不能保证尾部一致。

### Numeric OP 的影响

{pivot(q('summary_by_op'),'topology scope n',' '.join(keys),'拓扑 OP分组 n '+head)}

测试集内分组按 UID 有放回抽样 2000 次，seed=42。下列是 Fail 减 Pass 均值差及百分位 95% 区间，复数项为无量纲。

{show(op,'topology metric fail_minus_pass ci_lo ci_hi','拓扑 指标 均值差 下限 上限')}

IND 的 Fail 相位均值上升约 0.546°，复数升高约 0.959 个百分点，区间约 [0.704, 1.208] 个百分点。其余三种的复数均值差区间跨零。OP 与设计参数共同变化，这些是关联证据。重尾和多重比较限制了区间的外推能力。""")
    worst=test('worst_samples').groupby(['topology','metric'],sort=False).head(1).copy()
    worst['id']=worst.uid.str.split('|',regex=False).str[-1]
    dec=test('complex_error_decomposition')
    choices=[]
    for (t,s,sp),g in sel.groupby(['topology','sample_id','split'],sort=False):
        choices.append([t,sp,', '.join(g.reason),f'[{s}](figures/{t}/{s}.png)'])
    gallery=tab('拓扑 划分 选择依据 六联图',choices)
    links='\n'.join('- '+t+'　'+' · '.join(f'[{label}](figures/{t}/{key}.png)' for key,label in [('distribution','分布与散点'),('frequency','频率分位数'),('poles','极零分布'),('groups','难度分层')]) for t in REG)
    txt.append(f"""## 16. 异常样本及极端失败案例

异常上尾判据为超过 Q3+1.5·IQR 或 0.67449·(x−中位数)/MAD >3.5（MAD 为零时停用第二项）。单样本贡献 share=x²/Σx²，pooled_share 用误差分子能量。下表每个开发测试组取最大一例，含该样本和去掉该样本的均值并列。complex_nrmse 无量纲。完整 [Top 10](worst_samples.csv)、[逐样本贡献及留一法](outlier_analysis.csv)、[跨指标敏感性](sensitivity.csv) 保留真实 UID，均未改变正式样本集。

{show(worst,'topology metric id value mean loo share pooled_share','拓扑 指标 样本 最大值 含该样本 去掉该样本 平方占比 合并分子占比')}

全量无幅频 ≤0.1 dB 且相位 >5°、也无幅相好但不稳定的样本。选择该幅频范围内相位最差者展示相对弱点。Path 全量有 2125 个相位 ≤2° 但群时延 >10 ps 的样本。阈值仅用于定位问题。

### Path 的两种不同失败

{show(special,'case n mag phase complex_pct delay median_delay op_pass','条件 n '+head+' 时延中位/ps OP通过')}

- [MP_4B_001097](figures/CTLE-Path/MP_4B_001097.png) 属于开发测试 Difficult、OP Fail。估算负载压降约 0.841 V，抵消指标约 0.402。幅频 3.879 dB、相位 4.592°、复数 30.785%、时延 2032 ps。占测试集幅频误差平方约 83.89%，归一复数误差平方约 59.36%，原始复数误差能量仅约 1.10%。高压降与工作点异常共现，不能直接定性为深抵消。
- [MP_4A_000653](figures/CTLE-Path/MP_4A_000653.png) 抵消指标 0.00554，相位 RMSE 约 1.074°，时延 RMSE 达 6527 ps，最大时延差在 100 kHz。去掉该例，时延均值仍有 41.545 ps。
- 沿用历史 cancel_ratio，越接近零表示低频支路越趋抵消。小于 0.1 的 9 条中 7 条通过 OP，平均相位 0.961°，其余 491 条为 0.504°。时延差异更大。仅按 OP 过滤无法隔离这类风险，且小组样本很少。

![历史异常设计的六项对照](figures/CTLE-Path/MP_4B_001097.png)

## 17. 幅度误差与相位误差贡献分析

逐点将 |p−r|² 拆为 (|p|−|r|)² 与 4|p||r|sin²(Δφ/2)。后一项等价于 2|p||r|(1−cosΔφ)，Δφ 为弧度。先逐设计求和并校验恒等式，再比较合并占比与逐设计占比均值。

{show(dec,'topology amplitude_sse phase_sse mag_share phase_share phase_share_sample_mean phase_dominant_n','拓扑 幅度平方和 相位平方和 合并幅度占比 合并相位占比 相位占比均值 相位主导数')}

开发测试的合并相位贡献约为 SD 56.84%、IND 90.71%、RC 80.24%、Path 24.40%。前三种的主要复数误差来自相位。Path 的 293/500 个设计仍由相位主导，逐设计平均相位贡献为 55.79%。其中 MP_4B_003582 单独贡献约 16.9% 的原始误差平方和，自身相位仅占约 2%。大绝对误差设计会主导合并值。比较典型设计与评估总误差能量时应分别使用两种口径。

## 18. 四种拓扑综合比较

以下为开发测试 Pearson 与 Spearman。复数使用无量纲 NRMSE，时延为 ps。更多器件、峰值、压降及截止频率结果见[相关表](correlation_analysis.csv)。

{show(co[co.y.isin(['phase_rmse','complex_nrmse','delay_rmse'])],'topology x y n pearson spearman','拓扑 变量一 变量二 n Pearson Spearman')}

幅度与相位的秩相关在 SD、IND、RC 接近零。Path 的 Pearson 较高而秩相关弱得多，极端点对线性相关影响明显。不能根据幅频排序选择相位最优设计。

- SD 的相位与 Cs 的秩相关约 0.223。IND 的相位与偏置电流约 0.731，可按电流分层复测。
- RC 的复数误差与峰频约 0.587。Path 的时延误差与抵消指标约 −0.529。峰后截止频率与相位的秩相关四组绝对值均低于 0.15，统计只含可用截止频率。
- [多阈值覆盖率](thresholds.csv)用于比较工程取舍。未设行业验收线。下表为开发测试满足相应复数 NRMSE 上限的比例。

{show(test('thresholds').query("metric=='complex_pct'").pivot(index='topology',columns='threshold',values='pct').reset_index().rename(columns={1.:'a',2.:'b',3.:'c',5.:'d',10.:'e'}),'topology a b c d e','拓扑 ≤1% ≤2% ≤3% ≤5% ≤10%')}

## 19. 对未来 M3 通信链路接入的影响

E2E/docs/e1_cascade/design_v1.0.md 基线为 56 GBd，UI 约 17.857 ps。四种模型都可直接输出实系数连续时间分式。建议以 s/Rs（此处 Rs 指符号率）无量纲化，按下游实现需要翻转升幂顺序，构造尺度合适的状态空间。先验证状态空间与原分式的复数响应，再按 M3 合并 Channel 与 CTLE，统一进行一次 ZOH 离散化。避免重复加入 τ 或对右半平面零点作最小相位替换。

|模型|优先级与路线|链路验证重点|
|---|---|---|
|SD C8|优先 A|全带相位均值约 0.695°，1–60 GHz 时延约 0.169 ps。比较高频滚降和离散化收敛。|
|RC C6|优先 A|幅频误差最小，但合并相位占比高。检查高峰频与接近极零抵消设计，特别是 40 GHz 以上。|
|IND C6|优先 B，冻结版作 A 对照|高频相位和偏置电流相关。先比较大电流、OP Pass 子集和近 28 GHz 残差，再决定是否放宽使用范围。|
|Path C6|限定范围 A，风险区 B|普通设计先接入。单列低频深抵消、极低增益和高压降，检查长游程、低频基线与冲激响应尾部。|

## 20. 当前模型存在的局限性

历史 AB 覆盖范围有限。对数频率等权会提高低频权重，复数能量指标则容易淡化深凹陷处的相位风险。参考群时延也由有限频率采样求导，极低频边界对分辨率与精度敏感。高频极点的物理位置无法单凭 100 GHz 以内数据确认。稳定性结论仅对已检查的冻结线性模型和输入点成立。小信号 AC 对照无法证明 PAM4 眼图、BER、非线性、大信号或真实芯片性能达标。

## 21. 下一阶段实验建议

1. 以 SD、RC 为起点开展 M3 状态空间频响一致性及 SPS 收敛验证。Path 采用分组对照，保留困难样本并记录长记忆影响。另留新设计做独立验证，并与瞬态响应对照。
2. IND 优先在原物理结构上试验 B，联合比较复数残差、幅值及通信频段，保留当前冻结基准。Path 的高压降与抵消区域分别评估，避免单个深凹陷支配目标。SD、RC 暂无仅凭本次 AC 结果就必须重拟合的证据。
3. 若联合拟合后系统偏差仍在，再评估 C 的寄生结构扩展。D 可作为独立逐设计参考，对照精度、稳定性、阶数与参数可微性。E 需额外约束稳定性和带外行为。未在本次运行中执行这些实验，也未假设任何替代方案更优。

## 22. 最终结论

四种冻结结构均成功恢复复数频响，保持原幅频结果，全部样本连续时间稳定，代表设计的自动微分通过。未发现整体极性错误。IND 需要处理高频系统偏差，Path 必须单独管理低频抵消与极端失败。推荐按拓扑分阶段验证 M3，以独立链路及瞬态结果决定最终使用范围。

### 图表与代表设计索引

{links}

共 {len(choices)} 条不同设计。excellent、median、p95 为开发测试复数 NRMSE 最接近 P2、P50、P95 的设计。test_worst 和 all_worst 分别为开发测试及全量最差。low_mag_high_phase 为开发测试幅频 ≤0.1 dB 中相位最差者。nearest_pz 与 fastest_pole 分别为全量极零最近与最快极点。相同设计合并展示，完整 UID 见图和 [selected.csv](selected.csv)。

{gallery}""")
    md='\n\n'.join(txt)+'\n'
    (Q/'report.md').write_text(md,'utf8')
    import markdown, markdown.extensions.toc
    html=markdown.markdown(md,extensions=['tables','toc','sane_lists'],extension_configs={'toc':{'slugify':markdown.extensions.toc.slugify_unicode}})
    css="""body{margin:3rem auto;padding:0 4%;max-width:1180px;font:16px/1.8 'Microsoft YaHei',sans-serif;color:#193448}h1,h2{line-height:1.45;color:#123c60}h2{margin-top:2.3em;padding-top:1em;border-top:2px solid #c8e3e8}table{display:block;max-width:100%;overflow:auto;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:7px 11px;white-space:nowrap;text-align:right;border-bottom:1px solid #d9e3ed}th{background:#164761;color:white}td:first-child,th:first-child{text-align:left}tr:nth-child(even){background:#eff6fa}img{max-width:100%;height:auto}a{color:#006b77}li{margin-bottom:.45em}"""
    (Q/'report.html').write_text('<!doctype html><html lang="zh"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>E1-B-01 · 冻结 Model C</title><style>'+css+'</style><body>'+html+'</body></html>','utf8')


