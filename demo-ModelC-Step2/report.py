import pandas as pd,numpy as np,json,html,re,markdown,base64
from pathlib import Path
import theory
root=Path(__file__).resolve().parent
tops=['IND','RC','Path']
def read(p):return json.loads(p.read_text('utf8'))
def csv(p):return pd.read_csv(p,float_precision='round_trip')
def table(a,cols=None,names=None):
    if cols:a=a[cols.split()]
    def fmt(x):
        if pd.isna(x):return '—'
        if isinstance(x,float):return f'{x:.5g}'
        return str(x).replace('|','&#124;')
    def row(vals):return '|'+'|'.join(map(fmt,vals))+'|'
    return '\n'.join([row(names.split() if names else a.columns),row(['---']*len(a.columns))]+[row(r) for r in a.itertuples(index=False,name=None)])
def render(dst,s,title):
    (dst/'report.md').write_text(s,'utf8')
    body=markdown.markdown(s,extensions=['tables','fenced_code','toc'])
    def embed(m):
        return 'src="data:image/png;base64,'+base64.b64encode((dst/m[1]).read_bytes()).decode()+'"'
    body=re.sub('src="(fig/[^"]+)"',embed,body)
    body=re.sub('(<table>.*?</table>)',r'<div class="scroll">\1</div>',body,flags=re.S)
    page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>"""+title+"""</title><style>body{max-width:1190px;margin:auto;padding:3vw 4vw 8vw;font:16px/1.85 'Microsoft YaHei',sans-serif;color:#18364c;background:#fafcfc}h1{letter-spacing:-.04em;line-height:1.3}h2{margin-top:2em;border-top:2px solid #168779;padding-top:.7em}h3,strong,a{color:#006e68}table{border-collapse:collapse;font-size:14px;width:100%;background:white;font-variant-numeric:tabular-nums}td,th{padding:6px 9px;text-align:right;white-space:nowrap;border-bottom:1px solid #e1e9ec}th{background:#173c50;color:white}tr:nth-child(even){background:#eff6f6}tr:hover{background:#daf1ee}.scroll,pre{overflow:auto}pre{padding:15px;background:#edf3f6}img{width:100%;height:auto}li{margin:.6em 0}a{overflow-wrap:anywhere}</style><body>"""+body+'</body></html>'
    (dst/'report.html').write_text(page,'utf8')
notes={'IND':"""电感峰化没有要求额外线圈损耗。按 40 fF 计算，316 条设计的负载自然频率落在核心段，核心均值 0.07077 dB。ζ<0.35 的 73 条核心均值 0.08165，ζ≥1 的 106 条为 0.05616。比较只说明组内关联。全带最差 IND_4B_000980 的 L=33 nm、CS≈17.74 fF，压降仅 0.0143 V，OP 通过，100 kHz 低估 0.210 dB，最大偏差在 54.33 GHz。低频偏置与高频寄生均可能贡献，不能全部归因于谐振。核心最差另为 IND_4B_000510。

验证集 IND_4A_000048 压降 0.809 V，C6 全带误差 1.629 dB，而 C4 的验证集最大误差只有 0.590 dB。按预定平均值选出的 C6 在尾部没有一致优势。""",
'RC':"""全部 100 条低于全局 RLF 下界的设计和 70 条高于全局 CLF 上界的设计均保留。low_rlf 可低至 125 Ω，high_clf 可达 120 fF。开发测试中这两类越界样本分别为 10、7 条，均值约 0.04015、0.04601 dB。low_clf 等分组见下表。按冻结 C6 的有效 gm 回代经典式，零极点最近间距小于 0.02 decade 有 226 条，均值 0.03779 dB。附加支路转折在 10–40 GHz 有 261 条，均值 0.03446 dB。没有观察到近消导致的数值发散。

全带与核心段最差为 ARC_4B_001668，单指宽仅 0.31 μm、L=203 nm，压降约 0.539 V，电压与节点判据失败。RLF≈606 Ω、CLF≈41.36 fF 均在默认范围。最大绝对偏差出现在 100 GHz，约 −0.428 dB。窄指、长沟道与偏置组合比特殊 RC 采样更值得复查，尚不能确定唯一成因。""",
'Path':"""主路和辅助路的 OP 分开核验。按训练集 M6 的 Id 与 ibiass/2 比较，中位比 1.000084，极值约 0.99999–1.00206。训练集 100 kHz 复响应有 7 条实部为负，证实不能把复信号先取幅值。以主路直流有效跨导 G=g(2/Rs)/(2/Rs+d+g)，定义抵消比 |G−ga|/(G+ga)。小于 0.1 的 9 条开发设计低频均值 0.3011 dB，其余 491 条约 0.0571。真实首点低于 −30 dB 的 8 条低频均值 0.3327，接近 0 dB（±1 dB）的 24 条为 0.0384。线性增益趋零与 0 dB 是两种情形。

MP_4B_001097 的全带 RMSE 为 3.879 dB，贡献全带平方误差的 83.89%。首点由 −28.425 预测成 −34.091 dB，核心段也有 2.012 dB 误差。单侧总电流约 1.453 mA、RL≈579 Ω，估算 Vd 仅 0.059 V，饱和、电压及节点判据均失败。模型抵消比 0.402，未进入预设近抵消组。高压降下工作区转折比单纯抵消更能解释该样本，但无法排除多因素共同作用。验证集 MP_4B_003580 也有 0.742 V 高压降。仅移除开发集这一个极端设计后，平均值下降约 0.00765 dB。原始全样本成绩为主。

辅助尾电流 ≥85 μA 的 72 条全带均值 0.0820，Ls≥150 nm 的 165 条为 0.0525，Ws≥2 μm 的 164 条为 0.0841。辅助几何和电流与其他输入相关，不能据此确定独立因果效应。Rmul、Cmul、滤波转折以及 100 GHz 与 100 kHz 增益差的相关统计在 correlations.csv。分阶段平滑与直接拟合 C6 的留出均值都约 0.05016，未观察到明确精度增益。C7 减少辅助系数后，验证最大值从 1.732 降到 0.929 dB，均值从 0.05687 增至 0.05814 dB，且初始化敏感，故未入选。

![抵消与压降](fig/cancellation.png)"""}
def report(t):
    d=root/('CTLE-'+t)
    load=lambda s:csv(d/(s+'.csv'))
    cfg=read(d/'coefficients.json')
    metrics=load('metrics')
    test=metrics[metrics.split=='test']
    main=metrics[metrics.group=='Full']
    key=main[(main.split=='test')&(main.model=='C6')].set_index('band')
    tip=key.loc['full']
    prog=load('progress')
    ab=load('ablation')
    for col in ['mean','core']:ab['delta_'+col]=ab[col]-ab[col].iloc[0]
    st=read(d/'structure.json')
    ad=[read(d/('audit_'+s+'.json')) for s in ['train','val','test']]
    tests=read(d/'tests.json')
    grad=load('gradients')
    cases=load('cases')
    ct=cases[cases.split=='test'].drop_duplicates('row').copy()
    ct['id']=ct.uid.str.split('|').str[-1]
    rt=load('rates')
    rt=rt[(rt.split=='test')&(rt.model=='C6')&rt.group.isin(['Full','Pass','Fail'])].copy()
    for n in ['full','core','both']:rt[n]=[f'{j}/{N} ({r:.1f}%)' for j,N,r in zip(rt[n],rt.N,rt[n+'_pct'])]
    regions=load('regions')
    rg=regions[(regions.split=='test')&(regions.model=='C6')&~regions.region.str.endswith('_edge')]
    sens=load('sensitivity')
    pk=load('peaks')
    op=load('op_correlations')
    corr=load('correlations')
    cor=corr[(corr.model=='C6')&(corr.split=='test')].pivot(index='field',columns='band',values='rho').reset_index()
    schedule=prog[prog.label=='inner0']
    ph=load('physical')
    fc=read(d/'freeze.json')
    spec=pd.DataFrame(st['design']['parameters'])
    spec['bindings']=[', '.join(st['bindings'][v]) for v in spec.field]
    spec=spec[['field','netlist','unit','min','max','bindings']]
    formula=theory.specific[t]+theory.refs+theory.common
    (d/'formula.md').write_text('# '+d.name+'\n\n'+table(spec)+'\n\n'+formula,'utf8')
    count=0
    rec=[]
    for role,lengths in [('main',[36,20,8,10,6,11])]+([('aux',[36,20,8,8,4,1])] if t=='Path' else []):
        for grp,size in zip(['gm','gds','gs','gd','db','extra'],lengths):
            for i in range(size):
                rec.append([count,role,grp,i,cfg['theta'][count]])
                count+=1
    assert count==len(cfg['theta'])
    pd.DataFrame(rec,columns=['index','role','block','position','theta']).to_csv(d/'coefficient_table.csv',index=False)
    ex=load('per_uid').query("split=='test'").iloc[0]
    example='from forward import forward_'+t.lower()+'\nx = '+str([float(ex[q]) for q in cfg['inputs']])+'\nprint(forward_'+t.lower()+'(x, [1e5, 1.25e9, 1e10, 4e10, 1e11]))'
    (d/'example.py').write_text("import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).resolve().parents[1]))\n"+example+'\n','utf8')
    s=f"""# {d.name} 正向幅频模型

**MODEL-C-THREE-AB-01 · C6 · {len(cfg['inputs'])} 输入 · {count} 个共享系数**

## 开发测试结果

{table(test[(test.group=='Full')&test.band.isin(['full','core'])],'model band n mean median p90 p95 p99 maximum pooled','模型 频段 N 均值 中位数 P90 P95 P99 最大 pooled')}

500 条开发测试曲线，C6 全带平均 **{tip['mean']:.5f} dB**，10–40 GHz **{key.loc['core','mean']:.5f} dB**。全带相对 C0 降低 {100*(1-tip['mean']/main.query("split=='test' and model=='C0' and band=='full'")['mean'].iloc[0]):.2f}%。低频、40 GHz 以上、200 点均值依次为 {key.loc['low','mean']:.5f}、{key.loc['high','mean']:.5f}、{key.loc['p200','mean']:.5f} dB。对每个设计先算原生频点 dB 误差的均方根，再求算术平均。pooled 为逐条误差平方的平均再开根。无异常删除、无新增仿真或逆向搜索。

![累计分布](fig/cdf.png)

{notes[t]}

![开发测试典型曲线](fig/cases_test0.png)

横轴为 Hz，k、M、G 是数量级，阴影为 10–40 GHz。C6_full1 为全带最差，C6_core1 为核心最差，lf_min 表示真实首点增益最低。下表按行号去重，输入和全 UID、所有频段误差、工作点状态、采样组、平方贡献与最大偏差频率见 cases.csv 和 case_status.csv。首点、峰值、峰化和峰频逐设计统计保存在 per_uid.csv。

{table(ct,'id passed group C0_full C1_full C6_full C6_core C6_low C6_high C6_max_hz C6_signed_max C6_full_share','设计 OP 采样组 C0 C1 C6 核心 低频 高频 最大偏差Hz 带符号dB 平方份额')}

## 数据审计与隔离

ctle-2.5.1 的 4A、4B 按原 seed 42 划分。4A 为 800/100/100，4B 为 3200/400/400。训练缓存进入全量拟合 4000 条，验证及开发测试各 500 条。Numeric OP 通过数依次为 {ad[0]['op_pass']}、{ad[1]['op_pass']}、{ad[2]['op_pass']}，未通过者全部保留。总计核对 {sum(a['mos_rows'] for a in ad)} 行 MOS，逐 UID 与器件名配对，AC 全部有效。最大幅值回算差 {max(a['max_magnitude_diff_db'] for a in ad):.3g} dB。训练集静态 Vout+ 与 0.9−V 的最大偏差 {ad[0]['max_drop_error']:.3g} V。

公共文件仅取身份、划分与来源核对。先筛拓扑及 UID，再按允许行提取本地矩阵。NPZ 单矩阵解压后立即选行，开发测试冻结前不查看其曲线与 OP。CSV 以 UID 排除无关行。核对 manifest、sample_index、splits、data_splits、merged_row、sample_ids、位置、跨集 duplicate_group、设计键及响应键，5000 个 UID 和设计均唯一。网表与图的端口逐实例相符。组内边界覆盖全局边界，缺省字段继承。细节、可选空列、哈希及匹配见 audit*.json、structure.json 和 identity.csv。

每个目录单独初始化、计算五折、拟合、选型、保存系数，未加载其他拓扑统计或旧权重。各自完成预测后才取得 Val、Test 真值及 OP 分组。冻结时间 {fc['time']}，开发测试事件 {read(d/'test_event.json')['time']}。本历史开发集不能视为独立盲测。Numeric OP 不是可靠性签核。

## 变量、网表与传递函数

{table(spec)}

表中为全局 SI 范围。允许域按所属采样组核验。实际连接摘要如下。

~~~text
{chr(10).join(st['netlist'])}
~~~

{formula}

## 训练内实验与独立选型

按阶段、采样组、Numeric OP 分层五折，seed 4107。无重复组，少于 5 条的层可能缺折。第 0 折 800 条供比较，3200 条拟合。每个器件量以训练 OP 绝对值除去物理尺度再取自然对数，解岭回归 (BᵀB+10⁻⁴I)⁻¹ Bᵀy。电容字段训练均为负，取反仅作初值。主路附加六项初值为 [0,−0.4,0,−1.6,1,0.5]，扩展五项为零，辅助项为 −0.4。第二初值用 seed 71 标准差 0.04 扰动，先验不变。

用 float64 阻尼 Gauss–Newton，目标为 1201 点等权 dB MSE 加 10⁻⁵Σ(θ−初值先验)²。初始阻尼 0.001，成功乘 0.35，回退乘 6。最多 65 步，目标下降小于 10⁻¹⁰ 停止。Path 先用 10log10(|H|²+ε²) 同时处理预测与目标，ε=0.04、0.005、0，分别上限 20、18、55 步。最终阶段为精确 dB。raw 直接做精确 dB 对照。所有正式评价始终用原始 dB。limit 表示某段触及步数上限，保留记录，不宣称全部收敛。

{table(schedule,'model params iterations train mean core low p95 worst max_param pred_rms seconds','结构 系数 轮数 训练均值 留出均值 核心 低频 P95 最大 系数最大差 两初值预测差RMS 秒')}

C1 加有限电导与三支路电容。C2 引入负载压降转折，在部分留出样本中高频仍有偏差。C3 加电荷转移、附加对地电容与高频极点。C4 加短沟道及边缘修正。C4 在窄指、高电流密度和低偏置长沟道仍有系统偏差，C5 补充长度、密度和负载交互项。C6 进一步加入窄指短沟道交互，允许电荷转移比和时间常数随电流密度变化。各阶段整体重拟合。下面的关闭实验只保持系数不变，二者不可相加。progress.csv 逐次记录初值表现、最差 UID、耗时和收敛状态，logs/ 保留本地轨迹。

{table(prog[prog.label.isin(['raw','full'])],'label model n status iterations train train_core mean worst seconds','阶段 模型 训练数 停止状态 步数 训练均值 训练核心 留出均值 留出最大 秒')}

正式候选在各自全部 Train 上重拟合。按 Val 全带平均最小选取，距最优 ≤0.001 dB 时选参数更少者，再比核心均值及 P95。固定使用未扰动的初值。

{table(load('selection'),'model count mean core median p95 p99 maximum pooled','模型 系数 全带均值 核心均值 中位数 P95 P99 最大 pooled')}

"""

    s+=f"""## 物理量对照与结构敏感性

训练 OP 直接代入，从仅 gm 起按 gds、Cgs、Cgd、Cdb 顺序累计，Path 两路同步代入。不使用额外极点与修正。这是定位误差的诊断，不能用作推理成绩。

{table(load('op_diagnosis'),'branches mean core low p95 worst','已加入项数 全带 核心 低频 P95 最大')}

工作点统计仅来自训练集。Vd、Vgs、Vds 及 margin 为 V，电流 A，density 为 A/m，gm_Id 为 V⁻¹，电导 S，电容 F。ρ 为与 C6 训练全带误差的 Spearman 相关。

{table(op,'role field low median high rho','路径 工作点字段 最小 中位数 最大 ρ')}

下表对比全量训练 C6 和同一设计的工作点绝对值，ρ 比较两者秩，最后一列为两次初始化在内部留出上的有效参数相对差 P95。所有正值参数按构造为正。主路等效 Cdb 中位比 {ph.iloc[4]['median']:.3f}，与工作点数值存在明显偏离。它可能吸收其他端口电荷、未显式的输出寄生和模型误差。频响接近并不能证明内部物理量可唯一辨识。{'辅助管的等效 Cgd 同时参与输入负载、前馈和回授，需要独立看待。' if t=='Path' else ''}

{table(ph,'role field min_fit max_fit p05 median p95 rho init_delta_p95','路径 字段 拟合最小 拟合最大 比值P5 比值中位 比值P95 ρ 初值差P95')}

冻结训练内 3200 条拟合的 C6 系数，在同一 800 条上移除单项。gs 关闭时同步关闭依赖它的 T。headroom 仅去掉 v，edge 去掉 z 和 u，dispersion 去掉 p₆…p₁₀；feedback 仅切断输出回栅的矩阵元。负变化表示该项在当前口径下没有净收益。小变化可作为以后简化的线索。

{table(ab,'removed mean core delta_mean delta_core','移除项 全带 核心 全带变化 核心变化')}

## 泛化与达标率

原生对数轴每十倍频 200 点。full 为全部 1201 点，core 为 10–40 GHz 共 121 点（下标 1000–1120），low 为 ≤100 MHz 共 601 点，high 为 >40 GHz 共 80 点，p200 用项目原生索引 round(linspace(0,1200,200))。不重新采样或增加样本数。

{table(main,'split model band n mean median p90 p95 p99 maximum pooled','划分 模型 频段 N 平均 中位数 P90 P95 P99 最大 pooled')}

本拓扑 C0 训练五折折外 P90 为 {cfg['cut']:.6f} dB。严格超过为 Difficult，其余为 Regular。Train 用折外，其他集用全量训练 C0。各正式模型共享 UID 和分组。该难度依赖真值，仅用于事后统计。空组用破折号，少于 20 条谨慎解释。

{table(test[test.group.isin(['Difficult','Regular','Pass','Fail'])&(test.band=='full')],'model group n mean median p95 maximum','模型 分组 N 全带均值 中位数 P95 最大')}

以下为 C6 开发测试正向误差达标率。阈值采用 ≤，双达标按相同设计同时通过。所有模型及交叉分组见 rates.csv。

{table(rt,'group threshold full core both','分组 阈值dB 全带 核心 双达标')}

首点代表低频增益，峰值为原生网格最大值。优先标注边界峰，其余在峰顶下 0.05 dB 内跨度 ≥60 个频点间隔为平坦峰。边界峰在本频带外的真实位置无法确认。fp 单位 Hz，其他偏差为 dB，bias 为预测减真值。

{table(pk[(pk.split=='test')&((pk['shape']=='all')|(pk.model=='C6'))],'model shape metric n bias mae p95','模型 峰型 指标 N bias MAE 绝对差P95')}

## 异常与区域分析

对各划分、模型和频段独立标记 e>Q3+1.5 IQR 或 e>中位数+3.5×1.4826 MAD 的设计。平方贡献为 e²/Σe²，去一均值下降为 (e−均值)/(N−1)。DropOne 各自移除最大值，DropFinal 统一移除 C6 异常，DropUnion 同步移除 C0、C1、C6 异常并集。后两项都在同一批 UID 上重算。均未用于拟合。

{table(load('outliers').query("split=='test'"),'model band iqr mad n_iqr n_mad max_share max_drop','模型 频带 IQR MAD IQR数 MAD数 最大平方份额 最大去一影响')}

{table(sens[(sens.split=='test')&(sens.band==sens.mask_band)],'model band group n mean p95 maximum pooled','模型 频段 情形 N 均值 P95 最大 pooled')}

下表显示高压降（>0.5 V）、高峰化（≥6 dB）、拓扑特殊区和采样组的开发结果。组间允许重叠。距组内任一边界小于 5% 的结果另见 regions.csv。IND 的 under035、over1 为阻尼分组；RC 的 close 和 dominant 为最近间距小于 0.02 decade、CLF>CS；Path 的 cancel 为直流抵消比小于 0.1。

{table(rg,'region n full core low high lf_mae','区域 N 全带 核心 低频 高频 首点MAE')}

开发集各输入、峰频及组合量与 C6 各频段误差的 Spearman 相关如下。关联不等于已证实的物理原因。

{table(cor)}

![带符号残差](fig/bands.png)

![逐输入与误差](fig/parameters.png)

## 数值稳定性、梯度与重载

闭式实现与独立复数节点求解在 5000 条全频响上逐点比较，最大差为 {max(tests[j]['matrix_diff_db'] for j in ['train','val','test']):.3g} dB。理想基线复数最大差 {tests['ideal_complex']:.3g}。分母三次多项式各项为正，1−D₀D₃/(D₁D₂) 的全样本最小值为 {min(tests[j]['min_routh'] for j in ['train','val','test']):.5f}，满足三阶 Routh 稳定判据，τ 为正。只对数学多项式检查远端渐近趋势，约 −20 dB/dec，不能视作带外仿真验证。理想极限测试与独立重载结果如下。

{table(pd.DataFrame([(n,v) for n,v in tests.items() if not isinstance(v,dict)],columns=['检查','最大差']))}

独立子进程仅携带 forward.py、对应系数和测试输入/频率，禁止访问数据和预测缓存。支持乱序任意带内频率及单条、批量。单条与批量误差在浮点舍入范围。时间单位 ms，四个 CPU 线程，预热 3 次后取 12 次中位数，CUDA 同步，计入输入检查。backward=True 计前向及输出和对输入的梯度，不含生成完整雅可比。小批量下 Python 与 CUDA 同步开销较大。

{table(load('timing'))}

取 40 个训练域内点，Path 加 16 个训练低增益探针，31 个频点。各自按组内线性范围归一化，中心差分步长 10⁻⁴、10⁻⁵、10⁻⁶，所有扰动均在合法范围内，离散几何按连续变量求导。|自动梯度|≤10⁻⁶ 计为近零，不参与相对误差分母。下表为中间步长和各档最差情况。逐变量最差 UID、频率及两种导数见 gradients.csv。无 NaN/Inf。只说明实现自洽，未验证 Spectre 梯度。

{table(grad[grad.h==1e-5],'group field abs_max rel_max rel_p95 near_zero_pct nonfinite','探针 输入 最大绝对差 最大相对差 相对P95 近零% 非有限')}

{table(grad.loc[grad.groupby(['group','h']).abs_max.idxmax()],'group field h abs_max hz ad fd','探针 最差输入 步长 最大绝对差 频率Hz 自动差分 中心差分')}

## 调用示例与曲线索引

在项目新目录运行。只需要 PyTorch、forward.py 和本拓扑子目录的 coefficients.json。

~~~python
{example}
~~~

"""
    for split in ['test','train','val']:
        s+='\n### '+split+' 高影响与代表样本\n\n'+table(cases[cases.split==split].drop_duplicates('row'),'row case uid C6_full C6_core','行 代表情形 完整UID 全带 核心')+'\n\n'
        for p in sorted((d/'fig').glob('cases_'+split+'*.png')):
            if p.stem!='cases_test0':s+=f'![{p.stem}](fig/{p.name})\n\n'
    render(d,s,d.name+' 幅频模型')
if __name__=='__main__':
    for t in tops:report(t)


