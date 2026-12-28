from stats2 import *
import markdown,importlib.metadata
LABEL=['幅频 dB','相位 °','复数 %','时延 ps']
MODELS={'G0':'V1','G1':'V2','G4_P2':'V3'}
def val(x):
    if pd.isna(x):return '—'
    if isinstance(x,(float,np.floating)):return f'{x:.5f}' if x==0 or abs(x)>.0001 else f'{x:.3g}'
    return str(x).replace('|','／')
def tbl(cols,rows):
    def line(a):return '| '+' | '.join(map(val,a))+' |'
    return '\n'.join([line(cols),line(['---']*len(cols))]+[line(r) for r in rows])
def block(df,cols=None):
    z=df[cols.split()] if cols else df
    return tbl(list(z),z.itertuples(index=False,name=None))
def put(q,name,msg):(q/name).write_text(msg.strip()+'\n','utf8')
def report(R):
    Q,V=paths(R)
    def get(k):return csv(Q/(k+'.csv'))
    big=get('summary_regular_difficult_full')
    a=big.set_index(['topology','model','scope','split','difficulty','op','metric'],verify_integrity=True)
    def metric(t,g,dom='ABC',k='complex_pct',op='All',df='Full',split='test',col='mean'):
        return a.at[(t,g,dom,split,df,op,k),col]
    def link(t,g,dom='ABC',split='test',col='mean'):return metric(t,g,dom,'link_complex_pct','Pass','Full',split,col)
    def tr(v):return v.replace('CTLE-','').replace('SD-CTLE','SD')
    def overall(doms):
        return tbl(['拓扑','测试域','版本',*LABEL],[[t,dom,v,*[metric(t,g,dom,k) for k in MAIN]] for dom in doms for t in REG for g,v in MODELS.items()])
    def graph(t,k):return f'![{t} {k}](figures/{t}/{k}.png)'
    def pair(m,op='All',domains=['ABC']):
        z=paired[(paired.metric==m)&(paired.op==op)&paired.scope.isin(domains)]
        return tbl(['拓扑','域','n','V2','V3','改善 %','差值下界','上界','改善占比 %','严重退化','ΔP99','Δ最差'],[[r.topology,r.scope,r.n,r.old,r.new,r.improve_pct,r.ci_low,r.ci_high,100*r.improved,r.severe,r.d_p99,r.d_worst] for r in z.itertuples()])
    paired=get('paired_improvement').query("before=='G1' and after=='G4' and protocol=='P2'")
    ev=get('evaluation_map')
    aliases=ev.query("model=='G4_P2'") if 'model' in ev else ev[ev.key=='G4_P2']
    alias=dict(zip(aliases.topology,aliases.alias))
    train=get('training_summary');sel=get('validation_selection')
    ss=get('seed_summary')
    def scale(pr,dom):
        z=ss[(ss.protocol==pr)&(ss.scope==dom)&(ss.metric=='link_complex_pct')&(ss.op=='Pass')]
        return tbl(['拓扑','训练组','条数','合格/运行','均值 %','种子 SD','种子最小','种子最大','P95 %'],[[r.topology,r.family,r.train_n,f'{r.qualified}/{r.seeds}',r.avg,r.sd,r.low,r.high,r.p95] for r in z.itertuples()])
    def g3(t,col):
        return ss.query("protocol=='P2' and scope=='ABC' and metric=='link_complex_pct' and op=='Pass' and family=='G3' and topology==@t")[col].item()
    rec={'SD-CTLE':'V2 留用，V3 可并行对照','CTLE-IND':'优先进入 M3 前置验证','CTLE-RC':'留用 V2','CTLE-Path':'留用 V2，单查长记忆'}
    s=[]
    def add(*v):s.extend(v)
    def chapter(i,title,*body):add(f'## {i:02d}　{title}',*body)
    add('# 四拓扑 Model C 幅相联合拟合的数据规模扩展与泛化能力研究',f'MC-CPLX-02　·　{R.name}　·　ctle-4abc-development-1',
        '**建议只优先推进 CTLE-IND。** ABC 开发测试集的 OP Pass 设计中，1–60 GHz 平均复数 NRMSE 从 1.13435% 降至 1.12404%。SD 的改善很小，RC 与 Path 的均值升高。这三者的配对区间均跨零。当前没有充分依据整体切换 V3。Path 的全带群时延和异常点仍需单独控制。',
        '### 表一　相同 500 条 AB 开发测试设计的全带均值',overall(['AB']),
        '### 表二　C 与 ABC 开发测试集的全带均值','表一和表二均含 OP Fail。幅频、圆周相位、群时延报告逐设计 RMSE 的算术均值，复数报告逐设计 NRMSE 的算术均值。C 每拓扑 450 条，ABC 每拓扑 950 条。',overall(['C','ABC']),
        '### 表三　ABC-Test 的 OP Pass 通信频段误差','按 P2 选轮，单位为 %。G3 列取三个子集的指标均值，P95 先在各子集对应的同一批测试设计上计算再平均。G2 使用 ABC 验证集选轮，Path 与历史 V2 不同。',
        tbl(['拓扑','通过数','4000','5800','7600','4000 P95','5800 P95','7600 P95'],[[t,link(t,'G1',col='n'),link(t,'G2_P2'),g3(t,'avg'),link(t,'G4_P2'),link(t,'G2_P2',col='p95'),g3(t,'p95'),link(t,'G4_P2',col='p95')] for t in REG]),
        '### 表四　V3 采用建议','验证指标决定是否进入下一轮对照。测试区间只衡量风险，未用于重新选轮。差值为 V3 减 V2，单位为百分点，负数表示误差下降。',
        tbl(['拓扑','验证 V2','验证 V3','测试 V2','测试 V3','95% 下界','上界','建议'],[[t,link(t,'G1',split='val'),link(t,'G4_P2',split='val'),r.old,r.new,r.ci_low,r.ci_high,rec[t]] for r in paired.query("metric=='link_complex_pct' and op=='Pass' and scope=='ABC'").itertuples() for t in [r.topology]]),
        '![主结果](figures/overview.png)')
    put(Q,'executive_summary.md','\n\n'.join(s))
    chapter(1,'问题与范围','原始 AB 共 5,000 条。加入 4C 同时改变训练数量、区域比例和 P2 选轮依据。主实验衡量这项具体扩容策略，G5 固定组比例，单独考察嵌套样本规模。全部结论限于 Spectre 小信号 AC 的拟合。')
    chapter(2,'物理结构与历史版本','V1 从幅频拟合恢复复响应，V2 来自 MC-CPLX-01 的冻结 A4。保持 H=N(s)/[D(s)(1+s·τ)]，s=j2πf，差分输出除以 net3−net4，保留正值映射、非最小相位零点与历史极性。仅优化共享系数 θ。推理输入为电路 SI 参数与 Hz 数组，输出实虚部、复数、幅相与多项式，详见 [接口](model_contract.md)。',
        tbl(['拓扑','模型','输入维度','系数数','输入顺序'],[[t,v['model'],len(v['order']),v['count'],' → '.join(v['order'])] for t,v in REG.items()]))
    chapter(3,'正式数据与完整性','数据来自 demo/dataset_4abc，历史对照为 demo/dataset。每拓扑 4A 1,000 条、4B 4,000 条、4C 开发 4,500 条。计划盲测每拓扑 500 条，验收记录标记 NOT_RUN。未读取盲测，未补造样本。对齐 38,000 个 UID，原 AB 的参数、划分、1,201 点复数响应逐值一致。文件哈希、网表与差分定义见 [审计](input_audit.md) 和 [清单](experiment_manifest.json)。')
    ds=get('dataset_summary')
    chapter(4,'三阶段的分布','4C 仍有全局采样和高频定向采样。IND 的 OP 通过率由 AB 的 67.86% 提升到 C 的 72.82%，困难占比从 9.86% 降到 8.22%。Path 的困难占比从 10.26% 升到 11.40%。不同拓扑的新数据难度变化并不同步。各参数的上下界和分位数见 [分布表](dataset_distribution.csv)。',
        block(ds[ds.stage.isin(['4A','4B','4C'])],'topology stage n op_pass op_fail boundary_pct difficult cut'),graph('CTLE-Path','distribution'))
    chapter(5,'划分与防泄漏','沿用正式划分及种子 42。每拓扑 AB 为 4000 / 500 / 500，C 为 3600 / 450 / 450，合并后为 7600 / 950 / 950。训练、验证、开发测试按 UID 和重复组互斥。只有训练记录进入优化。原 AB 沿用 C0 历史难度，4C 用原 AB 冻结 C0 的 dB RMSE 与训练折外 P90 阈值分类。三个测试域相互重叠，不能叠加作独立证据。完整成员关系见 [划分](split_manifest.csv)。')
    chapter(6,'锁定 A4 损失','L = (M + 10⁻⁵‖θ−θ₀‖²) / 0.1² + C / 0.01²。M 为全设计全频点的幅度 dB 残差平方均值。C 为逐设计 Σ|H−R|² / (Σ|R|² + 10⁻³⁰) 的均值。R 是原始 Spectre 复响应。α=0，β=1，复残差含相位信息。圆周弦距损失仅记录。原始对数网格点等权，每十倍频程权重相同，与按线性 Hz 积分有别。无增益、符号、延迟对齐或频点删减。')
    chapter(7,'实验组与公平控制','G0 / G1 直接加载 V1 / V2。G2 的 4000、G3 的 5800 和 G4 的 7600 均从同一 V1 开始，沿用原 OP 正则先验。G3 在每个 4C 采样组内以种子 42、43、44 分别抽取，共补入 1800 条。G5 用三个 4000 子集交集的 OP，按原物理特征进行对数岭回归并保留原固定尾项，以此同时初始化和正则化。未使用 V1 系数或额外 AC 样本。交集由 split_manifest 的 shared_OP 标识。',tbl(['拓扑','共同 OP 训练设计数'],[[t,int(csv(R/t/'designs.csv').shared_OP.sum())] for t in REG]),'[训练子集分组比例](subsets.csv) · [选轮协议](model_selection_protocol.md)')
    chapter(8,'冻结模型与历史拟合复现','逐 UID 回归通过。G2-P1 的 4 组系数与历史 A4 逐值相等。AB 的通信主指标也复现，P2 仅在 Path 的 G2 选到不同轮次。',tbl(['拓扑','历史轮次','G2 P1','G2 P2','最大系数差','V2 AB 主指标 %'],[[r.topology,refs_epoch,r.P1,r.P2,r.max_V2_delta,link(r.topology,'G1','AB')] for r,refs_epoch in zip(train[train.group=='G2'].itertuples(),[7,3,5,5])]),'[逐指标回归](historical_regression.csv)')
    chapter(9,'训练与收敛','FP64 全批量阻尼 LM，复数为 complex128。初始阻尼 0.001，回退乘 6，成功乘 0.35，最多试探 14 次，上限 65 轮。未缩放目标下降小于 10⁻¹⁰ 时停止。块长 1000，末块按实际设计数累加。43 条样本用 17 和 43 两种块长交叉检查，更新相对差小于 3×10⁻¹³。耗时为迭代计算、训练和验证评价之和，不含落盘与审计。',tbl(['拓扑','次数','累计秒','G4 秒','峰值 MiB','合格 P1','合格 P2'],[[t,len(y),y.seconds.sum(),y[y.group=='G4'].seconds.item(),y.peak_MiB.max(),y.P1_valid.sum(),y.P2_valid.sum()] for t,y in train.groupby('topology')]),'47 次按下降阈值停止。Path 的 G5_4000_s43 达到 65 轮，P1 无合格候选，P2 选第 31 轮。未追加预算。G5 的无合格记录保留无约束最优值，只作诊断。',block(train[~train.P1_valid|~train.P2_valid],'topology group stop steps P1_valid P2_valid'),graph('CTLE-IND','training_G4'))
    chapter(10,'训练、验证和开发测试','下表为 G4-P2 在合并域上的均值，含 OP Fail。各规模使用自身训练 UID 的指标见 summary_by_split 中的 Fitted 行，ABC train 则固定为 7,600 条。Path 的训练误差也受到少量近抵消设计影响。',tbl(['拓扑','集合',*LABEL,'主指标 %'],[[t,k,*[metric(t,'G4_P2',k=m,split=k) for m in MAIN],link(t,'G4_P2',split=k)] for t in REG for k in ['train','val','test']]))

    desc=[];aux=[];cases=[];p95=[]
    for t in REG:
        b=csv(R/t/'designs.csv');y=retrieve(Q,t,'G4_P2')[b.split=='test']
        aux.append([t,y.near28_phase_bias.mean(),y.interp28_phase_bias.mean(),y.link_equiv_delay_ps.mean(),y.phase_share.mean(),y.delay_rmse.mean(),y.gd_analytic.mean()])
        desc.append([t,y.mag_mae.mean(),y.lf_gain_error.abs().mean(),y.peak_gain_error.abs().mean(),y.peak_freq_error_hz.abs().mean()/1e9,y.cutoff_error_hz.abs().mean()/1e9,y.cutoff_error_hz.isna().sum()])
    chapter(11,'幅频误差','以下配对表均为 ABC-Test。差值等于 V3 减 V2，改善百分比以 V2 为分母。IND 幅频均值下降，RC 上升。SD 和 Path 的区间跨零。第二表按 V3 统计，截止点取峰后首次下降 3 dB 处并在 Hz 上插值。任一曲线未穿越则该项缺测，保留其他评价。',pair('mag_rmse'),tbl(['拓扑','MAE dB','LF 绝对 dB','峰值绝对 dB','峰频绝对 GHz','截止绝对 GHz','不可比条数'],desc))
    chapter(12,'相位与等效延迟','逐点相位残差为 arg(H·conj(R))，单位为度。SD 和 IND 的全带相位改善有配对区间支持，另外两项不足以确认。下表补充 V3 原始近点与复数线性插值的有符号均值。等效延迟取 1–60 GHz 展开相位残差对角频率拟合斜率的负值，只作诊断。',pair('phase_rmse'),tbl(['拓扑','27.8612 GHz °','28 GHz °','等效时差 ps','相位 SSE 份额均值','数值 GD RMSE ps','解析模型 GD RMSE ps'],aux),graph('SD-CTLE','phase'))
    chapter(13,'复数响应','逐设计复数误差按参考能量开方归一化。总平方残差分解为 (|H|−|R|)² 与 4|H||R|sin²(Δφ/2)，已逐设计逐带核对。IND 的全带均值下降 0.77%，但最差值增加 0.65 个百分点。RC 均值上升 1.15%，两个设计达到严重退化门槛。Path 的均值略降但最大值上升 7.48 个百分点。',pair('complex_pct'),graph('CTLE-RC','compare_complex_pct'))
    chapter(14,'群时延','在实际角频率上展开相位并做非均匀二阶数值微分。模型另用 Re(D完整′/D完整−N′/N) 对照。第 12 节两列均使用同一参考数值导数。Path 的数值与解析模型结果均约 48.66 ps，说明进位误差不足以解释其高均值。极慢响应的单点导数绝对差仍可很大。RC 的全带和通信带均有退化。',pair('delay_rmse'),pair('link_delay_rmse'))
    chapter(15,'通信相关频段','第一表给出 AB、C、ABC 上 OP Pass 主指标。历史 V2 从 AB 迁至 C 时四拓扑误差均小幅上升。V3 在 IND 两域均有改善，SD 一升一降，Path 在 AB 上明确退化。第二表给出含 Fail 的 40–100 GHz 全部设计。IND 高频降约 1.20%，RC 降约 0.20% 且区间跨零。低频 0.0001–1、中频 1–10、核心 10–40、高频 40–100、链路 1–60 GHz 及两类 28 GHz 结果见 [分带表](summary_by_band.csv)。',pair('link_complex_pct','Pass',['AB','C','ABC']),pair('high_complex_pct'),graph('CTLE-IND','frequency'))
    chapter(16,'常规、困难和全体设计','同一 C0 分层下的全带复数 NRMSE。IND 常规与困难均改善，RC 两组均退化。SD 的困难组上升，抵消了大部分常规收益。Path 主要改善发生在困难组，常规组略升。',tbl(['拓扑','类别','条数','V2 %','V3 %','V3 P95 %','V3 池化 %'],[[t,z,metric(t,'G1',df=z,col='n'),metric(t,'G1',df=z),metric(t,'G4_P2',df=z),metric(t,'G4_P2',df=z,col='p95'),metric(t,'G4_P2',df=z,col='pooled')] for t in REG for z in ['Regular','Difficult','Full']]))
    chapter(17,'工作点通过与失败','下表均为全带复数百分误差。失败样本仍参与训练和全体评价。通过偏置检查也不保证动态预测可靠，Path 有通过 OP 且群时延偏差超过 10,000 ps 的测试设计。',tbl(['拓扑','OP','条数','V2 %','V3 %','V3 P99 %','V3 最差 %'],[[t,o,*[metric(t,g,op=o,col=c) for g,c in [('G1','n'),('G1','mean'),('G4_P2','mean'),('G4_P2','p99'),('G4_P2','worst')]]] for t in REG for o in ['Pass','Fail']]))
    chapter(18,'训练规模与精度','两张表分别对应历史域与完整域，各自采用相应的验证协议，单位为主指标 %。种子 SD 为不同训练子集上的样本标准差。仅一次运行的组无子集标准差。所有子集均计入诊断统计，请同时查看合格数。','### P1 · AB-Test',scale('P1','AB'),'### P2 · ABC-Test',scale('P2','ABC'),'### G3 与 G5 的各次结果','每个数均为同一 ABC-Test 上的 P2 主指标。星号表示无合格轮次。',tbl(['拓扑','G3 5800','G5 4000','G5 5800'],[[t,*[' / '.join(f'{link(t,g+"_s"+str(i)+"_P2"):.5f}'+('' if train[(train.topology==t)&(train.group==g+'_s'+str(i))].P2_valid.item() else '*') for i in SEEDS) for g in ['G3','G5_4000','G5_5800']]] for t in REG]),'每格顺序为 42 / 43 / 44。[两协议全部抽样结果](scaling_summary.csv) · [种子统计](seed_summary.csv)',graph('CTLE-IND','scale_link_complex_pct'))
    g5=get('paired_improvement').query("before=='G5_4000' and after=='G5_7600' and seed=='mean' and scope=='ABC' and op=='Pass' and metric=='link_complex_pct' and protocol=='P2'")
    chapter(19,'规模与分布变化','G5 嵌套分层比例固定，7600 端点三个种子完全相同，只训练一次。下表先对各 UID 求种子均值，再配对重采样。SD、RC、Path 的均值上升，IND 略降但区间跨零，且种子 43 在两档小规模上均无合格候选。G5 的初始化和正则中心与主实验不同，不能跨组把差额归因于单一因素。没有证据支持只增加同分布样本会普遍降低误差。',block(g5,'topology old new delta ci_low ci_high'),'所有配对按拓扑和相同 UID 独立实施，10,000 次有放回抽样，报告差值的 2.5% 和 97.5% 分位。每个测试 UID 只占一票。区间反映给定训练结果下的测试设计波动，不包含重新采样训练集的方差。多频段和多拓扑检验未校正多重比较，宜视作探索性证据。')
    tail=get('outlier_summary')
    final=tail[(tail.alias==tail.topology.map(alias))&(tail.scope=='ABC')&tail.metric.isin(['complex_pct','complex_sse','delay_rmse'])]
    chapter(20,'异常、尾部和单点影响','异常取超过 Q3 + 1.5 IQR 或上侧 MAD 标准分超过 3.5 的并集。下表为 V3 全体 ABC-Test。Top 列为比例，RMSE 和 NRMSE 采用逐设计指标平方份额，原始复数 SSE 直接求份额。cleaned 排除异常并集，loo_worst 只去掉最差设计。两者仅作影响诊断。所有正式主表保持原样本。',block(final,'topology metric union mean cleaned worst_id worst top1 top5 top10 loo_worst'),
        '严重退化要求同时上升超过 50% 和绝对门槛，幅频、相位、复数、时延分别为 0.05 dB、1°、1 个百分点、1 ps。V2 非上尾样本新超出同域 V2 最大值计为新增极端。四项全带指标在 ABC-Test 均未发现这种新增极端。原有异常加深的情形仍很突出。原始 SSE 列只按份额解读。',
        'IND_4C_D_000488 占 IND 原始复数 SSE 的 40.78%，SD_4C_D_001553 占 SD 的 7.14%。Path 中 MP_4B_001097 的归一化误差从 29.399% 增至 41.840%，独占平方和的 63.63%。原始 SSE 首位却是新增的 PATH_4C_D_001362，OP Fail，复数误差 12.689%，贡献约 21.63%。ARC_4B_001965 从 2.722% 升至 4.105%。这些例子说明平均指标会遗漏尾部风险。详细 UID 及逐点影响见 [异常清单](outlier_analysis.csv)。')
    path=get('path_special_analysis');pv=path[(path.model.isin(['G1',alias['CTLE-Path']]))&(path.scope=='ABC')&(path.split=='test')]
    chapter(21,'CTLE-Path 专项','取 U=2/Rs，主路 g=gm·U/(U+gm+gds)，辅助路 a 为辅助 gm。抵消比固定为 V1 的 |g−a|/(g+a)。AB 的 5000 条中有 65 条小于 0.1，C 的 4500 条中新增 29 条。测试中分别有 9 条和 4 条。历史 AB 由 V1 到 V2 的时延增量约 99.35% 来自这 9 条。',
        '在 ABC-Test，13 条近抵消设计的全带时延 RMSE 均值从 2098.62 升至 2294.64 ps，其余 937 条从 18.04 降至 17.50 ps。近抵消组增加的误差总和为 2548.35 ps，超过全体净增的 2042.37 ps。近抵消组通信带从 0.1625 降至 0.1600 ps，全体通信带却上升。V3 抵消比与全带时延误差的 Spearman 相关为 −0.460。P1 和 P2 选中相同系数，表中 G4_P1 即 V3。',
        block(pv[pv.region.isin(['ratio<.05','[.05,.10)','[.10,.20)','ratio>=.2','drop>0.5','lf<-30','peak>=40G'])],'model region n delay delay_max link_delay cplx rhp decay_med'),
        'MP_4B_002058 通过 OP，抵消比 0.022，LF 增益 −46.61 dB，V3 全带时延误差 10349.87 ps。MP_4B_001097 的压降 0.841 V，抵消比 0.402，残差约 98.9% 来自幅度项，两类风险应分开。新增 4C 中有 75 条高压降、28 条 LF 低于 −30 dB、337 条峰值频率至少 40 GHz。通过 OP 但全带复数误差超过 5% 的设计有 MP_4B_000626 和 PATH_4C_D_000539，后者属于训练集。训练样本 MP_4B_003303 的全带时延误差从约 10007 ps 升至 75343 ps，说明局部风险也存在于已见设计。',
        'Path 的右半平面零点总计在 V2 和 V3 均为 9514，全部 9500 条都有非最小相位零点。V3 最慢极点的时间常数中位数约 272 UI，范围 104–712 UI。扩容未消除低增益下的相位斜率敏感性或长记忆。',graph('CTLE-Path','cancellation'),graph('CTLE-Path','poles'))
    param=get('parameter_changes').query("from_version=='V2'");dev=get('device_changes').query("from_version=='V2'")
    chapter(22,'拟合系数与等效器件','以下比较 V3 与 V2。设备变化以全开发集的逐设计比值中位数汇总，列出偏离 1 最大的等效量。系数变化与等效器件量的变化不一一对应，不能据此推断制造参数改变。',tbl(['拓扑','系数差 L2','最大绝对差','支路','等效量','比值 P05','中位','P95'],[[t,np.linalg.norm(z.delta),z.abs_delta.max(),w.branch,w.field,w.p05,w.median_ratio,w.p95] for t,z in param.groupby('topology') for y in [dev[dev.topology==t]] for w in [y.loc[abs(y.median_ratio-1).idxmax()]]]),graph('CTLE-RC','parameters'))
    stab=get('stability_summary').query("model=='G4_P2'")
    chapter(23,'稳定性与极零点','74 组不同系数逐组在对应拓扑 9500 条开发设计上评估。输出有限，τ 均为正，全部严格真有理，未发现右半平面或虚轴极点。极点双尺度重算并验证多项式残差。下表为 V3。极零相对间距小于 0.001 计为近抵消，超过 1 THz 的极点按个计数。RC 近极零对多，IND 阻尼较低，均需在离散化时检查。表中导数相对差是解析与数值模型群时延之差的 RMS 除以解析 RMS。',block(stab,'topology n max_real min_tau min_damping near_pairs above_THz rhp_zeros slow_median slow_max gd_relative_p99 gd_relative_max'))
    grad=get('gradient_validation')
    chapter(24,'可微性与中心差分','验证集 40 个不同 UID，569 个模型与样本组合，共 111832 个标量检查。覆盖 AB/C 常规与困难、通过 OP、边界附近、高误差、Path 近抵消、IND 低阻尼和 RC 近极零对。采用 V2 方式，对 7 个频点的实部、虚部、幅频均值和每个升幂系数逐输入核对。输入方向按本身量级缩放，系数输出再按自身绝对值缩放。自适应相对步长不超过 10⁻⁵，双侧在采样箱内。θ 各分量以 10⁻⁶ max(1,|θ|) 作中心差分，核对全频 A4。',block(grad.groupby('topology').agg(uid=('uid','nunique'),checks=('checks','sum'),max_absolute=('absolute_error','max'),max_scaled=('scaled_error','max'),fail=('over_1e4neg','sum')).reset_index()),'绝对差按上述导数坐标计算，再除以 max(1,|自动微分值|) 为尺度化差。超过 10⁻⁴ 的检查为零。这里验证连续延拓，不代表离散制造网格可任意微调，也无法排除更靠近完全抵消的病态情况。')

    avg=get('four_topologies')
    chapter(25,'三代模型综合比较','以下为 ABC-Test 主指标，四拓扑共 2850 条 OP Pass。等权平均先在拓扑内取均值，样本加权则按各拓扑通过数加权。加权结果由 0.91166% 变为 0.91051%，量级远小于局部异常风险。',block(avg[(avg.scope=='ABC')&(avg.op=='Pass')&(avg.metric=='link_complex_pct')&avg.model.isin(MODELS)],'model equal n sample_weighted'),
        '严格历史协议下，四个拓扑在 AB 的 V2 与 G4 指标如下。SD 的验证协议会改变选中轮次，另外三者选中相同系数。',tbl(['拓扑','V2 %','G4-P1 %','G4-P2 %'],[[t,*[link(t,g,'AB') for g in ['G1','G4_P1','G4_P2']]] for t in REG]))
    chapter(26,'扩容的边际收益','下表取 P2 的同一主指标，相邻列显示后一步减前一步，单位为百分点。IND 第二步改善小于第一步，SD 在半量后回升。RC 与 Path 均未呈稳定下降。只有三个规模点，定向分布、局部极值、先验和早停都可能影响走势。较小的均值增益与持续的局部偏差提示要查模型表达能力，但尚不足以归因于物理结构上限。',tbl(['拓扑','4000 → 5800','5800 → 7600'],[[t,g3(t,'avg')-link(t,'G2_P2'),link(t,'G4_P2')-g3(t,'avg')] for t in REG]))
    chapter(27,'候选冻结与保护线','全部训练轨迹在测试前按 P1 与 P2 独立选轮。正式版本固定为 G4-P2。冻结时刻为 '+read(Q/'frozen.json')['at']+'。四个候选均通过 110% 幅频门槛。若改为 105%，SD 和 IND 均无合格轮次。120% 下四者选轮不变。仅在验证集上做敏感性分析。',block(sel[(sel.group=='G4')&(sel.protocol=='P2')],'topology guard limit eligible epoch mag link_pass'),'[冻结记录](frozen.json) · [显式模型编号](selected_models/registry.json) · [推理接口](model_contract.md)')
    chapter(28,'采用建议','SD 与 IND 满足预先规定的下一轮对照条件。建议优先验证 IND，保留 V2 做回退基线。SD 仅作并行对照，其旧域主指标和通信频段最差值均上升。RC 的全带幅频、复数和时延恶化，Path 的旧域主指标和慢响应风险仍在，两者暂不替换。未据测试结果回挑其他轮次。')
    chapter(29,'后续 M3 接入建议','先用显式 ID、SI 输入和完整分母进行离线接口核对。核查极性、非最小相位零点、连续转离散频响、记忆窗口和反向传播。IND 需留意低阻尼和通信带时延小幅增加。Path 先做抵消、起始状态和长记忆敏感性检查。未修改 M3，未执行通信训练或逆向优化。当前结果不能推出 BER、眼高或眼宽的改善。')
    chapter(30,'限制与下一步','当前仅覆盖开发集范围，4C 仍为开发数据。未运行外部仿真，未验证独立盲测或器件工艺角。在下一轮独立协议中优先区分近抵消、压降和高频寄生机理，并对候选采用预先固定的尾部约束。本次不修改既定损失和筛选标准。')
    representatives=get('representative_index')
    add('## 附录 A　逐拓扑图表','各拓扑含独立规模曲线、分位数、逐设计 CDF 与散点、工作区域以及 12 条训练轨迹。图中 P1 和 P2 虚线只表示所选轮次。')
    for t in REG:
        folder=Q/'figures'/t
        names={'compare':'逐设计 CDF 和散点','scale':'规模曲线','training':'训练与验证','other':'物理与分层诊断'}
        add('### '+t)
        for prefix,cn in names.items():
            files=[f for f in sorted(folder.glob('*.png')) if (f.stem.startswith(prefix+'_') if prefix!='other' else f.stem.split('_')[0] not in names)]
            add('**'+cn+'**　'+' · '.join('['+p.stem.removeprefix(prefix+'_')+']('+p.relative_to(Q).as_posix()+')' for p in files))
    add('## 附录 B　历史异常与代表设计','点击样本编号可打开幅频、相位、群时延和预测误差图。表中为可检验的解释线索，未作因果归因。15 条历史样本中 3 条属于训练集，12 条属于测试集。完整 UID、采样组、工作点、MOS、参数、极零点分别见 [索引](representative_index.csv) 和 representatives 下各拓扑的 CSV。',tbl(['样本','集合','OP','类别','V2 %','V3 %','V2 ps','V3 ps','线索'],[[f'[{w.sample_id}]({w.file})',w.split,'Pass' if w.op_pass else 'Fail',w.role,w.V2_complex_pct,w.V3_complex_pct,w.V2_delay_rmse,w.V3_delay_rmse,w.hypothesis] for w in representatives.itertuples()]))
    msg='\n\n'.join(s)
    put(Q,'report.md',msg)
    style="""body{margin:0;background:#f5f7fa;color:#213548;font:16px/1.75 'Segoe UI','Microsoft YaHei',sans-serif}main{max-width:1160px;background:white;margin:auto;padding:4vw}h1,h2,h3{color:#113957;line-height:1.35}h1{font-size:2em}h2{border-top:1px solid #c7d3db;padding-top:1.6em;margin-top:2.3em}h3{margin-top:2em}a{color:#007769;text-underline-offset:3px}img{max-width:100%}table{display:block;overflow:auto;font-size:14px;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:6px 9px;border-bottom:1px solid #dde6ed;white-space:nowrap;text-align:right}th{background:#183d58;color:#fff}tr:nth-child(even){background:#f0f6fa}td:first-child{text-align:left;font-weight:600}td:last-child{white-space:normal;min-width:6em}tr:hover{background:#def4ef}@media print{body{background:white}main{padding:0}table{font-size:10px}td,th{padding:3px}h2{break-after:avoid}tr,img{break-inside:avoid}}"""
    html=markdown.markdown(msg,extensions=['tables','toc','fenced_code'])
    put(Q,'report.html','<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MC-CPLX-02 | 数据规模与泛化</title><style>'+style+'</style><main>'+html+'</main></html>')
    put(Q,'model_selection_protocol.md',"""# 选轮和统计约定

G2–G5 共 48 条完整轨迹。P1 使用 500 条 AB 验证集，P2 使用 950 条 ABC 验证集。候选为更新后有限且稳定的轮次。全体验证设计平均 dB RMSE 上限为同域 V1 的 1.10 倍。按 OP Pass 的 1–60 GHz 复数百分误差、通过者全带相位、全部设计全带复数 P95、P99、最差值、轮次升序。零合格记录仅保留无约束最优作诊断。1.05 与 1.20 只用于敏感性分析。主候选固定 G4-P2。通过门槛且验证主指标优于 G1 时进入后续对照，保留历史基线。

汇总按设计等权，std 使用总体标准差，种子 SD 使用样本标准差。池化 RMSE 对逐设计 RMSE 平方平均开根号，复数池化按总残差与总参考能量比开根号乘 100。P95、P99 用线性分位数。各频段按闭区间取原始频点。精确 28 GHz 在 Hz 上对预测、参考实虚部和数值时延分别做线性插值。符号为预测减参考。分层阈值列 le1 至 le6 的顺序见 resolved_config.yaml 的 thresholds，above 是超过最后阈值的比例，缺少的档留空。地区表只列非空交叉单元。主结果包含所有 OP 和异常样本，另列 OP Pass 指标。

paired_improvement 的 seed=mean 按相同 UID 先求不同种子的均值。重采样在每个拓扑、域和 OP 集合内进行，同一配对共用 10000 次索引，rng 为随机种子。CI 是均值差的百分位区间，未校正多重比较。G5 含无合格候选的描述性结果，核查 seed_summary 中的 qualified。按 V2 上尾定义筛选新增极端，严重退化须满足两个门槛。SSE 的 severe 列仅作相对增幅诊断。详细定义见配置与报告第 20 节。

[运行前锁定配置](resolved_config.yaml) · [两协议敏感性](validation_selection.csv) · [冻结清单](frozen.json)
""")
    conf=read(PLAN)
    conf.update(optimizer_settings={k:C[k] for k in ['max_steps','lambda0','up','down','trials','stop_unscaled','chunk','zero_guard','scales']},architecture=REG)
    put(Q,'resolved_config.yaml',yaml.safe_dump(conf,allow_unicode=True,sort_keys=False))
    print(len(s),len(html),len(representatives))

