"""Chinese research report. Tables are generated from the same release as the figures."""
from .common import *
import markdown

def table(header,rows):
    def row(w):return '| '+' | '.join(str(k).replace('|',' / ') for k in w)+' |'
    keys=header.split()
    return '\n'.join([row(keys),row(['---']*len(keys)),*[row(w) for w in rows]])
def fmt(v):return f'{v:.5g}'
def sid(x):return x.split('|')[-1]
def pct(x):return f'{100*x:.1f}%'
def report(d,root):
    def val(s):return csv(d/(s+'.csv'))
    info=read(d/'experiment_manifest.json')
    g=val('per_design_metrics/g64')
    p=g[g.numeric_op_pass]
    u=val('designs')
    y=val('state_space_validation')
    freq=val('frequency')
    op=freq[freq.uid.isin(p.uid)]
    rank=val('ranking_metrics')
    top=val('topk')
    rule="metric=='mse' and rule=='cal' and s==64 and seed==0"
    main=rank.query(rule)
    recall=top.query(rule).pivot(index=['scope','fc','version'],columns='K',values='recall')
    fd=val('gradient_validation')
    nb=val('gradient_direction_validation')
    band=val('band_ranking').query("metric=='mse' and version=='V2'")
    intro=f"""# E1-B-03　四拓扑 Model C V2 接入连续时间 M3

**{root.name}**　·　{K['baseline']}　·　56 GBd Gray PAM4　·　历史开发测试集

## 核心结论

**允许接入，适合分拓扑初筛。建议有条件进入小步、受约束的可微实验，保留 AC 复核。** 四拓扑 20,000 个设计通过数值验证。固定 64 SPS、三个种子，1,472 个 OP Pass 设计在三信道等权平均的未对齐波形 NRMSE 从 {p.V1_wave.mean():.3%} 降至 {p.V2_wave.mean():.3%}，相对下降 {1-p.V2_wave.mean()/p.V1_wave.mean():.1%}。R3 判决 MSE 平均绝对误差只从 {p.V1_mse.mean():.6f} 变到 {p.V2_mse.mean():.6f}。

**首选相同，优秀区域仍可能排错。** V1、V2 和 P3 校准在 10、20、40 GHz 的联合池都命中 P3 测试冠军。40 GHz 全局 Top-10 召回率却从 50% 降到 30%，参考前 1% 的 105 对里反转从 35 增到 44。单看全局相关性会高估选型可靠性。

**建议每拓扑每信道保留 20 个。** 初扫可用 8–16 SPS，40 GHz 不在此处硬截断。先以 32 SPS 复筛，再以 64 SPS 三种子正式排序，入围后用 128 SPS 和独立 P3 复核。眼图临界或排名变化时检查 256/512 SPS。64 SPS 三种子均值下，每拓扑 Top-5 都包含该拓扑的 P3 冠军，但 40 GHz 的 IND 正好排第五。Top-20 给候选多样性留余量，不能保证全部召回。

**梯度只对冻结代理的平滑目标成立。** 主步长两种 MSE 与 ISI 共 4,320 项全部通过。能量 1,438/1,440，Path 两项独立递推复核通过。已有 AC 邻居中一阶投影与参考差值同号 {nb.grad_ac.mean():.1%}。这不足以认证真实电路局部灵敏度。不建议据此直接大步更新或宣称硬件达标。

{table('GHz 冠军 P3测试MSE V2首选的P3名次 绝对Regret',[[a.fc,sid(a.best_uid),fmt(a.truth),int(a.pred_rank),fmt(a.regret)] for a in main.query("scope=='All' and version=='V2'").itertuples()])}
"""
    (d/'executive_summary.md').write_text(intro+'\n详见 [完整报告](report.md) 和 [复核说明](README.md)。\n','utf8')
    body=[intro]
    add=body.append
    def fig(name,label):
        add(f'![{label}](figures/{name}.png)\n\n*{label}*')
    add("""## 1　数据、物理链路和测量边界

批准使用的 V2 来自 MC-CPLX-01 的 mc_20261227T160758_297245Z，均为 A4、seed 42。原注册表按 run_id 寻址，适配层按拓扑映射。逐文件完整 SHA256、原方程和 SI 参数顺序已核对，表中仅缩写供识别。V1 来源于历史 E1-B-01，基准复用 E1-B-02A/B。未重拟合、训练、优化或运行电路仿真。未使用 V3、4C 或盲测。""")
    add(table('拓扑 结构 轮次 输入数 系数数 联合阶数 OP通过/500 系数签名',[
        [t,e['architecture'],e['epoch'],len(e['order']),e['n'],int(y[y.topology==t].joint.max()),K['expected'][t][2],e['sha256'][:12]] for t,e in read(d/'model_registry.json').items()]))
    add("""四库各 5,000 个设计，原 4A/4B train、val、test 各 4000、500、500。以完整 UID 连接物理参数、原始行和 AC 复数矩阵。2,000 个开发测试设计全部计算，528 个 OP Fail 仅作诊断。17 个 RC 扩展框外设计保留原通信评价，局部扰动避开越界。详见 [输入审计](input_audit.md) 及 [事前协议](protocol.md)。

发送电平 −3、−1、1、3，112 Gb/s，UI 17.857 ps，Nyquist 28 GHz。IID 种子 42、43、44。周期 5120/18432 UI，从索引 80 起分别取 4096 UI 校准和 16384 UI 测试。无噪声、抖动。每段按周期不动点初始化，先读后推进。二阶 Butterworth 信道截止 10/20/40 GHz。

- P1 的 V1、V2 由 SI 升幂系数构造 q=s/Rs 连续状态空间。完整分母已含 τ 极点，保留原差分极性和右半平面零点。先联合再 ZOH，按 UI 推进并精确读取分数时刻。
- P2 的 F1、F2 在 1201 个原始频点取复响应。P3 的 AC 独立取库中实部与虚部。三者以 Hz 三次样条插值，DC 取 100 kHz 实部，80–100 GHz 余弦过渡，乘信道和矩形保持的 sinc 与线性相位，以共轭频谱合成周期波形。无带外测量。
- R1 固定半 UI、单位增益，R2 共享 P3 校准，R3 各路径用独立校准段在 0–9 UI 内搜索仿射最小 MSE，锁定后测试。门限为 −2、0、2。原始波形误差不校正时延、极性或增益。""")
    fig('paths','五路径共用符号流、信道与接收规则。图中首列标识响应来源。')
    co=val('coefficient_validation')
    q=val('sps_convergence')
    tail=val('pulse_tail')
    add('## 2　数学实现验收 · PASS')
    add(table('检查 范围 最大误差',[[k,n,fmt(x)] for k,n,x in [
        ('API与多项式','20,000 × 1201',co.polynomial.max()),('连续状态与多项式','20,000 × 25',co.state.max()),('联合频响与乘积','60,000 × 25',y.joint_err.max()),('阶跃留数参考','每设计轮换一信道',y.step_err.max()),('8与64共同点','20,000 短例',y.grid.max()),('长例共同点','43 × 3',q.s8_s64.max()),('分块拼接','43 × 3',q.block.max()),('周期闭合','43 × 3',q.closure.max()),('CPU/GPU系数','每拓扑前64',co.cuda64.max()),('抽取对独立8倍','12组',val('extraction').downsample.max()),('历史V1/F1/P3接收','12组',val('historical_replay').receiver.max())]]))
    add(f"""频响、波形与阶跃用二范数误差除以 max(参考范数, 1e−11)，闭合及历史标量用最大绝对差，阈值 1e−8。全数稳定、严格真有理，8 SPS 最大离散谱半径 {y.rho.max():.8f}。四拓扑最慢极点和近极零对见 stability_summary.csv。上表只约束实现间的一致性。

Path 最长时间常数 {y.slow_ui.max():.2f} UI。8 SPS 脉冲在 64、4096、16384 UI 后的最大剩余能量平方根占比分别为 {fmt(tail.L64.max())}、{fmt(tail.L4096.max())}、{fmt(tail.L16384.max())}。43 个历史代表例的启动偏差经 80 UI 后最高 {fmt(q.guard80.max())}，16384 UI 后 {fmt(q.guard16384.max())}。80 UI 保护段不能代替周期稳态。""")
    add('## 3　先看异常和分布，再比较误差')
    rows=[]
    for pool,z in [('Pass',p),('Fail',g[~g.numeric_op_pass]),('全部',g)]:
        for difficulty,w in [('Full',z),*list(z.groupby('difficulty'))]:
            v=w.V2_wave
            rows.append([pool,difficulty,w.uid.nunique(),*[f'{n:.3%}' for n in [w.V1_wave.mean(),v.mean(),*v.quantile([.5,.9,.95,.99,1])]]])
    add(table('OP 分层 UID V1均值 V2均值 V2中位 P90 P95 P99 最大',rows))
    out=val('outlier_pass').query("metric=='wave'")
    v=out.loc[out.V2.idxmax()]
    add(f"""上表为 64 SPS 原始波形 NRMSE。先在 UID × 信道内平均种子再汇总。历史难度不变。各拓扑与信道分别标记上侧 1.5 IQR 和稳健 MAD z>3.5，两版并集标记 {int(out.union.sum())}/{len(out)} 个设计信道对。全量主表未删除任何困难点。剔除并集后两版均值为 {out[~out.union].V1.mean():.3%} 和 {out[~out.union].V2.mean():.3%}。最大 OP Pass 误差来自 {v.sample_id}，{v.fc} GHz，组内平方贡献 {v.V2_share:.2%}，留一均值 {v.V2_loo:.3%}。其余逐点分析见 outlier_pass、outlier_fail、outlier_all 与 sensitivity_outliers。

连续指标按拓扑和信道对完整 UID 做 10,000 次配对 bootstrap，报告 V2−V1 的 95% 分位区间。跨信道重复项不充作独立 UID。排序逐种子、逐网格与改变参考窗复测。""")
    ci=val('v1_v2_comparison').query("metric=='wave'")
    add(table('拓扑 GHz V1波形 V2波形 差值及95%区间(百分点) 改善数/总数',[
        [a.topology,a.fc,f'{z.V1_wave.mean():.3%}',f'{z.V2_wave.mean():.3%}',f'{100*a.delta:.3f} [{100*a.low:.3f}, {100*a.high:.3f}]',f'{a.improved}/{a.n}']
        for a in ci.itertuples() for z in [p[(p.topology==a.topology)&(p.fc==a.fc)]]]))
    fig('cdf','按拓扑汇总三信道的未对齐 NRMSE。')

    add('## 4　频响、波形、眼图和判决')
    add(table('版本 幅度dB 相位° 复数NRMSE 1–60GHz 10–40GHz 40–100GHz 群时延ps',[[name,*map(fmt,w[['mag','phase','complex','band1','band10','band40','gd']].mean())] for name,w in op.groupby('version')]))
    add('相位采用圆周差，群时延用解缠后的残差斜率。低频抵消处导数易被放大。每个设计的加权复数误差按实际 Δf 对 sinc² 与信道功率加权积分。幅度 RMSE 和平均群时延误差略增，复数和圆周相位误差下降。')
    fig('freq','OP Pass 频域指标。群时延图用对数纵轴。')
    add(table('64SPS均值 V1 V2',[[label,fmt(p['V1_'+k].mean()),fmt(p['V2_'+k].mean())] for k,label in [
        ('wave','P1原始波形NRMSE'),('sample','R3采样NRMSE'),('time','采样时差UI'),('fixed_mse','R1 MSE绝对差'),('shared_mse','R2 MSE绝对差'),('mse','R3 MSE绝对差'),('eh','最小眼高绝对差'),('ew','最小眼宽绝对差UI'),('isi','ISI绝对差'),('ser','SER绝对差'),('ber','BER绝对差'),('AC_own_disagree','判决不一致率')]]+
        [['P2对P3波形',fmt(p.F1_wave.mean()),fmt(p.F2_wave.mean())],['P1对P2波形',fmt(p.V1_F1_wave.mean()),fmt(p.V2_F2_wave.mean())]]))
    add(f"""P1 两版直接波形差 {p.V1_V2_wave.mean():.3%}，以 V2 为分母。各差值相关，不能相减认定某一独立误差贡献。R1 的 MSE 差显著收窄，独立仿射校准吸收了一部分幅度和采样误差，R3 MSE 变化小。IND、RC 的 R3 MSE 平均绝对差下降，SD、Path 略升。

三个眼分别按相邻电平的 1% 和 99% 分位差测量，负眼高保留。宽度统计有效格点，左右余量插值，最小 EW 大于零判开。ISI 以主游标归一化，±24 UI 为主体，加 tail48/256/4096 分别得到相应总量。主游标小于 1e−11 时不定义归一化。逐种子表记录原始眼高、归一化眼高、独立眼宽、游标、误码与总位数。单种子 16,384 符号、32,768 比特。零错误仅限本段无噪声序列。""")
    eye=val('eye_pass')
    add(table('64SPS/R3 参考闭判闭 参考闭判开 参考开判闭 参考开判开',[[name,*[int(w[(w.truth==a)&(w.model==b)]['count'].sum()) for a,b in [(0,0),(0,1),(1,0),(1,1)]]] for name,w in eye.groupby('version')]))
    for k,label in [('metrics','各拓扑绝对误差。'),('scatter','R3 预测与 AC 参考。虚线为相等线。'),('changes','逐样本误差变化和频谱加权误差。负差表示改善。')]:fig(k,label)
    add('## 5　选型风险和候选损失')
    add("""主评价用模型校准段的 Decision MSE 升序选型，在 P3 测试段定名次。另列同测试段描述性排序 own 和 P3 自校准基线 AC/cal。EH、EW 越大越好，ISI、BER 越小越好。Top-K 边界分数名额，同分无放回计算期望最优参考值。并列 UID 仅供展示，期望召回率取名额权重内积除以 K。严格反转排除并列，参考非并列而代理并列计半对。常数向量相关系数留空。

Top-1 绝对损失等于首选参考损失减最小参考损失。Top-K 对名单取最优参考值再减全池最优值，代表后验复核的理想收益上界。相对量在参考最优绝对值 ≤1e−11 时留空。百分比名额向上取整。""")
    add(table('GHz 模型 Spearman τ-b 成对正确 R@5 R@10 R@20 R@1% R@5% Top1损失',
        [[a.fc,a.version,f'{a.spearman:.6f}',fmt(a.kendall_b),pct(a.pair_accuracy),*[pct(w[k]) for k in ['5','10','20','1%','5%']],fmt(a.regret)] for a in main.query("scope=='All'").itertuples() for w in [recall.loc['All',a.fc,a.version]]]))
    add('V1 与 V2 在联合池都命中三个冠军，所以各档绝对 Regret 均为零。40 GHz P3 自选的 Top-5/10/20 全部召回，代理名单偏离超过这组有限序列的自选偏差。六对跨拓扑的 V2 成对正确率范围如下，Pearson、Spearman、τ-b 在对应两拓扑的合并集合计算，成对计数仅计跨拓扑对。')
    cross=val('pairwise_ranking').query("metric=='mse' and version=='V2' and s==64")
    add(table('GHz 最低 最高 最低组合',[[fc,pct(w.pair_accuracy.min()),pct(w.pair_accuracy.max()),a.left+' × '+a.right] for fc,w in cross.groupby('fc') for a in [w.loc[w.pair_accuracy.idxmin()]]]))
    add(table('拓扑 GHz V2首选在P3名次 P3冠军在V2名次 R@5 R@10 R@20 绝对Regret@1 Regret@5',
        [[a.scope,a.fc,int(a.pred_rank),int(a.ref_rank),*[pct(w[k]) for k in ['5','10','20']],fmt(a.regret),fmt(b)] for a in main.query("scope!='All' and version=='V2'").itertuples()
          for w in [recall.loc[a.scope,a.fc,a.version]] for b in [top.query(rule).set_index(['scope','fc','version','K']).loc[(a.scope,a.fc,'V2','5'),'regret']]]))
    add("""40 GHz IND 代理冠军 IND_4B_001662 的 P3 名次为 14，P3 冠军在 V1 第 8、V2 第 5。Path 首选为 MP_4B_000041，P3 第 3。Top-5 在 12 组、三个单种子分别按同档参考均保住冠军。保住冠军和覆盖整组优选电路是两种目标，IND 40 GHz 的 Top-10 只覆盖四个。

参考前列为事后诊断。40 GHz 前 1% 准确率 66.7% → 58.1%，前 5% 却由 75.4% → 77.2%。前 10% 的 10,878 对中，V2 反转 1,217 对。用种子变号标记 144 对、用相同种子 32/64 SPS 变号标记 1,030 对，排除这些不稳定对后分别仍有 1,151 和 953 对反转。严格表未更改。elite_rank 中 percent=0 指两模型校准与 P3 测试前 5% 并集。""")
    for k,label in [('ranks','联合池全局与前 5% 名次。'),('elite','40 GHz 参考前 15 名的成对反转，矩阵对称展示。'),('topk','联合池召回与绝对损失。'),('recheck','拓扑内复核的上界，首选失误在小名单中可以纠正。')]:fig(k,label)
    add('## 6　SPS、入围池和参考频带')
    pooled=rank.query("scope=='All' and seed==0 and metric=='mse' and version=='V2' and rule=='cal'")
    add(table('GHz SPS V2首选 同档P3名次 同档Regret',[[a.fc,a.s,sid(a.proxy_uid),int(a.pred_rank),fmt(a.regret)] for a in pooled.itertuples()]))
    add("""8、64 SPS 全池三个种子。16、32 SPS 全池只用 42。用于隔离网格效应的同种子结果在 ranking_metrics 的 8、64 档取 seed=42，16、32 档取 seed=0。8 SPS 看似命中 20 GHz 同档冠军，但改用 64 SPS 的参考冠军，其在 8 SPS 的 V2 名次已是第 4。40 GHz 同理为第 11，拆分 IND、Path 后为第 39、34。粗筛不能过早裁掉候选。

128 SPS 每信道合并各档 V1/V2 校准均值前 20 及历史入围，分别有 20、25、48 个有效候选。另有 45 个诊断工况，三种子共 414 条。排名只在这些入围池内成立。下表给出 P3 测试最佳 MSE 和与 V2 校准排名的 Spearman。""")
    add(table('GHz 方案 池大小 P3冠军 MSE Spearman 反转数',[[a.fc,a.band,a.n,sid(a.best_uid),fmt(a.best_loss),fmt(a.spearman),a.reversals] for a in band.itertuples()]))
    q=val('reference_sensitivity')
    add(table('参考扰动 统计 波形NRMSE MSE差 眼高差 眼宽差UI ISI差',[[m,k,*[fmt(getattr(q[m+'_'+j],k)()) for j in ['wave','delta_mse','delta_eh','delta_ew','delta_isi']]] for m in ['edge90','zero'] for k in ['mean','max']]))
    add("""edge90 将余弦起点从 80 改到 90 GHz。zero 仅移除 DC，是压力测试。上述两种改变均未更换三个池内冠军或拓扑。40 GHz 的过渡带改变仍让 1,128 对中的 122 对参考次序不稳，最佳 MSE 约减半。100 GHz 足以开展有 AC 复核的算法探索。要判定微小差距及带外延拓，建议优先对 SD_4A_000354、IND_4B_001662、IND_4A_000383、IND_4B_002844、MP_4B_000041、MP_4B_001386 复查 100 kHz 到 150 和 200 GHz 两档，保留原网格重叠区，比较过渡窗和入围次序。MP_4B_000626 为 OP Pass 波形异常，另查低频抵消和 DC。此处仅列建议。

事后对 40 GHz 历史例、错选配对与各信道 seed 42 眼宽受过渡带影响最大例加密，9 个设计信道对、V2 与 P3。以 512 SPS 为暂定参照，原网格参考量为采样 1%、时差 0.002 UI、EH 0.02、EW 0.02 UI、ISI 0.001。它们仅用于分辨率判断。""")
    dense=val('dense_grid').set_index(['uid','fc','version'])
    def gap(s):
        z=dense[dense.s==s]
        return (z-dense[dense.s==512]).abs().max()
    add(table('SPS 最大时差UI MSE差 EH差 EW差UI ISI差',[[s,*map(fmt,gap(s)[['time','mse','eh','ew','isi']])] for s in [64,128,256]]))
    add('128 SPS 的眼高仍可能越过网格参考量。加密样本未覆盖全部候选，不能认定 512 SPS 已全局收敛。')
    fig('grid','首选的同档 P3 名次及各拓扑用已有 AC 数据重建的最佳 MSE。')
    fig('sensitivity','上排为参考扰动，下排为选定工况的网格复核。')

    add('## 7　历史样本与高风险区域')
    hist=g[g.sample_id.isin(K['historical']) & g.fc.eq(40)].merge(y[['uid','dc','slow_ui','pz_gap']]).merge(u[['uid','cancel_ratio']]).merge(freq[freq.version=='V2'])
    add(table('40GHz历史例 OP 压降V 慢极点UI 群延迟RMSE(ps) V1波形 V2波形 V2校准MSE P3测试MSE',[
        [a.sample_id,'通过' if a.numeric_op_pass else '失败',fmt(a.drop_v),fmt(a.slow_ui),fmt(a.gd),f'{a.V1_wave:.2%}',f'{a.V2_wave:.2%}',fmt(a.V2_cal_mse),fmt(a.AC_own_mse)] for a in hist.itertuples()]))
    rc=y[y.topology=='CTLE-RC'].merge(u[['uid','sample_id','numeric_op_pass','difficulty']]).query('numeric_op_pass').sort_values('pz_gap').iloc[0]
    add(f"""- IND_4B_001662 与 IND_4A_000383 在约 28 GHz 的有符号相位误差分别从 +1.83°、+1.75° 变到 +0.27°、−0.49°。20–40 GHz 残差斜率为 −0.0056、−0.0424 °/GHz，峰值 21.88、29.51 GHz，最低阻尼比 0.756、0.623。相位修正与振铃残差不足以分辨低 MSE 区的微小差别。IND_4A_000467 和 IND_4B_001841 在各自目标信道获选，IND_4B_001346 在 8 SPS、20 GHz 获选。
- Path 的 MP_4A_000653 和 MP_4B_002058 历史 cancel_ratio 约 0.0055 和 0.022，V2 DC 约 −0.00208 与 +0.00425。低频近抵消要联合看群时延与压降。MP_4B_001097 压降约 0.84 V，OP Fail，不能进入候选。16 至 8192 UI 等长正负游程，启动及末端差值见 long_runs.csv。
- RC 在 OP Pass 中最接近的极零对为 {rc.sample_id}，归一化距离 {rc.pz_gap:.3g}，分层 {rc.difficulty}。不取消极点，保留 Difficult 和边界样本复核。SD_4A_000354 的附加 τ 约 0.164 ps。SD 的 40 GHz 参考冠军在 8/16/32/64 SPS 的拓扑内 V2 名次为 3/2/2/1。
- special_cases.csv 逐拓扑逐信道列出时差跳变、眼图极差、波形改善或退化、排名退化与频响和通信相对名次相悖的案例。排名退化按相对 P3 的名次绝对偏差增量计算。""")
    for k,label in [('ind','IND 相位残差、脉冲尾部与高频振铃。'),('path','长游程基线漂移，按符号重复长度测量。'),('tail','Path 脉冲长尾和启动偏差，黑虚线读右轴。'),('SD_4A_000354','40 GHz 联合冠军。'),('IND_4B_001662','40 GHz IND 错选。'),('IND_4A_000467','10 GHz 联合冠军。'),('MP_4B_001097','Path 工作点失败，仅诊断。')]:fig(k,label)
    add('## 8　端到端微分和已有 AC 割线')
    forward=val('gradient_forward')
    add(f"""每拓扑 12 个 OP Pass，含两难度、各信道优秀者、边界、最慢极点、低阻尼和近抵消。三个信道共 144 个条件，64 SPS，seed 42。输入为 SI 参数的自然对数，梯度覆盖全部物理坐标和两个随机单位方向。只在参数框内作双侧连续扰动，不裁剪，不处理工艺离散化。

可微 V2 直接使用冻结系数。联合矩阵指数给出精确矩形保持响应，利用 (I−Aᴺ)⁻¹B 计算周期脉冲，再对符号做循环卷积，初始状态的参数导数保留。与独立状态递推逐工况先验算，再求导。测试采样、校准采样和四目标最大误差分别为 {fmt(forward.wave.max())}、{fmt(forward.cal.max())}、{fmt(forward.objective.max())}。

power 为整段波形均方，fixed 固定中心校准的时刻与仿射参数，affine 固定时刻且允许校准段最小二乘参数参与求导，isi 取 ±24 UI。离散选时、硬判决、BER、眼图分位数均未作连续求导。主判据为绝对差 ≤1e−8 或除以 max(|AD|, |FD|, 1e−11) 后 ≤1e−4。""")
    add(table('步长 目标 通过/总计 最大绝对差 最大尺度差 最小余弦 同号',[[f'{step:.0e}',name,f'{w.ok.sum()}/{len(w)}',fmt(w.absolute.max()),fmt(w.scaled.max()),f'{w.cosine.min():.12f}',pct(w.same_sign.mean())] for (step,name),w in fd.groupby(['step','objective'])]))
    add(f"""主步长 1e−5 共通过 5,758/5,760 项。三档 AD 中非有限值 {int((~np.isfinite(fd.ad)).sum())}，零值 {int((fd.ad==0).sum())}，绝对值小于 1e−8 共 {int(fd.tiny.sum())} 项。全三档保留 31 项超差。MP_4B_000542 的 rmul_ohm 在 20、40 GHz 能量差分绝对误差分别 1.097e−8、1.212e−8。独立 SciPy 矩阵指数和逐 UI 状态递推同一步长得到 1.05e−10、1.47e−10，支持原差分存在消减误差。1e−6 的 28 项也在独立同档复核通过。1e−4 的 IND_4B_001371 固定接收 dir1 复核仍超差，改用预定主步长通过，符合大步长截断敏感。保留原判定与 [独立复核明细](gradient_replay.csv)。

邻居仅由参数决定。同拓扑、同 4A/4B、同 sampling_group、测试池且 OP 通过、在参数范围内，按训练集 log 参数标准差缩放，取最近至多五点。中心的时刻、仿射增益、偏置同时作用于两端 V2 和 P3。比较 log 参数梯度点积、V2 有限变化、AC 有限变化。{len(nb)} 条记录含跨信道重复，距离范围 {nb.distance.min():.3f}–{nb.distance.max():.3f}，中位 {nb.distance.median():.3f}，无法当作无穷小扰动。""")
    bins=pd.qcut(nb.distance,4,duplicates='drop')
    add(table('分组 条数 距离中位 梯度与V2 V2与AC 梯度与AC',[[str(label),len(w),fmt(w.distance.median()),pct(w.grad_model.mean()),pct(w.model_ac.mean()),pct(w.grad_ac.mean())] for label,w in [('全部',nb),*list(nb.groupby('topology')),*list(nb.groupby(bins,observed=True))]]))
    add('有限差值的方向吻合度远高于一次线性投影。建议下一步先在可行域内部、各拓扑各选 Regular、Difficult 和优秀例，小范围双侧改变单参数及联合方向，分档验证缩步收敛、工作点和独立 AC，固定接收与重校准分开报告。任何物理仿真留待用户安排。')
    fig('gradients','自动微分、独立方向和数据库距离。')
    add('## 9　按工况的工程建议')
    limits={'CTLE-IND':'低阻尼、谐振','CTLE-RC':'扩展框、近抵消','SD-CTLE':'附加极点、边界','CTLE-Path':'慢极点、抵消、压降'}
    verdict=[]
    for a in main.query("scope!='All' and version=='V2'").itertuples():
        t=a.scope
        w=p[(p.topology==t)&(p.fc==a.fc)]
        z=fd[(fd.topology==t)&(fd.fc==a.fc)&(fd.step==1e-5)]
        verdict.append(dict(topology=t,fc=a.fc,m3='PASS',screen='CONDITIONAL PASS',retain='CONDITIONAL PASS',
          top1='FAIL' if a.pred_rank>1 else '仅本池命中',grid='128+加密' if a.fc==40 else '128复核',ac='必复核',inverse='限小步',limit=limits[t],
          wide='优先' if a.fc==40 else '必要时',refit='证据不足',wave=w.V2_wave.mean(),top20=recall.loc[t,a.fc,'V2']['20'],picked=a.pred_rank,
          grad_ok=z.ok.sum(),grad_total=len(z),regret=a.regret))
    save(verdict,d/'acceptance.csv')
    add(table('拓扑 GHz 波形误差 R@20 Top1判断 复核SPS 梯度通过 宽频 限制区域',[[a['topology'],a['fc'],f"{a['wave']:.3%}",pct(a['top20']),a['top1'],a['grid'],f"{a['grad_ok']}/{a['grad_total']}",a['wide'],a['limit']] for a in verdict]))
    add("""[12 组逐项结论](acceptance.csv) 的共同条件为 M3 数值 PASS，OP Pass 初筛和 Top-20 保留均为 CONDITIONAL PASS。Top-1 直接定版证据不足，已错选的两组判 FAIL。各组均需独立参考复核。允许域内受约束的小步可微研究，真实电路优化仍欠局部证据。40 GHz 优先补宽频。[各拓扑建议保留的候选和 SI 参数](recommended_candidates.csv) 按 V2 校准分数确定，P3 数据只列作核查。当前数据不足以认定必须重拟合，宜先分离带宽与有限样本敏感性，再决定是否需要改变物理模型。""")
    add('## 10　运行记录和复核边界')
    add(table('阶段 状态 墙钟秒 进程峰值MiB',[[k,v['status'],f"{v['elapsed']:.2f}",f"{v['peak_mib']:.1f}"] for k,v in info['stages'].items()]))
    perf=val('performance_benchmark')
    extra=val('per_seed128')
    add(table('SPS 记录数 各种子接收中位ms',[[s,int(w.n.sum()),' / '.join(f'{a.rx_ms:.2f}' for a in w.itertuples())] for s,w in perf.groupby('s')]+[[128,len(extra),' / '.join(f'{1000*w.rx_seconds.median():.2f}' for _,w in extra.groupby('seed'))]]))
    add(f"""主矩阵 48,000 个配对条件，五路径共 240,000 条路径评价。B 使用 {perf.device.iat[0]}，Torch 峰值分配 {perf.gpu_peak_mib.iat[0]:.1f} MiB。多档共用波形、分数读取、线程池与显存，表中各档是单条五路径测量中位耗时，不能相加为墙钟。128 包含附加频带诊断，256/512 按 512 统一读取，补充复核耗时见 experiment_manifest.json。

首次正式 B 因主机内存压力中断，旧记录保留。改用固定页锁定缓冲区后新编号从 A 重跑。早期 smoke 排名导出字段冲突已修正，正式矩阵无缺行。原始错误、重试和发布细节见运行目录、事件索引及 [复核说明](README.md)。历史开发集重复使用，未做未知分布盲测。有限带宽线性 AC 重建无法证明瞬态非线性、带外频响、硬件 BER 或电路真实梯度。""")
    text0='\n\n'.join(body)+'\n'
    (d/'report.md').write_text(text0,'utf8')
    fragment=markdown.markdown(text0,extensions=['tables','toc'],extension_configs={'toc':{'toc_depth':'2'}})
    css="""body{background:#f2f6fa;color:#173348;font:16px/1.8 'Microsoft YaHei',sans-serif;margin:auto;max-width:1120px}main{background:white;padding:5%;box-shadow:0 2px 14px #18283718}a{color:#006d77}h1{font-size:2em;line-height:1.35}h2{border-top:2px solid #006d77;padding-top:1em;margin-top:2em;color:#005862}img{max-width:100%;display:block}table{display:block;overflow:auto;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}td,th{white-space:nowrap;padding:.4em .7em;border-bottom:1px solid #ccdce1;text-align:right}th{background:#16435a;color:white}td:first-child{text-align:left}tr:nth-child(even){background:#f0f6f8}em{color:#507489}strong{color:#005e66}p,li{overflow-wrap:anywhere}@media print{img,table,tr{break-inside:avoid}body{font-size:11pt}table{font-size:8pt}main{padding:0}h2{break-after:avoid}}"""
    (d/'report.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>E1-B-03 · M3 系统验收</title><style>'+css+'</style><main>'+fragment+'</main></html>','utf8')

