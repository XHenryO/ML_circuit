"""Assemble a standalone, authenticated audit directory from the sealed stages."""
import json, re, shutil, subprocess, sys, uuid
import markdown
from scipy.stats import t as student
from .common import *
from .validation import collect
from .figures import plot
from ..e1b04b.report import table

LOCAL=['trajectory_p1.csv','focus_moments.csv','clean_regression.csv','independent_recheck.csv',
       'receiver_calibration.csv','noise_power_metrics.csv','inputs.json','commands.log']
def db(s):
    return '∞' if s=='clean' else s
def prob(v):
    return f'{v:.4g}' if v>0 else '无错判'
def mainset(v,k):
    return get(v,k).query("cohort=='test' and rx=='RX0'")

def more(r,v):
    for p in sorted((r/'validation').iterdir()):
        if p.name!='checksums.sha256':shutil.copyfile(p,v/p.name)
    for p in [*DOC.glob('*.md'),SRC/'figures.py',r/'commands.log']:
        shutil.copyfile(p,v/p.name)
    txt(v,'.gitattributes','* -text\n')
    write(v/'local_only.json',LOCAL)
    src=[ROOT/'e1b06a.py',CFG,SRC/'page.html',*SRC.glob('*.py'),*DOC.glob('*.md'),*ROOT.glob('tests/*06a*.*')]
    dump(v,'source_manifest',[dict(path=p.relative_to(ROOT).as_posix(),size=p.stat().st_size,sha256=sha(p)) for p in sorted(src)])
    # Cluster each trial over shared designs and all three fixed symbol streams.
    cols=['design','slot','iteration','snr','cohort','rx','rep','mc_mse','ber_mc']
    x=df(r/'mc/random_P3.csv',usecols=cols).query("iteration==50")
    data=[]
    for (co,rx,s),t in x.groupby(['cohort','rx','snr']):
        for group,ids in {**GROUPS,'Full_without_005':[1,2,3,4,6]}.items():
            h=t[t.slot.isin(ids)].groupby(['rep','design'])[['mc_mse','ber_mc']].mean().unstack()
            for name in ['mc_mse','ber_mc']:
                a,b=h[name]['04C'],h[name]['05']
                gap=a-b
                z=student.ppf(.975,len(h)-1)/np.sqrt(len(h)) if len(h)>1 else np.nan
                data.append(dict(cohort=co,rx=rx,snr=s,group=group,metric=name,reps=len(h),avg_04C=a.mean(),
                    avg_05=b.mean(),sd_04C=a.std(),sd_05=b.std(),gap=gap.mean(),sd_gap=gap.std(),half95=z*gap.std()))
    dump(v,'paired_group_mc',data)
    cp=mainset(v,'communication_metrics').query("path=='P3'")
    best=mainset(v,'best_checkpoint_by_snr').rename(columns={'best':'iteration'})
    winners=best.merge(cp,on=IX+['snr','rx','cohort'],validate='1:1')
    assert len(winners)==84
    winners['rank_in_arm']=winners.groupby(['design','snr']).expected.rank()
    dump(v,'selected_parameters',winners[IX+['snr','candidate_uid','job_id','rank_in_arm','expected','final_regret_pct',
        'ber_theory','time','gain','power_mW','op_ok','w_finger_m','l_m','rl_ohm','rs_ohm','cs_f','ibias_a','ind_h']])
    stats=[]
    for (arm,s),g in mainset(v,'surrogate_noise_accuracy').groupby(['design','snr']):
        for pair in ['12','23','13']:
            i,j=pair
            diff=g['direction_P'+i]-g['direction_P'+j]
            pairs=best[(best.snr==s)&(best.design==arm)]
            def steps(index):return pairs['P'+index+'_best'] if index!='3' else pairs.iteration
            stats.append(dict(design=arm,snr=s,pair='P'+i+'-P'+j,n=len(g),mse_mae=g['expected_'+pair].abs().mean(),
               ber_mae=g['ber_theory_'+pair].abs().mean(),noise_gain_mape=100*g['noise_rel_'+pair].abs().mean(),
               receiver_gain_mape=100*g['gain_rel_'+pair].abs().mean(),time_match=(g['time_'+pair]==0).sum(),
               matches=(diff==0).sum(),intervals=diff.count(),best_matches=(steps(i)==steps(j)).sum()))
    dump(v,'surrogate_summary',stats)
    mc=get(v,'analytical_vs_monte_carlo').query("snr!='clean'")
    results=[]
    for name,g in mc.groupby('path'):
        q=g[g.main_ber_gate]
        results.append(dict(path=name,n=len(g),power_mean=100*g.var_rel.abs().mean(),power_max=100*g.var_rel.abs().max(),
            mse_mean=100*g.mse_rel.abs().mean(),mse_max=100*g.mse_rel.abs().max(),mse_inside=g.mse_inside95.sum(),
            power_inside=g.power_inside95.sum(),ber_gate=len(q),max_z=q.ber_cluster_z.abs().max()))
    dump(v,'validation_summary',results)
    check(v/'recompute.py',read(v/'recheck.json')['script'])
    cx=get(v,'crossing_mc')
    assert len(cx)==36 and (cx.resolves_sign==cx.offset_db.ne(0)).all()
    sides=cx[cx.offset_db!=0]
    assert (sides.expected_gap*sides.mc_gap>0).all()
    assert get(v,'noise_validation').passed.all()
    assert len(get(v,'input_audit'))==795 and get(v,'input_audit').status.eq('OK').all()
    if (r/'errors.log').is_file():
        shutil.copyfile(r/'errors.log',v/'report_retries.log')
        LOCAL.append('report_retries.log')
        write(v/'local_only.json',LOCAL)

def validation_text(v):
    z=get(v,'validation_summary')
    a=get(v,'clean_regression')
    x=get(v,'noise_validation')
    r=read(v/'recheck.json')
    return f"""## 验证记录

独立验证检查 {len(x)} 项全部通过。完整 [测试日志](pytest.log) 含既有离线回归，历史测试沿用 05 的归档环境摘要。未运行虚拟机或调用仿真器。结果对应锁定的历史版本与同一 float64 口径。每个误差界和实测偏差见 [检查表](noise_validation.csv)。

1. **无噪声回归**　{len(a):,} 条逐码型记录的最大 MSE 绝对差为 {a.mse_delta.abs().max():.3g}，小于 1e−8。采样位置、增益、错误 bit 和错误符号数与历史精确一致。RX0 的眼高和眼宽也经交叉核对。两代起点随机结果逐行一致。
2. **有色噪声**　P3 的 288 次归一化实现均值 0.000106，均方 0.999102，跨实现均方标准差 0.01168，归一化噪声的四阶原点矩约 2.9965。最大自相关偏差 0.001011。每次实测 dB 的平均偏差 +0.00420 dB，标准差 0.05076 dB。相邻样点存在低通相关。见 [逐实现 SNR](snr_validation.csv) 和 [频谱](noise_psd_validation.csv)。
3. **单边带宽**　πfc/(2√2) 为 22.214415 GHz。P1 的 224 GHz 有限上限给出 22.209670 GHz，截断损失 0.02136%。P2/P3 共用渐消后为 22.134116 GHz，损失 0.36147%。相对独立连续积分，FFT 求和的有符号差依次为 −96.54 Hz 和 −0.0000114 Hz。两路实测周期图积分分别为 22.18731、22.11174 GHz。见 [积分与谱估计](noise_bandwidth.csv)。
4. **直通与定增益**　直通功率不变，−2.5 倍增益对应 6.25 倍噪声功率。六个终点的合并与分支传播最大时域差为 {x[x.test.str.startswith('superposition')].absolute_error.max():.3g}。
5. **尺度**　复频响整体乘 0.1、0.5、1、2、10 后，原始两种 RMS 同比变化，接收增益反向等比变化。输出 SNR、校正样点、MSE 在精度范围内一致，误码数完全一致。见 [尺度表](scale_invariance.csv)。
6. **条件 BER**　先在无 ISI 的独立理想 Gray PAM4 基准取 q=1/σ。SER=1.5Q(q)，BER=0.75Q(q)+0.5Q(3q)−0.25Q(5q)。只保留首项是近似。该基准 10 dB 下精确 BER 0.058993，随机 235797 / 4000000 bits，SER 0.117974 对 0.117888。链路另按每符号的实际均值和四判决区域求概率。见 [理想基准](ideal_awgn.csv) 和 [链路 BER](analytical_ber_validation.csv)。

### 功率和 MSE 的随机误差

每一行统计一条路径的含噪条件，先对固定的 9 条码型及其独立噪声重复求均值，再计算相对解析值的绝对误差。单元数包含两种接收、六档噪声和重复起点。95% 列分别给出覆盖解析值的功率与 MSE 单元数。

{table(['路径','单元数','功率均差 %','功率最大 %','MSE 均差 %','MSE 最大 %','95% 覆盖数','BER 检查数','最大偏差 / SE'],[[u.path,u.n,*[f'{k:.5f}' for k in (u.power_mean,u.power_max,u.mse_mean,u.mse_max)],f'{u.power_inside} / {u.mse_inside}',u.ber_gate,f'{u.max_z:.3f}'] for u in z.itertuples()])}

[逐点数据](analytical_vs_monte_carlo.csv) 给出按重复号汇总九条固定码型后的标准差和双侧 t 区间半宽。每个候选使用同一组底层随机实现，跨 SNR、候选及路径的结果相关，覆盖数不能当作独立覆盖率检验。两项最大偏差均低于预登记的 4%。期望至少 100 个错 bit 的 {z.ber_gate.sum():,} 项取重复标准误与 √期望计数 / 总位数两者中较大值，最大标准化残差 {z.max_z.max():.3f}，低于 6 的异常筛查界。更低 BER 按计数展示，零事件的经验标准差不能用来断言概率为零。

### 独立复算

独立脚本从码型、传递函数和差分 AC 恢复信号，分别用连续模态、正频谐波折叠、独立积分与四判决区概率核对全部 {r['rows']:,} 行。最大绝对误差为 MSE {r['maxima']['mse_abs']:.3g}、输出噪声功率 {r['maxima']['power_abs']:.3g}、BER {r['maxima']['ber_abs']:.3g}。近尾部另对比 log10 BER，最大差 {r['maxima']['log10_ber_abs']:.3g}。随机结果从各码型汇总值复加检查，完整逐次再生使用仓库命令。见 [复算摘要](recheck.json) 与 [脚本](recompute.py)。
"""

def narrative(v):
    manifest=read(v/'experiment_manifest.json')
    fig=get(v,'figure_sources').set_index('figure')
    used=[]
    def pics(*idx):
        used.extend(idx)
        return '\n\n'.join(f'![图{i}　{fig.loc[i,"title"]}]({fig.loc[i,"file"]})' for i in idx)
    def idx(k):
        return k.set_index('snr').loc[SNR].reset_index()
    s=mainset(v,'snr_sensitivity')
    z=idx(s[s.group=='Full'])
    gain=mainset(v,'paired_04c_05_comparison').query('iteration==50')
    out=mainset(v,'outlier_analysis').query("metric=='gain' and group=='Full' and slot==5").set_index('snr')
    rest=mainset(v,'leave_one_out').query("metric=='gain' and group=='Full' and removed==5").set_index('snr')
    paired=mainset(v,'paired_group_mc').query("group=='Full' and metric=='mc_mse'").set_index('snr')
    q=mainset(v,'communication_metrics').query("path=='P3'")
    e=q.query("design=='05' and iteration==50")
    ranking=mainset(v,'ranking_by_snr').set_index(['design','selector','snr'])
    def rank(arm,what,b):
        return ranking.loc[(arm,what,b)]
    def order(arm,b):
        return rank(arm,'P3',b)['rank'].replace('|',' › ')
    best=mainset(v,'best_checkpoint_by_snr')
    eye=e.set_index(['slot','snr'])
    def comp(b,k,fmt):
        return ' / '.join(format(eye.loc[(i,b),k],fmt) for i in [4,6])
    model=get(v,'surrogate_summary')
    rec=get(v,'receiver_comparison').query("design=='05' and path=='P3' and iteration==50 and cohort=='test'")
    rec=idx(rec.groupby('snr',as_index=False)[['expected_0','expected_1','ber_theory_0','ber_theory_1','mc_ber_0','mc_ber_1']].mean())
    parts=[f"""# 前端带限噪声如何改变 CTLE 的选择

**E1-B-06A　·　CTLE-IND　·　56 GBd Gray PAM4　·　{manifest['run_id']}**

主评价固定在正式测试组、各自无噪声校准的 RX0、历史 Spectre AC 参考路径 P3。除单独注明外，代际比较均指同起点第 50 步。以下先检查极端值，再报告平均表现。

## 样本与异常影响

审计登记 795 个文件，必要输入完整，未见摘要差异。04C、05 各 46 处历史检查点，六个起点共用，合计 86 个真实 AC 作业。所有比较最多只有六对初始电路。同一电路的优化步、码型、重复噪声和两种接收机均不能增加独立电路数。历史失败的 05 初始化批次已排除。见 [输入审计](input_audit.md)、[逐文件摘要](input_audit.csv) 和 [实验清单](experiment_manifest.json)。

**005 对平均值影响最大。** 以 ΔMSE = 04C − 05 为例，20 dB 下六对的最小值、Q1、中位数、Q3、最大值为 −0.002402、0.000237、0.005102、0.037460、0.187411。005 的稳健 Z 为 19.55，002 为 4.48。005 的 04C 终点仍有严重残余失真，05 延续了后段改善。002 也以干净失真下降为主。两者有可追溯的 AC 和参数记录，保留在原分组。006 的校准后噪声斜率也很突出，稳健 Z 为 10.10。

{table(['SNR / dB','六对平均 Δ','005 单独 Δ','005 占 ΣΔ²','去除 005 平均 Δ','配对 MC 平均 Δ ± 95% 半宽'],[[db(u.snr),f'{u.diff:.6f}',f'{out.loc[u.snr,"value"]:.6f}',f'{100*out.loc[u.snr,"sq_share"]:.2f}%',f'{rest.loc[u.snr,"average"]:.6f}',f'{paired.loc[u.snr,"gap"]:.6f} ± {paired.loc[u.snr,"half95"]:.6f}' if u.snr!='clean' else '确定性回归'] for u in z.itertuples()])}

去掉 005 后，各档平均差仍为正，10 dB 的幅度已很小。20 dB 单独去掉 002 或 006，均值分别为 0.039047、0.048895。005 也占 20 dB 时 BER 改善量平方和约 99.75%。改善量平方贡献按 Δ²/ΣΔ² 定义，不能解读为平均改善的百分比。异常筛查采用 1.5 IQR 和 0.67449×偏离中位数/MAD，MAD 为零单列。两例的组内分位数仅作描述。[异常明细](outlier_analysis.csv)、[逐一留出](leave_one_out.csv)、[组内分布](summary_regular_difficult_full.csv)、[配对随机波动](paired_group_mc.csv) 均保留。区间只量化固定电路与码型下的随机噪声，不支持总体显著性主张。

## 代际比较

**05 在七档输入下的平均 MSE 都更低，优势随噪声增强而收窄。** 原因是 05 的干净失真下降，但平均噪声斜率由约 4.535 升至 4.625。在 20 dB 的两组历史确认序列上，均值分别下降 33.35% 和 33.38%。这些数据在 05 已用过。

{table(['dB','04C MSE','05 MSE','均值降幅','逐对平均','逐对中位','胜 / 平 / 负','严格胜数'],[[db(u.snr),f'{u.old:.8f}',f'{u.new:.8f}',f'{u.pct:.2f}%',f'{u.avg_pct:.2f}%',f'{u.median_pct:.2f}%',f'{u.wins} / {u.ties} / {u.losses}',u.strict_wins] for u in z.itertuples()])}

均值降幅把六对的 MSE 分别平均后再算比例。逐对统计先用每个 04C 值作分母。工程持平界是 max(10⁻⁶, 0.1% × 04C MSE)，严格胜负只看符号。例如 004 在 20 dB 的期望改善为 0.0000252，配对 MC 为 0.0000234 ± 0.0000037，方向可分辨但工程上持平。

{pics(11,16)}

### 六对相对改善与历史分组

{table(['dB',*[f'{i:03d}' for i in range(1,7)]],[[db(b),*[f'{a:+.3f}%' for a in gain[gain.snr==b].sort_values('slot').gain_pct]] for b in SNR])}

{table(['组别','样本',*[db(b)+' dB' for b in SNR]],[[tag,'、'.join(f'{i:03d}' for i in ids),*[f'{a:.2f}%' for a in idx(s[s.group==tag]).pct]] for tag,ids in GROUPS.items()])}

Regular 保留 001–004，Difficult 保留 005、006。20 dB 下 Excellent 只提高 0.81%，不同起点的收益差别很大。逐对和分组原表见 [配对结果](paired_04c_05_comparison.csv) 和 [SNR 汇总](snr_sensitivity.csv)。

### BER 与有限样本

{table(['dB','04C 条件 BER','05 条件 BER','均值降幅','04C 错 bit / 总数','05 错 bit / 总数'],[[db(u.snr),prob(u.ber_old),prob(u.ber_new),f'{100*(1-u.ber_new/u.ber_old):.2f}%' if u.snr!='clean' else '见计数',f'{u.old_count:,} / {u.bits:,}',f'{u.new_count:,} / {u.bits:,}'] for u in z.itertuples()])}

上表计数合计六个电路，每个噪声档按 32 次重复统计，同一实现跨电路共享。30 dB 的 05 解析条件概率约为 3.45×10⁻⁸，实际 0 / 18,874,368 bits。25 dB 的 002 在首批为 0 / 3,145,728 bits，追加至 128 次后为 1 / 12,582,912 bits。追加集包含原集，不能相加。有限序列无错判不能证明硬件达到某个 BER。对数图省略零值。见 [追加计数](focus_counts.csv)。

{pics(12,13)}

## 如何选电路和历史步数

### 终点排序

按期望 MSE 由小到大排，前三项即 Top 3。ρ 和 τ 为 05 干净终点与当前 P3 排名的 Spearman 和 Kendall 系数。两种选择损失都在当档 P3 上按相对最小值的增幅计算。

{table(['dB','04C 排序','05 排序','ρ / τ','沿用干净最优','改按 P1 最优'],[[db(b),order('04C',b),order('05',b),f'{rank("05","clean",b).spearman:.3f} / {rank("05","clean",b).kendall:.3f}',f'{rank("05","clean",b).regret_pct:.3f}%',f'{rank("05","P1",b).regret_pct:.3f}%'] for b in SNR])}

**05 的 004 从无噪声到 15 dB 都居首，10 dB 换成 001。** 在 10 dB，001、003、004 的 MSE 依次为 0.458498、0.459020、0.465834。003 的条件 BER 约 0.052804，稍低于 001 的 0.052826，按 BER 选优结论会变。此微小差距只按模型数值描述。006 从干净第 2 降到 10 dB 的第 6。详见 [排名](ranking_by_snr.csv) 和 [成对反转](ranking_reversal.csv)。

{pics(17)}

### 交叉点怎样验证

RX0 固定时间和增益，令 m 为干净 MSE，β 为噪声斜率。每个候选满足 **M(S)=m+β·10^(−S/10)**。两个候选的 Δm 和 Δβ 符号相反时，交叉 SNR 为 **10 log₁₀(−Δβ/Δm)**。这条关系仅适用于当前固定校准条件。

05 终点中，随 SNR 下降，最小 MSE 在 14.530 dB 从 004 转到 003，在 10.837 dB 从 003 转到 001。004 与 001 在 13.404 dB 直接相交时，003 已领先。比较同编号两代终点，004 在 19.584 dB、006 在 27.211 dB 相交，均为低于该点时 04C 占优。

[全部解析交叉](crossing_snr.csv) 包括步间和代际结果，逐根检查 ±0.1 dB 的异号及根处残差。对正式组 10–35 dB 内的 12 个终点交叉，以三条码型各 128 次独立噪声做追加复测。使用固定增益下每个实际随机误差的常数、线性和平方项重构任意噪声尺度的 MSE，先在 20 和 25 dB 核对原始 32 次记录。12 个根处的配对差区间均含零，左右各 0.5 dB 共 24 处区间排除零且方向吻合。[追加结果](crossing_mc.csv) 属于观察后的数值验证。

{pics(34)}

### 按已验证步数回看

{table(['设计','dB','001','002','003','004','005','006','组内最低 MSE'],[[arm,db(b),*list(g.sort_values('slot').best),f'{g.best_mse.min():.6f}'] for arm in ['04C','05'] for b in SNR for g in [best[(best.design==arm)&(best.snr==b)]]])}

05 的 001、002、003、005 在所有档位均选第 50 步。004 在 15、10 dB 选第 5 步。006 从第 20 步到第 50 步在 25、20、15、10 dB 反而变差。15 dB 下，05 最佳已验点为 004 第 5 步，MSE 0.152422，仍略高于 04C 的 004 第 50 步 0.152159。**平均改善和单一最佳候选是两个问题。** 这是使用已有点的事后比较，不能宣称找到了全参数空间的最优解。[入选参数及作业编号](selected_parameters.csv) 与 [逐路步数损失](best_checkpoint_by_snr.csv) 可追到具体电路。

{pics(18,19,32)}
"""]
    parts.append(f"""## 逐路诊断与频响权衡

05 第 50 步的 P3 指标如下。G 是校正前的噪声功率比，a²G 是增益校正后的等效噪声比，β 表示输入噪声比例每增加一个单位导致的 MSE 增量。ISI 以主抽头能量归一化。

{table(['编号','峰化 dB','峰频 GHz','直流附近 dB','28 GHz dB','等效带宽 GHz','G','a²G','β','ISI'],[[f'{u.slot:03d}',f'{u.peaking_db:.2f}',f'{u.peak_hz/1e9:.2f}',f'{u.low_db:.2f}',f'{u.gain28_db:.2f}',f'{u.ctle_enbw_hz/1e9:.2f}',f'{u.noise_factor:.5f}',f'{u.enhancement:.4f}',f'{u.noise_slope:.4f}',f'{u.isi:.6f}'] for u in e[e.snr=='20'].sort_values('slot').itertuples()])}

### 001、002 与 003

- **001**　04C 到 05 原始输出信号 RMS 从 0.45855 降至 0.28611。a²G 只从 1.40258 变到 1.40455。噪声和信号一起缩小，校正基本抵消幅度差，20 dB 的收益主要来自干净失真下降。此结论依赖理想接收增益。
- **002**　峰化从 2.731 增至 3.275 dB，a²G 从 1.3873 升至 1.3952。干净 MSE 从 0.10067 降至 0.05358，20 dB 的条件 BER 从 0.002077 降至 0.000261，代价小于补偿收益。
- **003**　05 在两种接收模式下保持 1.25 UI。20 dB 校准流中，1.125、1.25、1.375 UI 处固定各相位无噪声增益的损失为 0.09480、0.05644、0.12393。邻相位仍敏感。对 04C 的小幅改善一直保留到 10 dB，此时为 0.53%。

{pics(20,21)}

### 004 和 006

以下每格均为 004 / 006，取 05 终点。最小眼高取相邻两级 1% 与 99% 分位差，负值表示重叠。最小眼宽以 UI 计，逐实现先按 1/8 UI 统计，再求均值，因此可出现非整格值。

{table(['dB','期望 MSE','最小眼高','最小眼宽','条件 BER'],[[db(b),comp(b,'expected','.6f'),comp(b,'noisy_eh','.3f'),comp(b,'noisy_ew','.4f'),comp(b,'ber_theory','.3g') if b!='clean' else '各 0 / 98,304 bits'] for b in SNR])}

004 的干净 MSE 略低，噪声斜率也更低，因此两者的 RX0 期望曲线没有正噪声交叉。004 在所有扫描档位 MSE 领先，含噪下条件 BER 也更低。20 dB 追加测得 59 与 282 个错 bit，各 12,582,912 bits。15 dB 时 006 的最小眼高已略为负，004 仍为正。两者工作点均通过历史检查，功耗 0.288、0.238 mW，只列作背景。

**006 出现局部过补偿。** 从第 10 步到第 50 步，峰化 6.748 → 7.380 dB，ISI 0.001638 → 0.001572，干净 MSE 0.008227 → 0.007896。20 dB 下校正噪声项却由 0.052722 增至 0.054668，总 MSE 由 0.060949 增至 0.062565，恶化 2.65%。说明继续追求微小的无噪声改进会付出代价。004 的这一效应较轻。

{pics(22)}

### 005 是否再次反弹

{table(['步','20 dB 的 04C','20 dB 的 05','05 噪声项','05 条件 BER','05 眼高','05 眼宽 UI'],[[u.iteration,f'{q[(q.slot==5)&(q.iteration==u.iteration)&(q.design=="04C")&(q.snr=="20")].expected.item():.6f}',f'{u.expected:.6f}',f'{u.noise_mse:.6f}',prob(u.ber_theory),f'{u.noisy_eh:.3f}',f'{u.noisy_ew:.4f}'] for u in q.query("design=='05' and snr=='20' and slot==5 and iteration>=15").sort_values('iteration').itertuples()])}

05 的这五个检查点在全部七档中 MSE 均逐次下降，04C 每档最低点均在第 15 步。005 原始噪声功率增益最高，但校正后噪声斜率最低。它的主要问题是剩余 ISI 和失真，20 dB 终点 MSE 仍在 05 中最高。图中 P3 只显示历史实测 AC 对应位置，未对空缺步插值宣称实测。

{pics(23)}

### 哪一类增益解释噪声

在 05 六个终点中，峰化与峰频对 a²G 的 Spearman 系数均为 1，等效带宽为 0.714，低频增益与 28 GHz 增益对原始 G 分别为 1、0.943。峰化与 ISI 的秩相关为 −0.943，与 20 dB MSE 和 BER 均为 −0.657。即使强峰化通常伴随更多校正噪声，干净补偿仍可能占优。逐路相邻检查点中，峰化增加、ISI 下降且 a²G 增加在 05 出现 18 / 40 次，在 04C 出现 12 / 40 次。这里只观察到局部权衡，无法推出所有电路都应减小峰化。见 [逐段变化](feature_tradeoff.csv)、[特征相关性](feature_association.csv) 与 [电路、OP 和频响索引](circuit_index.csv)。通信主表中原始电路与 OP 字段追溯到历史参考，P1/P2 的噪声计算使用各自的传递函数。

{pics(24,25,26)}

## Model C V2 在噪声下的精度

20 dB、RX0、正式组。每一代的 46 个位置等权统计。噪声功率和接收增益两列为绝对相对误差的均值，通信两列为绝对误差均值。最后三列分别统计采样时刻匹配数、相邻已验点间 MSE 变化方向匹配数和选中相同步数的轨迹数。

{table(['设计','路径','噪声 %','增益 %','MSE','BER','时间 / 46','方向 / 40','步数 / 6'],[[u.design,u.pair,f'{u.noise_gain_mape:.3f}',f'{u.receiver_gain_mape:.3f}',f'{u.mse_mae:.6f}',f'{u.ber_mae:.3g}',u.time_match,u.matches,u.best_matches] for u in model[model.snr=='20'].itertuples()])}

P1−P2 反映连续与有限带宽处理的总差异，P2−P3 在同频带隔离代理电路与历史 AC 的差异。两段有符号差相加等于 P1−P3，绝对误差不能直接相加。05 在 20 dB 的后段误差更大，因此仅改善频带处理不能消除模型偏差。P1 对 05 在 25 dB 的方向也匹配 39 / 40，15 dB 为 37 / 40。两代合在一起，20、25 dB 均命中 11 / 12 个最佳历史步数。15、10 dB 的 05 终点 P1 都选 003，带来 0.249%、0.114% 的参考损失。可用于初筛和提供梯度，微小差异、低 BER 尾部和最后排序仍需参考 AC 核对。见 [路径误差](surrogate_noise_accuracy.csv) 和 [汇总](surrogate_summary.csv)。

{pics(29,30)}

## 是否需要噪声统计校准

05 六终点的 P3 平均值。下表按正值表示 RX1 降低 MSE，BER 两列为条件概率。

{table(['dB','RX0 MSE','RX1 MSE','MSE 降幅','RX0 BER','RX1 BER'],[[db(u.snr),f'{u.expected_0:.7f}',f'{u.expected_1:.7f}',f'{100*(1-u.expected_1/u.expected_0):+.4f}%',prob(u.ber_theory_0),prob(u.ber_theory_1)] for u in rec.itertuples()])}

P3 各已验点均保持原采样位置。006 在 10 dB 的接收增益由 −5.6854 收缩到 −5.1307。RX1 降低均方误差时也会把外层 PAM4 电平拉向固定门限。10 dB 的平均实测 BER 从 0.05945 升到 0.06366，20 dB 从 0.000462 升到 0.000492。30、35 dB 校准流和测试流有限，测试 MSE 有微小反向波动。P1、P2 少数位置发生切相。若目标只看 MSE，强噪声值得重校准。若关心固定门限 BER，当前结果不支持直接替换 RX0。详见 [两种接收机](receiver_comparison.csv)。

{pics(31)}

## 后续实验建议

1. **优先 20、25 dB。** 以解析期望 MSE 为目标并独立记录条件 BER、眼图和无噪声链路代价。006 已出现最佳步数变化，004 接近代际反转。先比较单档与共享一套参数的多档目标，再决定是否有必要按 SNR 分档设计。
2. **15 dB 查排名，10 dB 作压力测试。** 保留无噪声及 30、35 dB 控制。尤其关注约 14.53 和 10.84 dB 附近的选择稳定性。增加独立起点和未使用码型后再谈推广。
3. **用解析梯度减少随机波动。** 固定相位内可微的 PSD 权重已接通七个电路参数，见 [梯度连通性](gradient_probe.csv)。采样格点切换仍是离散选择，临界点需单独核查。本次只做连通性测试和现有轨迹重评，未开展噪声感知优化。
""")
    parts.append(f"""## 数据来源与方法

**历史输入**　{CR.name} 与 {HR.name}。冻结模型 {N['model']}，V2、epoch 3。复用相同差分端口与负极性。P1 在两代 0–50 步共 612 个参数状态上走 M3 连续模型。P2 在 1,201 点网格取 Model C 复频响，P3 从既有晶体管 AC 频响重建。后两者各代只用 0、1、5、10、20、30、50 步，加 005 的 15 步和 001、002、005 的 40 步。P3 是线性 AC 参考。历史数据中没有本实验的噪声实现或硬件 BER。

**本次计算**　信号为 56 GBd、112 Gb/s、SPS 8、448 GSa/s 的矩形保持 PAM4，二阶 20 GHz Butterworth 信道。电平 −3、−1、1、3，Gray 码 00、01、11、10，门限 −2、0、2，偏置 0。P1 用精确连续 ZOH 级联，P2、P3 沿用复数三次插值、低频端点和直流实部、80–100 GHz 幅度余弦渐消。噪声使用全速白高斯序列，经同型低通整形后在 CTLE 前相加。两支路都通过 CTLE，噪声不乘矩形保持，渐消只作用一次。

> Y = Hctle · (Hch Xhold + Hn N)，Hn = Hch，|Hn|² = 1 / [1 + (f / 20 GHz)⁴]。
>
> Ps = {manifest['Ps']:.12f}，Pn = Ps · 10^(−SNR/10)，B = ∫ |Hn W|² df。
>
> Spre = (Pn/B) · |Hn W|²，σout² = ∫ |Hctle|² Spre df = Pn G。
>
> E[MSE] = MSEclean(d,a) + a²σout²。固定相位 d 下，RX1 取 a = E[xy] / (E[y²] + σout²)。

使用单边 Hz 积分，W 为各路径的有效频带窗。独立 40801 在信道后、CTLE 前的 16,384 个有效 UI 全八相取去均值方差。每个 SNR 的理论功率统一，生成后不逐条归一化。RX0 在 40401 的 4,096 个有效符号搜索 d=0…72，逐候选逐路径确定负增益和时间，跨 SNR 不变。RX1 用噪声统计量逐 SNR 重选，干净基准同步使用该次的时间与增益。条件 BER 以每个残留 ISI 的实际采样均值为中心，按高斯 CDF 和 Gray 汉明距离加权。稳定尾概率用对称尾积分。解析概率与随机 bit 计数分列。

**随机设计**　40511–13 正式测试，40611–13 和 40711–13 分组确认，均已用于 05。40402 及原优化码型仅核对摘要。白噪声 PCG64 由 [60601, 码型种子, 重复号] 独立生成。同一底层实现按档缩放，P2/P3 的实际输入相同，P1 则按自身频带整形。每码型 P1/P2 各六次，P3 十二次，所有终点、005 全程和 003–006 自第 15 步起用 32 次。全量验证 329,832 条记录，含确定性基线与重复起点。追加终点检查用原 32 次和新增 96 次。见 [协议](protocol.md)、[配置](resolved_config.json)、[随机流](noise_seeds.csv)、[追加流](focus_seeds.csv) 及 [完整公式和统计定义](noise_model_definition.md)。

**适用边界**　Hn=Hch 是无 PD/TIA 实测数据时的假设。输入端电 SNR 与输出 SNR、判决端 10 log₁₀(5/MSE)、Eb/N0、Es/N0、OSNR 分开。各档仅是归一化研究条件。没有 CTLE 器件及后级噪声、信号相关噪声、RIN、抖动、限幅、非线性、功耗惩罚或其他接收模块。没有训练、参数更新、新 Spectre 仿真或 Worker 操作。

{validation_text(v)}

### 噪声、频谱和数值验证图

{pics(*range(1,11))}

### 三眼统计与随机眼图

眼高、眼宽分别在每个实现的三个眼中取最差值后平均。图 27、28、33 仅展示 40511 的第一个噪声实现，不能用可见包络估计稀有误码。完整三眼与电平统计在主表，条件直方图按 0.06 一格，范围 −6 至 6，按各发送电平全体样本数归一。

{pics(14,15,27,28,33)}

## 复核入口

从 [复核说明](README.md) 和 [验证记录](validation.md) 开始。[通信主表](communication_metrics.csv) 按代、编号、步数、路径、接收机、SNR 与码型组索引。[码型汇总](per_seed_metrics.csv) 另含发送种子。逐图输入、哈希和重绘脚本见 [图源映射](figure_sources.csv) 与 [绘图脚本](figures.py)。审查范围见 [源文件](source_manifest.csv)、[文件清单](FILES.csv)、[校验表](checksums.sha256) 和 [建议上传清单](UPLOAD_GUIDE.md)。
""")
    assert sorted(used)==list(range(1,35))
    return '\n'.join(parts)

def webpage(v,doc):
    txt(v,'final_report.md',doc)
    md=markdown.Markdown(extensions=['tables','toc'],extension_configs={'toc':{'toc_depth':2,'slugify':lambda s,sep:'section-'+sha256str(s)[:10]}})
    body=md.convert(doc).replace('<table>','<div class="wrap"><table>').replace('</table>','</table></div>').replace('<img ','<img loading="lazy" ')
    intro,body=body.split('<h2 ',1)
    body='<h2 '+body
    first=body.index('<h3 ')
    abstract,body=body[:first],body[first:]
    nav=''.join(f'<a href="#{k}">{s}</a>' for k,s in re.findall('<h2 id="(.*?)">(.*?)</h2>',abstract+body))
    cols='design iteration slot snr rx cohort expected mc_mse ber_theory bit_errors total_bits noise_mse gain time noisy_eh noisy_ew'.split()
    data=get(v,'communication_metrics').query("path=='P3'").sort_values(['iteration','design'])
    records=json.dumps(data[cols].to_dict('records'),allow_nan=False,separators=(',',':'))
    def options(pairs,selected):
        return ''.join('<option value="'+str(k)+'"'+(' selected' if k==selected else '')+'>'+text+'</option>' for k,text in pairs)
    s=(SRC/'page.html').read_text('utf8')
    for k,x in dict(INTRO=intro,ABSTRACT=abstract,NAV=nav,BODY=body,RECORDS=records,
            SNR=options([(k,db(k)+' dB') for k in SNR],'20'),SLOT=options([(i,f'{i:03d}') for i in range(1,7)],6)).items():
        assert s.count('@@'+k+'@@')==1
        s=s.replace('@@'+k+'@@',x)
    txt(v,'final_report.html',s)

def sha256str(s):
    from hashlib import sha256
    return sha256(s.encode()).hexdigest()

def guide(v):
    entries=[p.relative_to(v).as_posix() for p in sorted(v.rglob('*')) if p.is_file() and p.name not in LOCAL]
    txt(v,'UPLOAD_GUIDE.md',"""# 建议上传清单

本次仅保存在本地。后续按仓库 AGENTS.md 检查内容后，可选以下文件。目录均相对 E2E。

## 代码和资料

""" + '\n'.join('- '+k for k in get(v,'source_manifest').path) + """

## 本批次审查资料

保留 review/e1b06a/""" + read(v/'experiment_manifest.json')['run_id'] + """/ 下列文件的相对结构。输入 AC 表仅保留 86 个唯一作业的必要差分复数频响，用于独立复算。传递函数表是参考点的预测结果。通信主表与各码型表仅保留已验位置的汇总，逐次随机明细在 runs。按 FILES.csv 的 review 类筛选，再加 FILES.csv 和 checksums.sha256。保留 .gitattributes 以免换行转换影响校验。

""" + '\n'.join('- '+k for k in sorted(entries+['UPLOAD_GUIDE.md','FILES.csv','checksums.sha256'])) + """

## 仅本地保留

""" + '\n'.join('- '+k for k in LOCAL) + """

完整 P1 逐步数据只用于本地重绘图 19、32。精简版保留所有图像与源数据摘要，通过 python -B recompute.py 校验已交付文件、重算主要指标。允许缺省的项目严格以 local_only.json 为限。

不上传 runs、模型权重、逐轮优化明细、逐批训练记录、大型中间数据、原始作业目录、.npz、临时文件、缓存、虚拟环境及仓库排除的 UniSize Step 3 正则化扫描内容。发布前再次检查已跟踪、暂存、待推送内容与压缩包，避免带入无关文件和授权材料。""")

def report(r):
    dest=ROOT/'review/e1b06a'/r.name
    dest.parent.mkdir(parents=True,exist_ok=True)
    assert not dest.exists() and not (r/'review_receipt.json').exists()
    v=r/('release_'+uuid.uuid4().hex[:6])
    v.mkdir()
    collect(r,v)
    more(r,v)
    print('Making figures in',v,flush=True)
    plot(v)
    assert len(get(v,'figure_sources'))==34
    txt(v,'validation.md',validation_text(v))
    webpage(v,narrative(v))
    guide(v)
    for row in get(v,'figure_sources').itertuples():
        check(v/row.file,row.sha256)
        for k,h in zip(row.data.split('|'),row.digests.split('|'),strict=True):check(v/k,h)
    for row in get(v,'source_manifest').itertuples():check(ROOT/row.path,row.sha256)
    assert all((v/p).is_file() for p in LOCAL)
    def entries(path):
        return [dict(path=p.relative_to(path).as_posix(),size=p.stat().st_size,sha256=sha(p)) for p in sorted(path.rglob('*')) if p.is_file()]
    dump(v,'FILES',[dict(**w,category='local' if w['path'] in LOCAL else 'review') for w in entries(v)])
    seal(v)
    verify(v)
    reduced=r/('review_test_'+uuid.uuid4().hex[:6])
    shutil.copytree(v,reduced,ignore=shutil.ignore_patterns(*LOCAL))
    for folder in [v,reduced]:
        s=(folder/'final_report.md').read_text('utf8')
        for k in re.findall(r'\]\(([^)]+)\)',s):assert (folder/k).is_file(),k
        subprocess.run(['node',str(ROOT/'tests/check_06a_report.js'),str(folder)],check=True)
    subprocess.run([sys.executable,'-B',str(reduced/'recompute.py')],check=True)
    check_inputs(r)
    v.rename(dest)
    verify(dest)
    files=entries(dest)
    write(r/'review_receipt.json',dict(run_id=r.name,created=now(),reduced_test=True,files=files))
    print('Sealed',dest,len(files),sum(q['size'] for q in files),flush=True)

