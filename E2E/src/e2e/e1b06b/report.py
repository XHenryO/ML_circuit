from .common import *
from .validation import collect
from .analysis import verify_parts
from .figures import plot
from .signals import symbols,white
import markdown,re
from scipy.stats import t as student
def table(head,rows):
    def fmt(a):return '| '+' | '.join(str(x).replace('|','&#124;') for x in a)+' |'
    return '\n'.join([fmt(head),fmt(['---']*len(head)),*[fmt(z) for z in rows]])
def db(s):return '∞' if s=='clean' else s
def observed(b,n):
    return (f'{b/n:.4g}　' if b else '')+f'{int(b):,} / {int(n):,}'
def supplement(r,v):
    for p in [*DOC.glob('*.md'),SRC/'figures.py',r/'commands.log']:
        shutil.copyfile(p,v/p.name)
    txt(v/'.gitattributes','* -text\n')
    src=sources()
    dump(v,'source_manifest',[dict(path=k,sha256=h,size=(ROOT/k).stat().st_size) for k,h in src.items()])
    dump(v,'development_streams',[dict(seed=k,length=26624,rep=0,symbol_hash=digest(symbols(k,26624)),noise_hash=digest(white(k,0,26624))) for k in config()['development']])
    a=get(v,'communication_metrics')
    b=get(v,'phase_calibration')
    static=b.set_index(['case','receiver'])
    s=a[a.receiver=='R2'].copy()
    s['valid_per_ui']=s.valid/24576
    s['valid_per_transition']=s.valid/s.transitions
    for rec in ['R0','R1','R1-G']:
        s['delta_'+rec]=diffphase(s.time_unwrapped-s.case.map(static.xs(rec,level=1).time))
    s['tx_symbols']=s.total_bits/2;s['rx_symbols']=s.total_bits/2
    dump(v,'phase_offsets',s[['case','cohort','snr','attempts','tx_symbols','rx_symbols','valid_per_ui','valid_per_transition','delta_R0','delta_R1','delta_R1-G','jitter','phase_std','phase_pp','phase_p95','phase_p99']])
    panels=[]
    for label in ['per_draw','additional_draws']:
        g=get(v,label)
        for keys,f in g.groupby(['case','cohort','snr']):
            for m in ['mse','ber']:
                y=f.groupby(['rep','receiver'])[m].mean().unstack()
                for rec in ['R0','R1','R1-G']:
                    w=y.R2-y[rec]
                    panels.append(dict(panel=label,case=keys[0],cohort=keys[1],snr=keys[2],metric=m,reference=rec,delta=w.mean(),
                        sd=w.std(),half95=student.ppf(.975,len(w)-1)*w.std()/np.sqrt(len(w))))
    dump(v,'receiver_paired_intervals',panels)
    # Include uncertainty and zero-event information for each pooled communication window.
    measures=[]
    for trial in a.itertuples():
        for p in ['acq_','','full_']:
            def take(k):return getattr(trial,p+k)
            N=take('total_bits')
            measures.append(dict(case=trial.case,receiver=trial.receiver,snr=trial.snr,cohort=trial.cohort,window=p.strip('_') or 'steady',
                errors=take('bit_errors'),bits=N,ber=take('ber'),symbol_errors=take('symbol_errors'),symbols=N//2,ser=take('ser'),
                zero95_iid=take('zero_iid95'),mse=take('mse'),eye_height=take('eye_height'),eye_width=take('eye_width')))
    dump(v,'window_counts',measures)
    readout=get(v,'cdr_frequency_tracking')
    assert (readout.min_spacing>0).all()
    stamp=get(v,'numerical_validation')
    assert stamp.passed.all()
    for row in get(v,'input_audit').itertuples():check(ROOT.parent/row.path,row.sha256)
    verify_parts(r)
def narrative(v):
    a=get(v,'communication_metrics')
    t=a[a.cohort=='test']
    y=t[t.receiver=='R2']
    m=get(v,'extended_comparison')
    summ=get(v,'summary_regular_difficult_full')
    z=summ.query("receiver=='R2' and cohort=='test' and group=='Full'").set_index('snr').loc[DB]
    loo=get(v,'leave_one_out').query("receiver=='R2' and cohort=='test' and group=='Full' and metric=='gain' and removed==5").set_index('snr')
    b=get(v,'best_checkpoint_by_receiver').query("cohort=='test' and within==1")
    rank=get(v,'circuit_ranking').query("population=='both' and cohort=='test' and mse_rank==1")
    cal=get(v,'phase_calibration')
    long=pd.concat([get(v,'cdr_acquisition'),get(v,'cdr_frequency_tracking')])
    fig=get(v,'figure_sources').set_index('figure')
    shown=[]
    def pics(*ids):
        shown.extend(ids)
        return '\n\n'.join(f'![图{i}　{fig.loc[i,"title"]}]({fig.loc[i,"file"]})' for i in ids)
    def stat(g):return [len(g),int(g.lock.sum()),f'{100*g.lock.mean():.4f}%',int(g.first_lock.median()),int(g.reloss.sum()),int(g.slip.sum())]
    def best(rec,s,kind):return rank[(rank.receiver==rec)&(rank.snr==s)&(rank['set']==kind)].case.item()
    def values(rec):return summ.query("receiver==@rec and cohort=='test' and group=='Full' and snr=='20'").iloc[0]
    headline="""# PAM4 反馈时钟恢复改变了 CTLE 的选择

**E1-B-06B　·　CTLE-IND / P3　·　56 GBd　·　448 GSa/s　·　8 SPS**

**20 dB 下，稳定锁定的时钟可能持续采在偏离最低 MSE 的位置。** 在现有 60 个唯一 AC 候选中，反馈接收机的最低稳态 MSE 来自两代共享的 003 起点。若只比较终点，04C 的 003 最低。正式组和确认组的选择一致。之前的 05 / 004 / 50 依然是 20 dB 静态接收机的选择，换成反馈时钟后会损失约 20.72% 的相对 MSE。

本文所有结论限于历史小信号 AC 通过行为级链路得到的离线结果。固定增益经过独立理想预校准，环路启动不读取理想相位。未新增电路仿真、训练、优化或噪声分支。"""
    out=[headline,f"""批次　{read(v/'experiment_manifest.json')['run_id']}。编号依次为设计代际、起点、优化步数。主表使用零频偏、正式组三码型、预定稳态窗口、全部试次。实测 BER 均为仿真判决计数。

## 极端样本先于均值

20 dB 下按起点成对计算 Δ = MSE(04C) − MSE(05)。六对最小值 −0.047633，最大值 0.184292，中位数 0.004109。005 的稳健 Z 为 5.18，占 ΣΔ² 的 88.64%。005 原来的 04C 终点残余失真很大，05 的后程改善显著。006 则是反方向影响最大的样本，原因主要是时钟锁点偏离。两者都有完整 AC 和 OP 记录，均保留。

{table(['SNR / dB','六对平均 Δ','去 005 后五对平均 Δ','05 胜 / 平 / 负'],[[db(s),f'{u.gain:.6f}',f'{loo.loc[s,"without"]:.6f}',f'{u.wins} / {u.ties} / {u.losses}'] for s,u in z.iterrows()])}

去除 005 后，20 dB 的代际优势接近抵消，15 dB 下反向。差异容差为 max(10⁻⁶,0.1%×04C MSE)。[异常统计](outlier_analysis.csv) 给出各组 min、max、中位、P90/95/99、IQR、MAD 和平方份额，稳健 Z 取 0.67449 倍偏离中位数除 MAD。MAD 为零时保留标志。[逐一剔除](leave_one_out.csv) 给出均值及反向情况。只有六个独立起点，重复试次和历史步数均不能扩大电路样本量。

## 主结果与代际比较

{table(['输入 dB','04C MSE','05 MSE','下降','04C BER 与错位 / 总位','05 BER 与错位 / 总位'],[[db(s),f'{u.mse_04C:.6f}',f'{u.mse_05:.6f}',f'{u.pct:.2f}%',observed(u.errors_04C,u.bits),observed(u.errors_05,u.bits)] for s,u in z.iterrows()])}

20 dB 下 Regular 平均 MSE 降幅 15.60%，Difficult 为 29.12%，完整轨迹子集 003–006 为 22.84%。六路 Full 为 23.57%，独立确认组为 23.68%。05 终点的单对比较中 001、002、005 改善，003、004、006 退化。无噪声和 25 dB 也都是三胜三负。[分组明细](summary_regular_difficult_full.csv)

### 20 dB 四种接收规则

{table(['接收机','04C 六路 MSE','05 六路 MSE','05 观测 BER 与计数','全候选最低 MSE','终点最低 MSE'],[[rec,f'{u.mse_04C:.6f}',f'{u.mse_05:.6f}',observed(u.errors_05,u.bits),best(rec,'20','all'),best(rec,'20','end')] for rec in ['R0','R1','R1-G','R2'] for u in [values(rec)]])}

R2 相比同增益 R1-G，05 六终点的 MSE 增加约 29.50%，BER 从约 0.000401 上升至 0.000814。静态模式每条波形只判决一次，R2 用八个初相，分母增大八倍但底层码型和噪声不变。配对区间先在同一随机实现内平均初相，再平均固定码型，按独立重复计算双侧 t 区间，仅表示该有限设计内的噪声波动。[接收机差值与区间](receiver_paired_intervals.csv) 和 [代际配对区间](paired_intervals.csv)。干净条件无随机噪声区间。零误码给出 0 / N，表中 1−0.05^(1/N) 只在独立比特假设下作为参考，不能当作真实系统保证。

{pics(16,17)}

## 研究结论

### 1　SPS=8 是否足够

对本次 100 GHz 内的 P3 输出，448 GSa/s 波形能够支持分数相位重建。32 抽头 Kaiser 窗 sinc 在 13 个偏移上与频移参考比较，涵盖单频、多频、真实 AC 及含噪波形，包括跨采样点和 UI 边界。最大相对 RMS 误差 5.09×10⁻⁷，限值 10⁻⁴。另在 64 个位置、四种静态校准结果上对比一条正式历史噪声实现，最大 MSE 差 1.57×10⁻⁷，硬判决无变化，组内名次相同。这个结论依赖有效带宽和插值器，不能外推为任意模拟信号均满足。

{pics(6)}

### 2　离散相位引入多少偏差

06A 历史码型 40511–13 的 R0 共 256 条回归，解析 MSE 最大绝对差 5.55×10⁻¹⁷，增益、时刻、bit 与符号错误计数一致。20 dB 历史期望值在去重 60 个作业上的 R0 与 R1 绝对差中位 0.001234、均值 0.004192、最大 0.027071，最大值在 005 起点。R1 以干净校准为目标，因此个别含噪测试点稍差。[回归表](baseline_regression.csv) 和 [历史细相位评价](historical_phase_metrics.csv)

### 3　003 有多少收益来自适应网格

历史 20 dB 下 05 的 003 在 R0 上从 0.060302 到 0.056302，改善 6.63%。R1 的延迟分别是 1.192206 和 1.229838 UI，代替原有两个 1.25 UI 后，MSE 从 0.054228 升至 0.055493，恶化 2.33%。R0 的改善量为 +0.003999，R1 为 −0.001265，两者相差 0.005264，足以解释并反转表面收益。R1-G 也反转。这是评价规则对照，不能作为参数优化过程的独立因果分解。

{table(['新正式组 20 dB','003 起点 MSE','05 终点 MSE','终点变化','起点 BER 与计数','终点 BER 与计数'],[[rec,f'{a0.mse:.6f}',f'{b0.mse:.6f}',f'{100*(b0.mse/a0.mse-1):+.2f}%',observed(a0.bit_errors,a0.total_bits),observed(b0.bit_errors,b0.total_bits)] for rec in ['R0','R1','R1-G','R2'] for g in [t[(t.snr=='20')&(t.receiver==rec)].set_index('case')] for a0,b0 in [(g.loc['05_003_00'],g.loc['05_003_50'])]])}

新码型中 R2 支持连续搜索的方向。32 次追加后，终点比起点高 0.001491 ± 0.000019。04C 的 003 也有同向反转。005 仍是真实改善，05 的 006 在 R0 和 R1 下起终点比较为改善，加入 R2 后退化，主要问题不同。

{pics(8,18)}

### 4　局部和全窗口是否一致

独立扫描 0 至 9 UI，以 1/64 UI 寻找所有候选谷及端点，逐谷用精确频移细化。局部只扫描 R0 左右各 1/8 UI。64 个位置的两个联合解全部相同。无噪声历史 05 终点 R0 为 004 领先，R1 则 006 的 0.007758 低于 004 的 0.007823。20 dB 下 004 又以 0.053699 优于 006 的 0.062868，006 的 R1 最低点为第 10 步。R1 是理想静态参照，不保证含噪最优。

{pics(7)}

### 5　R2 的结构

56 GBd，112 Gb/s。矩形保持和二阶 Butterworth 低通后，与独立同型带限噪声在 CTLE 前相加。P3 使用历史差分复数 AC，统一 80–100 GHz 渐消。预先按 40401 校准每个电路的负增益，偏置为零。R2 只继承增益，未将相位传入环路。数据和边沿各采一次，实际过零判决驱动比例积分环和有限相位插值器。硬判决每 UI 一次。无 VGA/AGC 环路。硬件仍需提供启动增益。

{pics(1,2,3)}

### 6　模块公式、控制方向与稳定性

1. R0 的增益 a=Σxy/Σy²，a<0，d 取 0 至 72 中使校准 MSE 最小的索引。R1 联合细化，R1-G 固定增益。读 y(t+τ) 对应频域乘 exp(+j2πfτ)。符号、频带及功率详见 [测量定义](measurement.md)。
2. 数据读值 z=ay，门限 −2、0、2，等于门限取上区。电平 −3、−1、1、3 对应 00、01、11、10。相邻两次数据之间的真实中点取边沿样本 E。仅前后判决互为相反数且 E 非零时投票 e=−sign(E·当前判决)。时钟偏早投 +1，延后采样。偏晚投 −1，无跳变或恰好过零投 0。
3. 每 16 UI 汇总 e 为净票 / 16，范围 [−1,1]。块 b 执行上一块待处理的误差。f[b+1]=clip(f[b]+0.000012 e[b−1], ±0.00045)，p[b+1]=p[b]+16 f[b+1]+0.03125 e[b−1]。限幅后不积累额外积分量。无票时保持频率。一个额外块的延迟保留在模型中。
4. q=floor(64p+0.5)，输出码 q mod 64，同时保留整数进位。每码 0.279 ps。t[k]=64+φ₀+(k+q/64)/(1+δ)，δ 是仿真器中的自由时钟频偏。控制器只接收当前及过去样点，评估端事后读真值。逐步核查严格递增。见 [完整真值表及公式](cdr_model_definition.md)。
5. 内部检测用 1024 UI 窗，有效票率、净票、积分范围、相位变化和饱和同时合格，连续两窗置锁，连续两窗失败解除。离线另查残余频偏、展开跨度、抖动、相关和滑移。详见 [冻结标准](validation_definition.md)。内部状态不参与选择计分区间。

开发集三组系数各 576 次，依次失败 2、1、0 次。按预先给出的排序选第三组，接受较高的稳态抖动。开环零点的实测局部斜率取负记 K。在状态 [p,f,待处理误差] 下的线性化矩阵三行为 [1,16,Kp+16Ki]、[0,1,Ki]、[−K,0,0]。稳定根的估计谱半径小于 1，仅局部支持，不保证任意相位非线性捕获。[开发结果](loop_selection.csv) 和 [线性检查](linear_check.csv)

{pics(4,5,9,10)}

各代表点在干净和 20 dB 均观察到一处负斜率稳定根与一处正斜率不稳定根。20 dB 时 003 起点的稳定根约 0.201 UI，005 第 15 步约 0.415 UI，有效票率约 23.1%，低于 003 的 25.0%。003 起点与 006 终点斜率约 −4.16 和 −3.84 每 UI，低于其干净状态的绝对斜率。残余 ISI 和相位响应使判决筛选后的边沿分布偏移。仅作对照的全跨零检测也见 [S 曲线原表](cdr_scurve.csv) 和 [零点](scurve_roots.csv)。建模依据见 [三篇参考文献](reference.md)。
"""]
    out.append(f"""### 7　从不同初相捕获

初相取绝对时基上的 0、1/8、…、7/8 UI。八个代表点零频偏长测共 4800 次，均曾报锁，4799 次满足严格验收。各主档首次内部报锁中位时间均 3072 UI。观察到首次报锁早于稳定的情况，单凭报锁信号可能过于乐观。

{pics(11,12)}

### 8　正负频偏跟踪

正频偏表示接收自由频率更快。关闭环路时，+100 ppm 经 10000 UI 累积 −0.999900 UI，−100 ppm 为 +1.000100 UI。[开环实算](open_loop.csv)。32768 UI 捕获和 65536 UI 稳态可覆盖约 4.92 或 9.83 UI 的自由漂移。非零频偏的理想参考独立按已知发送时钟读 R1-G 相位，不向闭环提供补偿值。

{table(['输入 ppm','通过 / 总数','平均积分补偿 ppm','最大绝对残余 ppm','码回绕','稳态滑移'],[[ppm,f'{int(g.lock.sum())} / {len(g)}',f'{g.compensated_ppm.mean():+.5f}',f'{g.residual_ppm.abs().max():.4f}',int(g.wraps.sum()),int(g.slip.sum())] for ppm,g in long.groupby('ppm')])}

聚合四个非零频偏的 20 dB 长测，已知频偏理想参考 MSE 约 0.093825，闭环 0.124233。相同重复计数下错位分别为 2389472 和 2879427，各 805306368 bits，观测 BER 约 0.002967 和 0.003576。参考值在各初相及频偏间重复，只用于配对损失。环路大多跟得上频率，剩余损失主要需要检查稳态锁点。[频偏逐次结果](cdr_frequency_tracking.csv)

{pics(13)}

### 9　分噪声档的锁定可靠性

{table(['长测范围','dB','尝试','严格通过','通过率','首次锁定中位 UI','撤锁','稳态 slip'],[[label,db(s),*stat(h[h.snr==s])] for label,h in [('0 ppm',long[long.ppm==0]),('五种频偏',long)] for s in DB])}

长测 20、25 dB 每码型各 8 次噪声，15 dB 非零频偏各 2 次、零频偏各 8 次。10 dB 在八个代表点短测，383 / 384 通过。短测六十个作业的正式组 20 dB 为 11519 / 11520，25 dB 为 11520 / 11520，15 dB 为 11517 / 11520。重复之间包含共同激励，不能对比成独立硬件良率。

{pics(14)}

### 10　实际锁点与最低 MSE 采样相差多少

20 dB 正式组去除共享起点重复之后，60 个位置相对 R1-G 的平均绝对偏差为 0.04634 UI，中位 0.03029 UI，最大 0.13075 UI。相位标准差与系统性偏差需分别解释。以下 Δ 是环形差，负号为偏早。完整 [相位对比](phase_offsets.csv) 另列相对 R1 和 R0 的偏差。

{table(['位置','R1-G / UI','R2 / UI','Δ / UI','Δ / ps','RMS 抖动 UI','眼高','眼宽 UI'],[[k,f'{cal[(cal.case==k)&(cal.receiver=="R1-G")].time.item():.5f}',f'{u.time_unwrapped:.5f}',f'{u.phase_delta:+.5f}',f'{u.phase_delta*UI:+.3f}',f'{u.jitter:.5f}',f'{u.eye_height:.4f}',f'{u.eye_width:.4f}'] for k in REP for u in [y[(y.case==k)&(y.snr=='20')].iloc[0]]])}

{pics(15)}

### 11　额外损失和启动代价

以下为 20 dB 正式主矩阵。每个 R2 位置包含 192 次捕获，错误计数按实际稳态判决统计。R1-G 与 R2 共用增益、噪声、数据和计分区间。动态采样与噪声可以相关，故未用静态解析 BER 公式代替实测。

{table(['位置','R1-G MSE','R2 MSE','相对变化','R2 BER 与计数'],[[k,f'{u.mse:.6f}',f'{w.mse:.6f}',f'{100*(w.mse/u.mse-1):+.2f}%',observed(w.bit_errors,w.total_bits)] for k in REP for g in [t[(t.case==k)&(t.snr=='20')].set_index('receiver')] for u,w in [(g.loc['R1-G'],g.loc['R2'])]])}

003 起点捕获、稳态、全程 MSE 依次为 0.074580、0.054280、0.061047，实测 BER 依次为 0.003161（9945 / 3145728）、3.815×10⁻⁶（24 / 6291456）、0.001056（9969 / 9437184）。[分期计数](window_counts.csv) 与 [三眼统计](communication_metrics.csv) 记录各窗口。未通过的试验计入主表。以 04C 的 005 第 15 步为例，20 dB 全 192 次 MSE 0.329949，仅通过的 191 次为 0.329979。[仅锁定对照](locked_only.csv)

### 12　排名与 004 稳定性

20 dB 的 60 个去重候选，R0、R1、R1-G 与 R2 的 Spearman 依次为 0.840、0.843、0.846，终点比较约 0.776。即使有较强的整体相关，静态选出的第一名仍可能偏离反馈接收机的第一名。用最低观测 MSE 选步的结果如下。001、002 只测试终点，不能由此断言其最佳步数。

{table(['20 dB','接收机','003','004','005','006'],[[arm,rec,*b[(b.design==arm)&(b.receiver==rec)&(b.snr=='20')&(b.slot>=3)].sort_values('slot').iteration.astype(int).tolist()] for arm in ['04C','05'] for rec in ['R0','R1','R1-G','R2']])}

两代 004 终点各 2424 次长测均通过，首次报锁中位数均 3072 UI。20 dB 的五档频偏下 04C 平均 MSE 分布在 0.06340–0.06341，05 在 0.06554–0.06556。初相分组的短测 MSE 极差约 0.000091 和 0.000100。05 的 20 dB 零频偏长测 RMS 抖动稍小，0.00991 对 0.01004 UI，平均相位却更早。没有观察到明确的捕获优势。

32 次复测中 04C 终点 MSE 0.063524，05 为 0.065631，后者增加 0.002107 ± 0.000035，约 3.32%，超过工程容差。对应 BER 为 2.31×10⁻⁵（582 / 25165824）与 3.00×10⁻⁵（755 / 25165824），差为 6.87×10⁻⁶ ± 2.92×10⁻⁶。结论限于配对噪声重复和给定电路。原 R0 的微小代际差没有保持。[排名](circuit_ranking.csv)、[排名一致性](rank_agreement.csv)、[分初相结果](phase_dependence.csv)

{pics(19,22,23)}

### 13　哪种历史优化方式更好

六终点平均值选 05，20 dB 时每对胜数恰好各三。004 和 006 都偏向 04C。若只比较终点，正式与确认组均在无噪声、25、20 dB 选 04C 的 003，在 15 dB 选 05 的 003。20 dB 追加复测两代 003 终点 MSE 差为 0.000164 ± 0.000020，04C 略好。无法据六个起点推断每个拓扑都适用。

### 14　005 后程改善与捕获

{table(['步','04C MSE','05 MSE','05 BER 与计数','05 最差眼高'],[[i,f'{a0.mse:.6f}',f'{b0.mse:.6f}',observed(b0.bit_errors,b0.total_bits),f'{b0.eye_height:.4f}'] for i in [0,15,20,30,40,50] for g in [y[(y.slot==5)&(y.snr=='20')&(y.iteration==i)].set_index('design')] for a0,b0 in [(g.loc['04C'],g.loc['05'])]])}

四档下 04C 的 005 都选第 15 步，05 都选第 50 步。20 dB 的 05 起点虽通过全部 192 次稳态验收，平均最差眼高仍为 −1.277，20 次首次报锁偏离最终锁点超过 0.10 UI。终点相同检查为 0 次。首次进入并保持在自身稳态中心 ±0.10 UI 内的事后平均时间约从 933 缩短至 532 UI。说明时钟能跟踪与数据眼充分打开是两个不同条件。第 30 步等仍有启动异常，性能改善不保证每一步更易锁定。

{pics(20)}

### 15　006 的过度均衡与定时损失

20 dB，05 第 10 步到第 50 步，峰化 6.748 → 7.380 dB，稳定鉴相零点从 0.63454 → 0.62118 UI，斜率从 −3.73 → −3.84。抖动从 0.009700 → 0.009733 UI，长测差也很小，无法证明高频峰化必然提高随机抖动。锁点相对 R1-G 提前量从 0.11784 增至 0.13075 UI。

{table(['05 步','理想固定相位加噪','固定平均锁点加噪','动态 R2','干净轨迹回放','噪声平方项','交叉项'],[[int(u.case[-2:]),*[f'{x:.6f}' for x in [u.fixed_noisy,u.mean_noisy,u.mse,u.dynamic_clean,u.dynamic_noise,u.cross]]] for u in get(v,'timing_replay').query("case in ['05_006_10','05_006_50'] and snr=='20' and cohort=='test'").sort_values('case').itertuples()])}

同一路径的动态误差逐样本展开成干净回放误差平方、实际采样噪声平方与两倍交叉项。第 10 至 50 步的总增量 0.031596 中约 0.029618 来自回放到干净波形后的误差增加，0.001937 来自噪声平方项，0.000040 来自交叉项。动态与固定平均锁点结果很接近，说明主要损失来自系统性锁点变化。轨迹本身由含噪反馈决定，这只是配对的代数分解。R2 第 10 步优于 50 步，按 MSE 第 5 步更优，按 20 dB 实测 BER 第 10 步较低。见 [完整回放](timing_replay.csv)。

{pics(21)}

### 16　候选选择

**若目标是冻结 R2 的最低稳态 MSE，建议优先复核 003 共用起点。** 正式与确认两组四档都是这一作业领先。20 dB 的 32 次追加结果中，003 起点为 0.054307，第二名 05 / 003 / 05 为 0.055314，差 0.001007 ± 0.000014。两者恰好都观察到 158 / 25165824 bits，约 6.28×10⁻⁶。25 dB 两者均为 0 / 25165824 bits，独立位假设下单侧 95% 参考上限约 1.19×10⁻⁷。未证实 BER 唯一最优。20 dB 仅终点按主表 MSE 和 BER 最低均为 04C 的 003。

- 候选 IND_4B_001841，作业 2ded5ce41ac7dbb286366b59ed44d62c，两代起始参数完全相同，两代第 0 步只计一个候选。
- 每指宽 0.320 μm，沟道长 60 nm，RL 77.0867 Ω，RS 121.662 Ω，CS 23.8825 fF，偏置 421.616 μA，电感 356.806 pH。
- 历史 OP 通过。输出共模 0.86750 V，记录的上侧余量 32.501 mV，最小器件裕度 674.708 mV，功耗 0.75891 mW。05 / 004 / 50 约 0.28780 mW。当前排序不含功耗惩罚，最小 MSE 的选择带来额外功耗。
- 低频增益 −14.760 dB，峰频约 38.46 GHz，峰化 5.783 dB，28 GHz 增益 −10.279 dB。详见 [候选和参数](selected_candidates.csv)、[原始工作点索引](circuit_index.csv) 及 [复频响子集](verification_ac.csv)。

{pics(24)}

### 17　适用范围和失效风险

保留信号和噪声经同一 CTLE、离散判决、对称筛选、独立数据和边沿、有限码距、延迟、饱和、自由频差与一次定帧。仍缺 PD/TIA 实测噪声和真实增益、阈值精度、相位插值非线性、采样器失配、振荡器相噪、时钟抖动、带宽和时序闭合实证。这里 3.5 GHz 块时钟、预校准增益及 64 码均为假设，不能据此宣称芯片启动或标准合规。未加入器件、后级、散粒噪声或 RIN。

全部 106752 次 R2 中 11 次未通过，均在捕获期间首次于 2048 UI 过早报锁、4096 UI 撤锁，随后在 6144 或 7168 UI 重新置锁。复算发现首次报锁时与最终锁点的绝对偏差为约 0.287–0.489 UI。若用额外 0.10 UI 规则检查全部试次，有 530 次首次报锁偏早，这一事后诊断没有替换冻结门槛。启动过程记录 4 次跨越滞回界，稳态没有观测到整数滑移。内部判断可能暂时停留在非稳定零点附近，不能只靠票数平衡启动数据交付。建议下一阶段独立验证更保守的报锁确认逻辑。[失败清单](failure_cases.csv)、[内部检测窗](alarm_windows.csv)、[过早报锁](early_flags.csv) 和 [事后收敛](settling.csv)

{pics(25)}

### 18　下一阶段建议

建议选 D。先用独立校准的 R1 或 R1-G 细相位与解析噪声目标提供低方差、可微的优化基础。相位分支及增益规则保持明确，不能把所有反馈相位都压到理想解。考虑用开发码型上估计的稳定过零分支和相位敏感性作辅助评价，定期使用冻结 R2 复排候选并选择停止步。最后以独立码型、多初相和频偏做 R2 验收，分别检查 MSE、真实判决计数、失锁和功耗。

原因是纯 R0 会奖励离散网格适应，理想静态相位则低估 004 和 006 的损失。R2 包含硬判决、筛选、量化、离散延迟和长时反馈，直接求梯度困难。每个含噪主档每路每组需运行 192 条短闭环，静态只需 24 条，迭代成本差距明显。优先研究 20、25 dB，保持 15 dB 和无噪声对照。仅给出路线建议，本次未启动下一阶段。
""")
    assert sorted(shown)==list(range(1,26))
    return '\n\n'.join(out)

def webpage(v,doc):
    body=markdown.markdown(doc,extensions=['tables','toc'],extension_configs={'toc':{'slugify':lambda s,sep:'s'+hashlib.sha256(s.encode()).hexdigest()[:9]}})
    body=body.replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>').replace('<img ','<img loading="lazy" ')
    top,rest=body.split('<h2 ',1)
    rest='<h2 '+rest
    intro,rest=rest.split('<h3 ',1)
    rest='<h3 '+rest
    links=''.join(f'<a href="#{k}">{name}</a>' for k,name in re.findall('<h3 id="([^"]+)">([^<]+)</h3>',rest))
    a=get(v,'communication_metrics').query("snr!='10'").copy()
    a['order']=a.receiver.map({'R0':0,'R1':1,'R1-G':2,'R2':3})
    a=a.sort_values(['iteration','order'])
    col='design slot snr cohort receiver iteration mse bit_errors total_bits eye_height eye_width phase_delta jitter successes attempts'.split()
    records=json.dumps(a[col].astype(object).where(a[col].notna(),None).to_dict('records'),allow_nan=False,separators=(',',':'))
    html="""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>E1-B-06B  ·  PAM4 接收相位与反馈 CDR</title>
<style>
*{box-sizing:border-box}
html{scroll-padding-top:10px}
body{margin:0;color:#19384b;font:16px/1.86 'Microsoft YaHei','PingFang SC',sans-serif;background:#f0f5f6}
header{background:#112f42;color:white;padding:16px max(5vw,20px);letter-spacing:1px;display:flex;gap:16px;justify-content:space-between;flex-wrap:wrap}
header a{color:#aff1df}
main{max-width:1220px;margin:auto;padding:28px 4% 54px;background:white}
a{color:#00665c;text-underline-offset:4px;overflow-wrap:anywhere}
h1,h2,h3{line-height:1.5;color:#0c3548}
h1{margin:10px 0;font-size:clamp(26px,3vw,41px)}
h1+p{font-size:14px;letter-spacing:1px;color:#125e6b}
h2{margin:42px 0 14px;border-top:2px solid #173a4f;padding-top:22px;font-size:26px}
h3{font-size:21px;color:#076d68;margin:42px 0 16px}
p,li{overflow-wrap:anywhere}
img{margin:14px 0 24px;width:100%;height:auto;border:1px solid #d9e4e9;border-radius:6px;display:block}
.scroll{overflow:auto;border:1px solid #cfdee2;margin:18px 0;border-radius:7px}
table{border-collapse:collapse;width:100%;white-space:nowrap;background:white;font:14px/1.7 Consolas,'Microsoft YaHei',sans-serif;text-align:right}
th,td{padding:8px 10px;border-bottom:1px solid #dfebef}
th{background:#1b455a;color:white;position:sticky;top:0}
td:first-child,th:first-child{text-align:left}
tr:nth-child(even){background:#f4f8f9}
tr:hover{background:#fff5df}
details{border-left:3px solid #008074;padding:10px 22px;background:#ecf7f5;margin-top:28px}
summary{cursor:pointer;font-weight:bold}
nav{display:grid;grid-template-columns:repeat(auto-fit,minmax(285px,1fr));gap:4px 16px;font-size:14px}
nav a{text-decoration:none}nav a:hover{text-decoration:underline}
section{padding:22px;background:#edf5f7;border-radius:7px;margin-top:32px}
section h2{margin:0 0 16px;padding:0;border:0;font-size:22px}
section .scroll{max-height:535px}
label{font-size:14px;display:inline-block;margin:4px 16px 4px 0}
select{background:white;padding:7px 13px;border-radius:4px;color:#163647;border:1px solid #9bb7c3;font:inherit}
td.hl{color:#9c3719;font-weight:bold}
td.low{background:#ceeae1;color:#005249;font-weight:bold}
small{display:block;line-height:1.7}
.up{position:fixed;bottom:14px;right:14px;background:#113548;color:white;padding:5px 14px;border-radius:5px;text-decoration:none;font-size:13px}
@media(max-width:660px){main{padding:13px}body{font-size:15px}section{padding:12px}label{margin-right:8px}td,th{padding:6px}h2{font-size:22px}}
@media print{.up,section,details,header{display:none}table{white-space:normal;font-size:9px}td,th{padding:2px}tr,img{break-inside:avoid}h3{break-after:avoid}.scroll{overflow:visible}}
</style></head><body><header id="home"><b>E1-B-06B　 /　光接收机研究</b><span>历史 AC　·　行为级闭环　·　独立复算</span><a href="#query">按电路查看 ↓</a></header>
<main>"""+top+'<details open><summary>研究结论目录</summary><nav>'+links+'</nav></details>'+intro+"""
<section id="query"><h2>按电路查看四种接收方式</h2>
<label>设计 <select id="arm"><option>05</option><option>04C</option></select></label>
<label>起点 <select id="slot"><option value="1">001</option><option value="2">002</option><option value="3" selected>003</option><option value="4">004</option><option value="5">005</option><option value="6">006</option></select></label>
<label>SNR <select id="snr"><option value="clean">无噪声</option><option value="25">25 dB</option><option value="20" selected>20 dB</option><option value="15">15 dB</option></select></label>
<label>数据集 <select id="cohort"><option value="test">正式</option><option value="confirm">确认</option></select></label>
<div class="scroll"><table><thead><tr><th>步</th><th>模式</th><th>MSE</th><th>观测 BER</th><th>错 bit / 总数</th><th>最差眼高</th><th>眼宽 UI</th><th>偏差 UI</th><th>抖动 UI</th><th>通过 / 尝试</th></tr></thead><tbody id="rows"></tbody></table></div>
<small>零频偏，稳态全试次。绿色标出每种模式最低 MSE。偏差相对 R1-G。001、002 只评价终点。初相共享码型和噪声，零事件参考界见分期表。筛选仅作用于此表。</small></section>
"""+rest+"""</main><a href="#home" class="up">↑ 顶部</a>
<script>
const data="""+records+"""
const el=k=>document.getElementById(k)
function render(){
 const rows=data.filter(x=>x.snr===el('snr').value&&x.cohort===el('cohort').value&&x.design===el('arm').value&&x.slot===Number(el('slot').value))
 el('rows').innerHTML=rows.map(x=>{
   const best=Math.min(...rows.filter(v=>v.receiver===x.receiver).map(v=>v.mse))
   const fields=[x.iteration,x.receiver,x.mse.toFixed(7),x.bit_errors?(x.bit_errors/x.total_bits).toExponential(3):'未观测到',x.bit_errors.toLocaleString('en-US')+' / '+x.total_bits.toLocaleString('en-US'),x.eye_height.toFixed(4),x.eye_width.toFixed(4),x.phase_delta==null?'—':x.phase_delta.toFixed(5),x.jitter==null?'—':x.jitter.toFixed(5),x.successes==null?'—':x.successes+' / '+x.attempts]
   return '<tr>'+fields.map((v,i)=>'<td class="'+(i===2&&x.mse===best?'low':i===1&&x.receiver==='R2'?'hl':'')+'">'+v+'</td>').join('')+'</tr>'
 }).join('')
}
for(const id of ['snr','arm','cohort','slot'])el(id).addEventListener('change',render)
render()
</script></body></html>"""
    txt(v/'final_report.html',html)
def finish(v):
    text=narrative(v)
    text+="""
## 实验与复核记录

审计核对 04C、05、06A 指定批次的历史摘要、清单及代码，登记 992 个文件。[输入清单](input_audit.csv) 的路径以仓库根为基准。回放只读 06A 真实 AC，未取失败批次、临时预览或代理模型中间点。共 64 个评价位置，其中 003–006 有 60 个，001、002 仅两代终点。4 个起点共用，共 60 个唯一 AC 作业。

正式与确认使用 62011–13 和 63011–13。冻结前只用 61001–02 开发。主矩阵每条正式和确认码型各使用 8 次独立噪声，代表点另做 10 dB 两次压力测试。13 个位置的 20、25 dB 正式组配对追加到 32 次。8 个初相共用底层随机实现。计入长测、短测和追加，共 106752 条闭环、32760 条静态评价，排除共享初始电路的重复。R2 累计稳态计分 5404360704 bits，实际独立激励数远少于计分次数。详见 [规模](scale.csv)、[配置](resolved_config.json)、[预登记](protocol.md)、[接收规则](receiver_definition.md) 及 [生成与字段](measurement.md)。

自动化测试 90 项通过，数值检查 96 项通过。独立复算覆盖 1024 条历史相位记录、2084 行主表、104 行追加表和 59 条完整闭环回放。独立时钟实现的整个相位字序列摘要、错误 bit 与符号数相符，最大 MSE 绝对差 9.06×10⁻¹² 以内。其余长测从逐次表核对汇总和判据，未声称从精简表重建所有原波形。理想激励的浮点零点及静默锁定测试曾暴露边界问题，修复记录和日志保留。

[复算指南](README.md) · [复算程序](recompute.py) · [独立误差表](independent_recheck.csv) · [数值检查](numerical_validation.csv) · [测试日志](pytest.log) · [开发记录](development_notes.md) · [图源](figure_sources.csv) · [上传建议](upload_manifest.csv)
"""
    txt(v/'final_report.md',text);webpage(v,text)
    summary=text.split('## 研究结论')[0].split('![图')[0]+"""
## 决策建议

- 以共享 003 起点作为 20 dB 反馈接收机 MSE 的首选复核对象。32 次复测为 0.054307，158 / 25165824 bits。只考虑终点则选 04C 的 003。003 起点功耗约 0.759 mW，需核对电路预算。
- 003 的离散采样收益在连续搜索和真实反馈下反转。004 反馈锁点偏早，005 后期改善保留。006 的 MSE 最佳已验点移到第 5 步，主要损失来自平均锁点偏离。
- 19,392 条长程闭环中 19,388 条严格通过，未观察到稳态整数滑移。全部 106,752 条闭环共有 11 次捕获期撤锁，内部报锁还需改进。
- 推荐下一阶段以连续静态接收机计算可微目标，加入锁点偏差检查并用冻结 R2 复排、选步和独立验收。本阶段只做行为级评价。
"""
    txt(v/'executive_summary.md',summary)
def inventory(v):
    # File list and the checksum file are added last to avoid recursive content digests.
    upload=[]
    for k,h in sources().items():upload.append(dict(base='E2E',path=k,include=True,category='source',sha256=h))
    for p in files(v):
        k=p.relative_to(v).as_posix()
        upload.append(dict(base='review',path=k,include=True,category='independent_review',sha256=sha(p)))
    for k in ['FILES.csv','checksums.sha256','upload_manifest.csv']:upload.append(dict(base='review',path=k,include=True,category='inventory'))
    for k in ['runs/e1b06b/','tmp/','.venv/','.cache/','*.npz','*.npy']:
        upload.append(dict(base='E2E',path=k,include=False,category='local_only'))
    dump(v,'upload_manifest',upload)
    dump(v,'FILES',[dict(path=p.relative_to(v).as_posix(),size=p.stat().st_size,sha256=sha(p)) for p in files(v)])
def verify_page(v):
    for row in get(v,'figure_sources').itertuples():
        check(v/row.file,row.sha256)
        for k,h in zip(row.sources.split('|'),row.hashes.split('|'),strict=True):check(v/k,h)
    for name in ['final_report.md','executive_summary.md']:
        for k in re.findall(r'\]\(([^)]+)\)',(v/name).read_text('utf8')):assert (v/k).is_file(),k
    subprocess.run(['node',str(ROOT/'tests/check_06b_report.js'),str(v)],check=True)
def report(r,v):
    collect(r,v);supplement(r,v)
    plot(v)
    finish(v);inventory(v);verify_page(v)
    print('Ready',v,len(files(v)),flush=True)

