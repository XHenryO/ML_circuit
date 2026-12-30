"""Chinese pilot report and separately sealed local and compact review manifests."""
from .common import *
import markdown
from datetime import datetime

def table(labels,rows):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [labels,['---']*len(labels),*rows])

def picture(n):return f'![{n}](figures/{n}.png)'
def attribution(r,d):
    from .free import Free,Y
    tests=[]
    for n in ['initial','final']:
        u=read(r/'02_target'/('free_equalizer_'+n+'.json'))
        p=Free(np.array(u['coordinate']))
        if n=='initial':t0=p.tau
        for tau in ([t0] if n=='initial' else [t0,p.tau]):
            y=p.data(tau,True)*p.g
            a=(y@Y)/(Y@Y)
            isi=np.mean((y-a*Y)**2);sc=np.mean(((a-1)*Y)**2)
            noise=p.g**2*p.power
            assert abs(isi+sc+noise-p.L(tau))<1e-12
            tests.append(dict(equation=n,tau=tau,gain=p.g,projection=a,isi_proxy=isi,scale_error=sc,noise=noise,total=p.L(tau)))
        assert abs(tests[-1]['total']-u['loss'])<1e-12
    dump(d,'distortion_decomposition',tests)

def run(r,d,k):
    attribution(r,d)
    a=r/'05_analysis'
    p=get(a,'communication_improvement');m=get(a,'receiver_metrics')
    g=get(r/'03_freeze','inverse_fit_checkpoints')
    s=get(a,'summary_regular_difficult_full')
    routes=get(a,'route_comparison')
    names={'test':'正式','confirm':'确认'}
    eq=get(r/'01_free_equalizer','free_equalizer_trajectory')
    free=eq.iloc[-1]
    checks=get(r/'01_free_equalizer','free_equalizer_gradient_check').query('h==0')
    fc=get(r/'03_freeze','inverse_fit_gradient_check').query('h==0')
    losses=get(a,'optimization_summary')
    times=get(a,'runtime_summary').query("route=='R1'")
    duration=times.seconds.sum()
    ev=times[times.stage.str.startswith('04')|times.stage.eq('00_baseline')].seconds.sum()
    f0=eq.iloc[0];v=(f0.loss-free.loss)/f0.loss
    assert (p.verdict.values==['worse','improved','improved','improved']*2).all()
    assert routes.verdict.eq('worse').all() and abs(v-.3259)<.0001
    h0=g[g.iteration==0].set_index('slot');h=g[g.iteration==50].set_index('slot')
    z=m.query("cohort=='test' and slot==6").sort_values('iteration')
    def results(label):
        return table(['起点','初始 MSE','自由 EQ','路线一','改善率','路线二','误码数','BER','最低眼高','眼宽 UI','严格锁定','加权 NRMSE'],
            [[f'{q.slot:03}',f'{q.initial:.6f}',f'{q.free:.6f}',f'{q.final:.6f}',f'{q.improvement_pct:+.2f}%',f'{q.route2:.6f}',
              q.bit_errors,f'{q.ber:.4g}',f'{q.eye_height:.4f}',f'{q.eye_width:.4f}',f'{q.success}/192',f'{q.nrmse:.3%}'] for q in p[p.cohort==label].itertuples()])
    def gaps():
        return table(['组','起点','绝对差','相对自由 EQ','保留率','初始 − 路线一 95% 区间','判定'],
          [[names[q.cohort],f'{q.slot:03}',f'{q.gap:.6f}',f'{q.relative_gap_pct:+.2f}%',f'{q.retention_pct:.2f}%',
            f'[{q.ci_low:+.6f}, {q.ci_high:+.6f}]',q.verdict] for q in p.itertuples()])
    def comparisons():
        return table(['组','起点','路线一优势','路线二 − 路线一','配对 95% 区间','ε','判定','误码数 一 / 二'],
          [[names[q.cohort],f'{q.slot:03}',f'{q.advantage_pct:+.2f}%',f'{q.delta_mse:+.6f}',f'[{q.ci_low:+.6f}, {q.ci_high:+.6f}]',f'{q.epsilon:.6f}',q.verdict,f'{q.r1_bit_errors} / {q.r2_bit_errors}'] for q in routes.itertuples()])
    def cases():
        return table(['步','NRMSE','MSE','锁点 UI','相对参考 UI','抖动 mUI','g','d','增益后噪声','最低眼高','眼宽 UI','误码数'],
         [[q.iteration,f'{g.query("slot==6 and iteration==@q.iteration").weighted_nrmse.iloc[0]:.3%}',f'{q.mse:.6f}',f'{q.time_unwrapped:.4f}',f'{q.lock_offset_ui:+.4f}',f'{1000*q.jitter:.3f}',f'{q.gain:.3f}',q.r0_d,f'{q.cal_noise:.5f}',f'{q.eye_height:.3f}',f'{q.eye_width:.3f}',q.bit_errors] for q in z.itertuples()])
    def params_table():
        return table(['起点','W 指宽 μm','L nm','RL Ω','Rs Ω','Cs fF','Ibias μA','IND pH','边界'],
         [[f'{i:03}',*[f'{x:.6g}' for x in params(q)*[1e6,1e9,1,1,1e15,1e6,1e12]],q.edges] for i,q in h.iterrows()])
    def ac_table():
        return table(['起点','步','J','加权 NRMSE','全带原始 / 对齐','幅差 dB 原始 / 对齐','相差 ° 对齐','群延迟差 ps 对齐','α','δ UI','峰频 GHz'],
            [[f'{q.slot:03}',q.iteration,f'{q.fit_loss:.6f}',f'{q.weighted_nrmse:.3%}',f'{q.raw_nrmse:.3f} / {q.aligned_nrmse:.3f}',
            f'{q.raw_mag_rmse_db:.2f} / {q.aligned_mag_rmse_db:.2f}',f'{q.aligned_phase_rmse_deg:.2f}',f'{q.aligned_gd_rmse_ps:.2f}',f'{q.alpha_fit:.3f}',f'{q.delta_ui:.4f}',f'{q.peak_hz/1e9:.2f}'] for q in g[g.iteration.isin([0,50])].itertuples()])
    def groups():
        return table(['组','样本','n','初始均值','路线一均值','逐个改善再平均','均值的改善率','路线二均值'],
          [[names[q.cohort],q.group,q.n,f'{q.initial:.6f}',f'{q.final:.6f}',f'{q.mean_pct:.2f}%',f'{q.pooled_pct:.2f}%',f'{q.route2:.6f}'] for q in s[~s.group.str.startswith('Unflagged')].itertuples()])
    def cost():
        return table(['训练对象','轮次','接受 / 拒绝','前向','反向','求根','对齐','回退','秒'],
          [[f'{x.stage} {x.slot:03}' if x.slot else x.stage,x.steps,f'{x.accepted} / {x.rejected}',x.forward,x.backward,x.root_searches,x.alignments,x.backtracks,f'{x.optimization_s:.3f}'] for x in losses.itertuples()])
    points=get(r/'00_preflight','initial_candidates')
    route_note=f"""## 两条路线的终点比较

路线二取 {ROUTE.name} 的连续方案 C。仅使用 003–006 各自第 50 步与路线一第 50 步配对。逐项核对见 [一致性检查](route_comparison_validation.csv)。没有使用历史 05 轨迹、06C-01 单步或其他候选替代。未重跑路线二优化。

{comparisons()}

优势 = 100 × (路线二 − 路线一) / 路线二。以路线二 MSE 为工程参考。八个区间都位于零以下，四组在两批上均为 worse。正式组 003 的路线一仍有较少误码和略高眼高。004、006 的路线一眼宽稍大、抖动稍低，但眼高更小且误码更多。005 的路线二误码为 9,720，眼宽 0.11458 UI，眼高 0.29964，改善更充分。低误码计数对码型与噪声敏感，未做 BER 显著性推断。"""
    txt(d/'route_comparison_summary.md',route_note.replace('## ','# ',1))
    executive=f"""# 一页组会摘要 · E1-A-02-PILOT

**拟合更准，通信 MSE 仍可能变差。** 公共目标对 004、005、006 有效，003 的 MSE 上升 6.04%。同样的第 50 步电路比较，直接优化在四组上的 MSE 都更低。独立确认组复现上述方向。

56 GBd PAM4，20 GHz LPF，8 SPS，20 dB，Model C V2，P2 动态 R2。正式组各点 192 次独立重启，每点累计计分 6,291,456 bit。表中误码和眼图取路线一终点。

{results('test')}

- 自由 EQ 训练期望 MSE 下降 {v:.2%}，峰化降低 1.58 dB。正式组零误码，确认组 68 个误码。
- 005 最低眼高从 −1.349 到 +0.150，恢复有限。006 拟合最接近目标，004 的路线一 MSE 最低。
- 四组逐个改善再平均为 36.64%，去掉 005 后为 23.25%。先平均 MSE 的改善率为 65.25%，受 005 支配。
- 下一步建议固定总预算，比较前段频响拟合、后段通信微调与两种纯路线。四个起点不足以外推总体。新参数的功耗、OP、器件噪声及非线性待验证。未新增 Spectre 仿真。

运行 {r.name}。可直接插入 PPT 的[单页摘要](figures/00_summary.png)及[动态眼图](figures/08_eyes.png)。
"""
    txt(d/'executive_summary.md',executive)
    body=f"""# E1-A-02-PILOT · 从自由均衡器到 CTLE-IND

**{r.name}**　｜　56 GBd Gray PAM4 · 20 GHz 二阶低通 · 8 SPS · SNR_ref 20 dB · 0 ppm

四路的加权复数拟合损失全部下降，动态通信 MSE 改善了三路。003 终点反向，004 中途反向。直接优化电路的路线二在本次四个起点上都取得更低终点 MSE。结论限于 Model C V2 行为级仿真与指定条件。未新增 Spectre 仿真。

{picture('00_summary')}

## 1　先检查输入、异常与计分完整性

初始候选固定取 05 的 003–006 第 0 步。核对样本 ID、七个 SI 量、参数哈希、边界和量化。V2 C6 / A4 / s42 / epoch 3 的 91 个系数通过核对，SHA-256 为 {Q['model_sha']}。四个起点的复频响交叉误差小于 4.5×10⁻¹⁶。原始 1,201 点轴来自共享包，未重建对数网格。

共享包 E1-SHARED-IND4-v1 的 manifest.json 与路线二相同。64 条指定记录的符号和噪声逐字节一致，联合摘要 {Q['joint']}。40401 供校准和软鉴相，40402 供训练。正式 68011–13、独立确认 69011–13 在优化之外使用。第 0 步两批共 8 个 MSE 与 06C-01 的绝对差为零，误码和锁定计数全部一致。路线二全部 1,536 条第 0 步启动记录逐字段相同。

先核对 25 个对象 × 384 次启动，按码型、rep 和初相检查缺失及重复。P0 共 3,456 次，P1 增补 006 共 1,536 次，P2 增补其他三路共 4,608 次。此处 P0 至 P2 指执行优先级，所有动态评价均用 P2 接入。个别失败仍纳入统计。原始 005 在 68012、rep 1、初相 0 有一次捕获期滑移，稳态通过。005 第 1 步在 68013、rep 1、初相 0 出现一次重新失锁，正式组为 191/192。全部 9,600 次中 9,599 次通过，未出现稳态滑移。没有因失败换样。

每个指标使用四分位围栏 1.5 IQR、MAD 和 |稳健 Z| > 3.5。按各样本指标平方除以平方和计算影响，同时逐个留出。正式组 005 的初始 MSE、终点 MSE 和 MSE 降幅分别占其平方和的 93.81%、71.19%、96.85%。这是指标平方的集中度，不是物理误差功率占比。005 在这些指标的筛查中被标记，仍纳入主结果。[全部分布](outlier_analysis.csv)与[逐一留出](leave_one_out.csv)保留极值、中位数、均值及排除诊断。四个电路仅用于描述。

{groups()}

Regular 固定 003/004，Difficult 固定 005/006。逐电路等权的分母为各自起点。均值之比使用所有起点 MSE 之和作分母，005 占约 71.3%。排除 005 后，后者由 65.25% 降至 36.50%，仍有改善。

## 2　链路与两阶段隔离

{picture('01_system')}

先用连续时间 P1、R3-Soft 和解析噪声期望优化一个四阶自由均衡器。噪声与信号经同一带宽限制，在均衡器之前相加。Ps = {PS:.10f}，Pn = {PN:.10f}。训练噪声项只加一次。负校准增益随参数求导，偏置为零，软锁点用隐式求导。固定第 20 步保留值，目标不含信道、发送谱、噪声、接收增益、采样相位和渐消窗。

第二阶段只优化固定输入谱加权的复数拟合损失。权重是频格宽度乘窗平方及输入信号与噪声谱之和。1,201 点积分与独立积分的相对差分别为 1.63×10⁻⁵ 和 1.76×10⁻⁵。各次搜索完整 ±0.5 UI 范围的 1,025 个网格点，并对候选峰连续精化和检查两端。只允许正实增益。非正候选排除，低能量或并列解拒绝。保存第 45 步供预算参考，主终点固定为第 50 步。详见[数学定义](mathematical_definition.md)和[接收协议](evaluation_protocol.md)。

正式接入只取未经拟合增益和延时修饰的复频响，按 P2 重建并施加一次 80–100 GHz 渐消窗。每个电路独立校准，动态 R2 各次重启，0 至 7/8 UI 共八相，捕获 8,192 UI，稳态 16,384 UI。每组共计 3,145,728 个符号。没有用测试标签选相、调参或挑选中间步。

## 3　自由均衡器的性能和频响

u = s/(2π·28 GHz)，q = s/(56×10⁹ s⁻¹) = πu。令 Dᵢ = 1 + 2ζᵢ s/ωᵢ + (s/ωᵢ)²，ωᵢ = 2πfᵢ。初始为负的 20 GHz Butterworth 分母除以 40 和 80 GHz 两个同型分母之积。频率范围 5–100 GHz、阻尼 0.4–2、DC −1、峰化上限 20 dB 是本次研究假设。

**H(s) = −(1 + {free.b1:.9f}u + {free.b2:.9f}u² + {free.b3:.9f}u³) / (D₁D₂)**

f₁、f₂ 为 {free.f1_GHz:.6f}、{free.f2_GHz:.6f} GHz，ζ₁、ζ₂ 为 {free.zeta1:.7f}、{free.zeta2:.7f}。在 q 平面，零点 −128.20367、−1.64360 ± 1.63196j，极点 −6.51957 ± 6.13090j、−3.15994 ± 2.91929j。最大极点实部 −1.770×10¹¹ rad/s。目标复数 SHA-256 为 {read(r/'02_target/free_equalizer_final.json')['H_sha256']}。

{picture('02_free_response')}

28 GHz 增益 5.851 → 4.955 dB。峰化 10.172 dB @ 55.859 GHz → 8.591 dB @ 54.565 GHz。主要补偿在 20–55 GHz，28 GHz 相位约 −161.77°，群时延 2.82 ps。级联后 20 GHz 约 −0.76 dB、28 GHz 约 −1.90 dB，低频至 28 GHz 群时延约 9–10 ps。该形状部分补偿信道，未全带求逆。55 GHz 级联已低约 9 dB，高频继续滚降。单独 EQ 在 100、224 GHz 分别为 4.97、−7.18 dB。100 GHz 及以上 P1 校准后噪声贡献为 {free.noise_above100:.7f}，P1 / P2 最终原始噪声分别约 0.051347 / 0.051256。P2 的渐消和重校准及动态定时都会改变结果。

{picture('03_free_training')}

自由 EQ 的期望 MSE 从 {f0.loss:.8f} 降至 {free.loss:.8f}，下降 {v:.2%}。干净失真 {f0.clean:.8f} → {free.clean:.8f}，贡献降幅的 {(f0.clean-free.clean)/(f0.loss-free.loss):.2%}。增益后噪声 {f0.noise:.8f} → {free.noise:.8f}，贡献 {(f0.noise-free.noise)/(f0.loss-free.loss):.2%}。软锁点 {f0.tau:.6f} → {free.tau:.6f} UI，最终根斜率 {free.slope:.5f}。第 1–9 步接受，后 11 步均在七次尝试后无下降。接受状态的离散 d 变化 6 次，无超过 0.05 UI 的根跳变。最后 11 步的候选均切换校准分支，局部导数无法跨越离散切换保证下降。当前解受结构、局部分支和预算限制，未证明全局最优。

为分离主游标尺度误差，将干净训练输出正交投影到目标符号上，剩余功率作为 ISI 近似量。其值由 0.006905 降至 0.000511，尺度误差由 0.009701 降至 0.000619。固定最终滤波器和增益，仅把采样改回初始软锁点，期望 MSE 为 0.054539，比最终值高 0.002808。这是条件诊断，已包含在干净失真变化里，不能再相加。动态 R2 无独立 ISI 计分项。[分解明细](distortion_decomposition.csv)。

## 4　四路对同一目标的拟合

{ac_table()}

加权 NRMSE = √J。全带列为 1,201 点等权复数范数比，幅差、相差、群延迟差为 RMSE。相差取响应比的主值，群延迟差由展开误差相位对物理频率求导。原始全带复数误差含增益及延迟差，不能用作本次训练下降的判据。

{picture('04_aligned_magnitude')}

{picture('04_aligned_phase')}

{picture('04_raw_magnitude')}

{picture('04_raw_phase')}

003、004、006 加权误差降至约 7%，005 仍为 18.78%。005 的 20–40 GHz 残差贡献约为 J 的 {h.loc[5].mid_share/h.loc[5].fit_loss:.1%}，峰频仅 20.65 GHz。其余三路峰频也只到约 39–40 GHz。四个终点都有一个右半平面零点，公共目标的零点都在左半平面，增益和纯延时无法消除这种差异。所有保留状态极点仍稳定。观察说明本次搜索在中高频复现不足，无法据此证明整个拓扑在某频带绝对不可实现。

{params_table()}

表中为第 50 步。各参数初值、绝对值变化、有符号变化和相对变化见[电路参数表](inverse_initial_final_parameters.csv)。历史起点功耗按 003–006 顺序为 {', '.join(f'{x:.4f}' for x in points.power_mW)} mW，历史 OP 均通过。[历史工作点](initial_candidates.csv)仅适用于初值。新参数的功耗、OP、器件噪声和非线性都待验证。

{picture('05_loss')}

四路分别有 49、45、34、23 个更新后状态触边。003 的 W/L 全程未变，005 的 L 全程未变，006 有 3 步 W/L 同时未变。量化维度静止不等于全参数停滞。零梯度、极小梯度、全参数无位移及连续拒绝均为 0。005、006 的对齐延时起初到达上界，终点回到内部。拟合 200 次更新全部接受。


## 5　接回动态接收机后的性能

动态指标按每个启动分别计分再平均，眼高先取三眼最小再平均。下表误码、眼高、眼宽、锁定与拟合指标均为路线一终点。共用同一自由 EQ，每批只评价一次。正式自由 EQ 为 0 / 6,291,456 bit，独立确认为 68 / 6,291,456 bit。零计数不能解释为真实 BER 为零。

### 正式测试组

{results('test')}

### 独立确认组

{results('confirm')}

{picture('07_performance')}

{picture('07_detail')}

{picture('08_eyes')}

眼图固定 68011、rep 0、初相 0，画稳态前 1,024 UI 的原始恢复时钟切片。眼宽指标按原打分器的稳态均匀抽样计算，不能直接读单张眼图估算。路线二没有留存 005 的该切片，使用原始冻结终点回放一次，逐次 MSE 与正式记录相符。此回放没有参与统计。完整 SER、误符号数、捕获时长、锁点、残余频偏、抖动和其他计数见 [receiver_metrics.csv](receiver_metrics.csv)。

### 从数学目标到电路的代价

差值为终点减自由 EQ，正数表示有损失。相对差除以自由 EQ，收益保留率为 (初始 − 终点) / (初始 − 自由 EQ)。只有分母大于工程容差才计算，未截断。003 的初始 MSE 距自由 EQ 只有约 0.00180，分母小令负保留率放大。

{gaps()}

## 6　相同拟合方向何时带来不同通信结果

{picture('06_tracking')}

每条轨迹取第 0、1、5、10、20、50 步。正式与确认的 Spearman ρ 均依次为 0.143、0.943、1、1，相邻变化方向一致率 80%、80%、100%、100%。四个终点的横截面 ρ 仅为 0.2。006 拟合误差最小，004 路线一 MSE 最低。轨迹点相互依赖，四个起点不能支持总体显著性判断。

**003**　第一步拟合损失下降 0.000339，MSE 反升 0.003931。校准 d 从 10 切到 9，锁点相对理想参考由 +0.0091 移至 +0.0322 UI。终点校准后噪声估计由 0.04533 增至 0.04740，理想干净采样残差由 0.00862 增至 0.00934。拟合中的连续延时和增益能吸收一部分通信端必须重新承担的代价。终点误码从 16 降至 8，但 MSE 恶化，两个指标没有同时优化。

**004**　第 1 到 5 步拟合损失下降 0.001341，MSE 从 0.065283 上升至 0.065628。该段配对差区间为 [−0.000438, −0.000253]，随后恢复改善。终点保留了较好眼图，眼宽 0.375 UI，最低眼高 0.855。

**005**　起点严格锁定仍明显闭眼，最低眼高 −1.3486，眼宽 0。第 20 步仍闭眼，终点最低眼高 0.1504，眼宽 0.0573 UI。确认组为 0.1460 和 0.0527 UI。改善明确，但只属于有限开眼，正式误码仍有 19,846 个。锁定并不保证数据判决可靠。

**006**　在六个已评价步数上，MSE 随拟合误差同步下降。没有依据推断未评价的每一步都单调。增益校准分支 14 → 13 → 12 → 11，锁点更接近理想参考。第 5 步增益后噪声暂升，第 10 步之后回落，抖动小幅波动。最终 28 GHz 和 100 GHz 的原始响应变化分别为 {h.loc[6].gain28_db-h0.loc[6].gain28_db:+.3f} 和 {h.loc[6].gain100_db-h0.loc[6].gain100_db:+.3f} dB。整体校准噪声低于初始，没有持续放大或捕获失败。噪声估计按 g² Pn 与噪声积分因子相乘，不等于动态采样残差的精确独立分量。

{cases()}

{picture('09_slot006')}

{route_note}

{picture('10_routes')}

每个 rep 先平均三条固定码型和八个初相，取 8 个配对差。区间为均值 ± t(0.975,7) × 样本标准差 / √8。ε = max(10⁻⁶, 0.001 × 参考 MSE)。锁定不足标 failed，绝对差不超过 ε 标 tie，超过门限但区间含零标 uncertain，其余按符号标 improved 或 worse。区间只表示这些固定码型下的噪声实现波动。

## 7　计算量与运行环境

{cost()}

路线一名义 220 步，实际接受 209 步。四路拟合内循环共 {losses.query("stage=='fit'").optimization_s.sum():.3f} s，公共目标摊至每路 {losses.iloc[0].optimization_s/4:.3f} s，平均每路含拟合 {losses.iloc[:5].optimization_s.sum()/4:.3f} s。内循环合计 {losses.iloc[:5].optimization_s.sum():.3f} s。动态评价阶段合计 {ev:.3f} s，含逐次记录及 P0 绘图。预检至最后动态批次的各阶段用时合计 {duration:.3f} s，含数值验证和落盘。全部阶段、出图和撰写的计时见 [runtime_summary.csv](runtime_summary.csv)，交互间隔不计为计算耗时。

路线二完整训练阶段 39.851 s，动态阶段 17.260 s，附带部分历史对照。路线二按已封存轨迹与源码还原调用数，每条链一次初始构建，每步一次重建、一次梯度图前向和反向，每次尝试一个新对象。求根按完整搜索次数计，反向按一次梯度例程计，均不折算为底层矩阵运算次数。路线一内循环与路线二含校验的并行训练阶段口径不同。两次正式运行时间未重叠，不能用这组时间宣称普遍加速比。

Windows，AMD Ryzen 9 9900X，24 逻辑处理器，本次动态评价最多 3 个工作线程。Python 3.13.13，NumPy 2.4.6，SciPy 1.17.1，PyTorch 2.11.0。详见 [环境](environment.json)。

## 8　判断与下一项实验

目前最直接的瓶颈是频响拟合的目标和动态接收机实际计分之间的差异。同样的物理模型及边界下，直接优化在四个终点都取得更低 MSE，说明差距并非全由模型表达能力决定。003 对校准分支敏感，005 的初始条件、偏置上界和频响残差同时存在。没有单因素对照，无法为边界、初始化和目标选择分配独立因果比例。

**只建议下一项实验**。固定共享包和总计 200 步的预算，公共 EQ 20 步，四路各 35 步拟合再 10 步通信微调。使用已保留的纯拟合第 45 步、直接优化第 50 步作为等名义预算对照，预先冻结评价矩阵，关注 003 的反向变化和 005 的开眼裕量。此建议未在本轮实施。

[验证记录](validation.md)　·　[复算及恢复命令](README.md)　·　[上传说明](UPLOAD_GUIDE.md)
"""
    txt(d/'final_report.md',body)
    style="""body{max-width:1150px;margin:42px auto;padding:0 4%;font:17px/1.82 'Microsoft YaHei',sans-serif;color:#20394b}
    h1{font-size:2em;line-height:1.45}h2{border-top:3px solid #177970;margin-top:2.2em;padding-top:.6em}h3,strong{color:#065f5a}
    table{font-size:14px;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;display:block;overflow:auto}
    td,th{padding:6px 10px;white-space:nowrap;text-align:right;border-bottom:1px solid #e4ebf1}th{background:#153951;color:white}
    tr:nth-child(2n){background:#f4f8fa}p{overflow-wrap:anywhere}img{display:block;width:100%;margin:1.5em auto}a{color:#126996}
    @media print{body{font-size:11pt}img,table{break-inside:avoid}table{font-size:7pt}td,th{padding:2px}}"""
    txt(d/'final_report.html','<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>E1-A-02-PILOT · CTLE-IND</title><style>'+style+'</style><body>'+markdown.markdown(body,extensions=['tables'])+'</body></html>')
    txt(d/'validation.md',f"""# 数值验证与复核边界

- 共享输入 64 条，V2 系数、设计边界、原始频格和历史候选检查通过。两条路线起点逐次回归通过。正式 4 组原始误码为 16、150、716288、13831。
- 自由初值解析误差 2.41×10⁻¹⁵ 以内，状态空间低于 2.4×10⁻¹⁵，独立波形最大差 1.65×10⁻¹² 以内。初始 b3 为零，SciPy 对分子首项为零打印 BadCoefficients 警告，独立复频响和波形核对均通过。未放松门限。
- 自由 0/1 步、7 坐标、损失/增益/锁点，外推绝对误差最大 {checks.absolute.max():.3g}，最小余弦 {checks.cosine.min():.12f}。扰动没有跨 d，训练状态有六次 d 切换。电路 4×2×7 个重搜对齐后的外推绝对误差最大 {fc.absolute.max():.3g}，最小余弦 {fc.cosine.min():.12f}。CSV 中 h=0 表示末两档外推，并未除以零。边界处检查的是连续模型延拓的偏导，接受步另经投影及实际网格检查。
- 25 个评价对象、9,600 次启动及 400 行按 rep 聚合的指标核对。极端样本保留。每批独立报告。005 原始捕获滑移和第 1 步失锁见 r2_failures.csv。空表拼接时 pandas 有未来版本类型推断提示，已与原始记录交叉验证。
- 独立脚本从系数表达式重建自由目标，以另一网格和有界搜索复核频响损失，检查端点 SI 与参数哈希、权重、失真分解加和、计数、MSE、配对 t 区间、收益及判定。完整模式检查 28 个频响检查点，精简模式检查 8 个端点。轻量复算不替代从原始数组重跑接收机。
- PNG 2160×1215。SVG 文本和坐标可编辑，眼图密集轨迹采用内嵌栅格图层。结果均为模型仿真。
""")


def publish(r):
    out=ROOT/'review/e1a02'/r.name
    if out.exists():
        verify(out);check(out/'checksums.sha256',read(r/'receipt.json')['sha256']);return
    d=r/('reviewdraft_'+uuid.uuid4().hex[:6]);d.mkdir()
    def copy(path,to=None):shutil.copyfile(path,d/(to or path.name))
    for k in STAGES:
        dest=location(r,k)
        check(dest/'checksums.sha256',read(r/(k+'.json'))['sha256']);verify(dest)
    for k in ['00_preflight','02_target','03_freeze','05_analysis','07_reports']:
        for p in (r/k).iterdir():
            if p.suffix in ['.md','.html','.csv','.json'] and p.stem not in ['matrix','test_C_005_50','runtime_summary']:copy(p)
    for name in ['free_equalizer_gradient_check','forward_validation','free_equalizer_trajectory']:
        copy(r/'01_free_equalizer'/(name+'.csv'))
    copy(r/'00_baseline/baseline_regression.csv')
    for p in DOC.glob('*.md'):
        if p.name!='README.md':copy(p)
    for p in [r/'experiment_manifest.json',r/'status.json',r/'history.log',SRC/'recheck.py',r/'06_figures/figure_sources.csv']:copy(p)
    if (r/'pytest_base.log').exists():copy(r/'pytest_base.log','pytest.log')
    (d/'figures').mkdir()
    for f in (r/'06_figures').glob('*.png'):
        copy(f,'figures/'+f.name);copy(f.with_suffix('.svg'),'figures/'+f.stem+'.svg')
    for n,new in [('inverse_fit_checkpoints','endpoint_fits'),('selected_frequency_responses','endpoint_responses')]:
        dump(d,new,get(d,n).query('iteration in [0,50]'))
    dump(d,'free_endpoints',get(d,'free_equalizer_trajectory').query('iteration in [0,20]'))
    dump(d,'endpoint_poles_zeros',get(d,'free_equalizer_poles_zeros').query('iteration in [0,20]'))
    u=get(r/'05_analysis','runtime_summary').query("route=='R2'")
    logs=[read(r/(k+'.json')) for k in STAGES]
    runtime=pd.DataFrame([{k:q[k] for k in ['stage','seconds','utc','sha256']} for q in logs]).assign(route='R1')
    fmt='%Y%m%dT%H%M%SZ'
    elapsed=(datetime.strptime(logs[-1]['utc'],fmt)-datetime.strptime(read(r/'experiment_manifest.json')['created'],fmt)).total_seconds()
    dump(d,'runtime_summary',pd.concat([runtime,u,pd.DataFrame([dict(stage='active_sum',route='R1',seconds=runtime.seconds.sum()),dict(stage='staged_elapsed',route='R1',seconds=elapsed)])],ignore_index=True))
    paths=[ROOT/'e1a02.py',CFG,*DOC.glob('*.md'),*(ROOT/'tests/e1a02').glob('*.py')]
    for group in ['e1a02','physical','e1b03','e1b04a','e1b04b','e1b05','e1b06a','e1b06b','e1b06c01','e1b06c03pilot']:
        paths.extend((ROOT/'src/e2e'/group).glob('*.py'))
    dump(d,'source_manifest',[dict(path=x.relative_to(ROOT).as_posix(),sha256=sha(x)) for x in sorted(set(paths))])
    txt(d/'.gitattributes','* -text\n')
    txt(d/'README.md',f"""# E1-A-02-PILOT　{r.name}

打开 [中文报告](final_report.html) 或 [一页摘要](figures/00_summary.png)。图片相对本目录引用，请保留 figures。原始运行在 E2E/runs/e1a02/{r.name}，正式复核在 E2E/review/e1a02/{r.name}。只读对照为 {ROUTE.name}。slot=0 指公共自由均衡器，route2 文件只收录方案 C 的原始与最终值。

## 离线复核

在当前目录使用有 NumPy、pandas、SciPy 的 Python。完整本地目录用第一条，按上传清单保留的精简目录用第二条。

    python -B recheck.py
    python -B recheck.py --compact

完整校验清单为 checksums.sha256。精简清单为 upload.sha256，文件列表为 upload_files.txt。请保留文件字节和换行。运行时长秒数 active_sum 汇总所有 16 个阶段，staged_elapsed 含分段间隔，均止于报告阶段，不含发布与外部测试。

## 实际执行与恢复

在原仓库 E2E 下运行，原始分段命令及 UTC 时间见 history.log。直接复核当前运行用第一条。第二条按阶段哈希检查并恢复同一运行，已有阶段不会重新优化。第三条开启全新 ID 的独立复现实验，需本地原始依赖、共享包和封存的路线二结果。

    .\\.venv\\Scripts\\python.exe -B e1a02.py --run {r.name} --verify
    .\\.venv\\Scripts\\python.exe -B e1a02.py --run {r.name} --until 07_reports
    .\\.venv\\Scripts\\python.exe -B e1a02.py
    .\\.venv\\Scripts\\python.exe -B -m pytest -q

失败时保留工作目录与日志。断点粒度为完整阶段或单路拟合，未封存部分从该阶段起点重做。实验入口与数据流见 E2E/docs/e1a02/README.md。禁止据此把模型结果作为器件验证。
""")
    omit={'checksums.sha256','history.log','pytest.log','free_equalizer_trajectory.csv','inverse_fit_metrics.csv',
        'inverse_fit_checkpoints.csv','selected_frequency_responses.csv','free_equalizer_poles_zeros.csv','high_frequency.csv'}
    txt(d/'UPLOAD_GUIDE.md',"""# 本地复核与后续上传

本轮未上传、未提交、未压缩。只按 upload_files.txt 的逐文件清单选择本目录内容。清单含图表、汇总、端点、独立脚本、说明、输入身份、配对统计、校验值。保留目录层次与 .gitattributes，避免换行转换破坏校验。复核使用 python -B recheck.py --compact。完整本地清单含额外文件，精简目录使用 upload.sha256。

下列文件仅供本地使用。

- free_equalizer_trajectory.csv 和 inverse_fit_metrics.csv 为逐轮轨迹。
- inverse_fit_checkpoints.csv、selected_frequency_responses.csv、free_equalizer_poles_zeros.csv 和 high_frequency.csv 包括检查点或高密度诊断。上传改用 endpoint_fits、endpoint_responses、endpoint_poles_zeros、free_endpoints 对应的 CSV。原始图表来源记录保留完整本地文件名。
- history.log、pytest.log 和 checksums.sha256 为本地日志及完整目录的校验清单。

仓库源码另选 E2E/e1a02.py、E2E/configs/e1a02、E2E/docs/e1a02、E2E/src/e2e/e1a02 的 Python 源码和 E2E/tests/e1a02 的测试。不要上传 runs、缓存、权重、共享原始数组、逐次波形、逐次训练/拟合记录、NPZ 或历史扫描模型。不要更改旧实验。上传前按仓库策略核对已跟踪、暂存及待推送内容。
""")
    items=sorted({x.relative_to(d).as_posix() for x in d.rglob('*') if x.is_file() and x.name not in omit}|{'upload_files.txt','upload.sha256'})
    txt(d/'upload_files.txt','\n'.join(items)+'\n')
    txt(d/'upload.sha256',''.join(sha(d/x)+'  '+x+'\n' for x in items if x!='upload.sha256'))
    seal(d);verify(d)
    for extra in [[],['--compact']]:
        subprocess.run([sys.executable,'-B',str(d/'recheck.py'),*extra],check=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    d.rename(out)
    write(r/'receipt.json',dict(sha256=sha(out/'checksums.sha256'),run_id=r.name,utc=now(),upload_sha=sha(out/'upload.sha256')))
    # The running command log remains append-only. Its publication snapshot is in review.
    for name in ['source_manifest.csv','input_manifest.json','environment.json','resolved_config.json','runtime_summary.csv']:
        shutil.copyfile(out/name,r/name)
    frozen=[p for p in r.iterdir() if p.is_file() and p.suffix in ['.json','.csv']]
    for k in STAGES:frozen.extend(files(location(r,k)))
    txt(r/'checksums.sha256',''.join(sha(p)+'  '+p.relative_to(r).as_posix()+'\n' for p in sorted(frozen)))
    verify(r)
    print('Published',out,'active seconds',runtime.seconds.sum(),'elapsed',elapsed)

