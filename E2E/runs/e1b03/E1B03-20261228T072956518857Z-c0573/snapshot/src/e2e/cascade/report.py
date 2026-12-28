"""Portable report assembled only from measured records."""
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
from ..store import rows,atomic

plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,
                     'grid.alpha':.22,'axes.prop_cycle':plt.cycler(color=['#154d78','#cf572b','#15836f','#873e86'])})


def save(fig,p,text):
    fig.suptitle(text,weight='bold',fontsize=12,color='#173651')
    fig.tight_layout()
    with atomic(p) as tmp:
        fig.savefig(tmp,format='png',dpi=130,bbox_inches='tight')
    plt.close(fig)


def curve(ax,data,x,y,label,log=False):
    xx = np.array([float(r[x]) for r in data])
    yy = np.array([float(r[y]) for r in data])
    if log:
        yy = np.where(yy>0,yy,np.nan)
        ax.set_yscale('log')
    ax.plot(xx,yy,'o-',ms=3,lw=1.2,label=label)


def make_figures(c,folder,b):
    fig,ax = plt.subplots(figsize=(12,4.2))
    ax.axis('off')
    ax.set(xlim=(0,12),ylim=(-.1,5))
    def node(x,y,text,color='#e8f2f8'):
        ax.text(x,y,text,ha='center',va='center',fontsize=10,bbox=dict(fc=color,ec='#7997ab',boxstyle='round,pad=.55'))
    node(1,2,'Gray PAM4\nNRZ symbols')
    node(10.8,2,'Paired RX\nfixed / shared / own')
    for i,t in enumerate(['M1    Channel ZOH   →   interstage ZOH   →   EQ',
                           'M2    Channel ZOH   →   linear interpolation   →   EQ',
                           'M3    Continuous state cascade   →   exact ZOH',
                           'M4    Joint transfer   →   step differences   →   linear FFT',
                           'Reference    Analytic pulse   ×   symbol sequence']):
        node(5.8,4-i,t,'#f1f6f8' if i!=4 else '#dbf3e9')
        for a,d in [((1.9,2),(3.1,4-i)),((8.5,4-i),(9.6,2))]:
            ax.annotate('',xy=d,xytext=a,arrowprops=dict(arrowstyle='->',color='#43637c'))
    save(fig,folder/'paths.png','56 GBd   |   Signal paths   |   Controlled noise enters after channel, before EQ')
    fig,axes = plt.subplots(2,3,figsize=(13,7))
    for method in c['methods']:
        sub = [r for r in b['t5_replay'] if r['method']==method]
        for ax,k in zip(axes[0],['mid','residual_mid','delay_ui']):
            curve(ax,sub,'sps',k,method,k!='delay_ui')
        sub = [r for r in b['groups'] if r['scope']=='Full' and r['split']=='test' and r['method']==method]
        for ax,k in zip(axes[1],['wave','d_eh','d_ew']):
            curve(ax,sub,'sps',k,method,True)
    for ax,title in zip(axes.flat,['T5 midpoint NRMSE','T5 minus fitted delay','Fitted delay (UI)',
                                   'Full waveform NRMSE','Worst |EH error| (amplitude)','Worst |EW error| (UI)']):
        ax.set(xscale='log',xlabel='Samples / UI',title=title)
        ax.legend(fontsize=7)
    save(fig,folder/'convergence.png','T5: H20 + R, stream 98765   |   Full: all channels / EQs / seeds, shared RX, clean, raw clock')
    fig,axes = plt.subplots(2,2,figsize=(12,7))
    for k in c['methods']:
        q = [r for r in b['traces'] if r['sps']==8 and r['method']==k]
        if k=='M1':
            axes[0,0].plot([r['ui'] for r in q],[r['analog'] for r in q],'k--',label='analytic')
        for i,name in enumerate(['output','residual']):
            curve(axes[0,i],q,'ui',name,k)
    for i,k in enumerate(['M1','M3']):
        ax = axes[1,i]
        q = [r for r in b['boundaries'] if r['sps']==32 and r['method']==k]
        for j,color in enumerate(['#154d78','#cf572b','#15836f']):
            x = [r['ui'] for r in q]
            ax.plot(x,[r[f'level{j}_q99'] for r in q],color=color,label='eye '+str(j+1))
            ax.plot(x,[r[f'level{j+1}_q01'] for r in q],color=color,ls='--')
            ax.axhline(2*j-2,color='gray',lw=.6)
            row = next(r for r in b['metrics'] if r['method']==k and r['rx']=='shared' and r['sps']==32 and
                       r['split']=='test' and r['mode']=='clean' and r['fc']==20 and r['eq']=='EQ_M' and r['seed']==42)
            for limit in [-row['left'+str(j+1)],row['right'+str(j+1)]]:
                ax.plot(limit,2*j-2,'o',color=color)
        ax.axvline(0,color='black',lw=.7)
    for ax,title in zip(axes.flat,['Output, 8 SPS','Residual, 8 SPS','M1 eyes, 32 SPS','M3 eyes, 32 SPS']):
        ax.set(xlabel='Time (UI)',ylabel='Amplitude',title=title)
        ax.legend(fontsize=7,ncol=2)
    save(fig,folder/'time.png','20 GHz / EQ_M   |   seed 42, test, clean   |   raw time above, shared RX crossing margins below')
    resp = rows(folder/'responses.csv')
    fig,axes = plt.subplots(1,3,figsize=(13,4))
    for k in ['analog']+c['methods']:
        q = [r for r in resp if r['method']==k and r['plane']=='total' and r['eq']=='EQ_M'
             and 0<float(r['frequency_hz']) and r['group_ps']]
        for ax,field,title in zip(axes,['magnitude_db','unwrapped_deg','group_ps'],['Gain (dB)','Phase (deg)','Group delay (ps)']):
            ax.semilogx([float(r['frequency_hz'])/1e9 for r in q],[float(r[field]) for r in q],label=k)
            ax.set(xlabel='Frequency (GHz)',title=title,xlim=(.1,100))
            ax.legend(fontsize=7)
    save(fig,folder/'frequency.png','20 GHz / EQ_M   |   Analog vs 8 SPS total   |   absolute phase, no delay removed, deterministic')
    fig,axes = plt.subplots(2,3,figsize=(13,7))
    for k in c['methods']:
        q = [r for r in b['costs'] if r['method']==k]
        for ax,name in zip(axes[0],['total_ms','peak_mib']):
            curve(ax,q,'sps',name,k)
        q = [r for r in b['groups'] if r['scope']=='Full' and r['method']==k and r['split']=='test']
        for ax,name in zip([axes[0,2],*axes[1,:2]],['d_mse','d_ber','d_isi']):
            curve(ax,q,'sps',name,k)
    pool = [r for r in b['ranking'] if r['seed']=='pooled']
    pick = max(pool,key=lambda r:(r['status']=='flip',abs(r['difference_error'])/r['uncertainty']))
    q = [r for r in pool if all(r[k]==pick[k] for k in ['method','metric','fc','eq_a','eq_b'])]
    curve(axes[1,2],q,'sps','delta',pick['method'])
    axes[1,2].axhline(pick['ref_delta'],ls='--',label='fine reference')
    axes[1,2].axhline(0,color='black',lw=.6)
    for ax,title in zip(axes.flat,['20 GHz EQ_M runtime (ms)','Process peak RSS (MiB)','Full |MSE error|',
                                 'Full |BER error|','Full |ISI error|',
                                 f"{pick['fc']} GHz {pick['eq_a']} - {pick['eq_b']} ({pick['metric']})"]):
        ax.set(xlabel='Samples / UI',title=title,xscale='log')
        ax.legend(fontsize=7)
    save(fig,folder/'cost_rank.png','Clean, no time shift   |   Cost: CPU seed 42 own RX   |   Errors: worst, ranking: pooled shared RX')


def summary(c,folder,b,m):
    text = [f"# 连续级联与采样精度 · {c['profile']}",'',f"运行 `{m['run_id']}`。"
            '仅考察已知解析传递函数的无负载单向链路。所有数值来自本次运行。','',
            f"实现检查 {m['checks']['PASS']} 项通过，{m['checks']['FAIL']} 项失败。"
            f"无噪声主矩阵 {len(list(filter(lambda r:r['mode']=='clean' and r['split']=='test' and not r['support'],b['waves'])))} 组。"
            f"各 seed 的校准和测试长度分别为 {c['length']['cal']}、{c['length']['test']} UI。"
            f"种子 {c['seeds']}，两侧各 {c['guard']} UI。附加 256 SPS 只用于确认更低档位。",'',
            '![级联路径](paths.png)','','## 旧 T5 的误差来源','',
            '|SPS|旧路径中点 NRMSE|去校准偏移后|偏移 UI|单 H20|直接 H40|离散 FFT|','|---:|---:|---:|---:|---:|---:|---:|']
    for r in b['t5_replay']:
        if r['method']=='M1':
            text.append('|'+str(r['sps'])+'|'+ '|'.join(f'{r[k]:.6g}' for k in ['mid','residual_mid','delay_ui','low20','direct40','discrete_fft'])+'|')
    text += ['','前四档逐项比对旧 sps.csv，64 和 128 为补充复算。单块 ZOH 的输入确为矩形，'
             '分段 ZOH 又把连续级间波形改成阶梯，R 的高频直通增益为 4。误差中包含形状变化，'
             '一个固定时延不能全部消除。所有中点都是共同物理时刻，采样相位取整无法解释这项差异。'
             '同一离散系统的频域乘积及递推一致只验证运算。该误差不属于旧数字 FIR 主实验。','',
             'M1 按级保持，M2 用已知端点线性连接并保留直通，M3 合并连续状态方程后仅离散一次，'
             'M4 将整体阶跃作差并执行补零线性卷积。两者均可作解析 CTLE 的波形路径，建议 M3 做主路径、M4 复核。'
             '简单 FFT 频点乘连续复响应隐含周期带限重建，补零只能减少边界串扰，不能恢复 NRZ 高频谱及采样后叠加的镜像。'
             '相位和保持的参考面必须一致。详见 [短序列](naive_fft.csv) 与 [频响](responses.csv)。','',
             '![频响](frequency.png)','','## 独立测试与最低采样率','',
             '波形用所有时刻 NRMSE。判决用公共中点及统一校准采样值的 NRMSE 和 ISI，'
             '上限依次为 1%、1%、0.001。眼图要求最小 EH 和格数法 EW 绝对偏差均不超过 0.02。'
             '校准段先锁定候选，要求该档与所有更细档均满足，测试段仅确认。下表中的数字为校准候选，括号内为独立测试。'
             'UNMET 表示没有满足条件的档位，INCONCLUSIVE 表示细参考未稳定。','',
             '|条件|范围|方法|波形|判决|眼图|','|---|---|---|---|---|---|']
    pool = {}
    for r in b['convergence']:
        if r['scope'] in ['Full','Regular','Difficult'] or r['mode']=='noise':
            pool.setdefault((r['mode'],r['scope'],r['method']),[]).append(
                f"{r['selected']} ({r['confirmation']})" if r['selected'] else r['calibration'])
    for names,values in pool.items():
        text.append('|'+'|'.join([*names,*values])+'|')
    text += ['','[分工况与失败依据](convergence.csv) · [各档最坏值及案例 ID](groups.csv) · [三栏接收指标](metrics.csv)','',
             '![收敛](convergence.png)','','![眼图与波形](time.png)','','## 排序、误差与反例','']
    for k in c['methods']:
        q = [r for r in b['ranking'] if r['seed']=='pooled' and r['method']==k and r['sps'] in c['sps']]
        cnt = Counter(r['status'] for r in q)
        text.append(f"- {k} 合并比较中一致 {cnt['agree']}、近似平局 {cnt['tie']}、明确翻转 {cnt['flip']}。")
    flips = [r for r in b['ranking'] if r['status']=='flip' and r['seed']=='pooled']
    if flips:
        r = max(flips,key=lambda x:abs(x['difference_error'])/x['uncertainty'])
        text += ['',f"示例为 {r['fc']} GHz / {r['method']} / {r['sps']} SPS，"
                 f"{r['eq_a']} 减 {r['eq_b']} 的 {r['metric']} 差值 {r['delta']:.6g}，"
                 f"参照 {r['ref_delta']:.6g}，不可区分尺度 {r['uncertainty']:.4g}。"
                 f"恢复稳定档为 {r['restored_sps'] or '未确认'}。"]
    worst = max((v for v in b['waves'] if v['mode']=='clean' and v['split']=='test'),key=lambda v:v['wave'])
    flags = [v for v in b['outliers'] if v['flag']=='severe']
    text += ['',f"最坏原始波形案例 {worst['case_id']}，{worst['method']}，{worst['sps']} SPS，NRMSE {worst['wave']:.5g}。"
             f"逐 UI 和 1024 UI 块的 IQR、MAD、最大贡献与留一种子检查共 {len(b['outliers'])} 行，严重标记 {len(flags)} 行。"
             '数值残差和判决平方误差分列，保留全部记录。'
             '若触发集中贡献，按 outliers 中的峰值波形、去峰值及去块结果调查局部跃迁，并以独立重复复核。','',
             '![代价与排序](cost_rank.png)','','## 适用边界','',
             '噪声用相同连续谱线，单边等期望功率，总方差目标 0.05，低通之后注入。M3 与 M4 按已知噪声频率走连续 EQ 支路。'
             '有噪实验仅供数值核对。BER、SER 必须结合实际分子分母，0/N 仅表示有限段未观察到错误。'
             '并列尺度不是统计置信区间。不同算法、网格、接收设置均为配对比较。'
             '没有对硬件灵敏度或实测误码率作推断。有限 Spectre AC 样点缺少带外及因果模型信息，不能直接沿用最低 SPS。','',
             '耗时包含核、校准与测试波形、接收定时和指标，单线程 CPU 预热后 3 次中位。'
             '峰值为进程 RSS 约 1 ms 采样，包含已驻留内存，可能漏过瞬时峰值。','',
             '[成本](costs.csv) · [排序](ranking.csv) · [异常](outliers.csv) · [实现检查](checks.csv) · [配方](inputs.json) · [预注册方案](design.md)']
    text += ['','## 8 SPS 在本次条件下的边界','',
             '下表为无噪 Full 组所有测试种子的最坏值。波形和判决列为 NRMSE，EH 为归一化幅度，EW 为 UI。','',
             '|方法|波形|中点|统一判决|最小 EH 偏差|最小 EW 偏差|ISI 偏差|','|---|---:|---:|---:|---:|---:|---:|']
    for r in b['groups']:
        if r['scope']=='Full' and r['split']=='test' and r['sps']==8:
            text.append('|'+r['method']+'|'+'|'.join(f"{r[k]:.5g}" for k in ['wave','mid','sample','d_eh','d_ew','d_isi'])+'|')
    text += ['','M3/M4 可在 8 SPS 取已知网格上的波形样点。要判断是否可直接测眼图或做接收优化，'
             '需分别查看表中各项和 [分工况判据](convergence.csv)。粗网格即便波形精确，也可能漏掉最佳判决时刻或门限交界。'
             '建议在接收相位附近独立加密并核查分位数。不能以 MSE 一致替代 BER 验证。','',
             '## 数学均衡器与开销','',
             '|模型|峰值频率 GHz|峰值 dB|28 GHz 增益 dB|100 GHz 增益 dB|','|---|---:|---:|---:|---:|']
    for r in rows(folder/'eq_models.csv'):
        text.append('|'+r['eq']+'|'+'|'.join(f"{float(r[k]):.4g}" for k in ['peak_ghz','peak_db','gain28_db','gain100_db'])+'|')
    text += ['','|M3 SPS|总耗时 ms|波形 ms|接收参数 ms|指标 ms|峰值 MiB|','|---:|---:|---:|---:|---:|---:|']
    for r in b['costs']:
        if r['method']=='M3':
            text.append('|'+str(r['sps'])+'|'+'|'.join(f"{r[k]:.3f}" for k in ['total_ms','wave_ms','receiver_ms','metrics_ms','peak_mib'])+'|')
    text += ['','## 文件与字段','',
             '输入由 inputs.json 中的 PCG64 子流与符号哈希标识。case_id 与 split、method、sps、rx 共同定位结果。'
             'fixed 为固定中点，shared 用细参考冻结的校准，own 独立校准。d_ 为候选减精细参照，solver_ 为同网格求解差，grid_ 为参照网格量化差。'
             'ref_ 为两级精细解的绝对差。waves 的 delay_ui 为诊断拟合时移，metrics 的 time_ui 才是接收时刻。'
             '左右裕量在冻结相位附近作线性插值，单侧网格内定位分辨率为 1/SPS，细化误差见 ref_margin。'
             'raw_eh 为原幅，norm_eh 为主游标归一化幅度，阈值跟随换算时宽度不变。'
             '频响文件摘录代表工况，1201 个对数频点后另含 4 个标记点。完整频响和原始冻结参数保留在本地。']
    invalid = [r for r in b['metrics'] if r['split']=='test' and not r['cursor_valid']]
    text += ['',f'测试记录中主抽头为零或不可分辨的行数为 {len(invalid)}。对应 ISI 和按主抽头归一化眼高留空，判决适用性失败。组内最坏 ISI 仅在可定义行中计算。'
             '40 GHz 整组参考按 4096 与 8192 SPS 核验，其他工况按 512 与 1024 SPS 核验。实际参照密度见 ref_sps。']
    return '\n'.join(text)+'\n'
