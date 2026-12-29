"""Every plotted series comes from a named sealed CSV. No connecting P3 samples."""
from .common import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

BLUE='#205c93';ORANGE='#d04b22';TEAL='#008473';GOLD='#916623';INK='#17354a'
ARM={'04C':BLUE,'05':ORANGE}
CLR=dict(C_TG=TEAL,F=BLUE,R=GOLD,F_AC0='#7658a6',C_TRANSFER=ORANGE)
MARK={'04C':'o','05':'D'}
def plot(v):
    mpl.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10,'text.color':INK,'axes.labelcolor':INK,
         'axes.edgecolor':'#c8d6df','axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold',
         'axes.titlepad':8,'axes.titlecolor':INK,'xtick.color':'#365067','ytick.color':'#365067','grid.color':'#dce5ed',
         'grid.linewidth':.7,'axes.axisbelow':True,'axes.grid':True,'axes.unicode_minus':False,'legend.frameon':False})
    folder=v/'figures'
    folder.mkdir()
    index=[]
    def read0(k):return pd.read_csv(v/(k+'.csv'),float_precision='round_trip',low_memory=False,dtype={'design':str})
    tr=read0('optimization_trajectory')
    met=read0('cross_evaluation')
    met=met[met.cohort=='test'].sort_values('iteration')
    tg=met[met['mode']=='C_TG']
    sur=read0('receiver_transfer').query("cohort=='test'").sort_values('iteration')
    pred=read0('trajectory_prediction_metrics')
    pred=pred[pred.cohort=='test'].groupby(['design','slot','iteration','mode'],as_index=False).mse.mean()
    def start(n,title,shape=(2,3),size=None):
        nonlocal fig,axes,label,number
        label=title;number=n
        fig,ax=plt.subplots(*shape,figsize=size or (13,7.5),squeeze=False,layout='constrained')
        axes=ax.ravel()
        fig.suptitle(f'{n:02d}    {title}',fontsize=17,fontweight='bold',color=INK,x=.035,ha='left')
    def finish(inputs):
        name=f'fig{number:02d}.png'
        fig.savefig(folder/name,dpi=165,bbox_inches='tight',facecolor='white',pad_inches=.18)
        plt.close(fig)
        index.append(dict(figure=number,title=label,file='figures/'+name,sha256=sha(folder/name),
            sources='|'.join(k+'.csv' for k in inputs.split()),source_hashes='|'.join(sha(v/(k+'.csv')) for k in inputs.split())))
    fig=axes=label=number=None
    def grids(unit):
        for i,ax in enumerate(axes,1):
            ax.set(title=f'{i:03d}',ylabel=unit,xlabel='优化步数',xlim=(-1.5,51.5))
            ax.set_xticks([0,10,20,30,40,50])
            yield ax,i
    def lines(ax,g,col,arm):
        ax.plot(g.iteration,g[col],color=ARM[arm],ls='--' if arm=='04C' else '-',lw=1.8,label=arm+' 模型')
    def dots(ax,g,col,arm):
        ax.scatter(g.iteration,g[col],marker=MARK[arm],s=47 if arm=='04C' else 28,
                   fc='white' if arm=='04C' else ARM[arm],ec=ARM[arm],lw=1.4,label=arm+' AC',zorder=4)
    def one(df,i,arm):return df[(df.slot==i)&(df.design==arm)]
    for n,mode,title in [(1,'C_TG','05 训练流与正式测试流'),(2,'C_TG','统一 C_TG 的两条优化轨迹'),
             (3,'F','统一 F 的两条优化轨迹'),(4,'C_TG','05 模型预测与 Spectre AC 参考')]:
        start(n,title)
        for ax,i in grids('判决 MSE'):
            if n==1:ax.plot(tr[tr.slot==i].iteration,tr[tr.slot==i].train_mse,c=BLUE,ls='--',label='40402 训练')
            for arm in (['05'] if n in [1,4] else ARM):
                lines(ax,one(pred[pred['mode']==mode],i,arm),'mse',arm)
                if n>1:dots(ax,one(met[met['mode']==mode],i,arm),'mse',arm)
            ax.legend(fontsize=8,ncol=2)
        finish('optimization_trajectory trajectory_prediction_metrics cross_evaluation')
    for n,k,title,unit in [(5,'time','05 动态采样位置','采样时刻 / UI'),(6,'gain_abs','05 接收机校正增益','|a| / 倍'),
                    (7,'gap','05 校准最优与次优位置间隔','校准 MSE 差')]:
        start(n,title)
        for ax,i in grids(unit):
            g=tr[tr.slot==i]
            ax.plot(g.iteration,g[k],c=TEAL,lw=2,drawstyle='steps-post' if n==5 else 'default',label='模型')
            if n!=7:dots(ax,one(tg,i,'05'),k,'05')
            if n==5:ax.yaxis.set_major_locator(MaxNLocator(5))
            if n==7:ax.set_ylim(bottom=0)
            if i==1:ax.legend()
        finish('optimization_trajectory cross_evaluation')
    start(8,'005 两次采样切换与局部导数',(2,2),(12,7))
    g=tr[tr.slot==5]
    for ax,k,name in zip(axes,['time','train_mse','g_norm','gradient_cosine'],['采样时刻 / UI','优化 MSE','梯度二范数','相邻梯度余弦']):
        ax.plot(g.iteration,g[k],color=BLUE,drawstyle='steps-post' if k=='time' else 'default')
        for it in g[g.switched].iteration:ax.axvline(it,color=ORANGE,ls='--',lw=1.3,label=f'第 {it} 步')
        ax.set(xlabel='优化步数',ylabel=name)
    axes[0].legend()
    finish('optimization_trajectory')
    start(9,'原始幅度与校正增益  ·  P3')
    for ax,i in grids('|a| / 倍'):
        ax.set(xlabel='校正前 RMS / 归一化量',xlim=None)
        for arm in ARM:
            g=one(tg,i,arm)
            ax.scatter(g.rms,g.gain_abs,c=ARM[arm],marker=MARK[arm],label=arm,alpha=.8)
        ax.set_xticks([]);ax.xaxis.set_major_locator(MaxNLocator(4));ax.autoscale(enable=True,axis='x')
        ax.legend()
    finish('cross_evaluation')
    start(10,'第 50 步接收机交叉评价  ·  P3 判决 MSE',(2,3),(13,6))
    for i,ax in enumerate(axes,1):
        z=met[(met.iteration==50)&(met.slot==i)].pivot(index='design',columns='mode',values='mse').loc[list(ARM),MODES]
        ax.imshow(z,cmap='Blues',aspect='auto',vmin=z.values.min(),vmax=z.values.max())
        ax.grid(False);ax.set_xticks(range(4),MODES);ax.set_yticks([0,1],list(ARM));ax.set_title(f'{i:03d}  ·  单例色阶')
        for (k,l),u in np.ndenumerate(z.values):
            ax.text(l,k,f'{u:.5f}',ha='center',va='center',color='white' if u>(z.values.max()+z.values.min())/2 else INK,fontsize=9)
    finish('cross_evaluation')
    dec=read0('calibration_gain_decomposition').query("cohort=='test' and iteration==50").sort_values('slot')
    for n,title,keys,unit in [(11,'第 50 步收益分解  ·  P3',['receiver','strategy','total'],'MSE 降低量'),
                          (12,'同 C_TG 下第 50 步策略差异  ·  P3',['strategy_pct'],'相对 04C 改善 / %')]:
        start(n,title,(1,len(keys)),(12,4.8))
        for ax,k,tag in zip(axes,keys,['接收机 A−B','策略 B−C','总量 A−C']):
            bars=ax.bar(dec.slot,dec[k],color=[TEAL if x>=0 else ORANGE for x in dec[k]],width=.65)
            ax.axhline(0,lw=.8,c=INK);ax.set(ylabel=unit,title=tag if n==11 else '分母为 04C 的 C_TG MSE')
            ax.set_xticks(range(1,7),[f'{i:03d}' for i in range(1,7)])
            ax.bar_label(bars,fmt='%.3g',fontsize=8,padding=3);ax.margins(y=.2)
        finish('calibration_gain_decomposition')
    for n,k,title,unit in [(13,'abs_e','模型与 AC 的绝对预测误差','|P1 − P3| / MSE'),
        (14,'time_diff','模型与 AC 的校准时间差','模型减参考 / UI'),(15,'transfer_cost','模型参数直接迁移至 P3 的代价','迁移减重校 / MSE'),
        (23,'eh','校正后三眼最小眼高','眼高 / 符号单位'),(24,'ew','三眼最小离散眼宽','眼宽 / UI'),(25,'isi','主抽头归一化干扰','ISI / 比值'),
        (27,'power_mW','真实 Spectre 静态供电功耗','功耗 / mW')]:
        start(n,title+'  ·  C_TG')
        sur['time_diff']=sur.model_time-sur.time
        for ax,i in grids(unit):
            for arm in ARM:dots(ax,one(sur,i,arm),k,arm)
            if i==1:ax.legend(fontsize=8)
        finish('receiver_transfer')

    for n,i in [(16,5),(17,3)]:
        start(n,f'{i:03d} 专项  ·  统一接收机下的 AC 参考',(2,2),(12,7))
        for ax,mode in zip(axes,MODES):
            for arm in ARM:
                dots(ax,one(met[met['mode']==mode],i,arm),'mse',arm)
                lines(ax,one(pred[pred['mode']==mode],i,arm),'mse',arm)
            ax.set(title=mode,xlabel='优化步数',ylabel='判决 MSE')
            ax.legend(ncol=2,fontsize=8)
        finish('cross_evaluation trajectory_prediction_metrics')
    start(18,'004 与 006 终点比较  ·  P3 同 C_TG',(1,3),(12,4.8))
    for ax,k,title in zip(axes,['mse','power_mW','upper_mV'],['判决 MSE','功耗 / mW','上侧静态压差 / mV']):
        for j,arm in enumerate(ARM):
            q=tg[(tg.iteration==50)&tg.slot.isin([4,6])&(tg.design==arm)].sort_values('slot')
            bars=ax.bar(np.arange(2)+(j-.5)*.38,q[k],width=.36,color=ARM[arm],label=arm)
            ax.bar_label(bars,fmt='%.4g',fontsize=8)
        ax.set_xticks([0,1],['004','006']);ax.set_ylabel(title);ax.margins(y=.3)
        if k=='mse':ax.legend(ncol=2,fontsize=8)
    finish('cross_evaluation')
    for n,k1,k2,title,unit,unit2 in [(19,'g_norm','realized_step','05 梯度与实际步长','梯度二范数','实际步长'),
        (20,'backtracks','wl_static','05 回退与 W/L 同时停滞','回退次数','W/L 未动 0 或 1')]:
        start(n,title)
        for ax,i in grids(unit):
            g=tr[tr.slot==i];ax2=ax.twinx();ax2.grid(False)
            ax.plot(g.iteration,g[k1],color=BLUE,lw=1.6)
            ax2.plot(g.iteration,g[k2].astype(float),color=ORANGE,lw=1.35,alpha=.8)
            ax.yaxis.label.set_color(BLUE);ax2.set_ylabel(unit2,color=ORANGE)
            if n==20:ax2.set_yticks([0,1]);ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        finish('optimization_trajectory')
    start(21,'七维参数相对初值的变化  ·  05',(2,3),(14,8))
    colors=['#246393','#cd4e24','#05826e','#7047a4','#b68218','#b23775','#395741']
    for ax,i in grids('相对变化 / %'):
        g=tr[tr.slot==i]
        for k,short,c in zip(ORDER,['W','L','RL','Rs','Cs','Ibias','Lind'],colors):
            ax.plot(g.iteration,100*(g[k]/g[k].iloc[0]-1),lw=1.65,label=short,c=c)
        ax.legend(fontsize=7,ncol=4,loc='upper center');ax.margins(y=.27)
    finish('optimization_trajectory')
    start(22,'七维参数到边界的距离  ·  05',(2,3),(13,7))
    for ax,i in grids('归一化位置'):
        g=tr[tr.slot==i]
        for k,short,c in zip(ORDER,['W','L','RL','Rs','Cs','Ibias','Lind'],colors):
            ax.plot(g.iteration,g['z_'+k],lw=1.8,label=short,c=c)
        ax.set_ylim(-.05,1.28);ax.axhline(1,c=INK,ls=':');ax.axhline(0,c=INK,ls=':')
        ax.legend(fontsize=7,ncol=4,loc='upper center')
    finish('optimization_trajectory')
    start(26,'有限序列误码  ·  每点 98,304 bit  ·  P3 同 C_TG',(2,3),(15,7.5))
    for ax,i in grids('误比特数'):
        for arm in ARM:dots(ax,one(tg,i,arm),'total_errors',arm)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True));ax.set_ylim(bottom=-max(.1,ax.get_ylim()[1]*.07))
        second=ax.secondary_yaxis('right',functions=(lambda x:x/98304,lambda y:y*98304))
        second.set_ylabel('有限序列 BER')
        second.yaxis.set_major_locator(MaxNLocator(4))
        if i==1:ax.legend(fontsize=8)
    finish('cross_evaluation')
    start(28,'功耗与性能的非支配点  ·  P3 同 C_TG',(1,2),(13,5.3))
    p=read0('pareto_candidates').query("mode=='C_TG' and cohort=='test'")
    for ax,cut in zip(axes,[False,True]):
        q=p[p.iteration==50] if cut else p
        for arm in ARM:
            w=q[q.design==arm]
            ax.scatter(w.power_mW,w.mse,marker=MARK[arm],c=ARM[arm],label=arm,alpha=.8)
            if cut:
                for row in w.itertuples():
                    ax.annotate(f'{row.slot:03d}',(row.power_mW,row.mse),xytext=(4,6 if arm=='05' else -12),textcoords='offset points',fontsize=8,color=ARM[arm])
        w=q[q.final_front if cut else q.global_front]
        ax.scatter(w.power_mW,w.mse,fc='none',ec=TEAL,s=145,lw=1.6,label='非支配')
        ax.set(xlabel='功耗 / mW',ylabel='判决 MSE',yscale='log',title='第 50 步' if cut else '全部实仿点')
        assert min(q.mse)>0
        ax.legend();ax.margins(.14)
    finish('pareto_candidates')
    start(29,'原始输出与通信性能  ·  P3 同 C_TG')
    for i,ax in enumerate(axes,1):
        for arm in ARM:
            w=one(tg,i,arm)
            ax.scatter(w.rms,w.mse,c=ARM[arm],marker=MARK[arm],label=arm)
        ax.set(xlabel='校正前 RMS / 归一化量',ylabel='判决 MSE',title=f'{i:03d}')
        if i==1:ax.legend()
    finish('cross_evaluation')
    start(30,'004、005、006 的终点频响  ·  Spectre AC',(2,3),(14,7.5))
    hz=read0('spectre_frequency')
    for j,i in enumerate([4,5,6]):
        for arm in ARM:
            w=one(hz[hz.iteration==50],i,arm)
            for ax,y,tag in [(axes[j],w.magnitude_db,'增益 / dB'),(axes[j+3],np.unwrap(np.angle(w.H_real+1j*w.H_imag))*180/np.pi,'展开相位 / °')]:
                ax.scatter(w.frequency_hz/1e9,y,s=4,c=ARM[arm],label=arm)
                ax.axvline(28,c=INK,ls=':',lw=1)
                ax.set(xscale='log',xlabel='频率 / GHz',ylabel=tag,title=f'{i:03d}')
                ax.legend(markerscale=3)
    finish('spectre_frequency')
    start(31,'005 眼图  ·  05 的 P3 离线重建  ·  40511 前 256 UI',(2,3),(13,7))
    eye=read0('eye_samples')
    for j,it in enumerate([0,15,50]):
        w=eye[(eye.candidate_uid==cid(5,it))&(eye.design=='05')]
        for ax,y,tag in [(axes[j],w.raw,'原始归一化量'),(axes[j+3],w.corrected,'校正后符号单位')]:
            ax.plot(np.arange(-8,9)/8,np.lib.stride_tricks.sliding_window_view(y.values,17)[::8].T,c=TEAL if j!=2 else BLUE,lw=.62,alpha=.16)
            ax.axvline(0,c=ORANGE,lw=1,ls='--')
            ax.set(xlabel='相对判决时刻 / UI',ylabel=tag,title=f'第 {it} 步')
    finish('eye_samples')
    start(32,'同 C_TG 策略收益  ·  仅共同检查点',(1,3),(13,4.6))
    st=read0('summary_regular_difficult_full').query("design=='05' and metric=='strategy' and removed==0 and cohort=='test'")
    for ax,group in zip(axes,['Regular','Difficult','Full']):
        g=st[st.group==group]
        ax.scatter(g.iteration,g['mean'],c=TEAL,label='均值')
        ax.scatter(g.iteration,g['median'],marker='x',c=ORANGE,label='中位数')
        ax.set(xlabel='优化步数',ylabel='04C 减 05 / MSE',title=group);ax.axhline(0,c=INK,lw=.8);ax.legend()
    finish('summary_regular_difficult_full')
    start(33,'终点单例平方贡献率  ·  Full 正式测试',(1,3),(13,4.7))
    o=read0('outlier_analysis').query("design=='05' and cohort=='test' and group=='Full' and iteration==50")
    for ax,k,name in zip(axes,['abs_e','e_minus_0','strategy'],['模型绝对误差','变化量预测误差','配对策略收益']):
        g=o[o.metric==k]
        ax.bar(g.slot,g.sq_share*100,color=[ORANGE if x else BLUE for x in g.max_abs])
        ax.set(ylabel='平方贡献率 / %',title=name,ylim=(0,105));ax.set_xticks(range(1,7))
    finish('outlier_analysis')
    start(34,'第 50 步配对收益  ·  三组码型分开评价',(2,3),(13,7))
    q=read0('independent_seed_comparison').query("mode=='C_TG' and iteration==50")
    for i,ax in enumerate(axes,1):
        g=q[q.slot==i].set_index('cohort').loc[list(COHORTS)]
        ax.bar(['正式','历史确认','全新确认'],g.improvement_pct,color=[TEAL if x>=0 else ORANGE for x in g.improvement_pct])
        ax.set(title=f'{i:03d}',ylabel='相对 04C 改善 / %');ax.axhline(0,c=INK,lw=.8)
    finish('independent_seed_comparison')
    assert sorted(x['figure'] for x in index)==list(range(1,35))
    save(sorted(index,key=lambda x:x['figure']),v/'figure_sources.csv')

