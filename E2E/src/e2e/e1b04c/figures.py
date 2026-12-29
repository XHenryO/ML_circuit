"""Separate trajectory lines from unconnected AC data. No imputation or curve fitting."""
from .common import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,ScalarFormatter
from matplotlib.lines import Line2D

COL=['#16569b','#008574','#ad5429','#7149ab','#d14c31','#0085b4','#8f7520']
INK='#17334b'
RED='#ce4c24'
MC=COL[0]
PAL=[MC,RED,COL[1]]
LABELS=['50 步优化轨迹与真实 AC 检查点','相对起点的判决误差','20 至 50 步的局部变化','相对起点的预测与参考降幅',
    '各起点的绝对预测误差','相对两种基准的变化量误差','梯度二范数','实际接受步长与回退次数','实际位移与负梯度方向余弦',
    '设计参数与相对变化','累计路径长度与误差','三种接收方式的 AC 参考 MSE','005 在 10 至 20 步的局部最优迹象',
    '005 的接收机敏感性','004 与 006 的排名','三眼最小眼高','离散与插值眼宽','符号间干扰','有限序列误码',
    '真实 VDD 功耗','输出共模与静态上侧压差','功耗与 MSE 的非支配点','代表电路幅度与展开相位','代表电路 PAM4 眼图',
    '按起点分组的通信表现','单起点贡献与留一影响','离线停止规则','独立确认组与正式测试组']
DATA=['spectre_mse_matrix','iteration_improvement','checkpoint_prediction_metrics','iteration_improvement',
      'surrogate_error','surrogate_error','gradient_validation','optimization_summary','optimization_summary',
      'boundary_analysis','surrogate_error','receiver_comparison','case005_analysis','receiver_sensitivity','case004_006_comparison',
      'communication_metrics','communication_metrics','communication_metrics','communication_metrics','power_op_summary',
      'power_op_summary','pareto_candidates','spectre_frequency','eye_samples','summary_regular_difficult_full',
      'outlier_analysis','early_stopping_analysis','independent_seed_comparison']

def plot(v):
    mpl.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10.5,'text.color':INK,'axes.labelcolor':INK,
         'axes.edgecolor':'#c8d6df','axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold',
         'axes.titlepad':9,'axes.titlecolor':INK,'xtick.color':'#365067','ytick.color':'#365067','grid.color':'#dce5ed',
         'grid.linewidth':.7,'axes.axisbelow':True,'axes.grid':True,'axes.unicode_minus':False,'legend.frameon':False})
    folder=v/'figures'
    folder.mkdir()
    allobs=csv(v/'iteration_improvement.csv')
    m=allobs[allobs.cohort=='test']
    f=m[m['mode']=='F']
    tr=csv(v/'optimization_trajectory.csv')
    model=csv(v/'trajectory_prediction_metrics.csv').query("cohort=='test'").groupby(['slot','mode','iteration'],as_index=False).mse.mean()
    S=csv(v/'summary_regular_difficult_full.csv').query("cohort=='test' and scope=='intact' and mode=='F'")
    def panel(n,note,rows=2,cols=3,h=8.7,rx='F'):
        fig,axs=plt.subplots(rows,cols,squeeze=False,figsize=(15.4,h))
        fig.subplots_adjust(left=.077,right=.968,top=1-1.52/h,bottom=1.08/h,wspace=.34,hspace=.56)
        fig.text(.036,1-.41/h,f'{n:02}    {LABELS[n-1]}',size=18,weight='bold')
        fig.text(.037,1-.78/h,note,size=10.5,color='#395975')
        fig.text(.963,1-.4/h,'E1-B-04C     /     CTLE-IND',ha='right',size=12,color='#037b72',weight='bold')
        fig.text(.04,.40/h,f'Model C V2 + M3   ·   56 GBd Gray PAM4   /   LP2 20 GHz   /   8 SPS   ·   {rx}    |    AC 共用 0、1、5、10、20、30、50 步，15 步仅 005，40 步仅 001 / 002 / 005',size=9.8)
        fig.text(.04,.13/h,'    '.join(f'{i:03}  {name}' for i,name in enumerate(B['anchors'],1)),size=9,color='#48637b')
        return fig,axs.ravel()
    def finish(n,fig,ax=None):
        if ax is not None:
            handles,labels=ax.get_legend_handles_labels()
            fig.legend(handles,labels,loc='upper right',ncol=len(labels),bbox_to_anchor=(.98,1-.54/fig.get_figheight()),columnspacing=1.2)
        fig.savefig(folder/f'{n:02}.png',dpi=145,facecolor='white')
        plt.close(fig)
    def scales(ax,start=0,end=50):
        ax.set_xticks(np.arange(start,end+1,10 if end-start>=30 else 2))
        ax.set_xlim(start-(end-start)*.04,end+(end-start)*.04)
        ax.set_xlabel('绝对优化步')
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        fmt=ScalarFormatter(useOffset=False);fmt.set_powerlimits((-4,4));ax.yaxis.set_major_formatter(fmt)
    def zero(ax):
        lo,hi=ax.get_ylim()
        ax.set_ylim(min(0,lo),max(0,hi))
    def dots(ax,x,y,c=RED,j=0,label=None,size=54):
        ax.scatter(x,y,color=c,s=size,marker=['o','D','^','s','v','P','X'][j],label=label,edgecolor='white',linewidth=.65,zorder=5)
    def views(axes,df=f,start=0):
        for i,g in df.groupby('slot'):
            ax=axes[i-1]
            ax.set_title(f'{i:03}    {B["anchors"][i-1]}',loc='left')
            scales(ax,start)
            yield i,ax,g
    for n in (1,2,3,4):
        start=20 if n==3 else 0
        fig,axes=panel(n,{1:'蓝线为 51 个模型状态，独立散点为真实参考。各子图纵轴独立，标注为 20 至 50 步的额外降幅。',
           2:'两条路径分别用各自起点归一化。1 表示与起点持平。',3:'各子图单独放大，纵轴不从零起。006 的模型与参考存在偏移。',
           4:'各自相对第 0 步的降幅，正数表示改善。'}[n])
        for i,ax,q in views(axes,start=start):
            p=model[(model.slot==i)&(model['mode']=='F')&(model.iteration>=start)]
            y=p.mse.to_numpy()
            q=q[q.iteration>=start]; z=q.P3.to_numpy()
            if n==2:y,z=y/y[0],z/z[0]
            if n==4:y,z=100*(1-y/y[0]),100*(1-z/z[0])
            ax.plot(p.iteration,y,c=MC,lw=2.3,label='P1 模型')
            dots(ax,q.iteration,z,label='P3 AC 参考',size=57)
            ax.set_ylabel({2:'MSE / 初值',4:'判决 MSE 降幅 (%)'}.get(n,'MSE (符号²)'))
            if n in (1,2):ax.set_ylim(0,max(y.max(),z.max())*1.27)
            if n==4:ax.set_ylim(-5,101)
            if n==1:ax.text(.95,.89,f'P3  ↓ {q.P3_pct20.iloc[-1]:.2f}%',color=RED,ha='right',transform=ax.transAxes,weight='bold')
        finish(n,fig,ax)
    for n in (5,6,11):
        fig,axes=panel(n,{5:'P1 与 P3 判决 MSE 的绝对差。子图量程独立。',6:'有符号误差减去基准误差。20 步基准只向后比较。子图量程独立。',
                          11:'仅画配对检查点。横轴为归一化参数的累计实际位移，各图量程独立。'}[n])
        for i,ax,q in views(axes):
            if n==6:
                dots(ax,q.iteration,q.transfer0,MC,0,'相对 0 步')
                h=q[q.iteration>=20]
                dots(ax,h.iteration,h.transfer20,RED,1,'相对 20 步')
                ax.set_ylabel('变化量误差 (符号²)');ax.axhline(0,c=INK,lw=.6)
            elif n==5:
                dots(ax,q.iteration,q.absolute_error,MC)
                ax.set_ylabel('绝对误差 (符号²)');zero(ax)
            else:
                ax.xaxis.set_major_locator(MaxNLocator(5))
                ax.set_xlim(-.05*q.path_length.max(),1.14*q.path_length.max())
                dots(ax,q.path_length,q.absolute_error,MC)
                ax.set(xlabel='累计路径长度',ylabel='绝对误差 (符号²)')
                for x in [q.iloc[0],q.iloc[-1]]:ax.annotate(str(int(x.iteration)),(x.path_length,x.absolute_error),xytext=(4,0),textcoords='offset points')
                zero(ax)
        finish(n,fig,ax if n==6 else None)
    for n in (7,8,9):
        fig,axes=panel(n,{7:'使用 40402 训练流。各图对数纵轴，末态梯度仅作诊断。',8:'蓝线读左轴（接受步长），橙柱读右轴（回退次数）。本轮没有整轮拒绝。',
                          9:'投影与量化后的实际位移相对单位负梯度。越接近 1 越一致。'}[n])
        for i,ax,q in views(axes,tr):
            h=q.iloc[1:]
            if n==7:ax.semilogy(q.iteration,q.g_norm,c=MC,lw=1.8);ax.set_ylabel('梯度范数 (符号²)')
            if n==8:
                ax.plot(h.iteration,h.accepted_alpha,c=MC,lw=1.8)
                ax.set_ylim(0,.011);ax.set_ylabel('接受步长',color=MC)
                other=ax.twinx();other.grid(False);other.set_ylim(0,6)
                other.bar(h.iteration,h.backtracks,color=RED,alpha=.48);other.tick_params(axis='y',colors=RED)
            if n==9:
                ax.plot(h.iteration,h.cosine,c=MC,marker='.',lw=1.6)
                ax.set(ylim=(-.02,1.06),ylabel='方向余弦')
        finish(n,fig)
    fig,axes=panel(10,'上两排为归一化对数坐标，下两排为相对各自初值的百分比变化。',4,3,14)
    for k in range(2):
        for i,ax,q in views(axes[6*k:],tr):
            for j,(field,name) in enumerate(zip(ORDER,['W','L','RL','RS','CS','Ibias','Lind'])):
                y=q['z_'+field] if not k else 100*(q[field]/q[field].iloc[0]-1)
                ax.plot(q.iteration,y,c=COL[j],lw=1.8,label=name)
            if not k:ax.set(ylim=(-.04,1.04),ylabel='归一化 z')
            else:ax.set_ylabel('相对变化 (%)');zero(ax)
    finish(10,fig,axes[0])
    for n in (12,16,17,18,19,20,21):
        fig,axes=panel(n,{12:'同一条电路轨迹上的三种接收机。重叠点表示非常接近。各图独立量程。',16:'按每个种子取最小眼高再平均，负值代表分位区间重叠。',
               17:'同一 8 SPS 栅格。线性插值仅供诊断。',18:'前后各 24 UI 的游标能量与主抽头能量之比，量程独立。',
               19:'每点 98304 bit。零值表示该长度内未观察到误码，各图独立量程，右轴为比特计数。',
               20:'按 DC 电源电流计算。各子图纵轴独立。',21:'两者之和为 900 mV。虚线标记 20 mV 关注线，静态距离不代表可用摆幅。'}[n],rx='P3 · F / R / F_AC0' if n==12 else 'P3 · F')
        for i,ax,q in views(axes):
            if n==12:
                for j,mode in enumerate(MODES):
                    h=m[(m.slot==i)&(m['mode']==mode)]
                    dots(ax,h.iteration,h.P3,PAL[j],j,mode,92-28*j)
                ax.set_ylabel('MSE (符号²)');zero(ax)
            elif n==17:
                dots(ax,q.iteration,q.ew,MC,0,'离散')
                dots(ax,q.iteration,q.ew_interp,RED,1,'插值')
                ax.set(ylabel='最小眼宽 (UI)',ylim=(-.04,.56))
            elif n==21:
                dots(ax,q.iteration,q.vout_cm_v*1e3,MC,0,'输出共模')
                dots(ax,q.iteration,q.upper_mV,RED,1,'上侧压差')
                ax.axhline(20,ls='--',c=RED,lw=1);ax.set(ylim=(-22,940),ylabel='静态电压 (mV)')
                ax.text(.96,.45,f'末态 {q.upper_mV.iloc[-1]:.2f} mV',transform=ax.transAxes,ha='right',color=RED)
            else:
                k,ylabel={16:('eh','眼高 (符号)'),18:('isi','ISI 能量比'),19:('ber','BER'),20:('power_mW','VDD 功耗 (mW)')}[n]
                dots(ax,q.iteration,q[k],MC)
                ax.set_ylabel(ylabel);zero(ax)
                if n==16:ax.set_ylim(-1.24,1.94);ax.axhline(0,lw=.8,c=INK)
                if n==19:
                    top=max(q.ber.max(),3/98304)
                    ax.set_ylim(-.055*top,top*1.12)
                    sec=ax.secondary_yaxis('right',functions=(lambda a:98304*a,lambda a:a/98304))
                    sec.yaxis.set_major_locator(MaxNLocator(4,integer=True))
                    ax.text(.94,.83,f'末态 {int(q.total_errors.iloc[-1])} bit',transform=ax.transAxes,ha='right')
        finish(n,fig,ax if n in (12,17,21) else None)

    fig,axes=panel(13,'分图局部放大，纵轴范围不同。模型逐步计算，AC 只有 10、15、20 三个点。',1,3,6.2,'F / R / F_AC0')
    for ax,mode in zip(axes,MODES):
        a=model[(model.slot==5)&(model['mode']==mode)&model.iteration.between(10,20)]
        g=m[(m.slot==5)&(m['mode']==mode)&m.iteration.between(10,20)]
        ax.plot(a.iteration,a.mse,c=MC,marker='.',lw=2,label='P1 模型')
        dots(ax,g.iteration,g.P3,RED,0,'P3 AC 参考',74)
        scales(ax,10,20);ax.set_xticks([10,12,14,15,16,18,20]);ax.axvline(15,c=INK,lw=.8,ls=':')
        ax.set_title(mode);ax.set_ylabel('MSE (符号²)')
    finish(13,fig,ax)
    fig,axes=panel(14,'每列量程独立。下排放大第 20 步之后的 MSE。',rx='F / R / F_AC0')
    for row in range(2):
        for ax,mode in zip(axes[row*3:],MODES):
            a=model[(model.slot==5)&(model['mode']==mode)&(model.iteration>=20*row)]
            g=m[(m.slot==5)&(m['mode']==mode)&(m.iteration>=20*row)]
            ax.plot(a.iteration,a.mse,c=MC,lw=2,label='P1 模型')
            dots(ax,g.iteration,g.P3,RED,0,'P3 AC 参考')
            scales(ax,20*row);ax.set_title(mode);ax.set_ylabel('MSE (符号²)')
            if not row:zero(ax)
    finish(14,fig,ax)
    fig,axes=panel(15,'上排从第 10 步局部放大，下排是六起点中 P3 的实际名次。',rx='F / R / F_AC0')
    for j,mode in enumerate(MODES):
        a,b=axes[j],axes[j+3];scales(a,10);scales(b)
        a.set_title(mode);b.set_title(mode)
        for k,i in enumerate([4,6]):
            q=m[(m.slot==i)&(m['mode']==mode)]
            h=q[q.iteration>=10]
            dots(a,h.iteration,h.P3,PAL[k],k,f'{i:03}')
            dots(b,q.iteration,q.P3_rank,PAL[k],k)
        a.set(ylabel='P3 MSE (符号²)',ylim=(.0080,.0088));b.set(ylabel='P3 排名',yticks=range(1,7),ylim=(6.4,.6))
    finish(15,fig,a)
    pareto=csv(v/'pareto_candidates.csv').query("cohort=='test' and pool=='all'")
    fig,axes=panel(22,'每列 46 点。上图双对数坐标，下图放大两条优秀轨迹。深色空心圈为全体非支配点。',rx='F / R / F_AC0')
    for j,mode in enumerate(MODES):
        for k,ax in enumerate([axes[j],axes[j+3]]):
            q=m[m['mode']==mode]
            best=pareto[pareto['mode']==mode]
            for i,g in q.groupby('slot'):dots(ax,g.power_mW,g.P3,COL[i-1],i-1,f'{i:03}',47)
            ax.scatter(best.power_mW,best.P3,facecolors='none',edgecolors=INK,s=112,lw=1,zorder=6)
            if k:ax.set(xlim=(.24,.305),ylim=(.0079,.0094))
            else:ax.set_xscale('log');ax.set_yscale('log')
            ax.set_title(mode);ax.set(xlabel='VDD 功耗 (mW)',ylabel='MSE (符号²)')
    finish(22,fig,axes[0])
    fig,axes=panel(23,'P3 复频响。相位低频端对齐至 +180° 分支，竖线标出 28 GHz。',rx='AC 小信号')
    spectrum=csv(v/'spectre_frequency.csv')
    for j,i in enumerate([4,5,6]):
        for k in range(2):
            ax=axes[j+3*k]
            for colour,s in zip(PAL,[0,20,50]):
                g=spectrum[(spectrum.slot==i)&(spectrum.iteration==s)]
                angle=np.unwrap(np.angle(g.H_real+1j*g.H_imag))
                angle+=2*np.pi*np.round((np.pi-angle[0])/(2*np.pi))
                ax.semilogx(g.frequency_hz/1e9,angle*180/np.pi if k else g.magnitude_db,c=colour,lw=1.8,label=f'{s} 步')
            ax.axvline(28,ls=':',lw=1,c=INK);ax.set_title(f'{i:03}')
            ax.set(xlabel='频率 (GHz)',ylabel='相位 (°)' if k else '幅度 (dB)')
    finish(23,fig,ax)
    eyes=csv(v/'eye_samples.csv')
    fig,axes=panel(24,'P3 · 40511，前 256 UI。纵轴为仿射校正后符号幅度。虚线为 −2 / 0 / 2，中心为采样点。',3,3,11.6,'F / AC 重建')
    for j,i in enumerate([4,5,6]):
        for k,step in enumerate([0,20,50]):
            ax=axes[j*3+k]
            q=f[(f.slot==i)&(f.iteration==step)].iloc[0]
            y=eyes[eyes.candidate_uid==q.candidate_uid].raw_v.to_numpy()*q.gain+q.bias
            w=np.lib.stride_tricks.sliding_window_view(y,17)[int(8*q.time)-8::8]
            ax.plot(np.arange(-8,9)/8,w.T,c=[MC,COL[3],COL[1]][k],lw=.67,alpha=.115)
            for val in (-2,0,2):ax.axhline(val,c=RED,lw=.87,ls='--')
            ax.axvline(0,c=INK,lw=.85)
            ax.set(xlim=(-1,1),ylim=(-5.6,5.6),xlabel='相对采样时刻 (UI)',ylabel='判决幅度 (符号)')
            ax.set_title(f'{i:03}    /    第 {step} 步    ·    {q.time:.3f} UI')
    finish(24,fig)
    fig,axes=panel(25,'各组仅比较共同的七个步数。上游校准始终固定。各图量程独立。',1,3,6.5)
    for j,(ax,name) in enumerate(zip(axes,['Regular','Difficult','Full'])):
        q=S[S.group==name]
        bars=ax.bar(range(len(q)),q.mean_pct,color=COL[j])
        ax.set_title(f'{name}   ·   n = {q.anchors.iloc[0]}')
        ax.set_xticks(range(len(q)),q.iteration)
        ax.set(ylim=(0,75),xlabel='绝对优化步',ylabel='起点等权平均降幅 (%)')
        ax.bar_label(bars,fmt='%.1f',padding=3)
    finish(25,fig)
    u=csv(v/'outlier_analysis.csv').query("iteration==50 and mode=='F' and cohort=='test'")
    fig,axes=panel(26,'第 50 步。上排为平方误差占比，下排为去掉相应起点后的 MAE，虚线为完整六起点。')
    for j,(k,name) in enumerate(zip(['error','transfer0','transfer20'],['当前误差','相对起点变化量误差','相对 20 步变化量误差'])):
        q=u[u.metric==k]
        for l,ax in enumerate([axes[j],axes[j+3]]):
            ax.bar(q.slot,q.loo_mae if l else q.squared_share*100,color=COL[:6])
            ax.set_xticks(range(1,7),[f'{i:03}' for i in range(1,7)])
            ax.set_title(name);ax.set_ylabel('留一 MAE (符号²)' if l else '平方占比 (%)')
            if l:ax.axhline(q.value.abs().mean(),c=INK,ls='--',lw=1.3)
            else:ax.set_ylim(0,100)
    finish(26,fig)
    fig,axes=panel(27,'E 仅使用近期损失，F 加入梯度和回退。空心圈表示该停止步缺少对应 AC 数据。',1,2,6.5)
    stops=csv(v/'early_stopping_analysis.csv').query("cohort=='test' and mode=='F'")
    for j,rule in enumerate('ABCDEF'):
        q=stops[(stops.rule==rule)&stops.threshold_pct.isin([0,.5])]
        x=q.slot+(j-2.5)*.115
        axes[0].scatter(x,q.step,edgecolors=COL[j],facecolors=[COL[j] if x else 'none' for x in q.verified],lw=1.3,s=44,label=rule)
    axes[0].set(xlabel='电路起点',ylabel='停止步',ylim=(0,55))
    for j,rule in enumerate('EF'):
        q=stops[stops.rule==rule].groupby('threshold_pct',as_index=False).saved_updates.mean()
        axes[1].bar(np.arange(5)+.34*j,q.saved_updates,width=.32,color=COL[j+4],label=rule)
    axes[1].set_xticks(np.arange(5)+.17,q.threshold_pct)
    axes[1].set(xlabel='窗口改善阈值 (%)',ylabel='平均节约轮数')
    finish(27,fig,axes[0])
    fig,axes=panel(28,'第 50 步各起点相对第 0 步的降幅。每组各 3 个测试种子，独立电路仍为 6 个。',1,3,6.4,'F / R / F_AC0')
    for ax,mode in zip(axes,MODES):
        for j,cohort in enumerate(['test','confirm']):
            q=allobs[(allobs.iteration==50)&(allobs.cohort==cohort)&(allobs['mode']==mode)]
            ax.bar(q.slot+.34*j,q.P3_pct0,width=.32,color=PAL[j],label=['正式','确认'][j])
        ax.set_title(mode);ax.set_xticks(np.arange(1,7)+.17,[f'{i:03}' for i in range(1,7)])
        ax.set(ylim=(0,100),ylabel='P3 MSE 降幅 (%)',xlabel='电路起点')
    finish(28,fig,ax)

