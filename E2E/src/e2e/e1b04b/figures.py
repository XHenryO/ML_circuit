"""Presentation figures. Only model trajectories are connected between AC checkpoints."""
from .common import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.colors import LinearSegmentedColormap

INK='#132e48'
C=['#145394','#008379','#9e5734','#7354ae','#d54e36','#0080a8','#8d7525']
AC='#ce4c24'
T=['六条优化轨迹与独立验证','相对各自起点的判决误差','预测和 AC 参考的相对改善率','误差水平与改善幅度误差',
   '变化量配对','冻结与重校准接收机','最小眼高','最小眼宽','残余符号间干扰','功耗与判决误差',
   '输出共模与静态压差','七维设计参数','优化步与梯度','幅频响应','相位和群时延','复频响误差',
   '003 与 004 的 PAM4 眼图','005 与 006 的误差来源','分组和异常敏感性','检查点硬件与通信表现']
def figures(v):
    mpl.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':10.5,
       'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':'#cbd6df','axes.spines.top':False,
       'axes.spines.right':False,'axes.titleweight':'bold','axes.titlepad':9,'axes.titlecolor':INK,
       'xtick.color':'#365067','ytick.color':'#365067','grid.color':'#dce5ed','grid.linewidth':.7,
       'axes.axisbelow':True,'axes.grid':True,'axes.unicode_minus':False,'legend.frameon':False})
    folder=v/'figures'
    folder.mkdir()
    allobs=csv(v/'iteration_improvement.csv')
    f=allobs[allobs['mode']=='F'].sort_values(['slot','iteration'])
    r=allobs[allobs['mode']=='R'].sort_values(['slot','iteration'])
    ms=csv(v/'trajectory_prediction_metrics.csv')
    ms=ms[ms['mode']=='F'].groupby(['slot','iteration']).mse.mean().unstack()
    opt=csv(v/'optimization_trajectory.csv')
    eyes=csv(v/'eye_samples.csv')
    response=csv(v/'spectre_frequency.csv')
    stats=csv(v/'summary_regular_difficult_full.csv')
    full=stats.query("group=='Full' and mode=='F' and scope=='intact'")
    seeds=B['anchors']
    def panel(n,rows=2,cols=3,h=8.5,note='',mode='F 固定接收机'):
        fig,axs=plt.subplots(rows,cols,squeeze=False,figsize=(15,h))
        fig.subplots_adjust(left=.078,right=.974,top=1-1.44/h,bottom=1.09/h,
                            wspace=.32 if cols>1 else .25,hspace=.56)
        fig.text(.036,1-.42/h,f'{n:02}    {T[n-1]}',size=19,weight='bold')
        fig.text(.038,1-.77/h,note,size=11,color='#3a5871')
        fig.text(.963,1-.39/h,'E1-B-04B     /     CTLE-IND',ha='right',size=12,color='#00796c',weight='bold')
        fig.text(.04,.40/h,f'Model C V2 + M3    |    56 GBd Gray PAM4    /    LP2 20 GHz    /    8 SPS    |    {mode}    |    Spectre AC 仅验证 0、1、5、10、20 步',size=10)
        fig.text(.04,.14/h,'    '.join(f'{i:03}  {name}' for i,name in enumerate(seeds,1)),size=9,color='#48637b')
        return fig,axs.ravel()
    def finish(n,fig):
        fig.savefig(folder/f'{n:02}.png',dpi=155,facecolor='white')
        plt.close(fig)
    def ticks(ax):
        ax.set_xticks([0,1,5,10,15,20])
        ax.set_xlim(-.7,20.7)
        ax.set_xlabel('迭代步')
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    def zero(ax):
        low,hi=ax.get_ylim()
        ax.set_ylim(min(0,low),max(0,hi))
    def views(axes,data=f):
        for i,(ix,q) in enumerate(data.groupby('slot')):
            ax=axes[i]
            ax.set_title(f'{ix:03}    {seeds[i]}',loc='left')
            yield ix,ax,q
    def dots(ax,y,j=0,label=None):
        ax.scatter(CP,y,s=54,marker=['o','D','s','^','v','P','X'][j],color=C[j],
                   label=label,edgecolor='white',linewidth=.65,zorder=4)
    def legend(fig,ax,ncol=3):
        fig.legend(*ax.get_legend_handles_labels(),loc='upper right',ncol=ncol,
                   bbox_to_anchor=(.978,1-.51/fig.get_figheight()),columnspacing=1.3)
    for n in (1,2,3):
        fig,axes=panel(n,note=['','实线含 21 个模型状态。圆点为 5 次独立 AC 参考，按三个新测试种子取均值。',
              '两条路径分别除以各自第 0 步 MSE。低于 1 表示改善。','相对各自第 0 步，正值表示改善。仅比较配对检查点。'][n])
        for i,ax,g in views(axes):
            x=ms.loc[i].to_numpy()
            y=g.ac.to_numpy()
            ticks(ax)
            if n==3:
                ax.scatter(CP,g.model_pct,color=C[0],marker='s',s=74,label='P1 预测')
                ax.scatter(CP,g.pct,color=AC,s=42,edgecolor='white',linewidth=.7,label='P3 参考')
                ax.set_ylabel('MSE 降幅 (%)')
                ax.set_ylim(-4,93)
            else:
                if n==2:x,y=x/x[0],y/y[0]
                ax.plot(range(21),x,lw=2.6,color=C[0],label='P1 预测')
                ax.scatter(CP,y,s=66,color=AC,edgecolor='white',linewidth=.9,zorder=5,label='P3 参考')
                ax.set_ylabel('判决 MSE (符号²)' if n==1 else 'MSE / 初值')
                ax.set_ylim(0,1.15*max(max(x),max(y)) if n==1 else 1.13)
                ax.text(.96,.89,'P3  ↓ %.1f%%'%g.pct.iloc[-1],transform=ax.transAxes,ha='right',weight='bold',color=AC)
        legend(fig,ax);finish(n,fig)
    fig,axes=panel(4,1,3,5.9,'左、中图为六起点等权均值。右图为减去起点偏差后的有符号误差。')
    for ax,key,name in zip(axes,['mae','transfer_mae'],['MSE 绝对误差均值','变化量绝对误差均值']):
        ax.set_title(name);ticks(ax);dots(ax,full[key]);ax.set_ylabel('MAE (符号²)');ax.set_ylim(0,.009)
    ax=axes[2];ticks(ax);ax.set_title('各起点的变化量误差')
    for i,g in f.groupby('slot'):dots(ax,g.transfer,i-1,f'{i:03}')
    ax.set_ylabel('ΔP1 − ΔP3 (符号²)');legend(fig,ax,6);finish(4,fig)
    fig,axes=panel(5,1,2,6.7,'各起点四个非零步配对。负值表示 MSE 下降。右图单列小变化。')
    for ax,k in zip(axes,[.26,.012]):
        ax.plot([-k,.002],[-k,.002],ls='--',lw=1.5,c='#8392a0')
        for i,g in f.query('iteration>0').groupby('slot'):
            z=g[(g.delta_ac>=-k)&(g.delta_model>=-k)]
            ax.scatter(z.delta_model,z.delta_ac,c=C[i-1],s=70,alpha=.88,label=f'{i:03}',edgecolors='white')
        ax.set(xlabel='Δ MSE · P1 (符号²)',ylabel='Δ MSE · P3 (符号²)',xlim=(-k,.002),ylim=(-k,.002))
        ax.set_aspect('equal',adjustable='box')
        ax.set_title('完整范围' if k>.1 else '局部放大')
    legend(fig,axes[0],6);finish(5,fig)
    for n,key,label in [(6,'ac','MSE (符号²)'),(7,'eh','眼高 (符号)'),(8,'ew','眼宽 (UI)'),(9,'isi','ISI 能量比')]:
        fig,axes=panel(n,note={6:'同一组电路。R 在独立校准流上重新确定采样时刻、增益和偏置。',
          7:'各序列先取三眼最小值再平均。负值表示分位区间重叠。',8:'每种子按 1/8 UI 栅格计算，三种子均值可以不是整格。',9:'前后各 24 UI 的游标能量相对主抽头的比值之和。'}[n],mode='P3 · F / R' if n==6 else 'P3 · F')
        for i,ax,g in views(axes):
            ticks(ax);ax.set_ylabel(label)
            if n==6:
                ax.scatter(CP,g.ac,s=84,facecolors='none',edgecolors=C[0],lw=1.8,label='F 固定')
                ax.scatter(CP,r[r.slot==i].ac,s=34,marker='x',c=AC,label='R 重校准')
                zero(ax)
            else:
                dots(ax,g[key],i-1)
                if n==7:ax.set_ylim(-1.26,1.92);ax.axhline(0,lw=.9,color=INK)
                elif n==8:ax.set_ylim(-.04,.60)
                else:zero(ax)
        if n==6:legend(fig,ax)
        finish(n,fig)
    fig,axes=panel(10,1,2,7.5,'每组五个点。标注为步数，空心圆圈出第 20 步。')
    for ax,(x,y,xl,yl) in zip(axes,[('power_mW','ac','VDD 功耗 (mW)','MSE (符号²)'),('power_pct','pct','相对功耗变化 (%)','MSE 降幅 (%)')]):
        for i,g in f.groupby('slot'):
            ax.scatter(g[x],g[y],color=C[i-1],s=44,label=f'{i:03}')
            ax.scatter(g[x].iloc[-1],g[y].iloc[-1],s=125,facecolors='none',edgecolors=C[i-1])
            for _,u in g.iterrows():
                if u.iteration in (0,20) and (x=='power_pct' or i in (2,5)):
                    ax.annotate(str(u.iteration),(u[x],u[y]),xytext=(6,4),textcoords='offset points',fontsize=9)
        ax.set(xlabel=xl,ylabel=yl)
        zero(ax);ax.axvline(0,color=INK,lw=.7)
    legend(fig,ax,6);finish(10,fig)
    fig,axes=panel(11,1,3,6.2,'上侧静态压差不代表可用动态摆幅。虚线为 20 mV 关注线。')
    for ax,key,title in zip(axes,['vout_cm_v','upper_mV','upper_mV'],['输出共模 (V)','VDD − Vcm (mV)','近电源轨样本 (mV)']):
        ticks(ax);ax.set_title(title)
        for i,g in f.groupby('slot'):
            if ax==axes[2] and i in (2,5):continue
            dots(ax,g[key],i-1,f'{i:03}')
        zero(ax)
        if ax==axes[2]:ax.axhline(20,ls='--',color=AC,lw=1)
    legend(fig,axes[0],6);finish(11,fig)
    fig,axes=panel(12,note='归一化对数坐标，0 和 1 为有效边界。')
    for i,ax,g in views(axes,opt):
        ticks(ax);ax.set_ylim(-.03,1.03);ax.set_ylabel('z (无量纲)')
        for j,(key,name) in enumerate(zip(ORDER,['W','L','RL','RS','CS','Ibias','Lind'])):
            ax.plot(g.iteration,g['z_'+key],color=C[j],lw=2,label=name)
    legend(fig,ax,7);finish(12,fig)
    fig,axes=panel(13,1,3,6.2,'梯度按状态计。步长和回退按到达步计，末态仅诊断。')
    for ax,key,title in zip(axes,['g_norm','realized_step','backtracks'],['梯度二范数 (符号²)','实际位移 ‖Δz‖','回退次数']):
        ticks(ax);ax.set_title(title)
        for i,g in opt.groupby('slot'):
            if key!='g_norm':g=g[g.iteration>0]
            ax.plot(g.iteration,g[key],label=f'{i:03}',color=C[i-1],lw=1.65,marker='.',alpha=.90)
        zero(ax)
    legend(fig,ax,6);finish(13,fig)

    for n in (14,15):
        fig,axes=panel(n,rows=2 if n==14 else 4,h=8.9 if n==14 else 14.8,
            note='P3 全带宽，竖线为 28 GHz。'+('' if n==14 else '低频相位对齐到 +180° 分支，群时延单位 ps。'))
        for i,g in response.groupby('slot'):
            i=int(i)
            for l in range(1 if n==14 else 2):
                ax=axes[6*l+i-1]
                ax.set_title(f'{i:03}    {seeds[i-1]}',loc='left')
                for j,(step,z) in enumerate(g.groupby('iteration')):
                    hz=z.frequency_hz.to_numpy()
                    phase=np.unwrap(np.angle(z.H_real+1j*z.H_imag))
                    phase+=2*np.pi*np.round((np.pi-phase[0])/(2*np.pi))
                    y=z.magnitude_db if n==14 else (phase*180/np.pi if l==0 else -1e12*np.gradient(phase,hz)/(2*np.pi))
                    ax.semilogx(hz/1e9,y,color=C[j],lw=1.8,label=f'{step} 步')
                ax.axvline(28,color=INK,ls=':',lw=1)
                ax.set(xlabel='频率 (GHz)',ylabel='幅度 (dB)' if n==14 else ('展开相位 (°)' if not l else '群时延 (ps)'))
        legend(fig,axes[0],5);finish(n,fig)
    fig,axes=panel(16,1,3,6.2,'P2 对 P3，完整 1201 点等权。相位差按圆周计算。')
    for ax,key,title in zip(axes,['complex_nrmse','mag_rmse_db','phase_rmse_deg'],['复数 NRMSE','幅度 RMSE (dB)','相位 RMSE (°)']):
        ticks(ax);ax.set_title(title)
        for i,g in f.groupby('slot'):dots(ax,g[key],i-1,f'{i:03}')
        zero(ax)
    legend(fig,ax,6);finish(16,fig)
    fig,axes=panel(17,2,2,9.4,'P3 测试流 40511 的前 256 UI 内截取，固定仿射校正。中心为判决时刻，横虚线为门限。')
    for ax,(i,t) in zip(axes,[(3,0),(3,20),(4,0),(4,20)]):
        row=f[(f.slot==i)&(f.iteration==t)].iloc[0]
        samples=eyes[eyes.candidate_uid==row.candidate_uid].raw.to_numpy()*row.gain+row.bias
        offset=int(round(8*row.time))
        w=np.lib.stride_tricks.sliding_window_view(samples,17)[offset-8::8]
        ax.plot(np.arange(-8,9)/8,w.T,c=C[0 if t==0 else 1],lw=.72,alpha=.12)
        for level in (-2,0,2):ax.axhline(level,ls='--',color=AC,lw=.9)
        ax.axvline(0,color=INK,lw=.9)
        ax.set(xlim=(-1,1),ylim=(-4.5,4.5),xlabel='相对判决时刻 (UI)',ylabel='判决幅度 (符号)')
        ax.set_title(f'{i:03}   /   第 {t} 步     ·     {row.time:.3f} UI')
    finish(17,fig)
    fig,axes=panel(18,2,3,8.9,'前两列为配对测试均值。右列为优化序列量化后位移与负梯度夹角余弦。',mode='F / R')
    for ix,i in enumerate((5,6)):
        g=f[f.slot==i];b=r[r.slot==i];o=opt[(opt.slot==i)&(opt.iteration>0)]
        a1,a2,a3=axes[ix*3:ix*3+3]
        for ax,title in zip([a1,a2,a3],['MSE (符号²)','P1 − P3 (符号²)','方向余弦']):
            ticks(ax);ax.set_title(f'{i:03}     {title}')
        for j,(vals,k) in enumerate([(g.ac,'P3 F'),(b.ac,'P3 R'),(g.model,'P1 F')]):dots(a1,vals,j,k)
        zero(a1);dots(a2,g.error,4);a2.axhline(0,color=INK,lw=.7)
        a3.bar(o.iteration,o.cosine,color=C[0]);a3.set_ylim(0,1.06)
    legend(fig,a1);finish(18,fig)
    fig,axes=panel(19,1,3,6.3,'第 20 步。敏感性子集剔除 F 误差曾被标记的 002、005、006，主结果全部保留。')
    h=stats.query("mode=='F' and iteration==20")
    h=pd.concat([h.query("scope=='intact' and group==@k") for k in ['Regular','Difficult','Full']]+[h.query("scope=='outside_union' and group=='Full'")])
    for ax,key,title in zip(axes,['mean_pct','mae','transfer_mae'],['平均降幅 (%)','MSE 预测 MAE (符号²)','变化量 MAE (符号²)']):
        rect=ax.bar(range(4),h[key],color=[C[0],AC,C[1],'#9caec0'])
        ax.set_xticks(range(4),['常规\nn=4','困难\nn=2','全部\nn=6','敏感性\nn=3'])
        ax.set_title(title);ax.set_ylim(0,max(h[key])*1.16)
        ax.bar_label(rect,fmt='%.2f' if key=='mean_pct' else '%.5f',padding=4)
    finish(19,fig)
    fig,axes=panel(20,2,2,9,'每列为一个已验证步数。颜色仅在各子图内表示数值高低。30/30 数值 OP 通过，大信号可行性未评估。')
    cmap=LinearSegmentedColormap.from_list('bluegreen',['#edf5f8','#78c3ba','#074675'])
    for ax,k,label,fmt in zip(axes,['ac','power_mW','upper_mV','min_margin_mV'],
        ['MSE (符号²)','VDD 功耗 (mW)','上侧静态压差 (mV)','最小 Vds − Vdsat (mV)'],['.5f','.3f','.2f','.1f']):
        a=f.pivot(index='slot',columns='iteration',values=k).values
        ax.grid(False);ax.imshow(a,aspect='auto',cmap=cmap,vmin=0)
        ax.set_title(label);ax.set_xticks(range(5),[str(t)+' 步' for t in CP]);ax.set_yticks(range(6),[f'{i:03}' for i in range(1,7)])
        for (i,j),value in np.ndenumerate(a):ax.text(j,i,format(value,fmt),ha='center',va='center',color='white' if value>a.max()*.68 else INK)
    finish(20,fig)

