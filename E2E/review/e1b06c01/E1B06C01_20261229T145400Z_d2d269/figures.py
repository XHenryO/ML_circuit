"""Standalone figures, using only the released CSV tables."""
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import hashlib
P=['#536a90','#9783ac','#d46a27','#008477','#356fa7','#b44553']
M=['A','AG','B','C']
names=['A','A-G','B','C']
font=next((x for x in ['Microsoft YaHei','Noto Sans CJK SC','PingFang SC','SimHei'] if x in {f.name for f in font_manager.fontManager.ttflist}),'DejaVu Sans')
mpl.rcParams.update({'font.family':[font,'DejaVu Sans'],'axes.unicode_minus':False,'font.size':10.5,'legend.frameon':False,
   'axes.titleweight':'bold','axes.titlelocation':'left','axes.spines.top':False,'axes.spines.right':False,
   'axes.edgecolor':'#b7c9d1','axes.labelcolor':'#1a394b','text.color':'#18384a','axes.grid':True,'axes.axisbelow':True,'grid.color':'#e0eaef'})
def plot(v,out):
    def read(k):return pd.read_csv(v/(k+'.csv'),float_precision='round_trip',dtype={'snr':str},low_memory=False)
    charts=[];fig=title=None;axes=[]
    (out/'figures').mkdir(parents=True,exist_ok=True)
    def init(name,n=1,m=1,h=4.55):
        nonlocal title,fig,axes
        title=name;fig,ax=plt.subplots(n,m,squeeze=False,figsize=(11.6,h),layout='constrained')
        axes=ax.ravel()
        fig.suptitle(f'{len(charts)+1:02}   {name}',x=.013,ha='left',fontsize=15.5,fontweight='bold')
        return axes[0]
    def save(keys):
        path=f'figures/fig{len(charts)+1:02}.png'
        fig.savefig(out/path,dpi=146,bbox_inches='tight',pad_inches=.14,facecolor='white')
        plt.close(fig)
        charts.append(dict(file=path,title=title,csv='|'.join(k+'.csv' for k in keys.split()),sha256=hashlib.sha256((out/path).read_bytes()).hexdigest()))
    def diag(ax,u,v,lab,c):
        ax.scatter(u,v,s=26,c=c,alpha=.74,label=lab)
        a=min(min(u),min(v));b=max(max(u),max(v))
        ax.plot([a,b],[a,b],c='#7e919b',ls=':',lw=1)
    s=read('scurve_samples').query("snr=='20'")
    t=read('lock_point_comparison')
    z=t.query("snr=='20'");hard=z.query("method=='Hard'");soft=z.query("method=='Soft'")
    init('对称过零鉴相器的平均投票  ·  P3 / 20 dB，虚线为 R2 锁点',2,2,6.6)
    for ax,k in zip(axes,['05_003_00','05_004_50','05_005_15','05_006_10']):
        for j,m in enumerate(['Hard','Soft']):
            u=s[(s.case==k)&(s.method==m)];ax.plot(u.tau,u.vote,c=P[j+2],label=m,lw=1.9)
        ax.axvline(hard.set_index('case').loc[k,'r2_time'],color=P[0],ls='--')
        ax.axhline(0,color='#91a6b1',lw=.8)
        ax.set(title=k,xlabel='数据采样延迟 / UI',ylabel='净票 / 符号');ax.legend(ncol=2,fontsize=9)
    save('scurve_samples lock_point_comparison')
    init('开环估计与闭环仿真均值  ·  历史 AC，20 dB，60 个作业',1,2)
    for ax,k,c in zip(axes,[hard,soft],P[2:]):
        diag(ax,k.r2_time,k.tau,k.method.iloc[0],c)
        ax.set(xlabel='R2 平均锁点 / UI',ylabel='预测锁点 / UI',title=f'{k.method.iloc[0]}   MAE {k.abs_ui.mean():.6f} UI')
    save('lock_point_comparison')
    ax=init('锁点绝对误差的分布  ·  1 mUI = 0.001 UI')
    for j,m in enumerate(['Hard','Soft']):
        g=t[t.method==m]
        q=[g[g.snr==s].abs_ui.values*1000 for s in ['clean','25','20','15']]
        b=ax.boxplot(q,positions=np.arange(4)+.18*(2*j-1),widths=.3,patch_artist=True,medianprops={'color':'#182e3c'})
        for x in b['boxes']:x.set_facecolor(P[j+2]);x.set_alpha(.65)
        ax.scatter([],[],s=65,c=P[j+2],label=m)
    ax.set_xticks(range(4),['无噪声','25 dB','20 dB','15 dB']);ax.set_ylabel('绝对误差 / mUI');ax.legend(ncol=2)
    save('lock_point_comparison')
    ax=init('不同采样方式的稳态 MSE  ·  P3 / 20 dB')
    for j,col in enumerate(['R1','AG','r2_mse','expected']):
        y=soft.sort_values('r2_mse')
        ax.plot(np.arange(1,61),y[col],lw=1.5,marker='.',c=P[j],label=['R1','R1-G','R2','R3-Soft 期望'][j])
    ax.set(xlabel='按 R2 由优至差排列的 AC 作业',ylabel='符号 MSE（对数轴）',yscale='log');ax.legend(ncol=2)
    save('lock_point_comparison')
    init('相同电路的名次变化  ·  P3 / 20 dB，数值小者靠前',1,3,4.2)
    for j,(ax,g,k,m) in enumerate(zip(axes,[hard,hard,soft],['R1','expected','expected'],['R1','Hard','Soft'])):
        diag(ax,g.r2_mse.rank(),g[k].rank(),m,P[j+1])
        ax.set(title=m+f'   ρ = {g.r2_mse.rank().corr(g[k].rank()):.4f}',xlabel='R2 名次',ylabel=m+' 名次')
    save('lock_point_comparison')
    init('七维连续坐标上的导数交叉验证  ·  20 dB，161 个分量',1,3,4.25)
    for j,(ax,m) in enumerate(zip(axes,['tau','B','C'])):
        u=read(('implicit_' if not j else '')+'gradient_validation')
        u=u[u.extrapolated&(u.quantity==m)]
        diag(ax,u.fd,u.ad,m,P[j+1]);ax.set(title=['锁点导数 / UI','固定锁点 B','总梯度 C'][j],xlabel='独立差分外推',ylabel='自动微分')
    save('implicit_gradient_validation gradient_validation')
    q=read('gradient_comparison').query("snr=='20'").sort_values('case')
    def byslot(ax,k,label):
        for j,(i,u) in enumerate(q.groupby('slot')):
            ax.plot(u.iteration,u[k],c=P[j],marker='o',lw=2,label=f'{i:03}')
        ax.set(xlabel='05 历史检查点 / 步',ylabel=label);ax.legend(ncol=4)
    ax=init('B 与 C 的梯度方向  ·  006 在第 5 步后明显分离')
    byslot(ax,'cos_B_C','梯度余弦');ax.set_ylim(.17,1.12)
    save('gradient_comparison')
    ax=init('锁点梯度的相对强度  ·  P1 / 20 dB')
    byslot(ax,'ratio','‖定时项‖ / ‖直接项‖');ax.axhline(1,c='#77919f',ls=':');ax.set_ylim(0,1.3)
    save('gradient_comparison')
    gc=read('gradient_components').query("snr=='20' and method=='C'")
    order=gc.parameter.unique()
    def mat(k):return gc.pivot(index='case',columns='parameter',values=k)[order]
    init('方向分量热图  ·  每行按自身最大绝对值归一化，P1 / 20 dB',1,3,7.5)
    labels=['W','L','RL','RS','CS','Ib','Lind']
    for ax,k,lab in zip(axes,['direct','timing','gradient'],['直接项 B','锁点项','总梯度 C']):
        t0=mat(k);ax.grid(False)
        im=ax.imshow(t0.values/t0.abs().max(axis=1).values[:,None],vmin=-1,vmax=1,cmap='RdBu_r',aspect='auto')
        ax.set_xticks(range(7),labels);ax.set_yticks(range(len(t0)),[x[3:].replace('_',' / ') for x in t0.index],fontsize=9)
        ax.set_title(lab)
    fig.colorbar(im,ax=list(axes),shrink=.65)
    save('gradient_components')
    f=read('one_step_comparison').query("cohort=='test'");main=f.query('scale==.01')
    ax=init('单步后 R2 的 MSE 降幅  ·  P2 / 20 dB，固定步长 0.01',h=5.25)
    for j,m in enumerate(M):
        x=main.query('method==@m').sort_values('case')
        ax.bar(np.arange(len(x))+.2*(j-1.5),x.percent,.2,label=names[j],color=P[j])
    ax.set_xticks(np.arange(len(x)),[c[3:].replace('_',' / ') for c in x.case],rotation=55,ha='right',fontsize=9)
    ax.axhline(0,color='#637989',lw=.8);ax.set_ylabel('相对起点的改善 / %');ax.legend(ncol=4,loc='lower right')
    save('one_step_comparison')
    ax=init('明确改善的位置数  ·  每组 23 点，拒绝和持平均不计改善')
    for j,m in enumerate(M):
        xx=[len(f[(f.method==m)&(f.scale==scale)&(f.result=='improved')]) for scale in [.001,.003,.01,0]]
        bars=ax.bar(np.arange(4)+.2*(j-1.5),xx,.195,label=names[j],color=P[j]);ax.bar_label(bars,padding=3)
    ax.set_xticks(range(4),['0.001','0.003','0.010','05 搜索']);ax.set_ylim(0,29);ax.set_ylabel('改善位置 / 个');ax.legend(ncol=4)
    save('one_step_comparison')
    x=read('case006_phase');u=read('case006_locks')
    init('006 的期望 MSE 与平均锁点  ·  P3 / 40401，20 dB',1,3,4.8)
    lks=['AG','R2','Hard','Soft']
    for ax,i in zip(axes,[5,10,50]):
        q0=x[x.step==i];rec=u[u.iteration==i].iloc[0]
        ax.plot(q0.tau,q0.expected,c='#526d7a')
        for j,k in enumerate(lks):
            t1=rec[k];ax.axvline(t1,color=P[j],ls=['--','-',':','-.'][j],lw=1.4,label=['R1-G','R2','Hard','Soft'][j])
            ax.scatter(t1,np.interp(t1,q0.tau,q0.expected),c=P[j],s=30)
        ax.set(title=f'第 {i} 步',xlabel='延迟 / UI',ylabel='期望 MSE',xlim=(1.53,1.83),ylim=(.04,.38))
        ax.legend(fontsize=8,ncol=2)
    save('case006_phase case006_locks')
    p=read('case006_pulse');b=read('case006_isi_decomposition').query("step in [5,10,50] and receiver in ['AG','R2']").sort_values(['step','receiver'])
    ax=init('006 的单符号响应及独立符号 MSE 分解  ·  P3 / 20 dB',1,2,5.05)
    for j,i in enumerate([5,10,50]):
        xx=p[p.step==i];ax.plot(xx.time,xx.value,color=P[j+1],label=f'第 {i} 步')
        rec=u[u.iteration==i].iloc[0]
        for name,mark in [('AG','x'),('R2','o')]:
            grid=rec[name]+np.arange(-2,4)
            ax.scatter(grid,np.interp(grid,xx.time,xx.value),color=P[j+1],marker=mark,s=28)
    ax.set(title='× 为 R1-G，圆点为 R2',xlabel='相对保持起点 / UI',ylabel='增益校准后的幅值',xlim=(-.6,5),ylim=(-.25,1.42))
    ax.legend(ncol=3,fontsize=9)
    ax=axes[1];base=np.zeros(len(b))
    for j,(k,lab) in enumerate(zip(['main_error','pre_isi','post_isi','noise'],['主符号误差','前游 ISI','后游 ISI','噪声'])):
        ax.bar(np.arange(len(b)),b[k],bottom=base,label=lab,color=P[j]);base+=b[k].values
    ax.set_xticks(range(len(b)),[f"{r.step} / "+('R1-G' if r.receiver=='AG' else 'R2') for r in b.itertuples()],rotation=32,ha='right')
    ax.set(ylabel='符号 MSE',ylim=(0,.23));ax.legend(ncol=2,fontsize=9)
    save('case006_pulse case006_isi_decomposition case006_locks')
    ax=init('006 的稳态延迟与参数变化  ·  05 历史轨迹，20 dB',1,2)
    for j,k in enumerate(lks):ax.plot(u.iteration,u[k],marker=['x','o','s','+'][j],ms=5,color=P[j],ls=['--','-',':','-.'][j],label='R1-G' if k=='AG' else k)
    ax.set(xlabel='检查点 / 步',ylabel='延迟 / UI',ylim=(1.59,1.81));ax.legend(ncol=2)
    for j,(k,m) in enumerate(zip(order,labels)):
        axes[1].plot(u.iteration,100*(u[k]/u[k].iloc[0]-1),marker='.',label=m)
    axes[1].set(xlabel='检查点 / 步',ylabel='相对初始参数变化 / %');axes[1].legend(ncol=3,fontsize=8)
    save('case006_locks')
    q=read('runtime_comparison');g=q.groupby('method')
    seq=['R1','Hard','Soft','R2',*M]
    ax=init('单进程预热后中位用时与峰值工作集  ·  CPU，九个代表点',1,2,4.6)
    for a0,w0,lab in [(ax,g.ms.median(),'耗时 / ms'),(axes[1],g.peak_MiB.max(),'峰值工作集 / MiB')]:
        bars=a0.barh(seq,w0.loc[seq],color=[P[0],P[2],P[3],P[4],*P[:4]])
        a0.bar_label(bars,fmt='%.1f',padding=3);a0.set_xlim(0,w0.max()*1.19);a0.invert_yaxis();a0.set_xlabel(lab)
    ax.set_title('R2 为 192 次，A 至 C 为完整一步',fontsize=11)
    axes[1].set_title('含解释器与依赖，独立进程',fontsize=11)
    save('runtime_comparison')
    init('006 的直接梯度与定时梯度  ·  P1 / 20 dB',1,3,4.7)
    for ax,i in zip(axes,[5,10,50]):
        row=gc[(gc.slot==6)&(gc.iteration==i)]
        for j,k in enumerate(['direct','timing','gradient']):
            ax.bar(np.arange(7)+(j-1)*.25,row[k],.24,color=P[j+1],label=['直接','定时','总计'][j])
        ax.set_xticks(range(7),labels);ax.axhline(0,color='#79949b',lw=.7);ax.set(title=f'第 {i} 步',ylabel='MSE 对归一化参数的导数',ylim=(-1.5,1.92));ax.legend(ncol=3,fontsize=8)
    save('gradient_components')
    q=read('gradient_direction_agreement').query("cohort=='test'")
    init('正负实际位移的 MSE 差  ·  20 dB，三种尺度合并',1,2,5.1)
    for ax,m,c in zip(axes,['B','C'],P[2:]):
        for k,g in q.groupby('h'):ax.scatter(g['prediction_'+m],g.actual,s=20,alpha=.68,label=str(k))
        ax.axhline(0,c='#8c9da5',lw=1);ax.axvline(0,c='#8c9da5',lw=1)
        ax.set(xlabel='梯度与实际位移差的内积',ylabel='R2 正侧 MSE − 负侧 MSE',title=m+'   预测与观测');ax.legend()
    save('gradient_direction_agreement')
    pd.DataFrame(charts).to_csv(out/'figure_sources.csv',index=False)
if __name__=='__main__':
    import sys
    plot(Path(__file__).parent,Path(sys.argv[1]))

