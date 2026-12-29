"""Standalone research figures from review tables only."""
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
C=['#186799','#008074','#9253a0','#d05420','#d19021','#3c5369','#669840','#a14058']
R=['R0','R1','R1-G','R2']
CA=['05_003_00','05_003_50','04C_004_50','05_004_50','05_005_15','05_005_50','05_006_10','05_006_50']
DB=['clean','25','20','15']
def sha(p):return sha256(p.read_bytes()).hexdigest()
def plot(v,out=None):
    folder=out or v
    (folder/'figures').mkdir(parents=True)
    font=next(s for s in ['Microsoft YaHei','Noto Sans CJK SC','PingFang SC','SimHei'] if s in {f.name for f in fm.fontManager.ttflist})
    mpl.rcParams.update({'font.family':[font,'DejaVu Sans'],'font.size':10.2,'axes.unicode_minus':False,'axes.titleweight':'bold','legend.frameon':False,
        'text.color':'#19384b','axes.labelcolor':'#163749','axes.titlecolor':'#163749','axes.edgecolor':'#bacbd5',
        'axes.axisbelow':True,'axes.grid':True,'grid.color':'#dfebef','axes.spines.top':False,'axes.spines.right':False})
    def read(k):return pd.read_csv(v/(k+'.csv'),float_precision='round_trip',low_memory=False,dtype={'snr':str,'design':str})
    idx=[];fig=axes=num=caption=None
    def start(n,title,shape=(1,1),size=(11,5)):
        nonlocal fig,axes,num,caption
        num=n;caption=title
        fig,ax=plt.subplots(*shape,figsize=size,squeeze=False,layout='constrained')
        axes=ax.ravel()
        fig.suptitle(f'{n:02d}   {title}',fontsize=15.5,fontweight='bold',x=.035,ha='left')
        return axes[0]
    def end(s):
        path=f'figures/fig{num:02d}.png'
        fig.savefig(folder/path,dpi=150,bbox_inches='tight',pad_inches=.16,facecolor='white')
        plt.close(fig)
        src=[k if '.' in k else k+'.csv' for k in s.split()]
        idx.append(dict(figure=num,title=caption,file=path,sha256=sha(folder/path),sources='|'.join(src),hashes='|'.join(sha(v/k) for k in src)))
    def box(x,y,w,h,text,i=0):
        a=axes[0]
        a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.03,rounding_size=.12',fc=C[i]+'12',ec=C[i],lw=1.5))
        a.text(x+w/2,y+h/2,text,ha='center',va='center',color=C[i],fontsize=11.5,fontweight='bold')
    def arrow(x,y,u,w):
        axes[0].add_patch(FancyArrowPatch((x,y),(u,w),arrowstyle='-|>',mutation_scale=16,color=C[5],lw=1.5))
    def diagram(n,name):
        a=start(n,name,size=(13.4,4.6))
        a.set(xlim=(0,14),ylim=(0,4.6));a.axis('off')
        return a
    a=diagram(1,'等效光接收链路  ·  两支路独立低通，CTLE 输入端相加')
    for y,label,name,i in [(3,'Gray PAM4\n矩形保持','信道低通\n20 GHz',0),(.6,'白高斯噪声\n448 GSa/s','独立整形\n20 GHz',1)]:
        box(.1,y,2,1,label,i);box(2.7,y,2,1,name,i)
        arrow(2.1,y+.5,2.7,y+.5);arrow(4.7,y+.5,5.55,2.3)
    box(5.5,1.9,.8,.8,'+',5)
    for j,(x,w,name,i) in enumerate([(6.9,2,'CTLE-IND\n历史差分 AC',0),(9.5,1.9,'固定增益\n采样时钟',3),(12,1.85,'判决与计分\n112 Gb/s',1)]):
        box(x,1.73,w,1.14,name,i);arrow(x-.57,2.3,x,2.3)
    a.text(7, .65,'56 GBd   /   8 SPS   /   20 GHz 二阶 Butterworth   /   零偏置',fontsize=11)
    end('resolved_config.json receiver_definition.md')
    a=diagram(2,'四种接收规则  ·  相位、增益与闭环信息边界')
    for i,(m,src,action,use) in enumerate(zip(R,['40401 校准码型']*3+['当前数据与边沿'],['1/8 UI 网格搜索','连续相位搜索','连续相位搜索','早晚投票与 PI 反馈'],['联合求增益，测试期固定','联合求增益，测试期固定','复用 R0 增益，测试期固定','复用 R0 增益，测试期跟踪'])):
        y=3.56-i*1.11
        box(.1,y,1.25,.8,m,i);box(2,y,2.65,.8,src,i);box(5.3,y,3.25,.8,action,i);box(9.2,y,4.6,.8,use,i)
        for x in [1.38,4.68,8.58]:arrow(x,y+.4,x+.6,y+.4)
    end('receiver_definition.md')
    a=diagram(3,'R2 闭环  ·  16 UI 解串，整块延迟，64 级相位控制')
    for x,w,label,i in [(.1,2.45,'本地时钟\n自由运行',5),(3.2,2.9,'采样器\n数据与中间边沿',0),(6.75,2.8,'PAM4 判决\n对称过零筛选',1),(10.2,3.45,'Alexander 型鉴相\n16 UI 早晚票累加',1)]:
        box(x,2.82,w,1.22,label,i)
        if x>1:arrow(x-.64,3.43,x,3.43)
    for x,w,label,i in [(10.2,3.45,'额外延迟一块\n净票数 / 16',2),(6.75,2.8,'比例积分滤波\n限幅 ±450 ppm',3),(3.2,2.9,'相位累加与量化\n控制码 mod 64',3)]:box(x,.4,w,1.22,label,i)
    arrow(11.9,2.8,11.9,1.65);arrow(10.2,1,9.56,1);arrow(6.75,1,6.11,1);arrow(4.65,1.63,4.65,2.8)
    a.text(1.3,.95,'发送真值仅在\n环外计分',ha='center',va='center')
    end('cdr_configuration.json cdr_model_definition.md')
    start(4,'理想上升沿  ·  边沿样点同旧判决为 Early，同新判决为 Late',(1,2),(12,4.6))
    x=np.linspace(-.86,.86,400)
    def edge(t):return 3*np.sin(np.pi*np.clip(t/.75,-.5,.5))
    for ax,delay,name in zip(axes,[-.13,.13],['偏早　+1，延后采样','偏晚　−1，提前采样']):
        ax.plot(x,edge(x),c=C[0],lw=2);ax.axvline(0,ls=':',c=C[5]);ax.axhline(0,c=C[5],lw=.7)
        for dt,txt,i in [(-.5,'旧数据',1),(0,'边沿',3),(.5,'新数据',1)]:
            u=dt+delay;ax.scatter(u,edge(u),color=C[i],s=60,zorder=3)
            ax.annotate(txt,(u,edge(u)),xytext=(6,8),textcoords='offset points',color=C[i])
        ax.set(xlabel='相对于过零点的时间 / UI',ylabel='归一化幅度',title=name,ylim=(-4,4.5))
    end('cdr_model_definition.md')
    ax=start(5,'PAM4 跳变  ·  行为旧数据，列为新数据',(1,1),(8.8,5.2))
    lv=[-3,-1,1,3]
    mat=np.array([[2 if a==-b else 1 if a*b<0 else 0 for b in lv] for a in lv])
    ax.imshow(mat,cmap=mpl.colors.ListedColormap(['#edf3f6','#fce7ce','#007968']),aspect='auto')
    ax.grid(False);ax.set(xticks=range(4),xticklabels=lv,yticks=range(4),yticklabels=lv,xlabel='当前判决',ylabel='前一判决')
    for (i,j),u in np.ndenumerate(mat):ax.text(j,i,['无跨零','非对称，弃权','有效投票'][u],ha='center',va='center',color='white' if u==2 else '#15384d')
    end('cdr_model_definition.md controller_tests')
    iv=read('interpolation_validation')
    ax=start(6,'32 抽头分数延迟与独立频移之差  ·  八个代表点及单频、多频激励')
    for j,k in enumerate(['sin','multi','clean','noisy']):
        g=iv[iv.signal==k].groupby('delay').rms_rel.max()
        ax.scatter(np.arange(len(g)),g,c=C[j],label=['正弦','多频','AC 无噪声','AC 20 dB'][j],s=25)
    ax.axhline(1e-4,c=C[3],ls='--',label='验收界')
    ax.set(yscale='log',ylabel='最大相对 RMS 误差',xlabel='采样偏移 / UI',xticks=range(len(g)),xticklabels=[f'{b:g}' if abs(b-.125)>1e-5 else f'{b:.7f}' for b in g.index])
    ax.tick_params(axis='x',rotation=35);ax.legend(ncol=5,fontsize=9,loc='lower center')
    end('interpolation_validation')
    scan=read('phase_scan');cal=read('phase_calibration')
    def curve(ax,k,full):
        g=scan[scan.case==k]
        p=cal[cal.case==k].set_index('receiver')
        ax.plot(g.delay,g.cost,c=C[1],lw=2,label='联合损失')
        ax.plot(g.delay,g.fixed,c=C[2],lw=1.3,ls='--',label='固定增益')
        for j,mode in enumerate(R[:3]):
            row=p.loc[mode];ax.scatter(row.time,row.cal_mse,c=C[j],s=45,marker=['s','o','x'][j],label=mode,zorder=4)
        if not full:ax.set(xlim=(1.12,1.31),ylim=(.005,.062))
        else:ax.set(yscale='log',xlim=(0,9))
        ax.set(xlabel='总延迟 / UI',ylabel='40401 校准 MSE',title=k.replace('_',' / '));ax.legend(ncol=2,fontsize=8)
    start(7,'R0 和连续搜索  ·  独立校准，合法窗口 0–9 UI',(1,2),(12,4.8))
    for ax,k in zip(axes,[CA[0],CA[3]]):curve(ax,k,True)
    end('phase_scan phase_calibration')
    start(8,'003 适应离散网格  ·  相同刻度观察两个局部极小值',(1,2),(12,4.8))
    for ax,k in zip(axes,CA[:2]):curve(ax,k,False)
    end('phase_scan phase_calibration')
    sc=read('cdr_scurve')
    for n,keys,title,size,shape in [(9,['ideal'],'理想有限过渡时间 PAM4  ·  鉴相特性',(10.5,4.6),(1,1)),(10,CA,'八个代表点  ·  开环鉴相曲线与固定增益最小 MSE 相位',(14,10),(4,2))]:
        start(n,title,shape,size)
        for ax,k in zip(axes,keys):
            for j,(s,f) in enumerate([('clean',True),('20',True),('20',False)]):
                g=sc[(sc.case==k)&(sc.snr==s)&(sc.filtered==f)].groupby('phase').error.mean()
                ax.plot(g.index,g.values,c=C[[0,3,5][j]],ls='--' if not f else '-',lw=1.6 if f else 1.1,label=['干净','20 dB','20 dB 全跨零'][j])
            ax.axhline(0,c='#567',lw=.7)
            ax.axvline(.5 if k=='ideal' else cal[(cal.case==k)&(cal.receiver=='R1-G')].phase.item(),ls=':',color=C[1],label='中心或 R1-G')
            ax.set(xlim=(0,1),ylim=(-.53,.53),title=k.replace('_',' / '),xlabel='相位 / UI',ylabel='平均净票 / UI')
            if ax==axes[0]:ax.legend(fontsize=8,ncol=4,loc='upper center')
        end('cdr_scurve phase_calibration')
    traces=read('clock_traces')
    def trace(k):return traces[(traces.case==k)&(traces.snr=='20')]
    start(11,'八种初相的捕获  ·  20 dB，0 ppm，62011，第 0 次噪声',(2,2),(12,7.3))
    for ax,k in zip(axes,CA[1::2]):
        t=trace(k)
        for j,(init,g) in enumerate(t[(t.ppm==0)&(t.ui<8192)].groupby('initial')):
            ax.plot(g.ui,g.residual+init,color=C[j],lw=1,label=f'{init:g}')
        ax.set(title=k.replace('_',' / '),xlabel='经过时间 / UI',ylabel='展开采样相位 / UI')
        if ax==axes[0]:ax.legend(ncol=4,fontsize=8)
    end('clock_traces')
    start(12,'05 / 006 / 50  ·  20 dB，0 ppm，初相 0，62011，第 0 次',(2,1),(11,6))
    g=trace(CA[-1]).query("initial==0 and ppm==0 and ui<8192")
    axes[0].plot(g.ui,g.freq*1e6,c=C[0]);axes[0].set(ylabel='积分状态 / ppm')
    axes[1].step(g.ui,g.code,c=C[3],where='post');axes[1].set(xlabel='经过时间 / UI',ylabel='相位码',ylim=(-1,65))
    end('clock_traces')

    start(13,'05 / 004 / 50  ·  20 dB，初相 0，时钟频偏产生持续漂移',(1,2),(12,4.6))
    for j,(ppm,g) in enumerate(trace(CA[3]).query('initial==0 and ppm!=0').groupby('ppm')):
        axes[0].plot(g.ui/1000,g.free,c=C[j],label=f'{ppm:+d} ppm')
        axes[1].plot(g.ui/1000,g.residual,c=C[j],lw=.8)
    for ax,name in zip(axes,['关闭反馈，理论漂移已独立验证','开启反馈，展开后减自由标称时间']):
        ax.set(xlabel='经过时间 / 千 UI',ylabel='累积时间误差 / UI',title=name)
    axes[0].legend(fontsize=9);end('clock_traces open_loop')
    lock=read('cdr_lock_summary');long=read('cdr_acquisition')
    start(14,'八个代表点  ·  零频偏长测，首次报锁与完整验收',(1,2),(12,4.8))
    g=long.groupby('snr').first_lock
    axes[0].boxplot([g.get_group(s) for s in DB],tick_labels=['∞',25,20,15],showmeans=True)
    axes[0].set(ylabel='首次报锁 / UI',xlabel='输入 SNR / dB',title='内部判据')
    a=long.groupby('snr').lock.agg(['size','sum']).loc[DB]
    axes[1].scatter(range(4),100*a['sum']/a['size'],c=C[:4],s=64)
    for j,u in enumerate(a.to_numpy()):axes[1].text(j,100*u[1]/u[0]-.014,f'{int(u[1])}/{int(u[0])}',ha='center')
    axes[1].set(xticks=range(4),xticklabels=['∞',25,20,15],xlabel='输入 SNR / dB',ylabel='成功率 / %',ylim=(99.88,100.03),xlim=(-.6,3.6),title='锁定成功率，纵轴局部放大')
    end('cdr_acquisition')
    start(15,'稳态平均锁点与去趋势抖动  ·  20 dB，0 ppm 长测',(1,2),(13,5))
    for ax,field,name in zip(axes,['phase_delta','jitter'],['相对 R1-G 的锁点偏差 / UI','单次去趋势 RMS / UI']):
        ax.boxplot([long[(long.case==k)&(long.snr=='20')][field] for k in CA],tick_labels=CA,showfliers=True,flierprops=dict(markersize=2))
        ax.tick_params(axis='x',rotation=45);ax.set(ylabel=name)
    end('cdr_acquisition')
    comm=read('communication_metrics').query("cohort=='test' and snr!='10'")
    ep=comm[(comm.iteration==50)&(comm.design=='05')]
    for num,field,title in [(16,'mse','稳态 MSE'),(17,'ber','观测 BER，零误码只在表中列出')]:
        start(num,'05 六终点  ·  '+title+'，0 ppm，正式组',(2,2),(12,7))
        for ax,s in zip(axes,DB):
            for j,rec in enumerate(R):
                u=ep[(ep.receiver==rec)&(ep.snr==s)].sort_values('slot')
                ax.scatter(u.slot+(j-1.5)*.12,u[field].where(u[field]>0),color=C[j],label=rec,s=30)
            if field=='ber' and s=='clean':
                ax.text(.5,.55,'各路均未观察到错误\n静态各 0 / 98,304 bits\nR2 各 0 / 786,432 bits',ha='center',transform=ax.transAxes)
                ax.set_yticks([])
            else:ax.set_yscale('log')
            ax.set(title='无噪声' if s=='clean' else s+' dB',ylabel=field.upper(),xticks=range(1,7),xticklabels=[f'{i:03d}' for i in range(1,7)],xlim=(.5,6.5))
            if ax==axes[0]:ax.legend(ncol=4,fontsize=8)
        end('communication_metrics')
    start(18,'003  ·  历史已验位置，20 dB，0 ppm，正式组',(1,2),(12,4.8))
    for ax,arm in zip(axes,['04C','05']):
        u=comm[(comm.design==arm)&(comm.slot==3)&(comm.snr=='20')]
        for j,rec in enumerate(R):
            g=u[u.receiver==rec].sort_values('iteration')
            ax.plot(g.iteration,g.mse,marker='o',ms=4,label=rec,c=C[j])
        ax.set(xlabel='历史优化步数',ylabel='稳态 MSE',title=arm);ax.legend(ncol=2,fontsize=9)
    end('communication_metrics')
    start(19,'004 终点配对复测  ·  20 dB，32 次噪声，0 ppm，正式组',(1,2),(12,4.6))
    e=read('extended_comparison').query("slot==4 and iteration==50 and snr=='20'")
    for i,arm in enumerate(['04C','05']):
        u=e[e.design==arm].set_index('receiver').loc[R]
        axes[0].errorbar(np.arange(4)+.09*(2*i-1),u.mse,yerr=u.mse_half95,c=C[i*3],fmt='o',capsize=4,label=arm)
        axes[1].bar(np.arange(4)+.18*(2*i-1),u.ber*1e6,width=.34,color=C[i*3],label=arm)
    for ax,label in zip(axes,['MSE ± 95% 区间','每百万 bit 观测错误数']):
        ax.set(xticks=range(4),xticklabels=R,ylabel=label);ax.legend()
    end('extended_comparison')
    start(20,'005  ·  R2 在历史 AC 点的稳态表现，20 dB，0 ppm，正式组',(1,2),(12,4.7))
    for ax,k in zip(axes,['mse','ber']):
        for j,arm in enumerate(['04C','05']):
            g=comm[(comm.slot==5)&(comm.design==arm)&(comm.receiver=='R2')&(comm.snr=='20')].sort_values('iteration')
            ax.plot(g.iteration,g[k],'-o',ms=5,c=C[j*3],label=arm)
        ax.set(xlabel='历史优化步数',ylabel=k.upper());ax.legend()
        if k=='ber':ax.set_yscale('log')
    end('communication_metrics')
    start(21,'05 / 006  ·  固定、平均和动态相位回放，20 dB，正式组',(1,2),(12.5,4.8))
    g=read('timing_replay').query("cohort=='test' and snr=='20' and case.str.startswith('05')",engine='python').sort_values('case')
    step=[int(k[-2:]) for k in g.case]
    for j,(field,title) in enumerate([('fixed_noisy','R1-G'),('mean_noisy','固定平均锁点'),('mse','动态 R2'),('dynamic_clean','回放到干净信号')]):
        axes[0].plot(step,g[field],'-o',ms=4,c=C[j],label=title)
    axes[0].legend(fontsize=8);axes[0].set(ylabel='稳态 MSE',xlabel='历史优化步数')
    for j,(field,title) in enumerate([('phase_delta','平均偏差绝对值'),('jitter','去趋势 RMS 抖动')]):
        axes[1].plot(step,g[field].abs(),'-o',c=C[j],label=title)
    axes[1].set(xlabel='历史优化步数',ylabel='时间 / UI');axes[1].legend(fontsize=9)
    end('timing_replay')
    start(22,'003–006 的最佳已验步数  ·  按稳态 MSE，正式组',(1,2),(13,6.6))
    for ax,arm in zip(axes,['04C','05']):
        g=comm[(comm.slot>=3)&(comm.design==arm)]
        labels=[(s,k) for s in DB for k in R]
        arr=np.array([[g[(g.snr==s)&(g.receiver==k)&(g.slot==i)].nsmallest(1,'mse').iteration.item() for i in range(3,7)] for s,k in labels])
        ax.grid(False);ax.imshow(arr,cmap='YlGnBu',aspect='auto',vmin=0,vmax=50)
        for (i,j),a in np.ndenumerate(arr):ax.text(j,i,str(a),ha='center',va='center',color='white' if a>=30 else '#12384b')
        ax.set(yticks=range(16),yticklabels=[('∞' if s=='clean' else s)+' dB   '+k for s,k in labels],xticks=range(4),xticklabels=['003','004','005','006'],title=arm)
    end('communication_metrics')
    start(23,'两代共 12 个终点  ·  20 dB，0 ppm，正式组，数值为 MSE 名次',size=(10.8,5.9))
    ax=axes[0];g=comm[(comm.iteration==50)&(comm.snr=='20')].pivot(index='case',columns='receiver',values='mse')[R].rank()
    ax.grid(False);ax.imshow(g,cmap='Blues_r',aspect='auto',vmin=1,vmax=12)
    for (i,j),a in np.ndenumerate(g.to_numpy()):ax.text(j,i,str(int(a)),ha='center',va='center',color='white' if a<6 else '#12384b',fontweight='bold')
    ax.set(yticks=range(12),yticklabels=g.index,xticks=range(4),xticklabels=R)
    end('communication_metrics')
    start(24,'发送参考与恢复时钟折叠  ·  20 dB，62011，第 0 次，初相 0，橙点为实际采样',(3,2),(12.4,9.5))
    t=read('eye_source')
    for i,key in enumerate([CA[0],CA[3],CA[-1]]):
        for j,mode in enumerate(['TX','CDR']):
            ax=axes[i*2+j]
            z=t[(t.case==key)&(t.fold==mode)]
            for _,g in z.groupby('idx'):
                ax.plot(g.offset,g.value,color=C[0],alpha=.18,lw=.75)
            p=z[z.offset==0];ax.scatter(p.actual_offset,p['sample'],s=6,c=C[3],alpha=.6,zorder=3)
            for y in [-2,0,2]:ax.axhline(y,c='#557',ls=':',lw=.8)
            ax.set(title=key.replace('_',' / ')+('　发送参考' if not j else '　恢复时钟'),xlabel='相对'+('发送整数边界' if not j else '每次实际采样')+' / UI',ylabel='归一化幅度',xlim=(-1,1),ylim=(-4.5,4.5))
    end('eye_source')
    start(25,'内部提前报锁后撤销  ·  05 / 003 / 50，15 dB，0 ppm，62012，重复 3，初相 0.75',(2,1),(11,6))
    u=read('alarm_trajectories').query("panel=='acquisition' and case=='05_003_50' and ui<8400")
    axes[0].plot(u.ui,u.offset,c=C[0])
    axes[0].axhspan(-.1,.1,color=C[1],alpha=.12);axes[0].set(ylabel='相对稳态锁点 / UI')
    axes[1].step(u.ui+16,u.locked,where='post',c=C[3],lw=2)
    axes[1].set(yticks=[0,1],yticklabels=['未锁','已锁'],xlabel='启动后时间 / UI',ylabel='内部状态',ylim=(-.1,1.1))
    end('alarm_trajectories alarm_windows')
    assert len(idx)==25
    pd.DataFrame(idx).to_csv(folder/'figure_sources.csv',index=False)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True,type=Path)
    plot(Path(__file__).resolve().parent,p.parse_args().output)

