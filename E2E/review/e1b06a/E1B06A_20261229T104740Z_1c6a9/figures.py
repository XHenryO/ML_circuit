"""Render from the review CSV tables without running experiments."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import MaxNLocator
COL=['#17629a','#d65424','#008771','#7757a1','#a17918','#714038']
ARM={'04C':COL[0],'05':COL[1]}
MARK={'04C':'o','05':'D'}
DB=['10','15','20','25','30','35','clean']
LABELS=DB[:-1]+['∞']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def plot(v,output=None):
    dest=output or v
    folder=dest/'figures';folder.mkdir(parents=True)
    font=next((s for s in ['Microsoft YaHei','Noto Sans CJK SC','PingFang SC','SimHei'] if s in {f.name for f in fm.fontManager.ttflist}),'DejaVu Sans')
    mpl.rcParams.update({'font.family':[font,'DejaVu Sans'],'font.size':10.5,'axes.unicode_minus':False,'axes.titleweight':'bold',
       'text.color':'#17364d','axes.labelcolor':'#17364d','axes.titlecolor':'#17364d','axes.edgecolor':'#c6d5e0','axes.axisbelow':True,
       'grid.color':'#dbe6eb','grid.linewidth':.7,'axes.grid':True,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False})
    idx=[]
    def read(k):return pd.read_csv(v/(k+'.csv'),float_precision='round_trip',low_memory=False,dtype={'snr':str,'design':str})
    def start(n,title,shape=(1,1),size=(10.8,4.8)):
        nonlocal fig,axes,num,tag
        num=n;tag=title
        fig,ax=plt.subplots(*shape,figsize=size,squeeze=False,layout='constrained');axes=ax.ravel()
        fig.suptitle(f'{n:02d}   {title}',fontsize=16,fontweight='bold',x=.04,ha='left')
        return axes[0]
    fig=axes=tag=num=None
    def end(data):
        name=f'fig{num:02d}.png'
        fig.savefig(folder/name,dpi=155,bbox_inches='tight',facecolor='white',pad_inches=.18)
        plt.close(fig)
        paths=[k+'.csv' for k in data.split()]
        idx.append(dict(figure=num,title=tag,file='figures/'+name,sha256=sha(folder/name),data='|'.join(paths),
            digests='|'.join(sha(v/k) for k in paths)))
    def snr(ax):
        ax.set_xticks(range(7),LABELS);ax.set_xlabel('输入 SNR / dB')
    def points(ax,g,y,arm):
        ax.scatter(g.iteration,g[y],s=45 if arm=='04C' else 28,fc='white' if arm=='04C' else ARM[arm],ec=ARM[arm],marker=MARK[arm],lw=1.4,label=arm+' AC',zorder=4)
    def pair(ax,g,y,unit,log=False):
        for arm in ARM:
            t=g[g.design==arm].set_index('snr').loc[DB]
            a=t[y].to_numpy()
            if log:a=np.where(a>0,a,np.nan)
            ax.plot(range(7),a,color=ARM[arm],marker=MARK[arm],ms=4,lw=1.7,label=arm)
        if log:ax.set_yscale('log')
        ax.set_ylabel(unit);snr(ax)
    noise=read('noise_example').iloc[:360]
    for n,k,title in [(1,'white','离散白高斯激励  ·  448 GHz'),(2,'filtered','20 GHz 二阶低通后的前端有色噪声')]:
        ax=start(n,title)
        ax.plot(noise.ps,noise[k],lw=1.15,color=COL[n-1])
        ax.set(xlabel='时间 / ps',ylabel='标准化幅度')
        end('noise_example')
    for n,k,title,x,y,t0,u0,u1 in [(3,'noise_histogram','滤波噪声的边缘概率密度','z','density','normal','标准化幅度','概率密度'),
                   (4,'noise_autocorrelation','噪声自相关与理论值','ps','empirical','theory','时间差 / ps','归一化自相关')]:
        ax=start(n,title)
        g=read(k).query("band=='P3'")
        ax.plot(g[x],g[t0],c=COL[0],lw=2,label='理论')
        ax.scatter(g[x],g[y],s=17,c=COL[1],label='288 组实现')
        ax.set(xlabel=u0,ylabel=u1);ax.legend()
        end(k)
    g=read('noise_psd_validation').query("band=='P3' and f_GHz<100")
    for n,title in [(5,'白噪声与滤波噪声的单边功率谱'),(6,'P3 理论功率谱与实测均值')]:
        ax=start(n,title)
        ax.plot(g.f_GHz,g.white_psd if n==5 else g.theory_psd,c=COL[0],label='标准白噪声' if n==5 else '理论滤波谱',lw=2)
        ax.scatter(g.f_GHz,g.shaped_psd,s=12,c=COL[1],label='实测滤波谱')
        ax.set(yscale='log',xlabel='频率 / GHz',ylabel='单边 PSD / 归一化量² Hz⁻¹');ax.legend()
        end('noise_psd_validation')
    ax=start(7,'输入 SNR 的随机偏差  ·  288 次实现')
    sn=read('snr_validation')
    for i,band in enumerate(['P1','P3']):
        s=sn[sn.band==band]
        arr=[s[s.snr==k].measured_snr-float(k) for k in DB[:-1]]
        ax.errorbar(np.arange(6)+(i-.5)*.12,[w.mean() for w in arr],yerr=[w.std() for w in arr],capsize=5,label=band+' 均值 ± 1 SD',fmt='o',c=COL[i])
    ax.axhline(0,lw=.9,c='gray');ax.set_xticks(range(6),DB[:-1]);ax.set(xlabel='目标输入 SNR / dB',ylabel='实测减目标 / dB');ax.legend(ncol=2)
    end('snr_validation')
    val=read('analytical_vs_monte_carlo').query("rx=='RX0' and snr!='clean'")
    for n,title,k,j,unit in [(8,'CTLE 输出噪声功率','output_var','output_ms','归一化量²'),(9,'接收机判决 MSE','expected','mc_mse','MSE'),
              (10,'条件 BER 与随机判决  ·  仅显示实际观测到错误的点','ber_theory','mc_ber','BER')]:
        ax=start(n,title+'  ·  解析与 MC')
        g=val[val[j]>0]
        for i,(path,s) in enumerate(g.groupby('path')):
            ax.scatter(s[k],s[j],s=14,alpha=.55,color=COL[i],label=path)
        lim=[g[[j,k]].min().min(),g[[j,k]].max().max()]
        ax.plot(lim,lim,ls='--',lw=1,c='#324252',label='一致线')
        ax.set(xscale='log',yscale='log',xlabel='解析 '+unit,ylabel='Monte Carlo '+unit);ax.legend()
        end('analytical_vs_monte_carlo')
    t=read('communication_metrics').query("cohort=='test' and rx=='RX0'")
    ref=t[t.path=='P3']
    f=ref[ref.iteration==50]
    m=read('snr_sensitivity').query("cohort=='test' and rx=='RX0' and group=='Full'").set_index('snr').loc[DB]
    ax=start(11,'六路终点平均期望 MSE  ·  P3 / RX0')
    for (arm,color),k in zip(ARM.items(),['old','new']):ax.plot(range(7),m[k],marker=MARK[arm],lw=2,c=color,label=arm)
    snr(ax);ax.set_ylabel('期望 MSE');ax.legend()
    end('snr_sensitivity')
    for n,title,k,unit in [(12,'六路终点期望 MSE','expected','期望 MSE'),(13,'条件 BER  ·  点为模型概率，零值留空','ber_theory','条件 BER'),
          (14,'含噪最小眼高  ·  相邻 1% 与 99% 分位差','noisy_eh','眼高 / 符号单位'),(15,'含噪最小眼宽  ·  8 SPS 离散定义','noisy_ew','眼宽 / UI')]:
        start(n,title+'  ·  P3 / RX0',(2,3),(14,7.3))
        for i,ax in enumerate(axes,1):
            pair(ax,f[f.slot==i],k,unit,k=='ber_theory')
            ax.set_title(f'{i:03d}')
            if i==1:ax.legend()
        end('communication_metrics')
    ax=start(16,'05 相对 04C 的终点 MSE 降幅')
    for i,g in read('paired_04c_05_comparison').query("iteration==50 and rx=='RX0' and cohort=='test'").groupby('slot'):
        ax.plot(range(7),g.set_index('snr').loc[DB].gain_pct,color=COL[i-1],lw=1.5,marker='o',ms=4,label=f'{i:03d}')
    ax.plot(range(7),m.pct,c='#19384a',lw=2.4,ls='--',label='均值降幅')
    ax.axhline(0,c='#526272',lw=.8);snr(ax);ax.set_ylabel('降幅 / %');ax.legend(ncol=2,loc='upper left',fontsize=9)
    end('paired_04c_05_comparison snr_sensitivity')
    for n,title in [(17,'终点 MSE 排名  ·  数字越小越好'),(18,'最佳已验步数  ·  各电路仅比较其真实检查点')]:
        start(n,title,(1,2),(12,5.3))
        for ax,arm in zip(axes,ARM):
            if n==17:arr=f[f.design==arm].pivot(index='slot',columns='snr',values='expected')[DB].rank()
            else:
                a=read('best_checkpoint_by_snr').query("rx=='RX0' and cohort=='test'")
                arr=a[a.design==arm].pivot(index='slot',columns='snr',values='best')[DB]
            ax.grid(False);ax.imshow(arr,cmap='Blues_r' if n==17 else 'YlGnBu',aspect='auto',vmin=1 if n==17 else 0,vmax=6 if n==17 else 50)
            for (i,j),v0 in np.ndenumerate(arr.to_numpy()):
                ax.text(j,i,str(int(v0)),color='white' if (v0<=3 if n==17 else v0>=30) else '#183453',ha='center',va='center',fontweight='bold')
            snr(ax);ax.set_yticks(range(6),[f'{i:03d}' for i in range(1,7)]);ax.set_title(arm)
        end('communication_metrics' if n==17 else 'best_checkpoint_by_snr')
    def history(n,arm):
        if not (v/'trajectory_p1.csv').is_file():
            print(f'Skipping figure {n} (local full trajectory omitted)')
            return
        pred=read('trajectory_p1').query("cohort=='test' and rx=='RX0' and design==@arm")
        start(n,arm+' 历史轨迹  ·  P1 连续曲线，P3 仅标记已验点',(2,3),(14,7.6))
        for i,ax in enumerate(axes,1):
            for j,s in enumerate(['clean','35','30','25','20','15','10']):
                g=pred[(pred.slot==i)&(pred.snr==s)].sort_values('iteration')
                w=ref[(ref.design==arm)&(ref.slot==i)&(ref.snr==s)]
                color=(COL+['#3b486c'])[j]
                ax.plot(g.iteration,g.expected,c=color,label='无噪声' if s=='clean' else s+' dB')
                ax.scatter(w.iteration,w.expected,c=color,s=22,edgecolor='white',lw=.4,zorder=3)
            ax.set(xlabel='历史优化步数',ylabel='期望 MSE',title=f'{i:03d}',yscale='log')
            if i==1:ax.legend(fontsize=8,ncol=2)
        end('communication_metrics trajectory_p1')
    history(19,'05')
    start(20,'001 与 002  ·  区分原始输出与校正后噪声',(2,2),(11.7,7))
    for i in [1,2]:
        for j,k in enumerate(['output_var','noise_mse']):
            ax=axes[2*(i-1)+j]
            g=f[(f.slot==i)&(f.snr!='clean')]
            for arm in ARM:
                z=g[g.design==arm].set_index('snr').loc[DB[:-1]]
                ax.plot(range(6),z[k],color=ARM[arm],marker=MARK[arm],label=arm)
            ax.set_xticks(range(6),DB[:-1]);ax.set(title=f'{i:03d}',yscale='log',xlabel='输入 SNR / dB',ylabel='输出噪声功率 / 归一化量²' if not j else '增益校正后噪声 MSE')
            ax.legend()
    end('communication_metrics')

    start(21,'003 采样时刻敏感性  ·  各分支以 40401 固定零噪声增益',(1,2),(12,4.8))
    a=read('timing_sensitivity').query('iteration==50')
    for ax,arm in zip(axes,ARM):
        for j,(time,g) in enumerate(a[a.design==arm].groupby('time')):
            ax.plot(range(7),g.set_index('snr').loc[DB].cal_expected,marker='o',color=COL[j],label=f'{time:.3f} UI')
        ax.set_title(arm);ax.set_ylabel('期望校准 MSE');snr(ax);ax.legend()
    end('timing_sensitivity')
    start(22,'004 与 006  ·  05 终点 P3 / RX0',(2,2),(12,7.4))
    for ax,k,title in zip(axes,['expected','ber_theory','noisy_eh','noisy_ew'],['期望 MSE','条件 BER','最小眼高 / 符号单位','最小眼宽 / UI']):
        for i,c0 in [(4,COL[0]),(6,COL[1])]:
            g=f[(f.design=='05')&(f.slot==i)].set_index('snr').loc[DB]
            ax.plot(range(7),g[k].where(g[k]>0) if k=='ber_theory' else g[k],c=c0,marker='o',label=f'{i:03d}')
        if k in ['expected','ber_theory']:ax.set_yscale('log')
        ax.set_ylabel(title);snr(ax);ax.legend()
    end('communication_metrics')
    start(23,'005 全部 AC 检查点  ·  相同接收规则',(2,3),(13.8,7.4))
    for ax,s in zip(axes,['clean','30','25','20','15','10']):
        for arm in ARM:points(ax,ref[(ref.slot==5)&(ref.design==arm)&(ref.snr==s)],'expected',arm)
        ax.set(title='无噪声' if s=='clean' else s+' dB',xlabel='历史步数',ylabel='期望 MSE')
        if s=='clean':ax.legend()
    end('communication_metrics')
    for n,k,title,unit in [(24,'isi','ISI 与校正后等效噪声','无噪声 ISI'),(25,'peaking_db','峰化增益与校正后等效噪声','峰化增益 / dB')]:
        start(n,title+'  ·  P3 / RX0',(1,2),(12,5.1))
        for ax,arm in zip(axes,ARM):
            for i in range(1,7):
                g=ref[(ref.slot==i)&(ref.design==arm)&(ref.snr=='20')]
                ax.scatter(g[k],g.enhancement,color=COL[i-1],s=24,label=f'{i:03d}',alpha=.85)
                q=g[g.iteration==50]
                ax.scatter(q[k],q.enhancement,ec=COL[i-1],s=88,fc='none',lw=1.2)
            if n==24:ax.set_xscale('log')
            ax.set(xlabel=unit,ylabel='校正后 / 输入噪声功率比',title=arm+'　空心圈标终点');ax.legend(ncol=2,fontsize=8)
        end('communication_metrics')
    start(26,'20 dB 前端噪声谱  ·  05 终点 P3',(1,2),(12,4.7))
    a=read('output_psd').query("design=='05' and f_GHz<100")
    for ax,slots in zip(axes,[[1,2,3],[4,5,6]]):
        for i in slots:
            g=a[a.slot==i]
            ax.plot(g.f_GHz,g.output_psd,c=COL[i-1],label=f'{i:03d} 输出')
        ax.plot(g.f_GHz,g.input_psd,ls='--',c='#273644',label='共同输入')
        ax.set(yscale='log',ylabel='PSD / 归一化量² Hz⁻¹',xlabel='频率 / GHz');ax.legend()
    end('output_psd')
    eye=read('eye_source')
    for n,title,panels in [(27,'05 终点 P3 离线眼图',[('05',i,s) for i in [4,6] for s in ['clean','30','20','15']]),
         (28,'两代终点 P3 离线眼图  ·  20 dB',[(arm,i,'20') for arm in ARM for i in [1,2,5,6]])]:
        start(n,title+'  ·  40511，第 0 次重复',(2,4),(15,6.8))
        for ax,(arm,i,s) in zip(axes,panels):
            y=eye[(eye.slot==i)&(eye.design==arm)&(eye.snr==s)].corrected.values
            seg=np.lib.stride_tricks.sliding_window_view(y,17)[::8].T
            ax.plot(np.arange(-8,9)/8,seg,color=ARM[arm],alpha=.19,lw=.7)
            for th in [-2,0,2]:ax.axhline(th,c='#667c90',lw=.8,ls=':')
            ax.axvline(0,c='#34766f',lw=1,ls='--')
            ax.set(title=f'{arm} / {i:03d}  '+('无噪声' if s=='clean' else s+' dB'),xlabel='相对判决时刻 / UI',ylabel='符号单位',ylim=(-5.5,5.5))
            assert abs(seg).max()<=5.5
        end('eye_source')
    start(29,'三条路径的 CTLE 输出噪声功率  ·  20 dB 终点',(1,2),(12,5))
    for ax,arm in zip(axes,ARM):
        for j,path in enumerate(['P1','P2','P3']):
            g=t[(t.snr=='20')&(t.design==arm)&(t.iteration==50)&(t.path==path)]
            ax.scatter(g.slot+(j-1)*.16,g.output_var,marker=['o','s','D'][j],c=COL[j],s=36,label=path)
        ax.set(yscale='log',xlabel='电路',ylabel='输出噪声功率 / 归一化量²',title=arm);ax.legend()
    end('communication_metrics')
    start(30,'MSE 的路径间绝对误差  ·  各路 46 个已验位置的描述性平均',(1,2),(12,4.8))
    a=read('surrogate_noise_accuracy').query("rx=='RX0' and cohort=='test'")
    for ax,arm in zip(axes,ARM):
        for j,k in enumerate(['12','23','13']):
            g=a[a.design==arm].groupby('snr')['expected_'+k].apply(lambda x:x.abs().mean()).loc[DB]
            ax.plot(range(7),g,c=COL[j],marker='o',label='P'+k[0]+' − P'+k[1])
        ax.set_ylabel('MSE 平均绝对差');snr(ax);ax.set_title(arm);ax.legend()
    end('surrogate_noise_accuracy')
    start(31,'RX1 相对 RX0 的变化  ·  六个终点 P3 均值',(1,2),(12,4.8))
    a=read('receiver_comparison').query("iteration==50 and cohort=='test' and path=='P3'")
    for ax,k,title in zip(axes,['expected','ber_theory'],['期望 MSE','条件 BER']):
        for arm in ARM:
            g=a[a.design==arm].groupby('snr')[[k+'_0',k+'_1']].mean().loc[DB[:-1]]
            ax.plot(range(6),100*(g[k+'_1']/g[k+'_0']-1),color=ARM[arm],marker=MARK[arm],label=arm)
        ax.axhline(0,c='gray',lw=.8);ax.set_xticks(range(6),DB[:-1])
        ax.set(xlabel='输入 SNR / dB',ylabel='相对变化 / %',title=title+'　负值表示降低');ax.legend()
    end('receiver_comparison')
    history(32,'04C')
    g=read('level_distributions').query("design=='05' and snr=='20'")
    start(33,'05 终点判决电平分布  ·  20 dB，40511，第 0 次重复',(2,3),(13,7))
    for i,ax in enumerate(axes,1):
        for j,(level,t) in enumerate(g[g.slot==i].groupby('level')):
            ax.plot(t.center,t['count']/t.population/.06,c=COL[j],label=f'{level:+g}')
        for x in [-2,0,2]:ax.axvline(x,ls='--',c='#4b5863',lw=.9)
        ax.set(xlabel='校正采样值',ylabel='条件概率密度',title=f'{i:03d}',xlim=(-4.5,4.5),ylim=(0,2.3))
        if i==1:ax.legend(ncol=4,fontsize=8,loc='upper center')
    end('level_distributions')
    start(34,'终点 MSE 差值与交叉点  ·  解析曲线及配对 MC 均值 ± 95% 区间',(2,2),(12,7.5))
    c=read('crossing_mc')
    for ax,(arm,i,j) in zip(axes,[('05',3,4),('05',1,3),('04C',4,4),('04C',6,6)]):
        z=c[(c.arm1==arm)&(c.slot1==i)&(c.slot2==j)].sort_values('snr_db')
        assert len(z)==3
        root=z.root.iloc[0]
        db=np.linspace(root-.7,root+.7,121)
        def curve(a,i):
            b=f[(f.design==a)&(f.slot==i)&(f.snr=='20')].iloc[0]
            return b.clean_mse+b.noise_slope*10**(-db/10)
        ax.axhline(0,color='#678',lw=.9)
        ax.axvline(root,color='#678',lw=.9,ls=':')
        ax.plot(db,1000*(curve(arm,i)-curve('05',j)),color=COL[0])
        ax.errorbar(z.snr_db,1000*z.mc_gap,yerr=1000*z.half95,fmt='o',capsize=5,c=COL[1])
        ax.set(xlabel='输入 SNR / dB',ylabel='MSE 差 × 1000',title=f'{arm} / {i:03d}  −  05 / {j:03d}     交叉于 {root:.3f} dB')
    end('communication_metrics crossing_mc')
    assert len(idx)==(34 if (v/'trajectory_p1.csv').is_file() else 32)
    pd.DataFrame(idx).to_csv(dest/'figure_sources.csv',index=False)
if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('--output',required=True,type=Path)
    args=cli.parse_args()
    plot(Path(__file__).resolve().parent,args.output)

