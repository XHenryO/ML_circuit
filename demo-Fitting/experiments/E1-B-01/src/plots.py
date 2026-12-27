from measure import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.titleweight':'bold','axes.titlecolor':'#183650','axes.labelcolor':'#365267','axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'axes.edgecolor':'#b8c7d0','axes.axisbelow':True,'grid.color':'#e2e9ef','axes.grid':True,'legend.frameon':False,'xtick.major.size':0,'ytick.major.size':0})
colors=['#126685','#e76a30','#09856e','#7754ac']
def page(title,sub,n=2,m=2,width=11,height=7):
    f,axes=plt.subplots(n,m,figsize=(width,height),squeeze=False)
    f.text(.054,.952,title,fontsize=16,color='#153951',fontweight='bold')
    f.text(.054,.908,sub,fontsize=9.5,color='#4c677c')
    f.subplots_adjust(top=.805,bottom=.095,left=.085,right=.965,wspace=.30,hspace=.62)
    return axes.flat
def finish(p):
    plt.savefig(p,dpi=138)
    plt.close()
def faxis(a):
    a.set_xscale('log')
    a.set_xlim(1e5,1e11)
    a.set_xticks(10.**np.arange(5,12),['100k','1M','10M','100M','1G','10G','100G'])
    a.minorticks_off()
    a.set_xlabel('频率 (Hz)')
    a.axvspan(1e10,4e10,color='#e4f3ec',zorder=-2)
def sample(folder,u,x,f,r,h):
    labels={'test':'开发测试','train':'训练','val':'验证'}
    ax=page(x.topology+'    /    '+x.sample_id+'    ·    '+labels[x.split]+'    ·    '+x.difficulty+'    ·    OP '+('Pass' if x.numeric_op_pass else 'Fail'),
        'UID   '+u+'      ｜      浅绿为 10–40 GHz     ·     复数 NRMSE %.3f%%'%x.complex_pct,3,2,12,10)
    for a,(name,unit,fn) in zip(ax,[('幅度','dB',lambda y:20*np.log10(abs(y))),('展开相位','°',lambda y:np.rad2deg(np.unwrap(np.angle(y)))),('实部','V/V',np.real),('虚部','V/V',np.imag),('群时延','ps',lambda y:delay(y[None],f)[0]),('圆周相位差','°',None)]):
        faxis(a)
        a.set_title(name+' ('+unit+')',loc='left')
        if fn:
            a.plot(f,fn(r),lw=2.5,color=colors[0],label='Spectre')
            a.plot(f,fn(h),'--',lw=1.65,color=colors[1],label='Model C')
            a.legend(fontsize=8,ncol=2,loc='best')
        else:
            a.axhline(0,color='#94a8b4',lw=1)
            a.plot(f,np.angle(h*r.conj(),deg=True),color=colors[3],label='Model C − Spectre')
            a.legend(fontsize=8)
        if name=='群时延' and x.topology=='CTLE-Path':a.set_yscale('symlog',linthresh=1)
    finish(folder/(x.sample_id+'.png'))
def plots(R,Q):
    out=Q/'figures'
    out.mkdir(exist_ok=True)
    samples=csv(Q/'per_sample_metrics.csv')
    dist=csv(Q/'frequency_error_statistics.csv')
    reps=np.load(Q/'representative_responses.npz')
    labels=[('mag_rmse','幅度 RMSE (dB)'),('phase_rmse','相位 RMSE (°)'),('complex_pct','复数 NRMSE (%)'),('delay_rmse','群时延 RMSE (ps)')]
    test=samples[samples.split=='test']
    axes=page('冻结 Model C    /    历史开发测试集的复数预测误差','100 kHz–100 GHz   ·   每拓扑 500 条设计   ·   按设计等权平均   ·   竖线表示中位数，右下为对数轴')
    for a,(key,label) in zip(axes,labels):
        for i,t in enumerate(REG):
            g=test[test.topology==t][key]
            bars=a.barh(i,g.mean(),color=colors[i],height=.53)
            a.bar_label(bars,fmt='%.4g',padding=6)
            a.plot(g.median(),i,'|',ms=12,mew=2,color='#202731')
        a.set_yticks(range(4),list(REG))
        a.invert_yaxis()
        a.set_title(label,loc='left')
        if key=='delay_rmse':a.set(xscale='log',xlim=(.08,180))
        else:a.set_xlim(0,test.groupby('topology')[key].mean().max()*1.23)
    finish(out/'overview.png')
    bands=csv(Q/'summary_by_band.csv')
    names=['low','mid','core','high','link','near28']
    axes=page('分频段表现    /    历史开发测试集','500 条设计均值   ·   横轴为 GHz 频段或最接近 28 GHz 的实测点   ·   群时延使用对数轴',width=12)
    for a,(key,label) in zip(axes,labels):
        for i,t in enumerate(REG):
            u=bands[(bands.scope=='test')&(bands.topology==t)&(bands.metric==key)].set_index('band').loc[names]
            a.bar(np.arange(6)+(i-1.5)*.19,u['mean'],width=.18,label=t,color=colors[i])
        a.set_xticks(range(6),['≤1','1–10','10–40','40–100','1–60','27.861'])
        a.set_title(label,loc='left')
        if key=='delay_rmse':a.set_yscale('log')
    plt.gcf().legend(*plt.gcf().axes[0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.98,.99),fontsize=9,ncol=4)
    finish(out/'bands.png')
    for t in REG:
        folder=out/t
        folder.mkdir(exist_ok=True)
        g=test[test.topology==t]
        head=t+'   /   '+REG[t]['model']+'     ·     '
        sub='历史开发测试   ·   n = 500   ·   100 kHz–100 GHz   ·   每条设计的全带误差'
        for u,h,r in zip(reps['uid'],reps['H_pred'],reps['H_ref']):
            if u.startswith(t+'|'):sample(folder,u,samples[samples.uid==u].iloc[0],reps['frequency_hz'],r,h)
        axes=page(head+'误差分布与样本关联',sub+'   ·   直方图按对数等距分箱，散点按 OP 分组',3,2,11,10)
        for key,label in [labels[2],labels[1]]:
            a,b=next(axes),next(axes)
            y=np.sort(g[key])
            a.hist(y,bins=np.geomspace(y.min(),y.max(),32),color=colors[0],edgecolor='white');a.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10,subs=[1,2,5]))
            a.set(xlabel=label,ylabel='设计数',xscale='log')
            b.step(y,np.arange(1,len(y)+1)/len(y),where='post',lw=2,color=colors[2])
            b.set(xlabel=label,ylabel='累计比例',ylim=(0,1.03),xscale='log')
            for axis in [a,b]:
                axis.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10,subs=[1,2,5]));axis.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:g}'));axis.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        for a,(key,label) in zip(axes,[labels[1],labels[2]]):
            for j,(flag,v) in enumerate(g.groupby('numeric_op_pass',sort=False)):
                a.scatter(v.mag_rmse,v[key],color=colors[0 if flag else 1],s=10,alpha=.65,label='OP Pass' if flag else 'OP Fail')
            a.set(xlabel=labels[0][1],ylabel=label,xscale='log',yscale='log');a.legend()
        finish(folder/'distribution.png')
        axes=page(head+'频点误差分位数','历史开发测试   ·   n = 500   ·   各频点取绝对误差后跨设计统计   ·   纵轴对数刻度，浅绿为 10–40 GHz')
        for a,key,label in zip(axes,['mag','phase','complex','delay'],['幅度 (dB)','圆周相位 (°)','复数差模长 (V/V)','群时延 (ps)']):
            v=dist[(dist.topology==t)&(dist.scope=='test')&(dist.metric==key)]
            faxis(a)
            for c,col,tag in zip(colors,['median_abs','p95_abs','p99_abs'],['中位数','P95','P99']):a.plot(v.hz,v[col],color=c,label=tag,lw=1.8)
            a.set_title(label,loc='left');a.set_yscale('log');a.legend(fontsize=8,ncol=3)
        finish(folder/'frequency.png')
        axes=page(head+'常规、困难与全体设计',sub+'   ·   实线为均值，菱形为中位数')
        for a,(key,label) in zip(axes,labels):
            cats=['Regular','Difficult','Full']
            ticks=[]
            for j,k in enumerate(cats):
                y=g[key] if k=='Full' else g[g.difficulty==k][key]
                ticks.append(k+'  ('+str(len(y))+')')
                a.vlines(j,0,y.mean(),lw=5,color=colors[j])
                a.scatter(j,y.median(),marker='D',s=38,color='#222b36',zorder=3)
                a.text(j,y.mean()*1.06,'%.4g'%y.mean(),ha='center')
            a.set_xticks(range(3),ticks);a.set_xlim(-.5,2.5);a.set_ylim(0,a.get_ylim()[1]*1.17);a.set_title(label,loc='left')
        finish(folder/'groups.png')
        axes=page(head+'连续时间极点与零点','全部 5,000 条设计   ·   复平面坐标 s / (2π × 1e9)，等效 GHz   ·   左图对称对数刻度，右图显示近原点区域',1,2,11,4.8)
        co=np.load(R/t/'coefficients.npz')
        for j,a in enumerate(axes):
            a.axvline(0,color='#607b8e');a.axhline(0,color='#607b8e')
            for i,lab in enumerate(['poles','zeros']):
                u=co[lab].ravel()/2/np.pi/1e9
                a.scatter(u.real,u.imag,s=11,alpha=.38,marker='x' if i==0 else 'o',c=colors[i],label=['极点','零点'][i],linewidth=.7)
            if not j:
                a.set_xscale('symlog',linthresh=.2)
                a.set_yscale('symlog',linthresh=.2)
                a.set_xticks([-1000,-100,-10,-1,0,1,10,100,1000],['-1k','-100','-10','-1','0','1','10','100','1k'])
                a.set_yticks([-100,-10,-1,0,1,10,100],['-100','-10','-1','0','1','10','100'])
            else:a.set_xlim(-100,100);a.set_ylim(-100,100)
            a.set(xlabel='实部 (GHz)',ylabel='虚部 (GHz)');a.legend(ncol=2)
        finish(folder/'poles.png')
        print(t,'plots complete',flush=True)

