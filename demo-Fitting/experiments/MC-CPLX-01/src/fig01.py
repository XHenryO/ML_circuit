from stats01 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e2e8ee','axes.axisbelow':True,'axes.unicode_minus':False,'legend.frameon':False,'axes.edgecolor':'#aac2d0','axes.labelcolor':'#3e596e','axes.titlecolor':'#143957','axes.titleweight':'bold','legend.fontsize':8})
pal=['#45637e','#dc7839','#008477','#8e539d','#547f30','#c25168','#1679aa','#917044']
navy,orange,teal=pal[:3]
labs=['幅频 RMSE (dB)','相位 RMSE (°)','复数 NRMSE (%)','群时延 RMSE (ps)']
def page(title,sub,n=2,m=2):
    fig,ax=plt.subplots(n,m,figsize=(12,3.1*n+1),squeeze=False)
    fig.subplots_adjust(left=.09,right=.966,bottom=.67/(3.1*n+1),top=1-1.17/(3.1*n+1),hspace=.6,wspace=.25)
    fig.text(.058,1-.38/(3.1*n+1),title,weight='bold',color='#153953',fontsize=16)
    fig.text(.058,1-.68/(3.1*n+1),sub,fontsize=9,color='#526d82')
    return ax.flat
def finish(p):
    plt.savefig(p,dpi=125)
    plt.close()
def axis(a):
    a.set_xscale('log');a.set_xlim(1e5,1e11)
    a.set_xticks(10.**np.arange(5,12),['100k','1M','10M','100M','1G','10G','100G'])
    a.set_xlabel('频率 (Hz)');a.axvspan(1e10,4e10,color='#ecf7f1',zorder=-1)
def bars(a,cats,items,label,log=False):
    x=np.arange(len(cats))
    for i,(k,y) in enumerate(items.items()):
        a.bar(x+(i-.5)*.36,y,.35,label=k,color=[navy,teal][i])
    a.set_xticks(x,cats);a.set_title(label,loc='left')
    if log:a.set_yscale('log')
    a.legend(ncol=2,loc='best')
def sample(out,v,resp,f,win):
    axes=page(f"{v.topology}   /   {v.sample_id}     ·     {v.split}     ·     {v.difficulty}     ·     OP {'Pass' if v.numeric_op_pass else 'Fail'}",v.uid+'     |     浅绿为 10–40 GHz，V1 与 A0 可能重合',3)
    for a,(lab,fn) in zip(axes,[('幅度 (dB)',lambda y:20*np.log10(abs(y))),('展开相位 (°)',lambda y:np.rad2deg(np.unwrap(np.angle(y)))),('实部 (V/V)',np.real),('虚部 (V/V)',np.imag),('群时延 (ps)',lambda y:e1.delay(y[None],f)[0]),('复数误差模长 (V/V)',None)]):
        axis(a);a.set_title(lab,loc='left')
        for j,(k,h) in enumerate(zip(['Spectre','V1','A0','V2 '+win],resp)):
            if fn is None and not j:continue
            a.plot(f,fn(h) if fn else abs(h-resp[0]),['-','-',':','--'][j],color=['#132f46','#ce6840','#a778bc',teal][j],lw=[2.8,2.1,1.6,1.7][j],label=k)
        if fn is None:a.set_yscale('log')
        if '时延' in lab and v.topology=='CTLE-Path':a.set_yscale('symlog',linthresh=1)
        a.legend(ncol=4,fontsize=7)
    finish(out/(v.sample_id+'.png'))
def plots(R,Q,trade_only=False):
    root=Q/'figures';root.mkdir(exist_ok=True)
    sm=csv(R/'training_summary.csv').query('seed==42')
    dec=csv(Q/'complex_error_decomposition.csv').query("scope=='test'")
    bands=csv(Q/'summary_by_band.csv').query("scope=='test'")
    hist=read(R/'frozen.json')['chosen']
    reps=[];data=[];rows=[];reg=[]
    for t in REG:
        out=root/t;out.mkdir(exist_ok=True)
        win=hist[t]['group']
        group=['V1',win]
        test='开发测试集全体 500 条 · 100 kHz–100 GHz · '+win+' 为验证集选出的 V2'
        models={k:csv(Q/'per_sample_metrics'/t/(k+'.csv')) for k in group}
        v1,v2=[g[g.split=='test'] for g in models.values()]
        assert v1.uid.equals(v2.uid)
        for k,v in zip(group,[v1,v2]):rows.append(dict(topology=t,group=k,**v[MAIN].mean()))
        s=sm[sm.topology==t]
        for z in ([] if trade_only else s.itertuples()):
            h=csv(R/t/z.group/'seed42/training_history.csv')
            ax=page(f'{t}    /    {z.group}   ·   训练与验证',f'全带按设计平均 · Train 4000 / Val 500 · 竖线为验证选择轮次 {z.epoch} · 第 0 轮为 V1 · 总目标含正则项',3)
            for a,key,label in zip(ax,['mag','phase','complex_pct','delay','L_total','L_regularization'],labs+['归一化总目标','物理正则项 (dB²)']):
                for j,k in enumerate(['train','val'] if key!='L_regularization' else ['train']):
                    a.plot(h.epoch,h[k+'_'+key],['-','--'][j],lw=1.8,marker='.' if len(h)<10 else None,color=pal[j],label=k if key!='L_regularization' else '正则项')
                a.axvline(z.epoch,ls=':',color=teal)
                a.set_title(label,loc='left');a.set_xlabel('LM 迭代');a.legend(ncol=2)
                a.xaxis.set_major_locator(MaxNLocator(integer=True));a.ticklabel_format(axis='y',useOffset=False)
            finish(out/('fit_'+z.group+'.png'))
        axes=page(t+'    /    验证集的幅相权衡','验证集 500 条 · 全带 100 kHz–100 GHz · 散点虚线为幅频保护线，折线为非支配前沿 · 主指标只看 OP Pass')
        old=models['V1'].query("split=='val'")
        labels=['V1',*s.group]
        colors=[navy if k=='V1' else teal if k==win else orange if k=='W1' else '#aec2d1' for k in labels]
        panels=list(axes)
        for a,y,lab in zip(panels[:2],[[old[old.numeric_op_pass].link_complex_pct.mean(),*s.val_link_pass],[old.mag_rmse.mean(),*s.val_mag]],['OP Pass · 1–60 GHz 复数 NRMSE (%)',labs[0]]):
            a.set_title(lab,loc='left');a.bar(labels,y,color=colors)
        for a,key,lab in zip(panels[2:],['phase','complex_pct'],labs[1:3]):
            x=np.array([old.mag_rmse.mean(),*s.val_mag]);y=np.array([old['phase_rmse' if key=='phase' else key].mean(),*s['val_'+key]])
            frontier=[j for j in np.argsort(x) if not ((x<=x[j])&(y<=y[j])&((x<x[j])|(y<y[j]))).any()]
            a.plot(x[frontier],y[frontier],color=teal,lw=1);a.scatter(x,y,c=colors,s=38,zorder=4)
            for j,k in enumerate(labels):
                a.annotate(k,(x[j],y[j]),xytext=(0,[6,-12,7,6,6,18,-12,7][j]),ha='center',textcoords='offset points',fontsize=8)
            a.margins(.12,.2);a.axvline(x[0]*1.1,ls=':',color=orange)
            a.set(xlabel=labs[0],ylabel=lab)
        finish(out/'tradeoff.png')
        if trade_only:continue
        for mode,title in [('cdf','误差累计分布'),('pairs','同一设计误差配对'),('groups','冻结难度分组'),('bands','频段对比')]:
            axes=page(t+'    /    '+title,test+(' · 横轴为 GHz，28* 采用 27.8612 GHz' if mode=='bands' else ''))
            for a,key,lab in zip(axes,MAIN,labs):
                if mode=='cdf':
                    for k,g,c in zip(group,[v1,v2],[navy,teal]):a.step(np.sort(g[key]),np.arange(1,501)/500,color=c,label=k,lw=2)
                    a.set(xlabel=lab,ylabel='累计比例',xscale='log');a.legend()
                elif mode=='pairs':
                    for j,(flag,v) in enumerate(v1.groupby('numeric_op_pass')):
                        a.scatter(v[key],v2.loc[v.index,key],s=9,alpha=.65,color=[orange,teal][j],label='Pass' if flag else 'Fail')
                    u=np.r_[v1[key],v2[key]]
                    a.plot([u.min(),u.max()],[u.min(),u.max()],ls='--',color=navy)
                    a.set(xscale='log',yscale='log',xlabel='V1 · '+lab,ylabel=win+' · '+lab);a.legend()
                elif mode=='groups':
                    bars(a,['Regular','Difficult','Full'],{k:[v[v.difficulty=='Regular'][key].mean(),v[v.difficulty=='Difficult'][key].mean(),v[key].mean()] for k,v in zip(group,[v1,v2])},lab)
                else:
                    bars(a,['全带','≤1','1–10','10–40','40–100','1–60','28*'],{k:bands[(bands.group==k)&(bands.topology==t)&(bands.metric==key)].set_index('band').loc[BANDS[:7],'mean'] for k in group},lab,True)
            finish(out/(mode+'.png'))
        axes=page(t+'    /    动态与误差来源','上排及左下为全量 5000 条 · 复平面采用对称对数刻度 · 右下为开发测试全频复数平方误差合计')
        for k in group:
            a=next(axes);v=csv(Q/'pole_zero_metrics'/t/(k+'.csv'))
            for key,c,l in [('p',navy,'极点'),('z',orange,'零点')]:
                real=v.filter(regex='^'+key+'[0-9]_real').values.flatten()/2/np.pi/1e9
                imag=v.filter(regex='^'+key+'[0-9]_imag').values.flatten()/2/np.pi/1e9
                a.scatter(real,imag,s=7,color=c,alpha=.45,label=l,marker='x' if key=='p' else 'o')
            a.set_xscale('symlog',linthresh=.2);a.set_yscale('symlog',linthresh=.2)
            a.set(xlabel='实部 / 2π (GHz)',ylabel='虚部 / 2π (GHz)');a.set_title(k,loc='left');a.legend(ncol=2)
        a=next(axes)
        for k,c in zip(group,[navy,teal]):a.step(np.sort(models[k].decay_ui),np.arange(1,5001)/5000,label=k,color=c,lw=2)
        a.set(xscale='log',xlabel='最慢极点衰减常数 (UI @ 56 GBd)',ylabel='累计比例');a.legend()
        a=next(axes);d=dec[dec.topology==t].set_index('group').loc[group]
        a.bar(group,d.amplitude_sse,color=navy,label='幅度');a.bar(group,d.phase_sse,bottom=d.amplitude_sse,color=teal,label='相位')
        a.set_ylabel('复数误差平方和 (V/V)²');a.legend()
        finish(out/'physics.png')
        cases={}
        def add(j,name):cases.setdefault(j,[]).append(name)
        for frac in [.5,.95,1]:add((v2.complex_pct-v2.complex_pct.quantile(frac)).abs().idxmin(),'P'+str(100*frac))
        add((v1.phase_rmse-v2.phase_rmse).idxmax(),'phase gain')
        add((v1.mag_rmse-v2.mag_rmse).idxmin(),'mag regression')
        add((v1.complex_pct-v2.complex_pct).idxmax(),'complex gain')
        for scope,old,new in [('All',*models.values()),('test',v1,v2)]:
            add(old.complex_pct.idxmax(),scope+' V1 worst complex')
            for k in MAIN:
                for j in new.index[new[k]>old[k].max()]:add(j,scope+' new max '+k)
                for j in old.index[old[k]**2>.25*(old[k]**2).sum()]:add(j,scope+' influential '+k)
        b,x,f,r,_=load(t)
        for j in b.index[b.sample_id.isin(['MP_4B_001097','MP_4A_000653'])]:add(j,'historical')
        ix=list(cases)
        curves=[r[ix]]
        for g in ['V1','A0',win]:
            p=M._load(t,T.device('cpu')) if g=='V1' else T.tensor(read(R/t/g/'seed42/best_validation.json')['theta'],dtype=T.float64)
            curves.append(evaluate(t,T.tensor(x[ix]),T.tensor(f),p)['H_complex'].numpy())
        groupdata=[]
        for z,j in enumerate(ix):
            v=models[win].loc[j]
            resp=np.stack(curves)[:,z]
            data.append(resp)
            reps.append(dict(topology=t,uid=v.uid,sample_id=v.sample_id,split=v.split,passed=v.numeric_op_pass,group=win,reason=', '.join(cases[j])))
            sample(out,v,resp,f,win)
            df=pd.DataFrame(dict(uid=v.uid,hz=f))
            for k,a in zip(['ref','V1','A0','V2'],resp):df[k+'_real']=a.real;df[k+'_imag']=a.imag
            groupdata.append(df)
        (Q/'representatives').mkdir(exist_ok=True)
        table(Q/'representatives'/(t+'.csv'),pd.concat(groupdata))
        print('plots complete',t,len(cases),flush=True)
    if trade_only:return
    table(Q/'representative_index.csv',reps)
    np.savez_compressed(Q/'representative_responses.npz',frequency_hz=f,uid=np.array([v['uid'] for v in reps]),labels=['ref','V1','A0','V2'],responses=np.stack(data))
    df=pd.DataFrame(rows)
    axes=page('MC-CPLX-01    /    联合拟合的收益与代价','历史开发测试 · 每拓扑 500 条 · 100 kHz–100 GHz 逐设计均值 · V2 为 A4 · 群时延用对数轴')
    for a,k,lab in zip(axes,MAIN,labs):
        bars(a,list(REG),{g:df[df.group==g][k].values for g in ['V1','A4']},lab,k=='delay_rmse')
    finish(root/'overview.png')
    axes=page('MC-CPLX-01    /    损失消融','历史开发测试 500 条 · 颜色与数值为相对各自 V1 的改善百分比 · 蓝绿为改善，橙色为退化 · W1 仅两组')
    sums=csv(Q/'summary_by_split.csv').query("scope=='test'")
    for a,k,lab in zip(axes,MAIN,labs):
        z=sums[sums.metric==k].pivot(index='topology',columns='group',values='mean').loc[list(REG)]
        gains=100*(1-z.drop(columns='V1').div(z.V1,axis=0))
        a.grid(False);a.imshow(gains,cmap='BrBG',vmin=-70,vmax=70,aspect='auto')
        a.set_xticks(range(len(gains.columns)),gains.columns);a.set_yticks(range(4),gains.index);a.set_title(lab.split(' (')[0]+' 改善率 (%)',loc='left')
        for (i,j),v in np.ndenumerate(gains.values):a.text(j,i,f'{v:+.1f}' if np.isfinite(v) else '—',ha='center',va='center',color='white' if abs(v)>41 else '#172f46')
    finish(root/'ablation.png')


