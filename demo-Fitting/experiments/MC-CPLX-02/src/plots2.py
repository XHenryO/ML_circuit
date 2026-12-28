from score2 import *
from fig01 import plt,page,finish,axis,pal,navy,orange,teal,labs
from matplotlib import colors
VER=['V1','V2','V3']
KEY=['G0','G1','G4_P2']
def title(a,s):a.set_title(s,loc='left')
def small(head,sub):
    fig,a=plt.subplots(figsize=(8.7,4.8))
    fig.subplots_adjust(left=.115,right=.96,bottom=.16,top=.76)
    fig.text(.067,.88,head,fontsize=15,color='#143957',weight='bold')
    fig.text(.067,.81,sub,color='#445f77')
    return a
def overlay(a,x,data,log=False):
    for j,(lab,y) in enumerate(data.items()):a.plot(x,y,label=lab,color=pal[j],lw=1.6,marker='o' if len(x)<12 else None)
    if log:a.set_yscale('log')
    a.legend(ncols=min(3,len(data)))
def overview(Q,s):
    out=Q/'figures'
    z=s[(s.difficulty=='Full')&(s.split=='test')&(s.scope=='ABC')&(s.op=='Pass')&(s.metric=='link_complex_pct')&s.model.isin(KEY)]
    pa=csv(Q/'paired_improvement.csv')
    a,b=page('数据扩容后，只有 IND 的通信频段误差明确下降','ABC-Test    /    Numeric OP Pass    /    1–60 GHz    /    每个拓扑独立配对 10,000 次    /    负差值表示改善',1,2)
    x=np.arange(4)
    for j,k in enumerate(KEY[1:]):
        y=z[z.model==k].set_index('topology').loc[list(REG),'mean']
        bars=a.bar(x+(j-.5)*.36,y,.35,label=VER[j+1],color=[orange,teal][j])
        a.bar_label(bars,fmt='%.4f',fontsize=8,padding=3)
    a.set_xticks(x,list(REG));a.set_ylim(0,1.42);a.legend(ncols=2);title(a,'逐设计复数 NRMSE 均值 (%)')
    v=pa.query("before=='G1' and after=='G4' and protocol=='P2' and op=='Pass' and metric=='link_complex_pct' and scope=='ABC'").set_index('topology').loc[list(REG)]
    b.axvline(0,color='#7c8d99',ls='--')
    for j,row in enumerate(v.itertuples()):
        b.errorbar(row.delta,j,xerr=[[row.delta-row.ci_low],[row.ci_high-row.delta]],fmt='o',lw=2,capsize=4,color=teal if row.ci_high<0 else navy)
    b.set_yticks(x,list(REG));b.set_ylim(3.5,-.5);title(b,'V3 减 V2 的差值与 95% 区间 (百分点)')
    finish(out/'overview.png')
def scales(Q,t,d,train):
    s=csv(Q/'seed_summary.csv')
    s=s[(s.topology==t)&(s.protocol=='P2')&(s.scope=='ABC')]
    for k,lab in zip(MAIN+['link_complex_pct','p95','p99'],labs+['通信频段复数 NRMSE (%)','全带复数 NRMSE · P95 (%)','全带复数 NRMSE · P99 (%)']):
        mode=k if k.startswith('p') and k!='phase_rmse' else 'avg'
        metric=k if mode=='avg' else 'complex_pct'
        op='Pass' if k=='link_complex_pct' else 'All'
        z=s[(s.metric==metric)&(s.op==op)].set_index('family')
        a=small(t+'   /   '+lab,'ABC-Test · '+op+' · P2   |   点为种子均值，均值曲线的误差棒为子集标准差，含无合格轮次的诊断值')
        for i,ks in enumerate([['G2','G3','G4'],['G5_4000','G5_5800','G5_7600']]):
            h=z.loc[ks]
            a.errorbar(h.train_n,h[mode],yerr=h.sd.fillna(0) if mode=='avg' else None,label=['AB 加入 4C','G5 固定比例'][i],color=[teal,navy][i],capsize=5,fmt='o-',lw=2)
        a.set_xticks([4000,5800,7600]);a.set_xlabel('训练设计数');a.set_ylabel(lab);a.legend()
        finish(d/('scale_'+k+'.png'))
    a=small(t+'   /   计算成本','同一 GPU · 训练计算含验证和阻尼试探，不含写盘 · 每点对应一次独立拟合')
    b=a.twinx();b.grid(False)
    for g,z in train.groupby(train.group.str[:2]):
        a.scatter(z.n,z.seconds,label=g,color=pal[int(g[1])-2],s=36)
    q=train.groupby('n').peak_MiB.max()
    b.plot(q.index,q,color=navy,ls='--',alpha=.5);b.set_ylabel('虚线 · 峰值显存 (MiB)')
    a.set_ylabel('计算时间 (s)');a.set_xticks(q.index);a.legend();finish(d/'cost.png')
    for row in train.itertuples():
        h=csv(Q/'histories'/t/(row.group+'.csv'))
        ax=page(t+'   /   '+row.group+'    ·    '+str(row.n)+' 个训练设计','虚线为 P1 和 P2 所选轮次   |   P1 合格 '+str(row.P1_valid)+'   P2 合格 '+str(row.P2_valid)+'   |   所有曲线包含第 0 轮初值',3,2)
        for a,k,lab in zip(ax,['L_total','mag','phase','complex_pct','delay','link_pass'],['A4 总损失',*labs,'OP Pass · Link (%)']):
            overlay(a,h.epoch,{s:h[p+'_'+k] for s,p in zip(['Train','AB Val','ABC Val'],['train','P1','P2'])},True)
            for i,ep in enumerate([row.P1,row.P2]):a.axvline(ep,color=pal[i+1],ls='--',lw=1)
            title(a,lab);a.set_xlabel('迭代轮次')
        finish(d/('training_'+row.group+'.png'))
def compare(Q,t,d,b,s,A,P):
    ix=np.flatnonzero(b.split=='test')
    s=s[(s.topology==t)&(s.split=='test')&(s.metric=='complex_pct')&(s.op=='All')]
    for k,cat in [('scope',['AB','C','ABC']),('difficulty',['Regular','Difficult','Full'])]:
        a=small(t+'   /   测试集全带误差','按 UID 等权，包含 OP Fail   |   ABC 汇总或对应数据域')
        for i,key in enumerate(KEY):
            z=s[(s.model==key)&((s.difficulty=='Full') if k=='scope' else (s.scope=='ABC'))].set_index(k)
            a.bar(np.arange(3)+(i-1)*.26,z.loc[cat,'mean'],.25,color=pal[i],label=VER[i])
        a.set_xticks(range(3),cat);a.set_ylabel(labs[2]);a.legend();finish(d/(k+'.png'))
    for k,lab in zip(MAIN,labs):
        a,h=page(t+'   /   '+lab,'ABC-Test · 全带，含 OP Fail   |   点位于对角线下方表示 V3 误差较小',1,2)
        for j,w in enumerate(A):
            yy=np.sort(w[k].values[ix])
            a.plot(yy,np.linspace(1/len(yy),1,len(yy)),label=VER[j],color=pal[j])
        a.set_xscale('log');a.set_xlabel(lab);a.legend();title(a,'经验累积分布')
        x,y=[u[k].values[ix] for u in A[1:]]
        h.scatter(x,y,s=7,c=np.where(y>x,orange,teal),alpha=.5,lw=0)
        limits=[min(x.min(),y.min()),max(x.max(),y.max())]
        h.plot(limits,limits,ls='--',lw=1,c=navy)
        h.set_xscale('log');h.set_yscale('log');h.set_xlabel('V2');h.set_ylabel('V3');title(h,'逐设计配对')
        finish(d/('compare_'+k+'.png'))
    reg=regset(Q,t).set_index('key')
    freq=[csv(Q/'frequency_error_statistics'/t/(reg.loc[k,'alias']+'.csv')) for k in KEY]
    ax=page(t+'   /   误差随频率变化','ABC-Test · 每个频点跨设计 RMS   |   绿色区域为 10–40 GHz')
    for a,k,lab in zip(ax,['mag','phase','relative_pct','delay'],[labs[0],labs[1],'点对点相对复数误差 RMS (%)',labs[3]]):
        overlay(a,freq[0].hz,{v:z[k+'_rms'] for v,z in zip(VER,freq)},True);axis(a);title(a,lab)
    finish(d/'frequency.png')
    a,h=page(t+'   /   相位偏差','ABC-Test · 有符号圆周差，单位为度   |   28 GHz 插值在实部、虚部上分别进行',1,2)
    overlay(a,freq[0].hz,{v:z.phase_mean for v,z in zip(VER,freq)});axis(a);title(a,'均值 (°)')
    for j,z in enumerate(A):
        h.hist(z.near28_phase_bias.iloc[ix],bins=55,label=VER[j],histtype='step',color=pal[j])
    h.legend();title(h,'最近频点 27.861 GHz · 样本数');h.set_xlabel('相位偏差 (°)');finish(d/'phase.png')
    a,h=page(t+'   /   极点与零点','V3 · 全开发集 9,500 条   |   复平面坐标按 2π × 1 GHz 归一化，使用对称对数刻度',1,2)
    for name,marker,label,c in [('p','x','极点',orange),('z','o','零点',teal)]:
        z=P[2];cols=[k[:-5] for k in z if k.startswith(name) and k.endswith('_real')]
        x,y=[z[[k+'_'+f for k in cols]].values.ravel()/2/np.pi/1e9 for f in ('real','imag')]
        a.scatter(x,y,s=7,alpha=.4,label=label,marker=marker,color=c)
    a.set_xscale('symlog',linthresh=.1);a.set_yscale('symlog',linthresh=.1);a.set_xlabel('实部');a.set_ylabel('虚部');a.legend()
    for j,z in enumerate(P):h.plot(np.sort(z.decay_ui),np.arange(1,len(b)+1)/len(b),label=VER[j],color=pal[j])
    h.set_xscale('log');h.legend();title(h,'最慢极点时间常数 CDF');h.set_xlabel('UI @ 56 GBd')
    finish(d/'poles.png')
    a,h=page(t+'   /   拟合系数与等效参数','V3 相对 V2 · 左图为有符号差，右图为 9,500 条设计的比值中位数与 P05–P95',1,2)
    w=csv(Q/'parameter_changes.csv');z=w[(w.topology==t)&(w.from_version=='V2')]
    a.bar(z['index'],z.delta,color=teal);a.set_xlabel('系数序号');a.set_ylabel('V3 − V2')
    w=csv(Q/'device_changes.csv');z=w[(w.topology==t)&(w.from_version=='V2')]
    h.errorbar(np.arange(len(z)),z.median_ratio,yerr=[z.median_ratio-z.p05,z.p95-z.median_ratio],fmt='o',color=navy,capsize=3)
    h.set_xticks(range(len(z)),[('A·' if s=='aux' else '')+n for n,s in zip(z.field,z.branch)],rotation=65,fontsize=7)
    h.axhline(1,color=orange,ls='--');h.set_ylabel('V3 / V2');plt.gcf().subplots_adjust(bottom=.23)
    finish(d/'parameters.png')
    order=REG[t]['order']
    a=small(t+'   /   电路设计参数分布','用各参数开发集极差归一化 · 点为中位数，竖线为 P05–P95')
    w=b[order];w=(w-w.min())/(w.max()-w.min())
    for i,(k,z) in enumerate(w.groupby(b.stage)):
        l,m,h=z.quantile([.05,.5,.95]).values
        a.errorbar(np.arange(len(m))+.18*(i-1),m,yerr=[m-l,h-m],fmt='o',color=pal[i],label=k,capsize=4)
    a.set_xticks(range(len(order)),order,rotation=22,fontsize=8);a.legend(ncols=3,loc='lower right');plt.gcf().subplots_adjust(bottom=.21)
    finish(d/'distribution.png')
    if t=='CTLE-Path':
        a,h=page(t+'   /   近抵消与低频时延','固定 V1 抵消比 · ABC 全开发集 · 颜色表示 V3 群时延 RMSE (ps)',1,2)
        for j in [1,2]:a.scatter(b.cancel_ratio,A[j].delay_rmse,label=VER[j],s=3,alpha=.45,color=pal[j])
        a.set_xscale('log');a.set_yscale('log');a.set_xlabel('cancel_ratio');a.set_ylabel(labs[3]);a.legend()
        c=h.scatter(b.cancel_ratio,b.drop_v,c=A[2].delay_rmse,norm=colors.LogNorm(),cmap='viridis',s=6)
        h.set_xscale('log');h.set_xlabel('cancel_ratio');h.set_ylabel('压降 (V)');plt.colorbar(c,ax=h)
        finish(d/'cancellation.png')

def cases(Q,t,b,x,f,r,A,P,store,rows):
    folder=Q/'representatives'/t;folder.mkdir(parents=True,exist_ok=True)
    idx=b.index[b.split=='test']
    y=A[2].complex_pct;v=A[1].complex_pct
    roles={}
    def add(i,why):roles.setdefault(i,[]).append(why)
    for quant in [.5,.95,.99,1]:
        add((y.loc[idx]-y.loc[idx].quantile(quant)).abs().idxmin(),f'复数 P{int(quant*100)}')
    for m in MAIN+['link_complex_pct']:
        add(A[2].loc[idx,m].idxmax(),m+' 最差')
    add(A[2].complex_sse.loc[idx].idxmax(),'原始 SSE 最大')
    for m,cut in zip(MAIN+[ 'link_complex_pct'],[.05,1,1,1,1]):
        if m=='delay_rmse':
            add((A[2][m]-A[1][m]).loc[idx].idxmax(),'时延增量最大')
            continue
        for i in idx:
            if A[2][m][i]>1.5*A[1][m][i] and A[2][m][i]-A[1][m][i]>cut:add(i,m+' 严重退化')
    add((y-v).loc[idx].idxmin(),'改善最多');add((y-v).loc[idx].idxmax(),'退化最多')
    add(y[b.numeric_op_pass&(b.split=='test')&(b.difficulty=='Difficult')].idxmax(),'OP Pass 困难')
    add(y[(b.domain=='C')&(b.split=='test')].idxmax(),'新增域最差')
    if t=='CTLE-Path':
        for i in idx[b.cancel_ratio.loc[idx]<.1]:add(i,'近抵消')
        add(y[b.numeric_op_pass].idxmax(),'OP Pass 全开发最差')
    for i in b.index[b.sample_id.isin(TRACK)]:add(i,'历史复查')
    ix=list(roles)
    reg=regset(Q,t).set_index('key')
    models=[theta(Q.parent.parent/'runs'/Q.name,t,reg.loc[k]) for k in KEY]
    hs=[r[ix]]+[evaluate(t,T.tensor(x[ix]),T.tensor(f),p)['H_complex'].numpy() for p in models]
    gd=[e1.delay(w,f) for w in hs]
    op=csv(ABC/t/'op_data.csv').set_index('uid').loc[b.uid.iloc[ix]].reset_index()
    mos=csv(ABC/t/'mos_op.csv')
    table(folder/'operating_points.csv',op);table(folder/'mos.csv',mos[mos.uid.isin(op.uid)])
    table(folder/'designs.csv',b.iloc[ix])
    table(folder/'poles_zeros.csv',pd.concat([w.iloc[ix].assign(version=k) for w,k in zip(P,VER)]))
    for j,i in enumerate(ix):
        sid=b.sample_id[i];tags=' · '.join(roles[i])
        store[sid]=np.stack([h[j] for h in hs])
        note=[]
        if b.boundary[i]:note.append('靠近分组边界，检查参数敏感度')
        if not b.numeric_op_pass[i]:note.append('工作点未通过，核查偏置与器件工作区')
        if b.drop_v[i]>.5:note.append('压降高，核查输出裕量')
        if t=='CTLE-Path' and b.cancel_ratio[i]<.1:note.append('主辅路低频抵消，低增益放大相位斜率偏差')
        if b.peak_frequency_hz[i]>=40e9:note.append('高频峰化，检查寄生项')
        if P[2].near_pair[i]:note.append('邻近极零对，检查参数敏感度')
        if P[2].min_damping[i]<.3:note.append('低阻尼，谐振附近误差敏感')
        if not note:note.append('相位项主导复残差' if A[2].phase_share[i]>.5 else '幅度项主导复残差')
        file=folder/(sid+'.png')
        rows.append(dict(topology=t,sample_id=sid,uid=b.uid[i],split=b.split[i],role=tags,hypothesis='，'.join(note),op_pass=b.numeric_op_pass[i],sampling_group=b.sampling_group[i],margin=b.margin[i],file=file.relative_to(Q).as_posix(),**{k+'_'+m:a[m][i] for a,k in zip(A,VER) for m in MAIN+['link_complex_pct','phase_share']}))
        ax=page(t+'    /    '+sid+'    ·    '+b.split[i],b.sampling_group[i]+'   |   OP '+('Pass' if b.numeric_op_pass[i] else 'Fail')+'   |   '+tags[:68],3,2)
        for l,(h,tau) in enumerate(zip(hs,gd)):
            label=['Spectre',*VER][l];c=['#203745',*pal[:3]][l]
            mag=20*np.log10(abs(h[j]));ph=np.unwrap(np.angle(h[j]))*180/np.pi
            ph-=360*np.round((ph[0]-np.angle(hs[0][j,0],deg=True))/360)
            data=[mag,mag-20*np.log10(abs(hs[0][j])),ph,np.angle(h[j]*hs[0][j].conj(),deg=True),tau[j],tau[j]-gd[0][j]]
            for n,w in enumerate(data):
                if n%2 and not l:continue
                ax[n].plot(f,w,color=c,label=label,lw=2 if l==0 else 1.4,ls=['-','--','-.','-'][l])
        for n,lab in enumerate(['幅频 (dB)','幅频误差 (dB)','展开相位 (°)','圆周相位误差 (°)','群时延 (ps)','群时延误差 (ps)']):
            a=ax[n];axis(a);title(a,lab)
            if n>=4 and t=='CTLE-Path':a.set_yscale('symlog',linthresh=.1)
            a.legend(ncols=2,fontsize=7)
        finish(file)
def plot(R):
    Q,_=paths(R)
    S=csv(Q/'summary_regular_difficult_full.csv')
    train=csv(Q/'training_summary.csv')
    store={};rows=[]
    (Q/'figures').mkdir(exist_ok=True)
    overview(Q,S)
    for t in REG:
        d=Q/'figures'/t;d.mkdir(exist_ok=True)
        b,x,f,r=dataset(R,t)
        A=[retrieve(Q,t,k) for k in KEY];P=[retrieve(Q,t,k,'pole_zero_metrics') for k in KEY]
        if '--cases' not in sys.argv:scales(Q,t,d,train[train.topology==t])
        if '--cases' not in sys.argv:compare(Q,t,d,b,S,A,P)
        cases(Q,t,b,x,f,r,A,P,store,rows)
        print(t,len(rows),flush=True);del r
    table(Q/'representative_index.csv',rows)
    np.savez(Q/'representative_responses.npz',frequency_hz=f,versions=np.array(['Spectre',*VER]),**store)



