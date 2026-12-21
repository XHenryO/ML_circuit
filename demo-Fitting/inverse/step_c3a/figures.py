from base import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#bac6cc','legend.frameon':False,'font.size':10,'axes.titleweight':'bold','axes.titlecolor':'#183950','axes.labelcolor':'#28415a','axes.grid':True,'grid.color':'#e2eaf0','axes.axisbelow':True})
P=REPORT/'figures'
P.mkdir(exist_ok=True,parents=True)
colors=['#99521c','#ee9737','#135a69','#05a792','#794896','#b779bd','#31559a','#69a2e0']
order=[(m,b) for m in ['Random_C','NN_C','Random_GNN','NN_GNN'] for b in B]
labels=[m.replace('Random','R')+' '+b for m,b in order]
k=['method','boundary']
s=load('summary')
x=load('combined_results')
v=load('convergence_curve')
d=load('device_stats')
freq=load('frequency')
z=read_npz(R/'combined.npz')
tgt=read_npz(R/'targets.npz')
def fig(title,n=1,m=1,w=11,h=4.7):
    global F
    F,a=plt.subplots(n,m,figsize=(w,h),layout='constrained')
    F.suptitle(title,x=.02,ha='left',color='#12324a',fontsize=15,fontweight='bold')
    return a
def close(name):
    F.savefig(P/(name+'.png'),dpi=150,facecolor='white')
    plt.close(F)
def group(g,j):
    m,b=order[j]
    return g[(g.method==m)&(g.boundary==b)].sort_values('budget' if 'budget' in g else 'step')
def line(a,g,key='rmse',n=8):
    for j in range(n):
        h=group(g,j)
        a.plot(np.arange(4),h[key],marker='o',color=colors[j],ls='-' if j%2 else '--',label=labels[j])
    a.set_xticks(range(4),T)
    a.set_xlabel('Adam 更新次数')
def heat(a,arr,rows,cols,limit=100):
    a.grid(False)
    a.imshow(arr,cmap='GnBu',aspect='auto',vmin=0,vmax=limit)
    a.set_xticks(range(len(cols)),cols)
    a.set_yticks(range(len(rows)),rows)
    for (i,j),val in np.ndenumerate(arr):
        a.text(j,i,f'{val:.0f}',ha='center',va='center',fontsize=9,color='white' if val>limit*.65 else '#163346')
def plots():
    full=s.query("scope=='Full' and topology=='All'")
    a=fig('01    连续优化  /  三起点中最低历史加权 RMSE，40 个目标均值',1,2)
    for i,ax in enumerate(a):
        for j in range(4):
            h=group(v[v.scope=='Full'],j)
            ax.plot(h.step,h.min_weighted,color=colors[j],label=labels[j])
        ax.set(xlabel='迭代步',ylabel='加权 RMSE (dB)',yscale='log',title=['完整轨迹','后段放大'][i])
        if i:ax.set(xlim=(500,2000),ylim=(.008,.4))
        ax.legend()
    close('01')
    a=fig('02    正式量化候选  /  纵轴为对数刻度',1,2)
    for i,key in enumerate(['rmse','core']):
        line(a[i],full,key)
        a[i].set(yscale='log',ylabel='RMSE (dB)',title=['全带','核心 10–40 GHz'][i])
    a[1].legend(loc='upper left',bbox_to_anchor=(1,1))
    close('02')
    h=load('thresholds').query("budget==2000 and scope=='Full' and topology=='All'")
    a=fig('03    2000 步预测达标率  /  百分比，分母 40',1,3,w=13)
    for i,band in enumerate(['full','core','both']):
        p=h[h.band==band].pivot(index=k,columns='threshold',values='percent').loc[order]
        heat(a[i],p.values,labels if not i else ['']*8,p.columns)
        a[i].set(title=['全带','核心','双频段'][i],xlabel='阈值 (dB)')
    close('03')
    a=fig('04    分拓扑的全带预测误差  /  每组 10 条，纵轴为对数刻度',2,2,h=7.8)
    for ax,t in zip(a.flat,REG):
        line(ax,s[(s.scope=='Full')&(s.topology==t)])
        ax.set(yscale='log',title=t,ylabel='RMSE (dB)')
    a[0,1].legend(loc='upper left',bbox_to_anchor=(1,1))
    close('04')
    h=d.query("scope=='Full' and budget==2000 and level=='winner'")
    m=h.pivot(index=['topology','field'],columns=k,values='quant_hit').loc[:,order]
    idx=[(t,f) for t in REG for f in REG[t]['order']]
    a=fig('05    量化候选的参数撞边率  /  %，每格 10 条',h=10)
    heat(a,m.loc[idx].values*100,[t+'   '+f for t,f in idx],labels)
    close('05')
    a=fig('06    从轨迹到候选  /  2000 步，按胜出轨迹统计',1,3,w=13)
    for i,col in enumerate(['ever','projected_steps','quant_hit']):
        p=full[full.budget==2000].set_index(k).loc[order,col].to_numpy().reshape(4,2)
        for j in [0,1]:
            bars=a[i].barh(np.arange(4)+.36*j,100*p[:,j],height=.33,color=['#305984','#00a38e'][j],label=B[j])
            a[i].bar_label(bars,fmt='%.1f',padding=3)
        a[i].set_yticks(np.arange(4)+.18,[r[0] for r in order[::2]] if not i else ['']*4)
        a[i].set(xlim=(0,100),title=['曾撞边的轨迹','被投影的更新步','量化后仍撞边'][i],xlabel='%')
    a[0].legend()
    close('06')
    a=fig('07    器件维度  /  2000 步，Model C 所有起点与两种边界合计',h=9)
    h=d.query("scope=='Full' and budget==2000 and level=='start' and method.str.endswith('_C')").groupby(['topology','field'])[['ever_low','ever_high','quant_low','quant_high']].mean().loc[idx]
    for j,(key,name) in enumerate(zip(h,['曾到下界','曾到上界','量化下界','量化上界'])):
        a.scatter(h[key]*100,range(32),color=colors[j],label=name,marker=['o','s','x','+'][j],s=52)
    a.set_yticks(range(32),[t+'   '+f for t,f in idx]);a.invert_yaxis();a.set_xlabel('比例 (%)');a.legend()
    close('07')
    a=fig('08    同一器件组合的双向复评  /  点在虚线上方表示另一代理误差更高',1,2)
    for i,suffix in enumerate(['_C','_GNN']):
        for j,t in enumerate(REG):
            h=x[(x.topology==t)&x.method.str.endswith(suffix)]
            a[i].scatter(h.rmse,h.cross_full,color=colors[j],alpha=.55,s=14,label=t)
        a[i].plot([.002,10],[.002,10],ls='--',color='#627383')
        a[i].set(xscale='log',yscale='log',title=['Model C 选出的 640 条','GNN 选出的 640 条'][i],xlabel='自评全带 RMSE (dB)',ylabel='交叉全带 RMSE (dB)')
        a[i].legend()
    close('08')
    a=fig('09    目标分组  /  2000 步全带预测均值')
    for i,sc in enumerate(['Regular','Difficult','Full']):
        q=s[(s.scope==sc)&(s.topology=='All')&(s.budget==2000)].set_index(k).loc[order]
        a.bar(np.arange(8)+i*.25,q.rmse,width=.23,label=sc,color=[colors[2],colors[1],colors[6]][i])
    a.set_xticks(np.arange(8)+.25,labels);a.set(yscale='log',ylabel='RMSE (dB)');a.legend()
    close('09')
    a=fig('10    连续与量化  /  对同一胜者进行比较',1,2)
    h=x[x.method.str.endswith('_C')]
    for j in range(4):
        g=group(h,j)
        a[0].scatter(g.continuous_rmse,g.rmse,color=colors[j],s=12,alpha=.6,label=labels[j])
        g=g.groupby('budget').quantization_db.mean()
        a[1].plot(range(4),g,marker='o',color=colors[j])
    a[0].plot([.001,10],[.001,10],'--',color='grey')
    a[0].set(xscale='log',yscale='log',xlabel='连续全带 RMSE (dB)',ylabel='量化全带 RMSE (dB)');a[0].legend()
    a[1].set_xticks(range(4),T);a[1].set(xlabel='预算',ylabel='量化减连续的平均差 (dB)')
    close('10')
    a=fig('11    三起点批次优化段耗时  /  不同执行方式，不能直接归因于模型')
    for j in [1,3,5,7]:
        a.plot(range(4),group(full,j).seconds,marker='o',color=colors[j],ls='--' if j in [3,7] else '-',label=labels[j])
    a.set_xticks(range(4),T);a.set(yscale='log',ylabel='秒，Model C 为并行摊销',xlabel='预算');a.legend()
    close('11')
    a=fig('12    支持域与外推  /  2000 步，分母 40')
    g=full[full.budget==2000].set_index(k).loc[order]
    heat(a,100*g[['sparse','ab_sparse','outside_ab_train','outside_ab_box','physical_tail']].values,labels,['历史稀疏','AB 稀疏','AB 极值外','AB 采样盒外','物理代理尾部'],50)
    a.set_xlabel('候选占比 (%)')
    close('12')
def cases():
    focus=jread(R/'analysis.json')['focus']
    out=REPORT/'cases'
    out.mkdir(exist_ok=True)
    for uid in focus:
        h=x[x.short==uid]
        i=int(h.batch.iloc[0][:2])
        assert len(h)==32
        h.to_csv(out/(uid+'.csv'),index=False)
        axes=fig(uid+'    /    '+h.topology.iloc[0]+'    /    '+h.category.iloc[0],3,2,h=10.2,w=12)
        a,b,c,d,e,g=axes.flat
        a.semilogx(freq.hz/1e9,tgt['target_db'][i],color='black',lw=2.5,label='目标')
        for j in range(8):
            v=group(h,j)
            w=v.iloc[-1]
            a.semilogx(freq.hz/1e9,z['mc' if j<4 else 'gnn'][w.name],color=colors[j],ls='--' if j%2==0 else '-',lw=1.25,label=labels[j])
            b.plot(range(4),v.rmse,marker='o',color=colors[j])
            if j<4:
                u=read_npz(R/'batches'/(w.batch+'.npz'))
                k0=w.start-1
                c.plot(abs(u['grad'][:,k0]).max(1),color=colors[j],alpha=.9)
                d.plot(abs(u['raw'][:,k0]-u['z'][1:,k0]).sum(1).cumsum(),color=colors[j])
            if j==3:
                for name,col in zip(REG[w.topology]['order'],u['z'][:,k0].T):
                    e.plot(col,label=name)
                g.semilogx(freq.hz/1e9,tgt['target_db'][i],color='black',label='目标',lw=2)
                for key,color in [('mc',colors[3]),('gnn',colors[5])]:
                    g.semilogx(freq.hz/1e9,z[key][w.name],color=color,ls='--',label=key)
        a.set(title='2000 步量化自评',xlabel='GHz',ylabel='dB');a.legend(ncol=3,fontsize=7)
        b.set_xticks(range(4),T);b.set(title='各预算全带误差',yscale='log',ylabel='RMSE (dB)')
        c.set_yscale('symlog',linthresh=1e-6)
        c.set(title='Model C 胜者梯度峰值',ylabel='max |∂L / ∂z|',xlabel='步')
        d.set(title='Model C 胜者累计投影阻断',xlabel='步',ylabel='Σ |raw − z|')
        e.set(title='NN_C  B2 胜者参数轨迹',xlabel='步',ylabel='组内 z')
        e.legend(ncol=3,fontsize=7)
        g.set(title='NN_C  B2 同一候选的双代理复评',xlabel='GHz',ylabel='dB');g.legend()
        close(uid)
if __name__=='__main__':plots();cases()
