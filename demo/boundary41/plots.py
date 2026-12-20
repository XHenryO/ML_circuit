"""Paired comparisons, trajectory diagnostics and log-frequency case sheets."""
from boundary41.stats import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

FIG=REPORT/'figures'
mpl.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10,
    'axes.spines.right':False,'axes.spines.top':False,'axes.titleweight':'bold','axes.titlepad':9,
    'text.color':'#18324a','axes.labelcolor':'#18324a','axes.edgecolor':'#91a0a8','axes.axisbelow':True,
    'axes.grid':True,'grid.alpha':.21,'pdf.fonttype':42,'axes.formatter.use_mathtext':False})
pairs=[(m,b) for m in METHODS for b in DIR]
colors=['#ffb969','#ea8117','#ab490f','#7bc79b','#15966b','#065c4b']
labels=[m.split('_')[0]+' '+b for m,b in pairs]
ls=[':', '--','-']*2
def get(name):return csv(TAB/(name+'.csv'))
def canvas(name,title,n=2,k=2,height=None,legend=True):
    fig,axes=plt.subplots(n,k,figsize=(13,height or 3.65*n+1.2),squeeze=False)
    fig.suptitle(title,x=.065,y=.985,ha='left',fontweight='bold',fontsize=16)
    if legend:
        handles=[Line2D([0],[0],color=c,lw=3,ls=l,label=t) for c,l,t in zip(colors,ls,labels)]
        fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.99,.985),ncol=3,frameon=False,fontsize=9)
    def savefig():
        fig.tight_layout(rect=[.01,.01,.99,1-.85/fig.get_figheight()],h_pad=2,w_pad=2)
        for ext in ['png','pdf']: fig.savefig(FIG/(name+'.'+ext),dpi=300)
        plt.close(fig)
    return axes.flatten(),savefig
def groups(x):
    u=x.groupby(GROUP)
    return [u.get_group(p) for p in pairs]
def bars(ax,x,col,title,pct=False):
    vals=[v[col].mean() for v in groups(x)]
    rect=ax.bar(labels,vals,color=colors,width=.68)
    ax.bar_label(rect,labels=[f'{v:.0%}' if pct else f'{v:.3f}' for v in vals],padding=3,fontsize=9)
    ax.set_ylim(0,max(vals)*1.22+.0001)
    if pct: ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.tick_params(axis='x',labelsize=8)
    ax.set_title(title)
def series(ax,x,y,title,log=False):
    for j,g in enumerate(groups(x)):
        ax.plot(g[xcol] if (xcol:='iteration') in g else np.arange(len(g)),g[y],color=colors[j],ls=ls[j],lw=2)
    if log:ax.set_yscale('log')
    ax.set_title(title);ax.set_xlabel('Adam 更新次数')
def main(run):
    FIG.mkdir(exist_ok=True)
    y=read(run,'all_starts');h=read(run,'optimization_history')
    x=y[y.selected];r=x[x.category!='difficult']
    a,end=canvas('01_regular','常规目标  /  32 个目标的预测匹配')
    for ax,col,title in zip(a,['mean','median','pooled','core'],['逐目标均值','中位数','池化 RMSE','核心频带均值']):
        bars(ax,get('regular_method_comparison'),col,title+'  ·  dB')
    end()
    a,end=canvas('02_scopes','不同目标集的预测表现',2,3)
    for i,(label,w) in enumerate(strata(x).items()):
        bars(a[i],w,'rmse',label+'  ·  平均 RMSE (dB)')
        for j,g in enumerate(groups(w)):
            a[i+3].plot([str(v) for v in TH],[(np.maximum(g.rmse,g.core)<=v).mean() for v in TH],
                        ls=ls[j],color=colors[j],marker='o',ms=4)
        a[i+3].set(title='全带和核心同时达标',xlabel='阈值 (dB)',ylim=(-.03,1.04))
        a[i+3].yaxis.set_major_formatter(PercentFormatter(1))
    end()
    a,end=canvas('03_topology','四拓扑  /  每种拓扑 10 个目标')
    for ax,(t,g) in zip(a,x.groupby('topology')):bars(ax,g,'rmse',t+'  ·  平均 RMSE (dB)')
    end()
    a,end=canvas('04_distribution','全体目标  /  预测误差与搜索位移')
    for j,g in enumerate(groups(x)):
        a[0].step(sorted(g.rmse),np.arange(1,41)/40,color=colors[j],ls=ls[j],lw=2)
    a[0].set(xscale='log',xlabel='全带 RMSE (dB)',title='经验累积分布')
    for ax,k,title in zip(a[1:],['rmse','displacement','radius01'],['全带 RMSE (dB)','全局归一化位移','0.1 半径内训练点数']):
        box=ax.boxplot([g[k] for g in groups(x)],patch_artist=True,tick_labels=labels,medianprops={'color':'#102432'})
        for rect,c in zip(box['boxes'],colors):rect.set_facecolor(c)
        ax.set_title(title);ax.tick_params(axis='x',labelsize=8)
        if k=='rmse':ax.set_yscale('log')
    end()
    a,end=canvas('05_limits','触边与投影  /  全部起点',3,2)
    for ax,col,title in zip(a,['ever','best_hit','final_hit','persistent','projection_count','blocked'],
             ['曾触边','最优连续点触边','第 200 步触边','最后 20 步同维持续向外','每条轨迹平均截断次数','每条轨迹截断量之和的均值 (z)']):
        bars(ax,y,col,title,col not in ['projection_count','blocked'])
    end()
    p=get('parameter_level_analysis')
    order=p[['topology','field']].drop_duplicates()
    a,end=canvas('06_devices','器件级边界诊断  /  每列 30 条同拓扑轨迹',1,3,11,False)
    for ax,col,title in zip(a,['coverage','persistent','projection_rate'],['坐标范围占比 (%)','持续向外 (%)','逐维截断率 (%)']):
        pivot=p.pivot(index=['topology','field'],columns=GROUP,values=col).reindex(columns=pd.MultiIndex.from_tuples(pairs))
        v=pivot.values*100
        ax.grid(False);ax.imshow(v,cmap='YlGnBu',aspect='auto',vmin=0,vmax=100)
        ax.set_xticks(range(6),['R0','R1','R2','N0','N1','N2'])
        ax.set_yticks(range(len(v)),[t.replace('CTLE-','').replace('-CTLE','')+'  '+k for t,k in pivot.index] if ax==a[0] else [])
        ax.set_title(title)
        for (i,j),n in np.ndenumerate(v):ax.text(j,i,f'{n:.0f}',ha='center',va='center',fontsize=8,color='white' if n>55 else '#142e44')
        ax.set_xlabel('R = Random    N = NN    数字为边界编号')
    end()
    a,end=canvas('07_budget','全部轨迹  /  200 次更新的收敛过程')
    for ax,(col,op,title) in zip(a,[('loss_db2','mean','平均损失'),('loss_db2','median','中位损失'),('best_loss','mean','历史最低损失的均值')]):
        w=h.groupby(GROUP+['iteration'])[col].agg(op).reset_index()
        series(ax,w,col,title+' (dB²)',True)
    for j,g in enumerate(groups(y)):
        a[3].step(sorted(g.best_iteration),np.arange(1,121)/120,ls=ls[j],color=colors[j],lw=2)
    a[3].set(title='最优步数累积分布',xlabel='达到最低连续损失的步数')
    end()
    a,end=canvas('08_pairs','同目标最优候选  /  对角线下方表示改善',2,3)
    for j,(m,sub) in enumerate([(m,x[x.method==m]) for m in METHODS]):
        w=sub.pivot(index='target_uid',columns='boundary',values='rmse')
        for ax,(f,t) in zip(a[j*3:],combinations(DIR,2)):
            ax.plot([.01,20],[.01,20],color='#728193',ls='--')
            ax.scatter(w[f],w[t],color=colors[1+j*3],s=20)
            ax.set(xscale='log',yscale='log',xlabel=f+' (dB)',ylabel=t+' (dB)',title=m+'  ·  '+t+' vs '+f)
    end()
    a,end=canvas('09_support','训练支持、外推与多起点差异')
    for j,g in enumerate(groups(x)):
        a[0].scatter(g.k20,g.rmse,s=23,alpha=.68,color=colors[j])
    a[0].set(yscale='log',title='第 20 近邻距离与预测误差',xlabel='K20 距离',ylabel='RMSE (dB)')
    bars(a[1],x,'risk','训练逐维越界或 K20 稀疏',True)
    bars(a[2],get('multistart'),'rmse_std','三起点全带 RMSE 标准差均值 (dB)')
    bars(a[3],get('multistart'),'pair_param','三起点两两参数距离均值')
    end()
    a,end=canvas('10_influence','全体目标  /  平方误差集中度与单目标影响',1,2,5)
    for j,g in enumerate(groups(get('outlier_detection').query('scope=="Full"'))):
        for ax,col,title in zip(a,['share','influence'],['平方误差贡献比例','移除一个目标后均值下降 (dB)']):
            ax.plot(np.arange(1,41),sorted(g[col],reverse=True),ls=ls[j],color=colors[j],lw=2)
            ax.set(title=title,xlabel='组内从高到低排序')
    end()
    curves(run,x,h)

def curves(run,x,h):
    cases=REPORT/'cases';cases.mkdir(exist_ok=True)
    t=np.load(run/'targets.npz')
    hz=t['hz200']
    y={b:np.load(run/v/'predictions.npz')['quantized_db'] for b,v in DIR.items()}
    def plot(ax,s,title):
        g=x[x.short==s]
        tar=t['target_db'][list(t['target_uid']).index(g.target_uid.iloc[0])]
        ax.semilogx(hz,tar,c='#172331',lw=2,label='Target')
        df=dict(hz=hz,target=tar)
        for j,one in enumerate(groups(g)):
            r=one.iloc[0]
            db=y[r.boundary][int(r.prediction_row)]
            df[labels[j]]=db
            ax.semilogx(hz,db,c=colors[j],ls=ls[j],lw=1.8)
        ax.set(title=title+'  ·  '+s,xlabel='频率 (Hz)   黑线为目标',ylabel='预测幅度 (dB)')
        pd.DataFrame(df).to_csv(cases/(s+'.csv'),index=False)
    a,end=canvas('11_path','历史 Path 异常目标  /  GNN 预测与参数演化',3,2)
    for i,s in enumerate(SPECIAL):
        plot(a[i],s,['117','120'][i])
        g=h[(h.short==s)&h.selected]
        for k,f in enumerate(['si_rs_ohm','si_rmul_ohm']):
            series(a[2+2*k+i],g,f,['RS','Rmul'][k]+' (Ω)  ·  各方案胜出轨迹')
    end()
    w=x.pivot(index='short',columns=GROUP,values='rmse')
    gain=w['Random_GNN','B0']-w['Random_GNN','B2']
    gap=(w['Random_GNN','B2']-w['NN_GNN','B2']).abs()
    pair=get('candidate_paired_comparison').query('scope=="Full" and method!="NN vs Random"')
    worst=pair.loc[pair.improvement.idxmin()]
    a,end=canvas('12_cases','代表案例  /  量化后 GNN 频响')
    for ax,s,title in zip(a,[gain.idxmax(),worst.short,gap.idxmin(),w['Random_GNN','B2'].idxmax()],
          ['随机 B2 相比 B0 改善最大',worst.method.split('_')[0]+' '+worst.comparison+' 最大恶化','B2 两法最接近','随机 B2 最大残差']):
        plot(ax,s,title)
    end()
    a,end=canvas('13_start','同一起点  /  参数范围与损失',2,2,8)
    bounds=read(run,'parameter_bounds')
    for j,m in enumerate(METHODS):
        s=gain.idxmax()
        row=x[(x.short==s)&(x.method==m)&(x.boundary=='B2')].iloc[0]
        g=h[(h.short==s)&(h.method==m)&(h.start==row.start)]
        box=bounds[(bounds.target_uid==row.target_uid)&(bounds.method==m)&(bounds.start==row.start)]
        for i,b in enumerate(DIR):
            v=box[box.boundary==b];w=g[g.boundary==b]
            fields=list(v.field)
            a[j].hlines(np.arange(len(v))+.19*(i-1),v.zmin,v.zmax,colors=colors[j*3+i],lw=4)
            a[2+j].plot(w.iteration,w.loss_db2,ls=ls[i],color=colors[j*3+i],lw=2)
        a[j].scatter(v.z0,np.arange(len(v)),color='black',s=12,zorder=3)
        a[j].set(yticks=np.arange(len(v)),yticklabels=fields,title=m+'  ·  '+s+'  #'+str(row.start),xlabel='原始 z 坐标，黑点为起点')
        a[2+j].set(yscale='log',title='加权损失 (dB²)',xlabel='Adam 更新次数')
    end()
if __name__=='__main__':main(ROOT/sys.argv[1])
