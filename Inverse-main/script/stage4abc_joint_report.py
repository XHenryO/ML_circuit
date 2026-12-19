"""Publication figures and Chinese report generated from the joint research tables."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

from stage4abc_joint_neighbors import TOPS, CORE, CX, FULL, LOW, MLP, RAW, REL, SHAPE, discrete_front


COLORS = ['#1D5C9B','#C86E2A','#39826D','#755399']
SHORT = dict(zip(TOPS,('SD','IND','RC','Path')))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'figure.dpi':115,'pdf.fonttype':42})


def table(root,name):
    return pd.read_csv(root/'tables'/(name+'.csv'))


def draw(root,fig,name):
    for suffix in ('png','pdf'):
        fig.savefig(root/'figures'/f'{name}.{suffix}',dpi=170,bbox_inches='tight')
    plt.close(fig)


def performance(root,q):
    metrics = {'peak_ghz':'Peak frequency (GHz)','peaking_db':'Peaking (dB)',
               'peak_gain_db':'Peak gain (dB)','lf_gain_db':'LF gain (dB)',
               'power_mw':'Power (mW)','post_3db_ghz':'Post-peak 3 dB frequency (GHz)'}
    fig,ax = plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for axes,(metric,label) in zip(ax.ravel(),metrics.items()):
        s = q[(q.metric==metric)&(q.subset=='OP')]
        for j,t in enumerate(TOPS):
            for i,ds in enumerate(('AB','ABC')):
                a = s[(s.topology==t)&(s.dataset==ds)].iloc[0]
                x = j+(i-.5)*.19
                color = COLORS[j]
                axes.vlines(x,a.p05,a.p95,color=color,lw=1.3,alpha=.55)
                axes.vlines(x,a.p25,a.p75,color=color,lw=4)
                axes.scatter(x,a['median'],facecolors=color if i else 'white',edgecolors=color,
                             zorder=3,s=40,label=ds if j==0 else None)
        axes.set(xticks=range(4),xticklabels=SHORT.values(),ylabel=label,title='OP pass')
    ax[0,0].legend(title='Open vs filled',fontsize=8)
    draw(root,fig,'01_performance_distributions')


def coverage_plot(root,cells,intersection):
    q = cells[(cells['subset']=='OP')&(cells.x=='peak_ghz')&(cells.y=='peaking_db')]
    fig,ax = plt.subplots(2,4,figsize=(15.2,6.6),layout='constrained')
    scales = LogNorm(vmin=1,vmax=max(2,q.ABC.max()))
    for i,ds in enumerate(('AB','ABC')):
        for j,t in enumerate(TOPS):
            s = q[q.topology==t].pivot(index='iy',columns='ix',values=ds)
            a = ax[i,j]
            im = a.imshow(np.ma.masked_less(s.to_numpy(),1),origin='lower',aspect='auto',cmap='Blues',norm=scales)
            if ds=='ABC':
                k = q[(q.topology==t)&q.new_cell]
                a.scatter(k.ix,k.iy,marker='s',s=62,facecolors='none',edgecolors='#D66728',linewidths=1.4)
            a.set(title=f'{SHORT[t]} · {ds}',xticks=range(11),
                  xticklabels=['.0001','.1','1','5','10','20','30','35','40','48','60'],
                  yticks=range(7),yticklabels=[0,1,3,6,10,15,20])
            a.tick_params(axis='x',rotation=35,labelsize=7)
            if j==0:
                a.set_ylabel('Peaking bin lower edge (dB)')
            if i==1:
                a.set_xlabel('Peak frequency bin lower edge (GHz)')
    fig.colorbar(im,ax=ax.ravel().tolist(),shrink=.75,label='OP designs (log scale)')
    draw(root,fig,'02_peak_peaking_coverage')
    s = intersection[(intersection.subset=='OP')&(intersection.x=='peak_ghz')&(intersection.y=='peaking_db')].copy()
    s['degree'] = s.membership.map(lambda x:0 if x=='none' else len(x.split('|')))
    fig,ax = plt.subplots(1,3,figsize=(12.8,4),layout='constrained')
    for a,m in zip(ax,(1,5,10)):
        z = s[s.min_n==m].groupby(['dataset','degree']).cells.sum().unstack().reindex(columns=range(5),fill_value=0).fillna(0)
        a.bar(np.arange(5)-.18,z.loc['AB'],.34,label='AB',color='#7696B6')
        a.bar(np.arange(5)+.18,z.loc['ABC'],.34,label='ABC',color='#D27D48')
        a.set(xticks=range(5),xlabel='Number of topologies occupying cell',ylabel='Cells',title=f'At least {m} OP designs per topology')
    ax[0].legend()
    draw(root,fig,'03_coverage_intersections')


def match_plot(root,full,fixed,ecdf):
    fig,ax = plt.subplots(2,4,figsize=(14,7.2),layout='constrained')
    reps = [(FULL,1.,'Full magnitude · 1 dB'),(CORE,1.,'Core magnitude · 1 dB'),
            (RAW,10.,'Raw circular phase · 10°'),(REL,10.,'Relative circular phase · 10°')]
    for j,(rep,th,title) in enumerate(reps):
        a = full if rep in (FULL,CORE) else fixed[fixed.query_source.eq('historical_validation')]
        s = a[(a.representation==rep)&(a.subset=='OP')&np.isclose(a.threshold,th)]
        for i,ds in enumerate(('AB','ABC')):
            z = s[s.dataset.eq(ds)].pivot(index='source',columns='target',values='match_rate').reindex(index=TOPS,columns=TOPS).to_numpy()*100
            im = ax[i,j].imshow(z,vmin=0,vmax=100,cmap='Blues')
            for k,l in np.ndindex(z.shape):
                ax[i,j].text(l,k,f'{z[k,l]:.0f}',ha='center',va='center',color='white' if z[k,l]>62 else '#183761')
            scope = 'all scans' if rep in (FULL,CORE) else 'fixed validation'
            ax[i,j].set(xticks=range(4),xticklabels=SHORT.values(),yticks=range(4),yticklabels=SHORT.values(),
                        title=f'{ds} · {title}\n{scope}',xlabel='Reference topology',ylabel='Query topology')
    fig.colorbar(im,ax=ax.ravel().tolist(),shrink=.70,label='Matching (%)')
    draw(root,fig,'04_directional_matching')
    fig,ax = plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
    pair = [('SD-CTLE','CTLE-RC'),('CTLE-RC','SD-CTLE'),('CTLE-IND','SD-CTLE'),('CTLE-Path','CTLE-IND')]
    for a,rep in zip(ax,(FULL,CORE)):
        for c,(s,t) in zip(COLORS,pair):
            z = ecdf[(ecdf.representation==rep)&(ecdf.subset=='OP')&(ecdf.source==s)&(ecdf.target==t)&(ecdf.threshold>0)]
            a.semilogx(z.threshold,z.cdf,color=c,label=f'{SHORT[s]} → {SHORT[t]}')
        a.axvline(1,color='#666',ls=':')
        a.set(xlabel='Nearest-neighbor RMS (dB)',ylabel='CDF',title=rep,ylim=(0,1.03),xlim=(.02,10))
    ax[0].legend(fontsize=8)
    draw(root,fig,'05_nearest_distance_ecdf')


def fairness_plot(root,eq,feas):
    s = eq[(eq.query_source=='historical_validation')&(eq.representation==FULL)&(eq.subset=='OP')&
           (eq.region=='OP')&np.isclose(eq.threshold,1)&(eq.source!=eq.target)]
    order = ['AB_full','ABC_full','AB_equal','ABC_equal','B_equal','C_equal']
    z = s.groupby(['comparison','repeat']).match_rate.mean().groupby('comparison').agg(['mean','std']).reindex(order)
    fig,a = plt.subplots(figsize=(9,4.5),layout='constrained')
    a.bar(order,z['mean']*100,yerr=z['std'].fillna(0)*100,color=['#7798B8','#255680','#729576','#3F7458','#E5A774','#CB7237'],
          capsize=4)
    a.set(ylabel='Mean directed cross-topology match (%)',title='Fixed historical OP queries · full magnitude ≤1 dB')
    a.tick_params(axis='x',rotation=17)
    draw(root,fig,'06_equal_size_controls')
    fig,ax = plt.subplots(1,2,figsize=(11.8,4),layout='constrained')
    for a,fold in zip(ax,('historical_validation','new_C')):
        s = feas[(feas.query_source==fold)&(feas.source=='all')&(feas.region=='core_OP')&
                 (feas.representation==FULL)&(feas.dataset=='ABC')]
        for r in s.itertuples():
            a.plot(range(5),[getattr(r,f'K{k}')/r.query_n*100 for k in range(5)],marker='o',label=f'{r.threshold:g} dB')
        a.set(title=fold,xlabel='Feasible topology count K',ylabel='Core OP targets (%)',xticks=range(5))
    ax[0].legend(title='RMS tolerance',fontsize=8)
    draw(root,fig,'07_feasible_topology_count')


def inverse_plot(root,front,sens,cases,waves):
    s = sens[(sens.query_source=='historical_validation')&(sens.region=='core_OP')&(sens.source=='all')].set_index('constraint')
    grid = np.array([[s.loc[f'gain{g:g}_power{p:g}','rate'] if f'gain{g:g}_power{p:g}' in s.index else 0
                      for p in (.5,1,2,np.inf)] for g in (-np.inf,-10,-5,0)])
    fig,ax = plt.subplots(1,2,figsize=(12,5),layout='constrained')
    ax[0].imshow(grid*100,vmin=0,vmax=100,cmap='Blues')
    for i,j in np.ndindex(grid.shape):
        ax[0].text(j,i,f'{grid[i,j]:.1%}',ha='center',va='center',color='white' if grid[i,j]>.60 else '#183761')
    ax[0].set(xticks=range(4),xticklabels=['0.5','1','2','None'],yticks=range(4),
              yticklabels=['None','−10','−5','0'],xlabel='Power cap (mW)',ylabel='Minimum peak gain (dB)',
              title='Historical core OP queries with a candidate')
    use = cases[(cases.kind=='SD_RC_matched_core')&(cases.role=='query')]
    u = use.uid.iloc[0] if len(use) else front.query_uid.iloc[0]
    z = front[front.query_uid==u]
    m = None
    for t,color in zip(TOPS,COLORS):
        a = z[z.target==t]
        if len(a):
            m = ax[1].scatter(a.power_mw,a.peak_gain_db,c=a.error_db,vmin=0,vmax=1,cmap='viridis',
                         edgecolors=color,lw=2,s=42,label=SHORT[t])
    if m is not None:
        fig.colorbar(m,ax=ax[1],label='Full RMS (dB)')
    ax[1].set(xlabel='Power (mW)',ylabel='Peak gain (dB)',title='Discrete candidate Pareto fronts · one query')
    ax[1].legend(fontsize=8)
    draw(root,fig,'08_gain_power_and_pareto')
    for name,selection in [('sd_rc',cases.kind.eq('SD_RC_matched_core')),
                           ('ind_path',cases.topology.isin(['CTLE-IND','CTLE-Path']) & cases.role.eq('query'))]:
        ids = cases.loc[selection,'case_id'].unique()
        if not len(ids):
            continue
        fig,ax = plt.subplots(len(ids),2,figsize=(12,3.5*len(ids)),layout='constrained',squeeze=False)
        for i,c in enumerate(ids):
            case = cases[cases.case_id==c].set_index('role')
            for k,(role,z) in enumerate(waves[waves.case_id==c].groupby('role',sort=False)):
                color = '#111827' if role=='query' else COLORS[TOPS.index(role)]
                s = case.loc[role]
                leg = f'{role} · {s.power_mw:.2f} mW'
                ax[i,0].semilogx(z.frequency_hz/1e9,z.magnitude_db,color=color,lw=1.2,label=leg)
                ax[i,1].semilogx(z.frequency_hz/1e9,z.phase_deg,color=color,lw=1.2)
            ax[i,0].legend(fontsize=7)
            ax[i,0].set(title=c,ylabel='Magnitude (dB)',xlabel='Frequency (GHz)')
            ax[i,1].set(title='Raw wrapped phase',ylabel='Phase (°)',xlabel='Frequency (GHz)')
            for a in ax[i]:
                a.axvspan(10,40,color='#bbbbbb',alpha=.15)
        draw(root,fig,f'09_{name}_representative_bode')


def ml_plot(root,h,embed,err):
    s = h[(h.query_source=='historical_validation')&(h.region=='OP')&
          (h.source=='all')&(h.reference_subset=='OP')].sort_values('mean_purity')
    fig,ax = plt.subplots(1,3,figsize=(16,5.1),layout='constrained',width_ratios=[1.15,1,1])
    ax[0].barh(range(len(s)),s.mean_purity,color='#367EA2')
    ax[0].set(yticks=range(len(s)),yticklabels=s.representation,xlim=(0,1.01),
              xlabel='Same-topology fraction among 5 nearest',title='Fixed validation · OP')
    for a,name in zip(ax[1:],('pca','tsne')):
        if name+'_x' not in embed:
            a.set_axis_off()
            continue
        for color,t in zip(COLORS,TOPS):
            q = embed[embed.topology==t]
            a.scatter(q[name+'_x'],q[name+'_y'],s=10,alpha=.48,color=color,label=SHORT[t])
        a.set(title=f'MLP200 raw dB · {name.upper()}',xlabel='Component 1',ylabel='Component 2')
    ax[2].legend(fontsize=8)
    draw(root,fig,'10_feature_separability')
    s = err[(err.source=='CTLE-Path')&(err.stratum=='top_decile')&(err.subset=='all')&
            (err.representation==LOW)]
    if not len(s):
        return
    order = ['AB_full','ABC_full','AB_equal','ABC_equal','B_equal','C_equal']
    z = s.groupby(['target','comparison']).median(numeric_only=True)['median'].unstack().reindex(index=TOPS,columns=order)
    fig,a = plt.subplots(figsize=(10,4.7),layout='constrained')
    z.plot.bar(ax=a,rot=0,width=.83)
    a.set(title='Path historical high-error targets · 100 kHz–100 MHz',
          ylabel='Median nearest RMS (dB)',xlabel='Reference topology')
    a.legend(fontsize=8,ncol=2)
    draw(root,fig,'11_path_historical_high_error')


def perc(x):
    return f'{x:.1%}' if pd.notna(x) else '—'


def num(x,n=2):
    return f'{x:.{n}f}' if pd.notna(x) and np.isfinite(x) else '—'


def get(df,**filters):
    for k,v in filters.items():
        df = df[np.isclose(df[k],v)] if isinstance(v,float) else df[df[k].eq(v)]
    return df


def scalar(df,key,**filters):
    z = get(df,**filters)[key]
    return z.iloc[0] if len(z) else np.nan


def global_front(root,front):
    if front.empty:
        return front
    ids = []
    for _,q in front.groupby('query_uid',sort=False):
        z = discrete_front(q.error_db.to_numpy(),q.power_mw.to_numpy(),
                           q.peak_gain_db.to_numpy(),np.arange(len(q)))
        ids.extend(q.index[z])
    glob = front.loc[ids].copy()
    glob.to_csv(root/'tables/pareto_global_candidates.csv',index=False,encoding='utf-8-sig')
    summary = []
    for (fold,src),z in glob.groupby(['query_source','source']):
        for region,selection in [('all',np.ones(len(z),bool)),('OP',z.query_OP),
                                 ('core_OP',z.query_core),('main_OP',z.query_main),('high_OP',z.query_high)]:
            a = z[selection]
            for t in TOPS:
                v = a[a.target==t]
                summary.append(dict(query_source=fold,source=src,region=region,topology=t,
                    frontier_candidates=len(v),queries_with_topology=v.query_uid.nunique(),
                    queries_with_global_front=a.query_uid.nunique()))
    pd.DataFrame(summary).to_csv(root/'tables/pareto_global_topologies.csv',index=False,encoding='utf-8-sig')
    return glob


def write_report(root,meta,topology,sub,cells,inters,full,fixed,eq,feas,h,sens,win,front,
                 div,err,pair,special,cases,checks):
    count = get(sub,subset='OP')
    a,b = (get(count,dataset=k).set_index('topology') for k in ('AB','ABC'))
    z = get(cells,subset='OP',x='peak_ghz',y='peaking_db')
    cv = get(inters,subset='OP',x='peak_ghz',y='peaking_db')
    robust = {}
    for n in (1,5,10):
        robust[str(n)] = {}
        for k in ('AB','ABC'):
            c = get(cv,dataset=k,min_n=n)
            no = int(c.loc[c.membership.eq('none'),'cells'].sum())
            degrees = c.membership.map(lambda x:0 if x=='none' else len(x.split('|')))
            robust[str(n)][k] = dict(occupied=int(c.cells.sum())-no,unoccupied=no,
                                      exclusive=int(c.loc[degrees.eq(1),'cells'].sum()),
                                      shared=int(c.loc[degrees.ge(2),'cells'].sum()))
    ff = get(feas,query_source='historical_validation',source='all',region='core_OP',
             representation=FULL,threshold=1.,dataset='ABC').iloc[0]
    ee = get(eq,query_source='historical_validation',representation=FULL,subset='OP',region='OP',threshold=1.)
    ee = ee[ee.source.ne(ee.target)]
    rates = ee.groupby('comparison')['mean'].mean().to_dict()
    shape = get(fixed,query_source='historical_validation',dataset='ABC',subset='OP')

    def m(source,target,rep,th):
        return float(scalar(shape,'match_rate',source=source,target=target,representation=rep,threshold=th))

    def hmetric(rep):
        return float(scalar(h,'mean_purity',query_source='historical_validation',source='all',
                            region='OP',reference_subset='OP',representation=rep))

    def min_gate(cons,region='core_OP'):
        return float(scalar(sens,'rate',query_source='historical_validation',source='all',
                            region=region,constraint=cons))

    reps = [FULL,MLP,SHAPE,RAW,REL,CX,CORE,LOW]
    r_rates = {t:{k:m(t,'CTLE-RC' if t=='SD-CTLE' else 'SD-CTLE',k,
                      .05 if k==CX else 10. if k in (RAW,REL) else 1.) for k in reps}
               for t in ('SD-CTLE','CTLE-RC')}
    pd.DataFrame([dict(source=t,target='CTLE-RC' if t=='SD-CTLE' else 'SD-CTLE',
                       representation=k,match_rate=rate) for t in r_rates for k,rate in r_rates[t].items()]
                 ).to_csv(root/'tables/sd_rc_selected_metrics.csv',encoding='utf-8-sig',index=False)
    high = get(err,source='CTLE-Path',target='CTLE-Path',subset='all',stratum='top_decile',representation=LOW)
    high_result = high.groupby('comparison')['median'].mean().to_dict()
    ind_path = {}
    for t in ('CTLE-IND','CTLE-Path'):
        for region in ('core','high','small_ind_H_AB_P20'):
            spec = get(special,topology=t,region=region,query_source='historical_validation')
            if len(spec):
                row = spec.iloc[0].to_dict()
                ind_path[t,region] = row
    sign = get(special,region='nearest_other',query_source='historical_validation')
    lines = [
        '# Stage 4ABC 四拓扑联合研究',
        '', '**研究判断：`PASS_WITH_WARNINGS`。建议进入 Step 2.5 开发侧整合审查。**',
        '',
        f'对 38,000 条正式开发响应复核了来源、频率轴和身份锚。OP Pass 为 {int(b.n.sum()):,}，'
        f'其中核心命中 {int(b.core_n.sum()):,}（AB 为 {int(a.core_n.sum()):,}）。'
        f'固定历史 OP 核心目标在全带 1 dB 下平均可找到 {ff.mean_K:.2f} 个拓扑的真实可行候选。'
        f'等规模历史查询表明，增加候选数量和改变采样分布的效果并不相同。',
        '', '## A · 性能分布与联合覆盖', '',
        '|拓扑|AB → ABC OP 核心数|ABC OP 40–60 GHz ≥3 dB|ABC OP 峰值增益中位 dB|ABC OP 功耗中位 mW|OP 峰频×峰化新增格|',
        '|---|---:|---:|---:|---:|---:|']
    for t in TOPS:
        g = scalar(topology,'median',dataset='ABC',subset='OP',topology=t,metric='peak_gain_db')
        p = scalar(topology,'median',dataset='ABC',subset='OP',topology=t,metric='power_mw')
        lines.append(f'|{t}|{a.loc[t,"core_n"]:,} → {b.loc[t,"core_n"]:,}|{b.loc[t,"high_n"]:,}|'
                     f'{num(g)}|{num(p,3)}|{int(z.loc[z.topology.eq(t),"new_cell"].sum())}|')
    lines += ['', 'OP 峰频×峰化的四拓扑交集采用共同的 77 格。下表按每拓扑在该格的最少样本数判定占格。'
              '频率目标只计算内点峰。核心为 [10,40) GHz × [3,10) dB，扩展为 [5,60) 或 [40,60) GHz 且 Peaking ≥3 dB。',
              '', '|最少设计数|有覆盖 AB → ABC|仅一个拓扑 AB → ABC|至少两个拓扑 AB → ABC|无覆盖 AB → ABC|',
              '|---:|---:|---:|---:|---:|']
    for n,obj in robust.items():
        lines.append('|'+n+'|'+ '|'.join(f'{obj["AB"][k]} → {obj["ABC"][k]}'
                     for k in ('occupied','exclusive','shared','unoccupied'))+'|')
    lines += ['', '完整分位数含 10/25/40/50 GHz 增益、LF 增益、功耗以及有值的 post-peak 3 dB。'
        '峰频和交点缺失单独保留。另有五种联合网格及交集计数。', '',
        '[性能分布](figures/01_performance_distributions.png) · [频响覆盖](figures/02_peak_peaking_coverage.png) · '
        '[交集](figures/03_coverage_intersections.png) · [联合网格表](tables/coverage_comparison.csv) · '
        '[交集表](tables/coverage_intersection.csv)',
        '', '## B/C · 有向最近邻与等样本量对照','',
        '六种欧氏表示在全部 38,000 条上按阶段和拓扑穷举。圆周相位在固定的 3,000 条查询上穷举候选，'
        '用弦距下界排除不可能优于当前值的候选，再用原始角度复核。相对相位减去 100 kHz 相位；'
        '原始相位保留极性。MLP200 直接调用正式 response_matrix 的频点选择，'
        '匹配以共同物理 dB 计量，不使用按拓扑拟合的尺度。复数距离为 √mean(|Hq−Hr|²)。'
        '联合幅相条件在同一条候选记录上校验。',
        '', f'固定历史 OP 查询，1 dB 全带幅度，12 个异拓扑方向等权平均；'
        f'完整 AB→ABC 为 **{perc(rates.get("AB_full",np.nan))} → {perc(rates.get("ABC_full",np.nan))}**。'
        f'等容量 AB→ABC 为 **{perc(rates.get("AB_equal",np.nan))} → {perc(rates.get("ABC_equal",np.nan))}**；'
        f'等容量 4B→4C 为 **{perc(rates.get("B_equal",np.nan))} → {perc(rates.get("C_equal",np.nan))}**。'
        f'等规模参考重抽 {meta["repeats"]} 次，所有查询从参考库全局排除，等规模参考在四拓扑间与 OP 条件内采用共同容量。'
        '历史 Validation 与独立抽取的 4C 开发查询分别统计。',
        '', '[有向热图](figures/04_directional_matching.png) · [累计分布](figures/05_nearest_distance_ecdf.png) · '
        '[等规模图](figures/06_equal_size_controls.png) · [全量匹配](tables/cross_topology_full.csv) · '
        '[固定查询匹配](tables/cross_topology_fixed.csv) · [抽样波动](tables/equal_size_comparison.csv) · '
        '[全带最大误差/P95/关键频点差](tables/fixed_nearest_point_differences.csv)',
        '', '## D/E · 逆向可实现性、同目标功耗与绝对增益',
        '', f'核心 OP 历史目标共 {int(ff.query_n)} 条。1 dB 下 K=0/1/2/3/4 的实际计数为 '
        + '/'.join(str(int(ff[f"K{k}"])) for k in range(5))+
        f'，平均 K={ff.mean_K:.2f}。这些目标本身来自观测电路，K 衡量当前样本库有多少可替代拓扑。',
        '', '|约束（历史核心 OP 目标）|存在可行候选比例|','|---|---:|']
    for k,label in [('full','全带幅度 ≤1 dB'),('core','核心幅度 ≤1 dB'),
                    ('full_core','全带和核心均 ≤1 dB'),('full_gain_minus5','全带 ≤1 dB 且峰值 ≥−5 dB'),
                    ('full_raw_phase_10','全带 ≤1 dB 且原始圆周相位 ≤10°'),
                    ('full_rel_phase_10','全带 ≤1 dB 且相对圆周相位 ≤10°'),('complex','复数 RMS ≤0.05'),
                    ('gain-5_power1','全带 ≤1 dB、峰值 ≥−5 dB、功耗 ≤1 mW'),
                    ('gain0_power0.5','全带 ≤1 dB、峰值 ≥0 dB、功耗 ≤0.5 mW')]:
        lines.append(f'|{label}|{perc(min_gate(k))}|')
    divok = get(div,query_source='historical_validation',query_core=True)
    divok = divok[divok.n_candidates.gt(0)]
    lines += ['', f'在至少一个候选的目标×拓扑组合中，独立参数组合数中位为 **{num(divok.n_candidates.median(),1)}**；'
        f'最远候选到最近幅度候选的同拓扑归一化参数 RMS 中位为 {num(divok.parameter_rms_to_nearest_max.median(),3)}。'
        f'这些候选的功耗跨度中位为 {num((divok.power_max_mw-divok.power_min_mw).median(),3)} mW。'
        '参数差按各自拓扑的固定物理尺度计算。离散 Pareto 最小化幅度误差和功耗、最大化峰值增益，'
        '所有前沿点均有真实 UID；相同目标向量保留一个代表。这是已模拟样本库的前沿。',
        '']
    macro = get(win,query_source='historical_validation',source='macro_4_topologies',region='core_OP',constraint='full')
    lines += ['历史核心目标按来源拓扑平衡后的最低功耗胜出比例为 '+
              '、'.join(f'{r.winner} {perc(r.rate)}' for r in macro.itertuples())+'。','',
        '[K 分布](figures/07_feasible_topology_count.png) · [增益/功耗与 Pareto](figures/08_gain_power_and_pareto.png) · '
        '[各目标可行性](tables/feasible_topology_count.csv) · [参数多解](tables/inverse_parameter_diversity.csv) · '
        '[约束敏感性](tables/gain_power_sensitivity.csv) · [全库前沿](tables/pareto_global_candidates.csv) · '
        '[最低功耗胜出](tables/pareto_topology_comparison.csv)',
        '', '## F · SD-CTLE 与 CTLE-RC','',
        '|固定历史 OP 有向匹配|全带 1 dB|LF 归一化 1 dB|核心 1 dB|原始相位 10°|相对相位 10°|复数 0.05|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for t,r in r_rates.items():
        lines.append(f'|{t} → {"CTLE-RC" if t=="SD-CTLE" else "SD-CTLE"}|'+
                     '|'.join(perc(r[k]) for k in (FULL,SHAPE,CORE,RAW,REL,CX))+'|')
    pp = get(pair,query_source='historical_validation',constraint='full')
    pp_matched = pp[pp.query_topology.isin(['SD-CTLE','CTLE-RC'])]
    rc_win = float(pp_matched.rc_minus_sd_mw.lt(0).mean()) if len(pp_matched) else np.nan
    lines += ['', f'同一个历史 SD/RC 来源目标、两拓扑各有 1 dB 候选时（{len(pp_matched)} 条），'
        f'RC 的最低功耗较低比例为 {perc(rc_win)}，RC−SD 功耗差中位 {num(pp_matched.rc_minus_sd_mw.median(),3)} mW。'
        f'固定参考下，只在本拓扑可匹配且自身等容量匹配率至少 80% 的历史 OP 目标数，'
        f'SD 为 {int(scalar(special,"unique_stable_n",topology="SD-CTLE",region="nearest_other",query_source="historical_validation"))}，'
        f'RC 为 {int(scalar(special,"unique_stable_n",topology="CTLE-RC",region="nearest_other",query_source="historical_validation"))}。'
        '边界支路组有更多参数备选，4C Step 1 显示归一化形状新增比例偏低。'
        '两拓扑高度重叠与历史 MLP 混淆相符，数据未隔离 RC 支路的独立效应。',
        '', '[SD/RC Bode](figures/09_sd_rc_representative_bode.png) · [有向专项统计](tables/sd_rc_overlap.csv) · '
        '[同目标功耗差](tables/sd_rc_same_goal_power.csv) · [专项组分布](tables/physical_group_focus.csv)',
        '', '## G · IND 的核心候选与 Path 的高频、极性和低频误差','']
    for (t,region),r in ind_path.items():
        lines.append(f'- **{t} / {region}**。历史查询 {r["query_n"]} 条，异拓扑最小幅度 RMS 的中位数 '
                     f'{num(r["other_magnitude_median"],3)} dB。约束内仅本拓扑可匹配且自身等规模成功率 ≥80% '
                     f'为 {r["unique_stable_n"]} 条。目标峰值增益中位 {num(r["peak_gain_median"])} dB，'
                     f'功耗中位 {num(r["power_mw_median"],3)} mW。')
    lines += ['', '四拓扑历史 OP 查询的 100 kHz 相位绝对值 >90° 的计数为 '+
        '、'.join(f'{r.topology} {r.lf_polarity_negative_n}/{r.query_n}' for r in sign.itertuples())+
        '。减去低频相位可检验形状重叠，原极性仍影响目标复数传递函数。IND 核心目标数量领先，可优先纳入候选，'
        '小电感优势应在共享增益与功耗阈值下判断。',
        '', '以 Path 的历史 OP 目标为查询，10° 容差内，指向 SD、IND、RC 的原始相位匹配率分别为 '+
        '、'.join(perc(m('CTLE-Path',t,RAW,10.)) for t in TOPS[:3])+
        '。改按相对低频相位，对应比例为 '+
        '、'.join(perc(m('CTLE-Path',t,REL,10.)) for t in TOPS[:3])+
        '。这些是单独的相位距离，幅相联合约束另见候选表。',
        '', f'Path 低频高误差历史目标对同拓扑全量参考的中位 RMS，AB→ABC 为 '
        f'{num(high_result.get("AB_full",np.nan),4)} → {num(high_result.get("ABC_full",np.nan),4)} dB；'
        f'等容量 B→C 为 {num(high_result.get("B_equal",np.nan),4)} → {num(high_result.get("C_equal",np.nan),4)} dB。'
        '高误差标记复用 Step 1 已对齐的 Step 3D 验证结果。候选距离衡量空间支持，实际 GNN 误差尚待重新训练验证。',
        '', '[IND/Path 实例 Bode](figures/09_ind_path_representative_bode.png) · [高误差图](figures/11_path_historical_high_error.png) · '
        '[专项分层](tables/ind_path_special_analysis.csv) · [目标与候选 UID](tables/representative_cases.csv) · '
        '[高误差近邻](tables/historical_high_error_coverage.csv)',
        '', '## H · 特征可分性及后续输入实验','',
        '|表示|固定历史 OP 查询五近邻平均同拓扑比例|','|---|---:|']
    purity = {}
    for rep in (MLP,FULL,'relative_phase_chord_deg','mlp_db_plus_relative_phase_w0.25',
                'mlp_db_plus_relative_phase_w1','mlp_db_plus_relative_phase_w4',CX,CORE):
        purity[rep] = hmetric(rep)
        lines.append(f'|{rep}|{perc(purity[rep])}|')
    lines += ['', '参考库以四拓扑等容量、固定抽样比较。幅相组合以 1 dB 为幅度尺度、10° 为相位弦距折算尺度，'
        '相位平方项权重为 0.25、1、4。圆周相位匹配和特征纯度的弦距使用不同统计定义。'
        'PCA 和 t-SNE 复用同一均衡样本清单，图只辅助观察。纯度是描述性近邻比例。',
        '', '保留 200 点幅度基线。后续建议在相同 UID 和训练预算下验证相对相位、复数和核心频段特征，'
        '同时考察 Top-K 候选拓扑选择及最终增益／功耗门槛。',
        '', '[特征图](figures/10_feature_separability.png) · [纯度与同/异拓扑距离](tables/feature_representation_comparison.csv) · '
        '[PCA/t-SNE 输入 UID](tables/embedding_coordinates.csv)',
        '', '## 研究边界与 Step 2.5','',
        '- 4C 扩充了高密度可用候选。固定等容量对照和鲁棒占格用于判断扩张程度，超出已观测候选的设计能力仍待验证。',
        '- 当前证据不支持按总量继续均匀加采样。若通信系统目标和约束冻结后仍出现高频稀疏格、低增益或 Path 低频覆盖缺口，可再设计目标导向试验。',
        '- Step 2.5 可检查开发侧 schema、采样计划和 4,500 条/拓扑门槛。历史 UID 划分保持不动，按固定规则为新增开发样本分配用途，盲测保持隔离。'
        '训练集预处理和模型输入消融属于后续阶段。',
        '- 现有 OP 属数值可行性。本轮的功耗和增益上限是研究敏感性条件。连续参数解、系统性能和实际拓扑筛选收益需要代理模型、Spectre 与通信链路验证。',
        '- CTLE-IND 4A 曾有一条近并列峰频的历史工程警告，沿用后续复核及发布派生指标。没有使用外部系统目标或独立盲测结果。'
        '相位精确搜索限于 3,000 条固定查询。等样本量表报告参考重抽样波动，未计算目标查询 bootstrap 区间。',
        '', f'入口锚和运行参数见 [run_metadata.json](run_metadata.json)。独立抽样重算 {len(checks)} 项，'
        f'通过 {int(checks["pass"].sum())} 项。重现命令及模块范围见 [README](README.md)。']
    (root/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    summary = dict(status='PASS_WITH_WARNINGS',development_n=meta['n'],op_pass_n=int(b.n.sum()),
        core_op_AB=int(a.core_n.sum()),core_op_ABC=int(b.core_n.sum()),fixed_queries=meta['query_n'],
        core_historical_feasibility=dict(n=int(ff.query_n),mean_K=float(ff.mean_K),
            **{f'K{i}':int(ff[f'K{i}']) for i in range(5)}),
        equal_size_cross_op_1db=rates,coverage_robust=robust,sd_rc_directional=r_rates,
        rc_cheaper_share_for_sd_rc_queries=rc_win,path_low_high_error=high_result,
        feature_purity=purity,global_pareto_records=len(front),distance_checks=len(checks))
    (root/'analysis_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')


def render(root):
    meta = json.loads((root/'run_metadata.json').read_bytes())
    if meta['smoke']:
        raise ValueError('Formal report requires full-development inputs')
    names = ('topology_summary','subsets','coverage_comparison','coverage_intersection',
        'cross_topology_full','cross_topology_fixed','equal_size_comparison','feasible_topology_count',
        'feature_representation_comparison','gain_power_sensitivity','pareto_topology_comparison',
        'pareto_candidates','inverse_parameter_diversity','historical_high_error_coverage',
        'sd_rc_same_goal_power','ind_path_special_analysis','representative_cases','independent_distance_checks')
    p = {name:table(root,name) for name in names}
    topo,sub,cell,inter,full,fixed,eq,feas,h,sens,win,front,div,err,pair,special,cases,checks = p.values()
    assert len(checks) and checks['pass'].all()
    glob = global_front(root,front)
    for fn,arg in [(performance,(topo,)),(coverage_plot,(cell,inter)),
                    (match_plot,(full,fixed,table(root,'nearest_distance_ecdf'))),
                    (fairness_plot,(table(root,'equal_size_repeats'),feas)),
                    (inverse_plot,(glob,sens,cases,table(root,'representative_bode_values'))),
                    (ml_plot,(h,table(root,'embedding_coordinates'),err))]:
        try:
            fn(root,*arg)
        except Exception as exc:
            with (root/'logs/plot_warnings.log').open('a',encoding='utf8') as stream:
                stream.write(f'{fn.__name__}: {exc!r}\n')
            plt.close('all')
    write_report(root,meta,topo,sub,cell,inter,full,fixed,eq,feas,h,sens,win,glob,
                 div,err,pair,special,cases,checks)
    readme = r"""# Stage 4ABC 联合分析复现

在仓库根目录使用现有 demo 虚拟环境中的 Python。分析只从正式 Stage 4A/B/C Development 发布目录、公开研究表与历史 Validation UID 读取。

```powershell
demo/.venv/Scripts/python.exe -B Inverse-main/script/analyze_stage4abc_joint.py --device auto --seed 42 --repeats 10 --chunk 224
```

可用 CUDA 时使用 CUDA float64；设备探测或 CUDA 初始化不通过时使用 CPU。可显式指定 `--device cpu`。数值计算和绘图可分开重跑：

```powershell
demo/.venv/Scripts/python.exe -B Inverse-main/script/analyze_stage4abc_joint.py --modules coverage matching fixed
demo/.venv/Scripts/python.exe -B Inverse-main/script/analyze_stage4abc_joint.py --modules report
```

入口运行前对照历史锚验 SHA-256，核对公开 4C 发布摘要、UID 和频率。未改变历史划分。每拓扑固定 500 个历史 Validation 与 250 个分组抽取的 4C 目标，每个固定查询从所有参考池排除。全量欧氏模块排除同拓扑重复设计键。圆周相位在固定查询上用弦距下界精确复核，抽样核对文件单列。所有匹配都属于有限模拟候选库。

大表中，`fixed_nearest_uid` 与 `fixed_nearest_point_differences` 保存最近候选追踪，`candidate_constraint_winners` 保存同一候选联合约束，`pareto_global_candidates` 为各拓扑前沿合并后的真实离散前沿。绘图数据均在 tables。日志只记录计算过程。
"""
    (root/'README.md').write_text(readme,encoding='utf8')
    print('Joint report and figures generated',flush=True)
