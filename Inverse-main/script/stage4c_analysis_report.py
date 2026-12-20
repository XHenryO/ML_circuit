"""Static figures and Chinese reports for the Stage 4C development analysis."""
import json
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

COHORT = {'4A':('4A',), '4B':('4B',), '4C':('4C',), 'AB':('4A','4B'), 'ABC':('4A','4B','4C')}
COLORS = dict(zip(COHORT,['#4B5563','#235FA6','#D06D29','#567C60','#7857A3']))
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10,
                     'axes.labelsize':10,'figure.dpi':115,'pdf.fonttype':42})


def write(root,fig,name):
    for ext in ('png','pdf'):
        fig.savefig(root/'figures'/f'{name}.{ext}',dpi=170,bbox_inches='tight')
    plt.close(fig)


def save(root,name,rows):
    pd.DataFrame(rows).to_csv(root/'tables'/(name+'.csv'),index=False,encoding='utf-8-sig')


def selection(d,stage,subset):
    use = d.stage.isin(COHORT[stage]).to_numpy()
    return use & d.op.to_numpy() if subset=='OP' else use


def figures(root,d,H,f,x,fields,primary,geo,grade,nn,err,pairs):
    (root/'figures').mkdir(exist_ok=True)
    fig,ax = plt.subplots(1,2,figsize=(13.2,5),layout='constrained',width_ratios=[1,1.6])
    p = primary[primary.subset.eq('all')]
    u = primary[primary.subset.eq('OP')]
    xs = np.arange(len(p))
    for i,(name,vals) in enumerate([('Numeric OP pass',p.op_rate),('Core hit, all AC',p.core_3_10_rate),
                                    ('Core hit, OP pass',u.core_3_10_rate)]):
        ax[0].bar(xs+(i-1)*.25,vals*100,.24,label=name)
    ax[0].set(xticks=xs,xticklabels=p.cohort,ylabel='Rate (%)',title='Stage comparison',ylim=(0,105))
    ax[0].legend(fontsize=8,loc='lower left')
    g = grade[grade.subset.eq('OP')].sort_values('c_core_op_n')
    ix = np.arange(len(g))
    for i,(key,label) in enumerate([('stage4c_op_rate','OP pass | all'),('c_core_op_rate','Core hit | OP pass'),
                                     ('magnitude_novel_rate','Magnitude NN > 1 dB | OP')]):
        ax[1].barh(ix+(i-1)*.24,g[key]*100,.23,label=label)
    ax[1].set(yticks=ix,yticklabels=g.group,xlabel='Rate (%)',title='Stage 4C group outcomes',xlim=(0,105))
    ax[1].legend(fontsize=8,loc='lower right')
    write(root,fig,'01_op_and_groups')

    fig,axs = plt.subplots(2,3,figsize=(13,6.6),layout='constrained')
    for r,sub in enumerate(('all','OP')):
        cases = [geo[(geo.cohort==ds)&(geo.subset==sub)].n.to_numpy().reshape(7,11) for ds in ('AB','ABC')]
        cases.append(cases[1]-cases[0])
        vmax = max(np.max(c) for c in cases)
        for j,(name,z) in enumerate(zip(('AB','ABC','Added by C'),cases)):
            a = axs[r,j]
            a.imshow(np.ma.masked_less(z,1),origin='lower',aspect='auto',norm=LogNorm(vmin=1,vmax=max(2,vmax)),cmap='Blues')
            for row,col in zip(*np.nonzero(z)):
                a.text(col,row,str(z[row,col]),ha='center',va='center',fontsize=7,
                       color='white' if z[row,col]>vmax**.67 else '#102941')
            a.set(xticks=np.arange(11),xticklabels=['.0001','.1','1','5','10','20','30','35','40','48','60'],
                  yticks=np.arange(7),yticklabels=['0','1','3','6','10','15','20'],
                  xlabel='Peak frequency bin lower edge (GHz)',ylabel='Peaking bin lower edge (dB)',title=f'{sub} · {name}')
            a.tick_params(axis='x',labelsize=8,rotation=35)
    write(root,fig,'02_cumulative_coverage')

    fig,axs = plt.subplots(2,3,figsize=(12.5,6.8),layout='constrained',sharex='row',sharey='row')
    hist = []
    interior = d.peak_status.eq('interior').to_numpy()
    for row,(k,label) in enumerate([('peaking_db','Peaking (dB)'),('peak_gain_db','Peak gain (dB)')]):
        finite = d[k].dropna().to_numpy()
        bins_y = np.linspace(np.floor(finite.min()),np.ceil(finite.max())+1e-9,36)
        bins_f = np.linspace(0,100,41)
        for col,stage in enumerate(('4A','4B','4C')):
            a = axs[row,col]
            maps = []
            for subset in ('all','OP'):
                q = selection(d,stage,subset)&interior
                z,_,_ = np.histogram2d(d.peak_ghz[q],d[k][q],bins=[bins_f,bins_y])
                maps.append(z)
                hist.extend(dict(metric=k,stage=stage,subset=subset,f_lo=bins_f[i],f_hi=bins_f[i+1],
                    m_lo=bins_y[j],m_hi=bins_y[j+1],n=int(z[i,j])) for i,j in np.ndindex(z.shape))
            a.pcolormesh(bins_f,bins_y,np.log1p(maps[0].T),cmap='Blues',vmin=0,vmax=np.log1p(150))
            if maps[1].max()>3:
                a.contour((bins_f[1:]+bins_f[:-1])/2,(bins_y[1:]+bins_y[:-1])/2,maps[1].T,
                          levels=[v for v in (3,10,30) if v<maps[1].max()],colors='#DB702D',linewidths=.7)
            a.axvspan(10,40,facecolor='none',edgecolor='#333333',linewidth=.7,linestyle='--')
            a.set(xlabel='Interior peak frequency (GHz)',ylabel=label,title=f'{stage} · all density / OP contours')
    save(root,'peak_joint_histograms',hist)
    write(root,fig,'03_peak_frequency_tradeoffs')

    fig,axs = plt.subplots(2,4,figsize=(14,6.4),layout='constrained')
    hist = []
    for col,k in enumerate(('lf_gain_db','peaking_db','peak_ghz','power_mw')):
        e = np.linspace(d[k].min(),d[k].max()+1e-12,42)
        for row,subset in enumerate(('all','OP')):
            a = axs[row,col]
            for ds in COHORT:
                q = selection(d,ds,subset)
                z = np.histogram(d[k][q].dropna(),e)[0]
                a.stairs(z/q.sum()*100,e,color=COLORS[ds],label=ds)
                hist.extend(dict(metric=k,cohort=ds,subset=subset,lo=l,hi=h,n=n,denominator=int(q.sum()))
                            for l,h,n in zip(e[:-1],e[1:],z))
            a.set(title=f'{subset} · {k}',ylabel='% of subset')
    axs[0,0].legend(fontsize=8)
    save(root,'distribution_histograms',hist)
    write(root,fig,'04_distributions')

    mag = 20*np.log10(abs(H))
    phase = np.unwrap(np.angle(H),axis=1)*180/np.pi
    fig,axs = plt.subplots(2,3,figsize=(13.2,6.7),layout='constrained',sharex=True)
    envelope = []
    for j,(name,arr,label) in enumerate([('absolute',mag,'Gain (dB)'),('shape',mag-mag[:,:1],'Gain relative to LF (dB)'),
                                         ('phase',phase-phase[:,:1],'Relative phase (°)')]):
        for i,subset in enumerate(('all','OP')):
            a = axs[i,j]
            for ds in COHORT:
                q = selection(d,ds,subset)
                quant = np.quantile(arr[q],[.05,.5,.95],axis=0)
                a.semilogx(f/1e9,quant[1],lw=1.4,color=COLORS[ds],label=ds)
                if ds in ('AB','ABC'):
                    a.fill_between(f/1e9,quant[0],quant[2],color=COLORS[ds],alpha=.12,lw=0)
                envelope.extend(dict(cohort=ds,subset=subset,representation=name,f_hz=hz,p05=l,median=m,p95=h)
                                for hz,l,m,h in zip(f,*quant))
            a.axvspan(10,40,color='grey',alpha=.09)
            a.set(title=f'{subset} · {name}',ylabel=label,xlabel='Frequency (GHz)')
    axs[0,0].legend(fontsize=8)
    save(root,'bode_envelopes',envelope)
    write(root,fig,'05_bode_and_phase')

    fig,axs = plt.subplots(2,len(pairs),figsize=(12.5,7),layout='constrained',squeeze=False)
    for j,(a,b) in enumerate(pairs):
        ix,iy = fields.index(a),fields.index(b)
        for i,subset in enumerate(('all','OP')):
            axes = axs[i,j]
            for ds in ('AB','4C'):
                q = selection(d,ds,subset)
                axes.scatter(x[q,ix],x[q,iy],s=3,alpha=.17,rasterized=True,label=ds,color=COLORS[ds],linewidths=0)
            axes.set(xlabel=a+' (scaled)',ylabel=b+' (scaled)',title=subset,
                     xlim=(x[:,ix].min()-.03,x[:,ix].max()+.03),ylim=(x[:,iy].min()-.03,x[:,iy].max()+.03))
    axs[0,0].legend()
    save(root,'normalized_parameter_points',pd.DataFrame(x,columns=fields).assign(stage=d.stage,group=d.group,op=d.op))
    write(root,fig,'06_parameter_joint_coverage')

    reps = nn.representation.unique()
    fig,axs = plt.subplots(2,math.ceil(len(reps)/2),figsize=(14.5,6.5),layout='constrained')
    for ax in axs.ravel()[len(reps):]:
        ax.set_axis_off()
    for ax,rep in zip(axs.ravel(),reps):
        for subset in ('all','OP'):
            for ds in ('AB_LOO','C_to_AB'):
                s = nn[(nn.representation==rep)&(nn.subset==subset)&(nn.comparison==ds)]
                z = np.sort(s.distance.to_numpy())
                ax.plot(z,np.arange(1,len(z)+1)/len(z),color=COLORS['4B' if ds=='AB_LOO' else '4C'],
                        ls='-' if subset=='all' else '--',label=f'{ds}, {subset}')
        ax.set(title=rep,xlabel='Nearest-neighbor RMS distance',ylabel='ECDF',ylim=(0,1.02))
    axs[0,0].legend(fontsize=8)
    write(root,fig,'07_nearest_distances')

    fig,ax = plt.subplots(figsize=(10.6,5.2),layout='constrained')
    i = np.arange(len(g))
    ax.barh(i-.18,g.c_core_op_n,.34,label='Core hits | OP',color='#235FA6')
    ax.barh(i+.18,g.sparse_or_new_samples,.34,label='Samples in AB cells with <5 | OP',color='#CB732E')
    ax.set(yticks=i,yticklabels=g.group,xlabel='Count',title='Stage 4C contribution by sampling group')
    ax.legend()
    write(root,fig,'08_group_contribution')

    if not err.empty:
        fig,axs = plt.subplots(1,3,figsize=(12.4,4.1),layout='constrained')
        focus_band = 'magnitude_low' if d.attrs['topology']=='CTLE-Path' else 'magnitude_core'
        for ax,rep in zip(axs,('parameters','magnitude',focus_band)):
            z = err[(err.representation==rep)&(err.subset=='all')]
            med = z.groupby(['error_stratum','comparison'])['median'].mean().unstack()
            med = med.rename(columns={'error_AB_equal':'AB','error_C_equal':'4C'})
            med.plot.bar(ax=ax,color=['#235FA6','#D06D29'],rot=0)
            ax.set(title=rep,ylabel='Mean of within-repeat medians',xlabel='Historical error stratum')
        write(root,fig,'09_historical_error_neighborhoods')


def fnum(x,n=2):
    return f'{x:.{n}f}' if pd.notna(x) and math.isfinite(x) else '—'


def pct(v):
    return f'{v:.1%}' if pd.notna(v) else '—'


def count_rate(row,name):
    return f'{int(row[name+"_n"]):,} ({pct(row[name+"_rate"])})'


SPECIAL = {
    'SD-CTLE': ('优先拆分高频折中、长沟道与高峰化。在历史归一化坐标比较 RL、Rs、Cs、W/L 与峰频，'
                '同时检查偏置、低频增益与功耗。高峰化的近邻冗余按 1 dB 和 AB LOO 95 分位双口径判断。'),
    'CTLE-IND': ('比较高频扩展、折中、过渡和 midband_gain_tradeoff。以电感–RL 与电感–Cs 的历史分位格'
                 '复核小电感的 OP、峰频和峰增益差异。电感组的目标差异包含配额与组成变化。'),
    'CTLE-RC': ('分开审查低 RLF、低 CLF、高 CLF、moderate_peaking 和 dual_objective。'
                'RLF–CLF、CLF–Cs 与 RLF–Cs 的联合格显示参数和 OP 的联系，'
                '绝对幅度新颖、归一化形状新颖与参数新颖用不同列。'),
    'CTLE-Path': ('主辅路径联合分布覆盖主辅 W、偏置及 Rmul–Cmul。按 core/high/main 的共同物理边界'
                  '比较目标样本的参数 P95−P05。多峰判据沿用 0.5/1 dB prominence 与 10/20/40 点最小间距。')}


def physical_evidence(root,top,grade):
    """Topology-specific evidence from the observed group and physical tables."""
    selected = {
        'SD-CTLE': ['high_frequency_tradeoff','high_frequency_long_channel','high_peaking'],
        'CTLE-IND': ['high_frequency_extension','high_frequency_tradeoff',
                     'high_frequency_transition','midband_gain_tradeoff'],
        'CTLE-RC': ['moderate_peaking','dual_objective','low_rlf','low_clf','high_clf'],
        'CTLE-Path': ['high_frequency_A','transition_B','mid_high_frequency','moderate_peaking']}
    q = grade.set_index('group')
    out = []
    for name in selected[top]:
        r = q.loc[name]
        out.append(f'- **{name}**。同名组 OP 核心命中 {r.b_core_op_n}→{r.c_core_op_n}，'
                   f'峰值增益中位 {fnum(r.b_peak_gain_op)}→{fnum(r.c_peak_gain_op)} dB，'
                   f'低频增益 {fnum(r.b_lf_gain_op)}→{fnum(r.c_lf_gain_op)} dB，'
                   f'功耗 {fnum(r.b_power_mw_op,3)}→{fnum(r.c_power_mw_op,3)} mW。'
                   f'4C 形状距离 >1 dB 的比例为 {pct(r.shape_novel_rate)}。')
    d = pd.read_csv(root/'tables/observed_design_metrics.csv')
    if top in ('SD-CTLE','CTLE-IND'):
        field = 'l_m' if top=='SD-CTLE' else 'ind_h'
        q = d.loc[d.stage.ne('4C'),field].quantile(.8 if field=='l_m' else .2)
        threshold = d[field].ge(q) if field=='l_m' else d[field].le(q)
        values = []
        for stage in ('4B','4C'):
            r = d[d.stage.eq(stage)&threshold]
            ok = r[r.op]
            values.append(f'{stage} {len(r)} 条、OP {len(ok)} 条（{pct(r.op.mean())}）、OP 核心命中 {int(ok.core_3_10.sum())}')
        out.append(f'- 以 AB 固定分位划定 {field} '+('≥' if field=='l_m' else '≤')+
                   f'{q:.4g} SI 的区域，'+'；'.join(values)+'。这是实际物理区域计数，包含不同采样组。')
    if top=='CTLE-RC':
        bins = pd.read_csv(root/'tables/physical_joint_bins.csv')
        b = bins[(bins.cohort=='4C')&(bins.subset=='all')&(bins.x=='rlf_ohm')&(bins.y=='clf_f')&(bins.n>=30)]
        if len(b):
            lo,hi = b.loc[b.op_rate.idxmin()],b.loc[b.op_rate.idxmax()]
            out.append(f'- RLF×CLF 的 AB 分位格中，4C 且至少 30 条的格，OP 通过率从 '
                       f'{pct(lo.op_rate)}（{int(lo.n)} 条）到 {pct(hi.op_rate)}（{int(hi.n)} 条）。'
                       '另用 CLF×Cs 和 RLF×Cs 分位格检查主路径与附加支路的关联。')
    if top=='CTLE-Path':
        v = pd.read_csv(root/'tables/target_design_concentration.csv')
        v = v[(v.subset=='OP')&(v.target=='high')].pivot(index='parameter',columns='cohort',values='normalized_p95_p05')
        if {'4B','4C'}.issubset(v):
            s = v[['4B','4C']].dropna()
            out.append(f'- 40–60 GHz 且 ≥3 dB 的 OP 样本，11 个物理坐标中有 '
                       f'{int((s["4C"]>s["4B"]).sum())}/{len(s)} 个 P95−P05 扩宽。'
                       '这检验高频样本是否在多轴上放宽，仍须配合联合格和形状近邻判断设计独立性。')
    return out


def report(root,top,primary,geo,grade,ctrl,err,validation):
    p = primary.set_index(['cohort','subset'])
    ar,br,cr = [p.loc[(stage,'all')] for stage in ('4A','4B','4C')]
    bp,cp,abp,abcp = [p.loc[(stage,'OP')] for stage in ('4B','4C','AB','ABC')]
    s = grade[grade.subset.eq('OP')].copy()
    cells = {}
    for subset in ('all','OP'):
        a = geo[(geo.cohort=='ABC')&(geo.subset==subset)]
        cells[subset] = (int((a.ab_n>0).sum()),int((a.abc_n>0).sum()),
                         int(a.sparse_ab.sum()),int((a.sparse_ab&(a.abc_n>=5)).sum()))
    ranked = s.sort_values('c_core_op_n',ascending=False)
    distinctive = s.sort_values('magnitude_novel_rate',ascending=False).iloc[0]
    high_invest = s[s.stage4c_n>=200].assign(
        yield_core=lambda r:r.c_core_op_n/r.stage4c_n).sort_values(['yield_core','magnitude_novel_rate']).iloc[0]
    parts = [f'# {top} · Stage 4C Development 独立分析','',
        f'4C 增加 4,500 个 AC 有效设计，其中 {int(cr.op_n):,} 个 Numeric OP Pass。'
        f'OP 通过率从 4B 的 {pct(br.op_rate)} 变为 {pct(cr.op_rate)}，差 {(cr.op_rate-br.op_rate)*100:+.2f} 个百分点。'
        f'累计 9,500 个设计、{int(abcp.n):,} 个 OP Pass。'
        f'累计 OP 核心命中从 {int(abp.core_3_10_n):,} 增至 {int(abcp.core_3_10_n):,}，'
        f'通过 OP 的历史频响网格占格从 {cells["OP"][0]} 增至 {cells["OP"][1]}。','',
        '## 阶段与有效目标命中','',
        '|数据|分母|样本|OP 通过|5–60 GHz 且 ≥3 dB|10–40 GHz 且 3–10 dB|10–40 GHz 且 ≥3 dB|40–60 GHz 且 ≥3 dB|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for (ds,sub),r in p.iterrows():
        parts.append(f'|{ds}|{sub}|{r.n:,}|{r.op_n:,}|{count_rate(r,"main_ge3")}|{count_rate(r,"core_3_10")}|'
                     f'{count_rate(r,"core_ge3")}|{count_rate(r,"high_40_60_ge3")}|')
    parts += ['', '频率目标采用内点峰值和左闭右开窗口。边界峰和无交点分别计数，未给缺失值填常数。'
              '功耗以 mW、频率以 GHz 报告。未设统一绝对增益或功耗合格线，应用取舍应查看联合分布。', '',
        '## 逐组评价','',
        '|组|4B→4C 配额|OP 通过率|4B→4C OP 核心命中|4C OP 峰值增益 / 低频增益 dB|功耗 mW|参数 / 幅度新颖率|少于 5 条的历史格贡献|目标判定|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in s.itertuples():
        parts.append(f'|{r.group}|{r.stage4b_n}→{r.stage4c_n}|{pct(r.stage4c_op_rate)}|'
                     f'{r.b_core_op_n}→{r.c_core_op_n} ({pct(r.b_core_op_rate)}→{pct(r.c_core_op_rate)})|'
                     f'{fnum(r.c_peak_gain_op)} / {fnum(r.c_lf_gain_op)}|{fnum(r.c_power_mw_op,3)}|'
                     f'{pct(r.parameter_novel_rate)} / {pct(r.magnitude_novel_rate)}|{r.sparse_or_new_samples}|{r.assessment}|')
    first=ranked.iloc[0]
    parts += ['', f'按 OP 核心命中的绝对数，{first.group} 贡献最高（{first.c_core_op_n}）。'
        f'按 OP 幅度新颖率，{distinctive.group} 排首位（{pct(distinctive.magnitude_novel_rate)}）。'
        f'在配额至少 200 的组中，{high_invest.group} 的核心产出最低（{high_invest.c_core_op_n}/{high_invest.stage4c_n}），'
        '是否投入过多还需结合该组的原定用途、形状新颖与稀疏格补充。','',
        '组别判定用于研究回顾。目标组要求 OP 子集至少 20 条，命中数增加且命中率至少 10%、较 4B 下降不超过 5 个百分点。'
        'global_lhs 以补充稀疏格或幅度新颖率至少 5% 为证据。RC 专项看形状新颖率和 OP，'
        '形状新颖率至少 10% 且 OP ≥60% 作为实现参考。长沟道和偏置过渡组要求 OP 样本数增加，'
        '且有参数新颖或稀疏格贡献。高峰化组同时考察强峰化命中增量与幅度或形状新颖率，'
        '避免只按峰高判为实现。具体目标列、两个分母和冻结采样理由见逐组表。','']
    for r in s.itertuples():
        parts.append(f'- **{r.group}**。{r.rationale}。本组 OP 样本中，{r.parameter_novel_magnitude_similar_n} 条'
            f'参数距离 >0.1、幅度距离 ≤1 dB，新增空格 {r.new_cells} 个（可与其他组重叠）。'
            f'相对 LF 的形状新颖率 {pct(r.shape_novel_rate)}。')
    parts += ['', '## 物理可行性与覆盖贡献','',SPECIAL[top],'']
    parts.extend(physical_evidence(root,top,grade[grade.subset.eq('OP')]))
    rule = pd.read_csv(root/'tables/op_checks.csv')
    for stage in ('4B','4C'):
        q = rule[(rule.cohort==stage)&(rule.group=='all')].nlargest(3,'fail_n')
        parts.append(f'- {stage} 最高频失效旗标为 '+ '、'.join(f'{r.rule} {r.fail_n}' for r in q.itertuples())+
                     '。同一样本可能触发多个旗标。')
    for subset,(ab,abc,sparse,dense) in cells.items():
        parts.append(f'- {subset} 的 AB→ABC 峰频/峰化占格为 {ab}→{abc}/77，'
                     f'原有 {sparse} 个 1–4 条的格中有 {dense} 个增至至少 5 条。')
    equally = pd.read_csv(root/'tables/equal_size_cells.csv')
    for subset in ('all','OP'):
        q = equally[equally.subset.eq(subset)]
        for compare in ('4B:4C','AB:ABC'):
            qq = q[q['compare'].eq(compare)]
            a,b = compare.split(':')
            m = qq.groupby('cohort').occupied.agg(['mean','std'])
            parts.append(f'- {subset} 的等规模占格对照（每组 {int(qq.n.iloc[0]):,} 条，'
                         f'{qq.rep.nunique()} 次）：{a} {m.loc[a,"mean"]:.1f} ± {m.loc[a,"std"]:.1f}，'
                         f'{b} {m.loc[b,"mean"]:.1f} ± {m.loc[b,"std"]:.1f}。')
    limits = geo[(geo.cohort=='ABC')&(geo.subset=='OP')]
    bnds = pd.read_csv(root/'tables/group_parameter_bounds.csv')
    chg = bnds[bnds.stage.eq('4C')].bounds_changed.sum()
    parts.append(f'- 对照 Stage 4B 实际采样范围，最终冻结配置有 {int(chg)} 个组×变量边界变化。'
                 '同名组仍受 LHS 抽样和样本组成影响。早期提案配额与冻结开发配额见 group_evaluation.csv。')
    enriched = limits[limits.ab_n.lt(5)].assign(add=lambda q:q.abc_n-q.ab_n).nlargest(4,'add')
    parts.append('- 原先少于 5 条的 OP 格中，增量最高的格（GHz × dB）为 '+ '、'.join(
        f'{r.f_low:g}–{r.f_high:g} × {r.p_low:g}–{r.p_high:g}（{r.ab_n}→{r.abc_n}）' for r in enriched.itertuples())+'。')
    limits = limits[(limits.f_low>=10)&(limits.f_high<=60)&(limits.p_low>=3)&(limits.p_low<15)]
    weakest = limits.sort_values(['n','f_low','p_low']).head(6)
    parts.append('- OP 目标边缘中累计最稀的格（GHz × dB）为 '+ '、'.join(
        f'{r.f_low:g}–{r.f_high:g} × {r.p_low:g}–{r.p_high:g}（{r.n}）' for r in weakest.itertuples())+'。')
    assoc = pd.read_csv(root/'tables/parameter_associations.csv')
    rx = assoc[(assoc.cohort=='4C')&(assoc.subset=='all')].copy()
    for outcome in ('op','peak_ghz','peak_gain_db'):
        q=rx[rx.outcome.eq(outcome)].dropna(subset=['spearman']).assign(abs_r=lambda a:abs(a.spearman)).nlargest(3,'abs_r')
        parts.append(f'- 4C 与 {outcome} 的主要单变量 Spearman 关联为 '
                     +'、'.join(f'{r.parameter} {r.spearman:+.2f}' for r in q.itertuples())+
                     '。这是受组组成影响的关联，联合格结果见 physical_joint_bins.csv。')
    if top=='CTLE-Path':
        peaks = pd.read_csv(root/'tables/multipoles.csv')
        q = peaks[(peaks.prominence_db==1)&(peaks.separation_points==20)&(peaks.subset=='OP')&
                  (peaks.group=='all')&peaks.cohort.isin(['4B','4C'])]
        parts.append('- 1 dB / 20 点主口径的 OP 多峰为 '+ '、'.join(
            f'{r.cohort} {r.multi_n}/{r.n}（两个峰均在 5–60 GHz {r.multi_5_60_n}）' for r in q.itertuples())+
            '。结果表示采样曲线上的局部峰，不单独证明电路机制。')
    parts += ['', '## 等规模对照与频响新颖性','',
        '最近邻使用原始 1,201 点、同拓扑内分块穷举。参数沿用 4B 全局组物理边界，尺度和上下界对历史与新增固定，不裁剪越界值。'
        '频响使用绝对 dB、LF 归一化 dB、展开后减去低频相位的相对相位、复数 H 的 RMS，以及低频／核心频段 dB。'
        '相对相位阈值用于相位形状，不能当作原始圆周相位判据。']
    if top=='CTLE-IND':
        parts.append('CTLE-IND 4A 曾在初版工程审查中因单条近并列峰频被标记。'
                     '后续数据准备复核显示两峰增益仅差约 2.7×10⁻¹⁵ dB。'
                     '本轮仍使用正式响应指标表中的峰频标签。')
    records = []
    for subset in ('all','OP'):
        q = ctrl[(ctrl.subset==subset)&(ctrl.representation=='magnitude')&ctrl.threshold.eq(1)]
        agg=q.groupby('comparison').within_rate.agg(['mean','std'])
        m = agg['mean']
        parts.append(f'- {subset}，固定历史留出、1 dB 匹配：AB {pct(m.holdout_AB)} → ABC {pct(m.holdout_ABC)}。'
            f'将 ABC 下采样至同一容量为 {pct(m.holdout_ABC_equal_AB)}；等规模 4B 和 4C 候选分别为 '
            f'{pct(m.holdout_B_equal)} 和 {pct(m.holdout_C_equal)}。重复波动见 heldout_equal_size_distances.csv。')
        records.append(dict(subset=subset,ab=float(m.holdout_AB),abc=float(m.holdout_ABC),
            abc_equal=float(m.holdout_ABC_equal_AB),b_equal=float(m.holdout_B_equal),c_equal=float(m.holdout_C_equal)))
    parts += ['', '固定留出来自既有 AB，每次从任何参考集排除同批留出行。'
        '这一对照衡量对历史分布的覆盖，不代表外部应用目标或独立盲测。'
        '同名 4B/4C 组的边界与观测范围已逐变量比较。组占比与样本量变化本身会影响全体结果。','',
        '## 历史误差区域与下一阶段','']
    if validation is not None and not err.empty:
        parts.append(f'已用阶段、样本 ID、采样组及逐值 SI 参数对齐 {len(validation)} 个 Step 3D 验证样本，'
            f'每样本 {int(validation.seeds.min())} 个扩展训练 seed。高误差定义为拓扑内前 10%，'
            + ('Path 用 100 kHz–100 MHz。' if top=='CTLE-Path' else '其余使用 10–40 GHz。'))
        for rep in ('parameters','magnitude','magnitude_low' if top=='CTLE-Path' else 'magnitude_core'):
            z = err[(err.subset=='all')&(err.representation==rep)&(err.error_stratum=='top_decile')]
            med = z.groupby('comparison')['median'].mean()
            parts.append(f'- 高误差样本到等量历史 AB 和 4C 的 {rep} 中位距离（重复均值）'
                         f'分别为 {fnum(med.get("error_AB_equal",np.nan),4)} 和 '
                         f'{fnum(med.get("error_C_equal",np.nan),4)}。')
        focus = pd.read_csv(root/'tables/historical_error_by_group.csv').query('val_n >= 10').nlargest(3,'focus_rmse_mean')
        parts.append('历史误差较高且至少 10 个验证样本的组，其 4B→4C 配额为 '+
                     '、'.join(f'{r.group} {r.stage4b_n}→{r.stage4c_n}' for r in focus.itertuples())+'。')
    else:
        parts.append('缺少可对齐历史验证数据，本报告仅采用 Step 3C/3D 聚合证据。')
    parts += ['', '累计设计池为逆向研究提供更多已知 AC 响应及 OP 候选。'
        '本轮未训练模型。下一阶段应检验同目标窗中可行候选的绝对增益与功耗取舍、'
        '相位及幅频形状的互补信息，以及接近响应是否对应多组可行设计参数。','',
        '## 图表及可复核数据','']
    for fig in sorted((root/'figures').glob('*.png')):
        parts.append(f'- [{fig.stem}](figures/{fig.name})')
    parts += ['', '图的原始统计、OP 原因组合、参数格、频响距离、等规模重抽样、'
                  '实际边界及逐组理由均在 tables/。输入、固定变换和随机种子见 run_metadata.json。']
    (root/'report.md').write_text('\n'.join(parts)+'\n',encoding='utf8')
    return dict(topology=top,stage4a_op=int(ar.op_n),stage4b_op=int(br.op_n),stage4c_op=int(cr.op_n),
                stage4b_op_rate=float(br.op_rate),stage4c_op_rate=float(cr.op_rate),abc_op=int(abcp.n),
                b_core=int(bp.core_3_10_n),c_core=int(cp.core_3_10_n),ab_core=int(abp.core_3_10_n),
                abc_core=int(abcp.core_3_10_n),op_cells_ab=cells['OP'][0],op_cells_abc=cells['OP'][1],
                op_sparse_improved=cells['OP'][3],top_core_group=str(first.group),
                top_magnitude_group=str(distinctive.group),low_core_yield_group=str(high_invest.group),
                matched_validation_n=0 if validation is None else len(validation),
                equal_size=records)


def summary_report(out,summaries):
    export = [dict(data,**{r['subset']+'_'+k:v for r in data['equal_size'] for k,v in r.items() if k!='subset'})
              for data in summaries]
    pd.DataFrame([{k:v for k,v in r.items() if k!='equal_size'} for r in export]).to_csv(
        out/'topology_summary.csv',index=False,encoding='utf-8-sig')
    (out/'analysis_summary.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2),encoding='utf8')
    parts = ['# Stage 4C 四拓扑独立研究汇总','',
        f'此次分析覆盖 {len(summaries)} 个拓扑，每套正式开发数据 9,500 条。'
        '以下比较来自各拓扑自己的历史和新增数据。','',
        '| 拓扑 | 4B→4C OP 通过率 | 4C OP 样本 | OP 核心命中 4B→4C | 累计 OP 核心命中 AB→ABC | OP 占格 AB→ABC | 核心贡献最多的组 |',
        '|---|---:|---:|---:|---:|---:|---|']
    for r in summaries:
        t=r['topology']
        parts.append(f'| [{t}]({t}/report.md) | {pct(r["stage4b_op_rate"])}→{pct(r["stage4c_op_rate"])} | '
                     f'{r["stage4c_op"]:,} | {r["b_core"]}→{r["c_core"]} | {r["ab_core"]}→{r["abc_core"]} | '
                     f'{r["op_cells_ab"]}→{r["op_cells_abc"]} | {r["top_core_group"]} |')
    parts += ['', '## 采样收益和样本量','']
    for r in summaries:
        q = next(q for q in r['equal_size'] if q['subset']=='OP')
        parts.append(f'- **{r["topology"]}**。历史 OP 留出集按 1 dB 匹配，完整 AB→ABC 为 '
            f'{pct(q["ab"])}→{pct(q["abc"])}，等规模 ABC 为 {pct(q["abc_equal"])}。'
            f'等规模 4B→4C 为 {pct(q["b_equal"])}→{pct(q["c_equal"])}。'
            f'核心贡献最多的是 {r["top_core_group"]}，幅度新颖率最高的是 {r["top_magnitude_group"]}。')
    parts += ['', '## 进入联合分析前应验证','',
        '- 在固定目标、绝对增益、功耗和 Numeric OP 条件下评估候选多样性，并分别保留宽带幅度、相位和复数匹配的结果。',
        '- 在多个等规模参考集下复核稀疏格与高误差区域的覆盖收益。将新增设计分布证据与模型实际误差分开解释。',
        '- 历史 MLP 的 SD/RC 混淆和 Path 的低频误差属于前序实验。当前研究不重新估计跨拓扑可分性或预测误差。',
        '', '## 来源与限制','',
        '口径沿用 Stage 4A 联合分析的频率与 Peaking 分箱、Stage 4A+B Step 1 验收与 Step 2 的距离和尺度。'
        '组评价读取 Stage 4C 早期 proposal 及最终冻结配置，计数按真实 Development 发布数据。'
        '历史 Step 3A MLP 验证 Top-1 为 79.8%，Step 3B GNN 验证全带 RMSE 为 0.756 dB。'
        '误差联系来自 Step 3C 学习曲线及 Step 3D 验证输出。'
        '旧分析的跨拓扑结果仅用于背景解释。','',
        '本轮只读取 Stage 4A、4B、4C Development 与历史验证数据。冻结盲测的具体参数及频响没有参与。'
        '未运行仿真、训练、正式数据整合或逆向优化。各拓扑运行记录列明输入和重抽样种子。','',
        '- [Stage 4C 工程验收](../stage4c_acceptance/audit_report.md)',
        '- [Stage 4A/B Step 1 初版验收](../../dataset/analysis/stage4ab/validation/validation_report.md)及'
        '[CTLE-IND 4A 峰频近并列复核](../../../demo/reports/dataset_preparation_report.md)',
        '- [Stage 4A/B Step 2 统计](../../dataset/analysis/stage4ab/joint_analysis/analysis_report.md)',
        '- [采样提案](../../../demo/reports/stage4c_sampling_proposal/stage4c_sampling_proposal.md)',
        '- [Step 3C](../../../demo/reports/step3c_learning_curve_analysis/report.md)及'
        '[Step 3D](../../../demo/reports/step3d_stage4c_preparation/report.md)',
        '', '在仓库根目录使用现有 Python 环境重跑。', '',
        '```powershell',
        'demo/.venv/Scripts/python.exe -B Inverse-main/script/analyze_stage4c.py --topology all',
        '```']
    (out/'analysis_summary.md').write_text('\n'.join(parts)+'\n',encoding='utf8')
