"""Each image links to its numeric sources. Offline plots never impute new P3 data."""
from .common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
COL={'base':'#566681','B':'#176aa0','C':'#dc6a2c'}
X=np.arange(8)
def plots(d,offline):
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'axes.spines.top':False,
        'axes.spines.right':False,'axes.labelcolor':'#223751','text.color':'#17304c','axes.titleweight':'bold',
        'axes.edgecolor':'#a8b5c0','font.size':10,'legend.frameon':False,'savefig.dpi':145})
    (d/'figures').mkdir()
    links=[]
    path='P2' if offline else 'P3'
    def save(fig,num,title,source):
        title=('离线复核  ·  ' if offline else '电路验证  ·  ')+title
        fig.suptitle(title,fontsize=14,fontweight='bold',x=.06,y=.985,ha='left')
        fig.tight_layout(rect=[0,0,1,.92])
        name=f'figures/{num:02}.png'
        fig.savefig(d/name,facecolor='white');plt.close(fig)
        links.append(dict(file=name,title=title,source='|'.join(k+'.csv' for k in source.split())))
    def axis(ax,label,legend=True):
        ax.set_xticks(X,[x[3:].replace('_',' / ') for x in CASES],fontsize=9)
        ax.set_ylabel(label);ax.set_axisbelow(True);ax.grid(axis='y',color='#dde4ea')
        if legend and ax.get_legend_handles_labels()[0]:ax.legend(ncol=4,fontsize=9)
    def series(ax,t,k,unit):
        for i,method in enumerate(METHODS):
            v=t[t.method==method]
            if not len(v):continue
            values=v.set_index('case')[k].reindex(CASES)
            ax.scatter(X+(i-1)*.18,values,c=COL[method],label=method,marker=['s','o','D'][i],s=30)
        axis(ax,unit)
    def stack(n):return plt.subplots(n,1,figsize=(10,1.3+2.3*n),squeeze=False)
    m=get(d,'receiver_metrics').query("cohort=='test'")
    t=get(d,'optimization_transfer').query("cohort=='test'").set_index('case').reindex(CASES)
    e=get(d,'model_vs_spectre').query("band=='all'")
    active=m[m.path==path]
    fig,ax=plt.subplots(figsize=(10,4))
    for i,(p,g) in enumerate(m[m.method=='base'].groupby('path')):
        ax.bar(X+(i-.5)*.38,g.set_index('case').mse.reindex(CASES),.37,color=['#176aa0','#16a08d'][i],label=p)
    axis(ax,'稳态 MSE');save(fig,1,'八个历史起点的模型与真实 AC 闭环对比','receiver_metrics')
    fig,ax=plt.subplots(figsize=(10,4));series(ax,active,'mse','稳态 MSE')
    save(fig,2,path+' 闭环稳态误差 · test','receiver_metrics')
    paths=['P2'] if offline else ['P2','P3']
    fig,axes=stack(2)
    for ax,method in zip(axes.flat,['B','C']):
        for i,p in enumerate(paths):
            ax.bar(X+(i-.5)*.35,t['I_'+method+'_'+p],.34,label=p,color=['#7792b0',COL[method]][i])
        axis(ax,method+' 降幅（%）');ax.axhline(0,color='#41586d',lw=.7)
    save(fig,3,'固定步长下的相对降幅 · test','optimization_transfer')
    fig,ax=plt.subplots(figsize=(10,4))
    for i,p in enumerate(paths):
        ax.errorbar(X+.14*i,t['Adv_'+p],yerr=t['ci_pp_'+p],fmt='o',capsize=4,color=['#176aa0','#ce5727'][i],label=p)
    axis(ax,'C 相对 B 优势（百分点）');ax.axhline(0,color='gray',lw=.8)
    save(fig,4,'C 相对 B 的优势与配对 95% 区间 · test','optimization_transfer paired_draws')
    if not offline:
        fig,ax=plt.subplots(figsize=(6,5))
        for method in ['B','C']:
            ax.scatter(t['I_'+method+'_P2'],t['I_'+method+'_P3'],color=COL[method],label=method)
        lo,hi=ax.get_xlim();ax.plot([lo,hi],[lo,hi],ls='--',color='gray')
        ax.set(xlabel='预测降幅（%）',ylabel='真实 AC 闭环降幅（%）');ax.legend()
        save(fig,5,'收益预测与真实 AC 仿真值 · test','optimization_transfer')
    for num,z,title,spec,src in [
        (6,e,'全频幅度误差',[('rmse_db','RMSE（dB）')],'model_vs_spectre'),
        (7,e,'相位、群时延和复数频响偏差',[('phase_rmse_deg','相位 RMSE（°）'),('gd_rmse_ps','群时延 RMSE（ps）'),('complex_relative','复数相对误差')],'model_vs_spectre'),
        (8,active,path+' 锁点移动 · test',[('delta_time_unwrapped','展开差（UI）'),('circular_shift','环形差（UI）')],'receiver_metrics'),
        (9,active,path+' 错误率和眼图 · test',[('ber','BER'),('eye_height','最小眼高（归一化）'),('eye_width','眼宽（UI）')],'receiver_metrics'),
        (10,get(d,'power_comparison'),'直流功耗与工作点',[('power_mw','静态功耗（mW）'),('min_margin_mv','最小裕量（mV）')],'power_comparison')]:
        fig,axes=stack(len(spec))
        for ax,(k,unit) in zip(axes.flat,spec):
            series(ax,z,k,unit)
            if k in ['ber','mse']:ax.set_yscale('symlog',linthresh=1e-7)
        save(fig,num,title,src)
    for num,slot,metrics,title in [(11,3,[('r0_d','R0 位置（1/8 UI）'),('mse','稳态 MSE')],'003 校准分支与误差'),
                                   (12,5,[('gain','校准增益'),('noise_gain','噪声增益'),('mse','稳态 MSE')],'005 失配诊断')]:
        fig,axes=stack(len(metrics))
        cases=[k for k in CASES if int(k.split('_')[1])==slot]
        labels=[k[-2:]+' / '+u for k in cases for u in METHODS]
        for ax,(col,unit) in zip(axes.flat,metrics):
            for i,p in enumerate(['P2','P3']):
                g=m[(m.slot==slot)&(m.path==p)].set_index(['case','method'])
                y=g[col].reindex(pd.MultiIndex.from_product([cases,METHODS]))
                ax.scatter(np.arange(len(labels))+i*.12,y,label=p,marker=['s','o'][i],color=['#206b9c','#d8662c'][i])
            ax.set_xticks(np.arange(len(labels)),labels);ax.set_ylabel(unit);ax.legend(ncol=2)
        save(fig,num,title+' · test','receiver_metrics')
    freq=get(d,'spectre_ac_complex')
    fig,axes=plt.subplots(3,3,figsize=(12,8))
    for col,k in enumerate(CASES[-3:]):
        for method,g in freq[freq['case']==k].groupby('method'):
            for ax,y in zip(axes[:,col],['magnitude_db','phase_deg','group_delay_ps']):
                ax.plot(g.frequency_hz/1e9,g[y],label=method,color=COL[method])
        axes[0,col].set_title('Step '+k[-2:]);axes[0,col].legend()
        axes[-1,col].set_xlabel('频率（GHz）')
    for ax,title in zip(axes[:,0],['幅度（dB）','展开相位（°）','群时延（ps）']):ax.set_ylabel(title)
    save(fig,13,'006 真实 AC 频响'+(' · 仅历史起点' if offline else ''),'spectre_ac_complex')
    q=get(d,'case006_cross_phase_replay')
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,k in zip(axes,CASES[-3:]):
        z=q[(q.path==path)&(q.cohort=='test')&(q['case']==k)]
        y=z.pivot(index='method',columns='clock',values='static_mse').reindex(index=METHODS,columns=METHODS).to_numpy()
        ax.imshow(y,cmap='Blues',alpha=.64)
        for (i,j),val in np.ndenumerate(y):ax.text(j,i,f'{val:.5f}' if np.isfinite(val) else '缺',ha='center',va='center')
        ax.set_xticks(range(3),METHODS);ax.set_yticks(range(3),METHODS);ax.set_title('Step '+k[-2:])
        ax.set(xlabel='静态锁点来源',ylabel='电路')
    save(fig,14,'006 '+path+' 交叉锁点回放 · 静态 MSE · test','case006_cross_phase_replay')
    q=get(d,'case006_isi_decomposition')
    z=q[(q.path==path)&(q.cohort=='test')&(q.clock==q.method)]
    fig,ax=plt.subplots(figsize=(10,4));total=np.zeros(len(z))
    for k,title,color in zip(['main','pre','post','noise'],['主抽头','前游','后游','噪声'],['#213c60','#3980a4','#26a290','#e29d43']):
        ax.bar(np.arange(len(z)),z[k],bottom=total,label=title,color=color);total+=z[k].values
    ax.set_xticks(np.arange(len(z)),z.case.str[-2:]+' / '+z.method);ax.set_ylabel('均方误差分量');ax.legend(ncol=4)
    save(fig,15,'006 '+path+' 自身静态锁点误差分解 · test','case006_isi_decomposition')
    eyes=get(d,'eye_samples')
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
    for ax,method in zip(axes,METHODS):
        z=eyes[(eyes.path==path)&(eyes.method==method)]
        if len(z):
            ax.plot(np.linspace(-1,1,65),z[['s'+str(i) for i in range(65)]].values.T,c=COL[method],lw=.45,alpha=.085)
        else:ax.text(.5,.5,'缺少 AC',transform=ax.transAxes)
        ax.axvline(0,lw=1,c='#303d53');ax.set(xlabel='相对恢复时钟（UI）',title=method,ylim=(-5,5))
    axes[0].set_ylabel('归一化幅度')
    save(fig,16,'006 Step 5 '+path+' 眼图 · 68011 / 噪声 0 / 初相 0 / 稳态前 512 UI','eye_samples')
    fig,axes=stack(2)
    a0=get(d,'outlier_analysis');key='Adv_P2' if offline else 'Adv_Error'
    a0=a0[(a0.cohort=='test')&(a0.metric==key)].set_index('case').reindex(CASES)
    axes[0,0].bar(X,a0.contribution*100,color='#337c9b');axis(axes[0,0],key+' 平方贡献（%）',False)
    lo=get(d,'leave_one_out').query("cohort=='test'").set_index('group').reindex(CASES)
    axes[1,0].bar(X,lo['Adv_'+path],color='#26998c');axis(axes[1,0],'剔除后优势（百分点）',False)
    save(fig,17,'异常贡献与逐个位置剔除 · test','outlier_analysis leave_one_out')
    dump(d,'figure_sources',links)

