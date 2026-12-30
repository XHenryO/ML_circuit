"""Wide, white-background group meeting figures, with source data links."""
from .common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.ticker import MaxNLocator,FormatStrFormatter
FONT='Microsoft YaHei'
for fname in ['msyh.ttc','msyhbd.ttc']:
    f=Path('C:/Windows/Fonts')/fname
    if f.exists():font_manager.fontManager.addfont(str(f))
NAVY='#112d47';TEAL='#007e79';BLUE='#365d94';ORANGE='#c34e24';GRAY='#536b80';RULE='#d9e3e9'
plt.rcParams.update({'font.family':FONT,'axes.unicode_minus':False,'font.size':13,'axes.spines.top':False,
 'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':RULE,'text.color':NAVY,'axes.labelcolor':NAVY,
 'axes.titlecolor':NAVY,'xtick.color':GRAY,'ytick.color':GRAY,'legend.frameon':False,'axes.titleweight':'bold',
 'xtick.major.size':0,'ytick.major.size':0,'xtick.major.pad':7,'ytick.major.pad':6,'pdf.fonttype':42})
def line(f,x1,x2,y,c=RULE,w=1):
    f.add_artist(Line2D([x1,x2],[y,y],transform=f.transFigure,lw=w,color=c))
def canvas(n,title,sub):
    f=plt.figure(figsize=(16,9),facecolor='white')
    f.text(.055,.942,'CTLE-IND    /    E1-B-06C-03-PILOT',color=TEAL,weight='bold',fontsize=12)
    f.text(.945,.942,n,ha='right',weight='bold',color=GRAY,fontsize=12)
    f.text(.052,.869,title,fontsize=26,weight='bold')
    f.text(.055,.819,sub,fontsize=14,color=GRAY)
    line(f,.055,.945,.069)
    f.text(.055,.028,'Model C V2   /   有限频带 P2 + 行为级动态 R2 评价    ·    新参数未经 Spectre 验证',fontsize=11,color=GRAY)
    f.text(.945,.028,'PAM4     56 GBd     8 SPS     20 dB',ha='right',fontsize=11,color=GRAY)
    return f
def panels(f):
    gs=f.add_gridspec(2,2,left=.105,right=.95,bottom=.144,top=.736,wspace=.27,hspace=.55)
    return [f.add_subplot(gs[i,j]) for i in range(2) for j in range(2)]
def style(ax,s,change=None):
    ax.set_title(f'{s:03}    '+('Regular' if s<5 else 'Difficult'),loc='left',fontsize=15,pad=10)
    if change is not None:ax.text(1,1.07,change,ha='right',transform=ax.transAxes,color=TEAL,weight='bold',fontsize=14)
    ax.set_axisbelow(True);ax.grid(axis='y',color=RULE,lw=.9)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.tick_params(labelsize=11)
def legend(f,entries):
    f.legend([Line2D([],[],lw=2.8,color=c,ls=ls,marker=marker) for _,c,ls,marker in entries],[k for k,*_ in entries],
             ncol=len(entries),bbox_to_anchor=(.955,.944),loc='upper right',columnspacing=1.4,fontsize=13)
def save(f,p):
    f.savefig(p,dpi=240,facecolor='white');plt.close(f)
def figures(r,d):
    out=d/'figures';out.mkdir()
    t=get(r/'train','trajectory')
    q=get(r/'analysis','receiver_metrics');m=q[q.route=='C']
    co=get(r/'analysis','core_results').query("cohort=='confirm'").set_index('slot')
    rows=[]
    def finish(f,num,title,src):
        name=f'Figure_{num:02}.png';save(f,out/name)
        rows.append(dict(number=num,file='figures/'+name,title=title,sources=src))
    f=canvas('FIGURE   01','四个起点的训练损失随连续更新下降','P1 连续模型的期望 MSE，含噪声功率与 R3-Soft 锁点。各图独立纵轴，右上角为第 50 步相对起点的降幅。')
    for s,ax in zip(SLOTS,panels(f)):
        z=t[t.slot==s]
        style(ax,s,f'下降 {co.loc[s,"p1_drop_pct"]:.2f}%')
        ax.plot(z.iteration,z.loss,lw=2.6,c=TEAL)
        ax.scatter([0,50],z.loss.iloc[[0,-1]],s=48,c=TEAL,zorder=4)
        ax.set_xlim(-1,51);ax.margins(y=.13)
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.5f' if s==3 else '%.3f'))
        if s==3:ax.text(.95,.65,'首轮拒绝，后续接受 49 次',ha='right',transform=ax.transAxes,color=GRAY,fontsize=12)
    f.text(.51,.089,'优化步数',ha='center');f.text(.022,.45,'P1 训练损失',rotation=90,va='center')
    finish(f,1,'P1 训练损失','optimization_trajectory.csv')
    f=canvas('FIGURE   02','动态 R2 评价中，004、005 和 006 的改善最明显','横轴按检查点等距展示，纵轴为稳态 MSE，分图量程不同。右上角为确认组第 50 步相对第 0 步的降幅。')
    legend(f,[('测试组',BLUE,'--','o'),('确认组',TEAL,'-','D')])
    for s,ax in zip(SLOTS,panels(f)):
        style(ax,s,f'下降 {co.loc[s,"drop_pct"]:.2f}%')
        for group,color,ls,mk in [('test',BLUE,'--','o'),('confirm',TEAL,'-','D')]:
            z=m[(m.slot==s)&(m.cohort==group)]
            ax.plot(np.arange(6),z.mse,c=color,lw=2.3,ls=ls,marker=mk,ms=9 if group=='test' else 5,mfc='white' if group=='test' else color,mew=1.5)
        ax.set_xticks(range(6),CP);ax.margins(y=.13)
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.5f' if s==3 else '%.3f'))
    f.text(.51,.089,'优化检查点',ha='center');f.text(.022,.45,'P2 + R2 稳态 MSE',rotation=90,va='center')
    finish(f,2,'动态 R2 稳态 MSE','receiver_metrics.csv')
    f=canvas('FIGURE   03','004、005 和 006 的误码率与 MSE 同时下降','纵轴为对数刻度。点旁标注错误位数，每个点共 6,291,456 bit。003 误码计数略增，配对区间包含零。')
    legend(f,[('第 0 步',BLUE,'-','o'),('第 50 步',TEAL,'-','D')])
    for i,(label,title) in enumerate([('test','测试组'),('confirm','确认组')]):
        ax=f.add_axes([.103+i*.457,.176,.382,.55]);ax.set_title(title,loc='left',pad=14)
        ax.set_yscale('log');ax.minorticks_off();ax.set_ylim(1e-7,1)
        ax.set_xticks(range(4),['003','004','005','006']);ax.set_xlim(-.5,3.5);ax.grid(axis='y',color=RULE)
        ax.set_yticks(10.**np.arange(-7,1));ax.tick_params(labelsize=12)
        if not i:ax.set_ylabel('BER')
        for j,s in enumerate(SLOTS):
            g=m[(m.cohort==label)&(m.slot==s)&m.iteration.isin([0,50])].sort_values('iteration')
            x=np.array([j-.145,j+.145]);y=np.maximum(g.ber.values,1.2e-7)
            ax.plot(x,y,color='#b3c3cd',lw=2.5)
            for k,v in enumerate(g.itertuples()):
                c=[BLUE,TEAL][k]
                ax.scatter(x[k],y[k],c=c,marker=['o','D'][k],s=105,zorder=3)
                text=f'{v.bit_errors:,}' if v.bit_errors else f'0 / {v.total_bits:,}'
                ax.annotate(text,(x[k],y[k]),xytext=(0,11 if k==0 or not v.bit_errors else -21),
                            textcoords='offset points',ha='center',color=c,weight='bold',fontsize=12)
    f.text(.51,.095,'电路编号',ha='center')
    finish(f,3,'前后 BER 与误码计数','core_results.csv')
    eyes=get(r/'analysis','eye_data').query("cohort=='confirm'")
    f=canvas('FIGURE   04','004 和 006 的恢复时钟眼图','确认组 69011，噪声序号 0，初相 0 UI。稳态前 1,024 UI，虚线为恢复时钟，标注眼高为确认组均值。')
    gs=f.add_gridspec(2,2,left=.104,right=.955,bottom=.152,top=.73,hspace=.32,wspace=.12)
    for i,s in enumerate([4,6]):
        for j,it in enumerate([0,50]):
            ax=f.add_subplot(gs[i,j]);c=[BLUE,TEAL][j]
            g=eyes[(eyes.slot==s)&(eyes.iteration==it)]
            vals=g[[f'v{k}' for k in range(65)]].values
            times=np.broadcast_to(np.linspace(-1,1,65),vals.shape)
            ax.add_collection(LineCollection(np.stack([times,vals],axis=2),colors=c,alpha=.047,linewidths=.6))
            ax.axvline(0,c=NAVY,ls='--',lw=1.15)
            ax.set(xlim=(-1,1),ylim=(-5,5),xticks=[-1,-.5,0,.5,1],yticks=[-4,-2,0,2,4])
            ax.set_title(f'{s:03}    /    第 {it} 步',loc='left',pad=7,fontsize=14,color=c)
            ax.text(1,1.046,f"最低眼高  {co.loc[s,'eye_height'+str(it)]:.3f}",transform=ax.transAxes,ha='right',fontsize=12)
            ax.tick_params(labelsize=11)
    f.text(.51,.094,'相对恢复时钟的偏移（UI）',ha='center');f.text(.03,.45,'归一化幅度',va='center',rotation=90)
    finish(f,4,'004、006 恢复时钟眼图','eye_data.csv | core_results.csv')
    f=canvas('FIGURE   05','006 的旧轨迹在第 5 步后反弹，方案 C 继续下降','两条轨迹从同一组原始参数出发。用同一组实际输入重新计算 P2 + R2，横轴按六个检查点等距展示。')
    legend(f,[('E1-B-05 历史方案',ORANGE,'--','o'),('方案 C',TEAL,'-','D')])
    for j,(label,title) in enumerate([('test','测试组'),('confirm','确认组')]):
        ax=f.add_axes([.094+j*.463,.20,.385,.512])
        ax.set_title(title,loc='left',pad=12)
        for route,c,ls,mk in [('historical05',ORANGE,'--','o'),('C',TEAL,'-','D')]:
            z=q[(q.slot==6)&(q.cohort==label)&(q.route==route)]
            ax.plot(range(6),z.mse,marker=mk,ls=ls,color=c,ms=8,lw=2.8)
            ax.text(5.17,z.mse.iloc[-1],f'{z.mse.iloc[-1]:.4f}',color=c,weight='bold',va='center',fontsize=13)
        ax.set_xticks(range(6),CP);ax.set_xlim(-.15,6.25);ax.set_ylim(.04,.195);ax.grid(axis='y',color=RULE)
        ax.tick_params(labelsize=12)
        if not j:ax.set_ylabel('稳态 MSE')
        g=q[(q.slot==6)&(q.cohort==label)&(q.iteration==50)].set_index('route')
        drop=100*(1-g.loc['C','mse']/g.loc['historical05','mse'])
        ax.text(1,1.04,f'第 50 步比历史方案低 {drop:.2f}%',transform=ax.transAxes,ha='right',color=TEAL,weight='bold')
    f.text(.51,.104,'优化检查点',ha='center')
    finish(f,5,'006 历史方案与方案 C 的同口径比较','case006.csv | paired_changes.csv')
    f=canvas('FIGURE   06','四个 CTLE 的幅频响应变化','Model C V2 的 1,201 点复频响，图中显示 0.1 MHz 至 100 GHz。灰色虚线标记 28 GHz 奈奎斯特频率。')
    legend(f,[('第 0 步',BLUE,'--',None),('第 50 步',TEAL,'-',None)])
    freq=get(r/'analysis','frequency_response')
    for s,ax in zip(SLOTS,panels(f)):
        style(ax,s)
        ax.axvline(28,c='#a6b2be',ls=':',lw=1.8)
        for it,c,ls in [(0,BLUE,'--'),(50,TEAL,'-')]:
            z=freq[(freq.slot==s)&(freq.iteration==it)&(freq.route=='C')]
            ax.plot(z.frequency_hz/1e9,z.db,color=c,ls=ls,lw=2.3)
        ax.set_xlim(0,100);ax.set_xticks([0,10,28,40,60,80,100])
    f.text(.51,.088,'频率（GHz）',ha='center');f.text(.035,.45,'幅度（dB）',rotation=90,va='center')
    finish(f,6,'CTLE 幅频响应','frequency_response.csv')
    f=canvas('FIGURE   07','七维物理参数的联合更新','每格为第 50 步相对第 0 步的变化。深蓝表示减小，橙色表示增大，色阶在 ±50% 间固定。')
    ax=f.add_axes([.108,.219,.824,.477])
    z=get(r/'analysis','parameters').pivot(index='slot',columns='parameter',values='relative_pct').loc[SLOTS,ORDER]
    cmap=LinearSegmentedColormap.from_list('changes',['#164d83','#eaf1f4','#ffffff','#fae5d5','#b3411c'])
    ax.imshow(z,cmap=cmap,norm=TwoSlopeNorm(vmin=-50,vcenter=0,vmax=50),aspect='auto')
    ax.set_xticks(np.arange(7),['W / finger','L','RL','Rs','CS','Ibias','Lind']);ax.xaxis.tick_top()
    ax.set_yticks(range(4),['003','004','005','006']);ax.tick_params(pad=14,labelsize=15)
    for spine in ax.spines.values():spine.set_visible(False)
    for (i,j),value in np.ndenumerate(z.values):
        ax.text(j,i,f'{value:+.1f}%' if value else '0.0%',ha='center',va='center',fontsize=17,
                weight='bold',color='white' if abs(value)>35 else NAVY)
    for y in [.5,1.5,2.5]:ax.axhline(y,c='white',lw=3)
    for x in np.arange(.5,6):ax.axvline(x,c='white',lw=3)
    f.text(.108,.133,'005 的偏置电流达到 1.50 mA 上限。006 的偏置电流增加约 46%，功耗仍待电路验证。',fontsize=14,color=GRAY)
    finish(f,7,'七维电路参数相对变化','parameters.csv')
    dump(d,'figure_sources',rows)

def meeting(r,d):
    g=get(r/'analysis','groups').query("group=='Full'").set_index('cohort')
    m=get(r/'analysis','core_results').query("cohort=='confirm'").set_index('slot')
    z=get(r/'analysis','case006').query("cohort=='confirm'")
    p=get(r/'analysis','paired_changes').query("metric=='mse' and cohort=='confirm' and contrast=='historical05_to_C' and step0==50").iloc[0]
    f=canvas('组会摘要    /    方案 C',f"50 轮连续优化后，四个起点在确认组的平均 MSE 降幅为 {g.loc['confirm','mean_drop_pct']:.2f}%",
      f"逐电路计算相对降幅后等权平均，测试组为 {g.loc['test','mean_drop_pct']:.2f}%。采用 CDR 锁点隐式梯度，200 次更新中接受 199 次，未按测试结果选步。")
    ax=f.add_axes([.088,.347,.376,.326])
    for route,c,ls,mk in [('historical05',ORANGE,'--','o'),('C',TEAL,'-','D')]:
        q=z[z.route==route]
        ax.plot(range(6),q.mse,c=c,lw=2.6,ls=ls,marker=mk,ms=7)
        ax.text(5.17,q.mse.iloc[-1],f'{q.mse.iloc[-1]:.4f}',va='center',color=c,fontsize=12,weight='bold')
    ax.set_xlim(-.1,6.65);ax.set_ylim(.04,.20);ax.set_xticks(range(6),CP);ax.set_yticks([.05,.10,.15,.20])
    ax.tick_params(labelsize=12);ax.grid(axis='y',color=RULE)
    f.text(.055,.737,'006   /   确认组动态 MSE',fontsize=16,weight='bold')
    f.text(.088,.263,'优化检查点',fontsize=11,color=GRAY)
    f.text(.225,.263,'●  E1-B-05 历史方案',color=ORANGE,fontsize=12)
    f.text(.380,.263,'◆  方案 C',color=TEAL,fontsize=12)
    f.text(.515,.737,'四个起点   /   确认组第 0 步到第 50 步',fontsize=16,weight='bold')
    for x,k in zip([.519,.587,.742,.823],['电路','稳态 MSE','降幅','误码位数']):
        f.text(x,.669,k,fontsize=12,color=GRAY)
    line(f,.515,.945,.65)
    for i,(s,q) in enumerate(m.iterrows()):
        y=.587-i*.082
        f.text(.519,y,f'{s:03}',weight='bold',fontsize=13)
        f.text(.587,y,f'{q.mse0:.5f} → {q.mse50:.5f}',fontsize=12)
        f.text(.742,y,f'{q.drop_pct:.2f}%',color=TEAL,weight='bold',fontsize=13)
        f.text(.823,y,f'{q.bit_errors0:,} → {q.bit_errors50:,}',fontsize=12)
        line(f,.515,.945,y-.024)
    f.text(.515,.262,'每点 6,291,456 bit，四个终点均锁定 192/192 次。',fontsize=12,color=GRAY)
    f.text(.055,.178,f'006 的六个检查点连续下降，终点比历史方案低 {p.relative_drop_pct:.2f}%。',fontsize=17,color=TEAL,weight='bold')
    f.text(.055,.111,'003 的 BER 改善证据不足。005 的偏置电流触及上限。006 的眼高、眼宽改善，抖动略增。仅有四个独立起点。',fontsize=13)
    f.savefig(d/'meeting_summary.pdf',facecolor='white')
    save(f,d/'meeting_summary.png')

