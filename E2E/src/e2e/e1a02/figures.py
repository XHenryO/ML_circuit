"""16:9 meeting charts. All dynamic points are measured in the behavioral loop."""
from .common import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
INK='#183149';BLUE='#26649A';ORANGE='#CA5329';TEAL='#007D71';PURPLE='#7952A6';GRAY='#627488';LIGHT='#D9E3EB'
COL=[BLUE,TEAL,ORANGE,PURPLE]
LAB=['原始 CTLE','公共自由 EQ','路线一 · 拟合','路线二 · 直接优化']
mpl.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],'font.size':12,'text.color':INK,'axes.labelcolor':INK,
 'axes.edgecolor':'#bdcbd6','axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold',
 'axes.titlepad':9,'axes.titlecolor':INK,'xtick.color':'#365067','ytick.color':'#365067','grid.color':'#e2e9ee',
 'grid.linewidth':.8,'axes.axisbelow':True,'axes.grid':True,'axes.unicode_minus':False,'legend.frameon':False,
 'svg.fonttype':'none','svg.hashsalt':'A02','figure.facecolor':'white'})
def start(title,sub,n=2,m=2,top=.78,w=.23,h=.43):
    fig,ax=plt.subplots(n,m,figsize=(16,9),squeeze=False)
    fig.subplots_adjust(top=top,bottom=.14,left=.08,right=.955,wspace=w,hspace=h)
    fig.text(.04,.912,title,fontsize=22,weight='bold')
    fig.text(.041,.857,sub,fontsize=12.5,color=GRAY)
    fig.text(.04,.04,'CTLE-IND    /    56 GBd PAM4    /    20 GHz LPF    /    SNR_ref 20 dB    /    8 SPS    /    Model C V2    /    P2 + Dynamic R2    /    No new Spectre simulation',fontsize=10.5,color=GRAY)
    return fig,ax.ravel()
def put(fig,d,name):
    for ext in ['png','svg']:fig.savefig(d/(name+'.'+ext),dpi=135,facecolor='white')
    plt.close(fig)
def priority(d,t):
    t=t.query("cohort=='test'")
    fig,axes=start('公共目标与四路拟合终点的动态通信表现','P2 动态 R2  ·  正式测试组，每个点 192 次启动，6,291,456 bit。误码率使用线性刻度，零值按实际计数显示。',top=.735)
    for ax,k,label in zip(axes,['mse','ber','eye_height','eye_width'],['稳态 MSE','有限序列 BER','最小眼高 / 符号单位','眼宽 / UI']):
        for j,(tag,c) in enumerate(zip(['base','free','fit'],COL)):
            q=t[t.route==tag].sort_values('slot')
            y=q[k].values if j!=1 else np.repeat(q[k].iloc[0],4)
            bars=ax.bar(np.arange(4)+(j-1)*.24,y,width=.22,color=c,label=LAB[j])
            if k in ['ber','mse']:ax.bar_label(bars,fmt=lambda x:'0' if not x else f'{x:.2g}',fontsize=8,padding=2)
        ax.set_xticks(range(4),[f'{i:03}' for i in SLOTS]);ax.set_ylabel(label);ax.margins(y=.19)
        ax.axhline(0,lw=.7,color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.83),ncol=3)
    put(fig,d,'07_performance')


def board(fig,ax):
    ax.axis('off');ax.set_position([0,0,1,1]);ax.set_xlim(0,1);ax.set_ylim(0,1)
def rect(ax,x,y,w,h,color):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.003,rounding_size=0.009',fc=color,ec='none'))
def overview(d,p):
    fig,(ax,)=start('路线一  /  一次训练公共目标，四路分别拟合','E1-A-02-PILOT     ·     同批输入     ·     两阶段优化结束后冻结参数，再进行正式与独立确认测试',1,1)
    board(fig,ax)
    for i,(label,c,boxes) in enumerate([
        ('01     自由均衡器训练     /     P1',TEAL,[('PAM4 输入','矩形保持'),('20 GHz 信道','均衡前加噪'),('自由均衡器','七个连续变量'),('R3-Soft','增益与隐式锁点'),('期望 MSE','失真 + 噪声')]),
        ('02     逆向拟合     /     同一个复数目标',ORANGE,[('目标 H(f)','冻结第 20 步'),('功率谱加权','正增益、单时延'),('复数拟合损失','每次重算对齐'),('Model C V2','四路各 50 步'),('CTLE-IND','七维电路参数')]),
        ('03     正式评价     /     P2 + 动态 R2',BLUE,[('物理频响','移除拟合对齐'),('P2 重建','渐消窗只乘一次'),('接收机校准','独立重启 CDR'),('动态 R2','每点 384 次启动'),('稳态计分','MSE、BER、眼图')])]):
        y=.615-i*.235
        ax.text(.045,y+.15,label,weight='bold',color=c,fontsize=15)
        for j,(a,b) in enumerate(boxes):
            x=.046+j*.187
            rect(ax,x,y,.159,.119,'#eff4f7')
            ax.text(x+.0795,y+.075,a,ha='center',weight='bold',color=c,fontsize=14)
            ax.text(x+.0795,y+.028,b,ha='center',fontsize=11)
            if j<4:ax.annotate('',(x+.183,y+.06),(x+.163,y+.06),arrowprops=dict(arrowstyle='->',color=c,lw=1.8))
    put(fig,d,'01_system')
    fig,(ax,)=start('拟合公共频响后，四个起点中有三个降低了通信 MSE','E1-A-02-PILOT     /     正式组与确认组方向一致     /     四个独立起点     /     电路均由代理模型预测',1,1)
    board(fig,ax)
    for j,(value,note,c) in enumerate([('0.052316','自由 EQ 的动态 MSE',TEAL),('+36.64%','逐电路改善率平均值',BLUE),('4 / 4','路线二的最终 MSE 更低',PURPLE)]):
        x=.043+j*.309
        rect(ax,x,.63,.293,.167,'#eff4f7')
        ax.text(x+.019,.714,value,weight='bold',fontsize=25,color=c);ax.text(x+.019,.659,note,fontsize=13)
    cols=[.073,.189,.317,.435,.568,.697,.845]
    for x,l in zip(cols,['起点','初始 MSE','拟合 NRMSE','路线一 MSE','相对初始','路线二 MSE','路线一误码数']):
        ax.text(x,.55,l,fontsize=13,weight='bold',ha='center')
    for j,u in enumerate(p.itertuples()):
        y=.483-.065*j
        if j%2==0:rect(ax,.041,y-.015,.911,.056,'#f1f6f8')
        for n,(x,l) in enumerate(zip(cols,[f'{u.slot:03}',f'{u.initial:.6f}',f'{u.nrmse:.2%}',f'{u.final:.6f}',f'{u.improvement_pct:+.2f}%',f'{u.route2:.6f}',f'{u.bit_errors:,}'])):
            ax.text(x,y,l,ha='center',fontsize=14,color=(TEAL if u.improvement_pct>0 else ORANGE) if n==4 else INK,weight='bold' if n in [0,4] else 'normal')
    ax.text(.044,.207,'003 拟合更准，通信 MSE 却上升。005 平均眼高转正，眼宽仅 0.057 UI。006 在六个实测点持续改善。',weight='bold',fontsize=14)
    ax.text(.044,.142,'正式组每点 6,291,456 bit，终点均 192/192 严格锁定。剔除 005 后，逐电路平均改善降至 23.25%。',fontsize=12.5,color=GRAY)
    put(fig,d,'00_summary')

def freq(ax,mark=False):
    ax.set_xlim(0,100);ax.axvspan(80,100,color=GRAY,alpha=.09)
    for v in (20,28):ax.axvline(v,ls=':',color=GRAY,lw=1)
    ax.set_xticks([0,20,28,40,60,80,100])
    if mark:ax.set_xlabel('频率 / GHz')
def legend(fig,ax):
    fig.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.833),ncol=5,fontsize=12)
def freeplots(d,t,u):
    fig,axes=start('自由均衡器降低峰化，级联响应在带内更平坦','连续物理频响  ·  虚线标记 20 和 28 GHz，灰区为 P2 渐消频带。曲线本身未乘窗，反相响应的低频相位统一为 −180°。',1,3,.723,.25)
    for ax,key,title in zip(axes,['magnitude_db','phase_unwrapped_deg','group_delay_ps'],['幅度 / dB','展开相位 / 度','群时延 / ps']):
        for (name,it),label,c in zip([('channel',20),('free',0),('free',20),('cascade',20)],['信道','自由 EQ 初始','自由 EQ 最终','信道 × 最终 EQ'],[GRAY,BLUE,TEAL,ORANGE]):
            sub=t[(t.response==name)&(t.iteration==it)]
            v=sub[key].values.copy()
            if 'phase' in key and v[0]>150:v-=360
            ax.plot(sub.frequency_hz/1e9,v,lw=2.3,c=c,label=label)
        freq(ax,True);ax.set_title(title)
    legend(fig,axes[0]);put(fig,d,'02_free_response')
    fig,axes=start('自由均衡器前 9 步下降，后 11 步保留原状态','P1 + R3-Soft  ·  实线为实际保留值，灰区内每轮回退后仍未满足下降要求。分支 d 和稳态根分别记录。',2,3,w=.26)
    for ax,key,title in zip(axes,['loss','clean','noise','tau','gain','d'],['总期望 MSE','干净失真','增益后噪声贡献','软锁点 / UI','校准增益 g','R0 离散分支 d']):
        ax.axvspan(9.5,20,color=GRAY,alpha=.10)
        ax.plot(u.iteration,u[key],'.-',ms=8,lw=2,color=TEAL);ax.set_title(title)
        ax.set_xticks([0,5,10,15,20]);ax.set_xlim(-.5,20.5);ax.set_xlabel('训练步');ax.ticklabel_format(axis='y',useOffset=False)
        if key=='d':ax.set_yticks([7,8,9])
    put(fig,d,'03_free_training')
def fitplots(d,g,f,t,m):
    for aligned in [False,True]:
        for phase in [False,True]:
            title='展开相位 / 度' if phase else '幅度 / dB'
            state='对齐后，仅用于损失计算' if aligned else '原始物理频响'
            fig,axes=start(f'公共目标与四路电路的{title}    ·    {state}','Model C V2  ·  灰区为 80–100 GHz。每个电路的初始和最终响应分别对照同一个自由 EQ 目标。',top=.727,h=.48)
            for i,ax in zip(SLOTS,axes):
                for sub,label,col,ls in zip([t,f.query('slot==@i and iteration==0'),f.query('slot==@i and iteration==50')],['公共目标','初始电路','拟合后电路'],[TEAL,BLUE,ORANGE],['-','--','-']):
                    z=(sub.aligned_real+1j*sub.aligned_imag) if aligned and sub is not t else sub.H_real+1j*sub.H_imag
                    v=np.degrees(np.unwrap(np.angle(z))) if phase else 20*np.log10(abs(z))
                    if phase and v[0]>150:v-=360
                    ax.plot(sub.frequency_hz/1e9,v,c=col,ls=ls,lw=2.2,label=label)
                ax.set_title(f'{i:03}',loc='left',pad=4)
                ax.set_ylabel(title);freq(ax,i>4)
            legend(fig,axes[0]);put(fig,d,'04_'+('aligned' if aligned else 'raw')+('_phase' if phase else '_magnitude'))
    fig,axes=start('四路拟合均接受 50 步，最终均有电路参数触边','复数拟合损失 J  ·  圆点表示接受，竖线表示触边，空心方块表示 W、L 同时未变。整步拒绝和全参数停滞均为零。',h=.52)
    for i,ax in zip(SLOTS,axes):
        u=g[g.slot==i]
        ax.plot(u.iteration,u.fit_loss,'.-',color=BLUE,lw=2)
        for mask,mk,col in [(u.boundary,'|',ORANGE),(u.wl_static,'s',PURPLE),(~u.accepted & u.iteration.gt(0),'x',ORANGE)]:
            ax.plot(u.iteration[mask],u.fit_loss[mask],marker=mk,ms=9 if mk=='|' else 5,ls='',mfc='none',color=col)
        ax.set_title(f'{i:03}   /   '+('Ibias 上界' if i==5 else 'RL 下界'),loc='left',pad=5)
        ax.set_ylabel('拟合损失 J');ax.set_xlabel('拟合步')
    put(fig,d,'05_loss')
    fig,axes=start('拟合损失持续下降，003 与 004 的通信 MSE 曾反向变化','上排为全部拟合步。下排仅圆点为 P2 动态 R2 实算，虚线辅助读图。各列使用独立纵轴，横轴为拟合步。',2,4,.745,.46,.26)
    for j,i in enumerate(SLOTS):
        h=g[g.slot==i];a,b=axes[j],axes[j+4]
        a.plot(h.iteration,h.fit_loss,lw=2.3,c=TEAL);a.set_title(f'{i:03}')
        for name,c in [('test',ORANGE),('confirm',BLUE)]:
            y=m[(m.cohort==name)&(m.slot==i)].sort_values('iteration')
            b.plot(y.iteration,y.mse,'o--',lw=1.4,c=c,label='正式组' if name=='test' else '确认组',ms=7 if name=='test' else 4)
        for ax in [a,b]:
            ax.set_xticks([0,10,20,30,40,50]);ax.tick_params(labelsize=10);ax.yaxis.set_major_locator(MaxNLocator(5))
        b.set_xlabel('拟合步')
    axes[0].set_ylabel('拟合损失 J');axes[4].set_ylabel('通信 MSE')
    legend(fig,axes[4]);put(fig,d,'06_tracking')


def eyes(r,d):
    fig,axes=start('动态眼图  /  005 重新开眼，但裕量仍小','正式组 68011，rep 0，初相 0，稳态前 1024 UI。竖线是动态判决点，横线为门限。眼宽按三眼中最窄的连续区间计，越界率 ≤1%，步长 1/8 UI。',3,4,.756,.14,.23)
    for j,i in enumerate([4,5,6]):
        for l,p in enumerate([r/'00_baseline/eyes'/f'test_{i:03}_00.csv',r/'04_endpoints/eyes/test_000_20.csv',r/'04_endpoints/eyes'/f'test_{i:03}_50.csv',(r/'05_analysis' if i==5 else ROUTE/'ends/eyes')/f'test_C_{i:03}_50.csv']):
            ax=axes[j*4+l];t=df(p)
            assert t.seed.eq(68011).all() and t.rep.eq(0).all() and t.initial.eq(0).all() and len(t)==1024
            x=np.arange(-32,33)/32
            from matplotlib.collections import LineCollection
            y=t[[f'v{k}' for k in range(65)]].values
            ax.add_collection(LineCollection(np.stack((np.broadcast_to(x,y.shape),y),axis=2),colors=COL[l],linewidths=.4,alpha=.105,rasterized=True))
            ax.set_ylim(-5,5);ax.set_xlim(-1,1);ax.grid(False)
            for h in [-2,0,2]:ax.axhline(h,c=INK,lw=.95,ls='--')
            ax.axvline(0,c=INK,lw=1.2);ax.set_yticks([-4,-2,0,2,4]);ax.tick_params(labelsize=10)
            if not j:ax.set_title(LAB[l],color=COL[l])
            if not l:ax.set_ylabel(f'{i:03}    幅度')
            if j==2:ax.set_xlabel('相对恢复时钟 / UI',fontsize=11)
            else:ax.set_xticklabels([])
    put(fig,d,'08_eyes')

def diagnostics(d,m,g,v):
    t=m.query("cohort=='test' and slot!=5 and (iteration==0 or iteration==50 or slot==0)")
    fig,axes=start('局部细节  /  003 的误码数下降，MSE 却上升','P2 动态 R2 正式组  ·  省略 005 以放大其余三组。BER 为实际误码比例，标签为误码数，分母均为 6,291,456。',top=.724)
    for ax,k,y in zip(axes,['mse','ber','eye_height','eye_width'],['稳态 MSE','BER','最低眼高','眼宽 / UI']):
        for j,(name,col) in enumerate(zip(['base','free','fit'],COL)):
            q=t[t.route==name].sort_values('slot')
            a=np.broadcast_to(q[k].values,3);x=np.arange(3)+.20*(j-1)
            ax.scatter(x,a,s=73,c=col,label=LAB[j])
            if k=='ber':
                for xx,yy in zip(x,a):ax.annotate(str(round(yy*6291456)),(xx,yy),xytext=(0,7),textcoords='offset points',ha='center',fontsize=10)
        ax.set_xticks([0,1,2],['003','004','006']);ax.set_ylabel(y);ax.margins(y=.22,x=.16)
        if k=='ber':ax.set_ylim(bottom=-.0000009);ax.axhline(0,lw=.8,c=GRAY)
    legend(fig,axes[0]);put(fig,d,'07_detail')
    fig,axes=start('006  /  六个实测点未见通信 MSE 反弹','正式组  ·  频响 NRMSE 为逐步计算。动态指标的圆点为实测，虚线仅作引导，横轴为拟合步。各点严格锁定 192/192。',2,3,.77,.30,.45)
    t=m.query("cohort=='test' and slot==6").sort_values('iteration')
    for ax,k,title in zip(axes,['weighted_nrmse','mse','time_unwrapped','jitter','gain','eye_height'],['加权复数 NRMSE','稳态 MSE','锁点 / UI','RMS 抖动 / mUI','校准增益 g','最低眼高 / 符号单位']):
        a=g[g.slot==6] if k=='weighted_nrmse' else t
        ax.plot(a.iteration,a[k]*(1000 if k=='jitter' else 1),'-' if a is not t else 'o--',c=TEAL if a is not t else ORANGE,lw=2)
        ax.set_title(title);ax.set_xlabel('拟合步');ax.set_xticks([0,5,10,20,30,40,50])
    put(fig,d,'09_slot006')
    fig,axes=start('两条路线均取第 50 步，直接优化的 MSE 在四组上都更低','P2 动态 R2  ·  左图为正式组。右图为路线二减路线一的配对差和 95% t 区间，按噪声序号配成 8 对，负值表示路线一 MSE 更高。',1,2,.739,.23)
    x=np.arange(4)
    for j,route in enumerate(['route1','route2']):
        y=v[v.cohort=='test'][route]
        bars=axes[0].bar(x+(j-.5)*.34,y,width=.32,color=COL[j+2],label=LAB[j+2])
        axes[0].bar_label(bars,fmt='%.4f',fontsize=10,padding=3)
    axes[0].set_xticks(x,['003','004','005','006']);axes[0].set_ylabel('稳态 MSE');axes[0].set_ylim(0,.176)
    for j,grp in enumerate(['test','confirm']):
        q=v[v.cohort==grp];y=q.delta_mse
        axes[1].errorbar(y,x+(j-.5)*.25,xerr=q.ci_high-y,fmt='o',capsize=5,c=[TEAL,BLUE][j],label=['正式组','确认组'][j])
    axes[1].set_yticks(x,['003','004','005','006']);axes[1].invert_yaxis()
    axes[1].axvline(0,c=INK,lw=1);axes[1].set_xlabel('MSE 差值  /  路线二 − 路线一')
    for ax in axes:ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.00))
    put(fig,d,'10_routes')

def run(r,d,k):
    import shutil
    a=r/'05_analysis';p=get(a,'communication_improvement')
    m=get(a,'receiver_metrics');g=get(r/'03_freeze','inverse_fit_metrics')
    overview(d,p.query("cohort=='test'"))
    freeplots(d,get(r/'02_target','free_equalizer_frequency'),get(r/'01_free_equalizer','free_equalizer_trajectory'))
    fitplots(d,g,get(r/'03_freeze','selected_frequency_responses'),get(r/'02_target','target_frequency_response'),m)
    for ext in ['svg','png']:shutil.copy2(r/'04_endpoints'/('07_performance.'+ext),d)
    eyes(r,d);diagnostics(d,m,g,get(a,'route_comparison'))
    sources=['communication_improvement.csv','evaluation_protocol.md','free_equalizer_frequency.csv','free_equalizer_trajectory.csv',
        'selected_frequency_responses.csv|target_frequency_response.csv','inverse_fit_metrics.csv','inverse_fit_metrics.csv|receiver_metrics.csv',
        'receiver_metrics.csv','runs:00_baseline/eyes|04_endpoints/eyes|05_analysis/test_C_005_50.csv|'+ROUTE.name+'/ends/eyes',
        'inverse_fit_metrics.csv|receiver_metrics.csv','route_comparison.csv']
    dump(d,'figure_sources',[dict(figure=p.name,source=sources[int(p.name[:2])],sha256=sha(p)) for p in sorted(d.glob('*.*'))])

