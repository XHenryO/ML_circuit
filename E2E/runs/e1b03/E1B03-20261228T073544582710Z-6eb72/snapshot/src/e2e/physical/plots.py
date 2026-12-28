"""Plot only published tables and trace samples in original physical alignment."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from .audit import R

COL=['#006D77','#C85322','#4655A2','#AD4066','#789844']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.17,
    'font.family':'DejaVu Sans','font.size':9,'axes.titleweight':'bold','axes.titlelocation':'left',
    'axes.prop_cycle':plt.cycler(color=COL),'axes.labelcolor':'#21334A','text.color':'#152D43','axes.edgecolor':'#B4C2CC'})
def canvas(title,subtitle,n=2,m=2,w=12,h=7.4):
    fig,ax=plt.subplots(n,m,figsize=(w,h),squeeze=False)
    fig.subplots_adjust(top=.82,hspace=.48,wspace=.30,bottom=.10,left=.085,right=.97)
    fig.text(.055,.925,title,weight='bold',fontsize=17)
    fig.text(.055,.87,subtitle,color='#446175',fontsize=10)
    return fig,ax.ravel()
def finish(fig,out,name):
    fig.savefig(out/'figures'/(name+'.png'),dpi=165,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def diagram(out,a):
    fig,arr=canvas('01    Physical CTLE   /   continuous cascade' if a else '01    Separating solver, bandwidth and model errors',
        '56 GBd   /   IID Gray PAM4   /   normalized amplitudes   /   no injected noise   /   left-edge samples',1,1,12,5)
    ax=arr[0]
    ax.axis('off')
    rows=([['Circuit inputs','Frozen V1','N(s), D(s)','Joint A, B, C, D','One ZOH'],
        ['PAM4','Hold','Butterworth','CTLE 3 / 4 poles','RX + metrics'],
        ['Cross-check','Hch x Hctle','Step residues','Common times','SPS + guard']] if a else
        [['P1    Model C','Joint states','Periodic init','Exact ZOH','Calibrate + test'],
         ['P2    Model C','Complex AC','Cubic spline','Hold + IFFT','Calibrate + test'],
         ['P3    Spectre','Measured grid*','Cubic spline','Hold + IFFT','Calibrate + test']])
    for i,seq in enumerate(rows):
        for j,k in enumerate(seq):
            x=.005+j*.202
            y=.78-i*.295
            ax.add_patch(FancyBboxPatch((x,y),.171,.158,boxstyle='round,pad=.004,rounding_size=.014',
                fc=COL[i] if j==0 else '#EEF4F7',lw=0))
            ax.text(x+.085,y+.079,k,ha='center',va='center',color='white' if j==0 else '#132F40',weight='bold')
            if j<4:ax.annotate('',(x+.198,y+.079),(x+.175,y+.079),arrowprops=dict(arrowstyle='->',color=COL[i]))
    ax.text(.005,.035,'No interstage hold   /   no zero mirroring   /   5 or 6 joint states' if a else
        '* Archived small-signal AC simulations only.  P2 and P3 share the 80-100 GHz taper. No delay correction.',fontsize=10)
    finish(fig,out,'paths')

def frame(out,k):
    d=pd.read_csv(out/(k+'.csv'))
    if 'uid' in d and 'topology' not in d:d['topology']=d.uid.str.split('|').str[0]
    return d
def stage_a(out):
    diagram(out,True)
    fig,ax=canvas('02    Pole and zero distributions','All 20,000 designs   /   normalized q = s / Rs   /   no cancellations   /   symmetric log axes')
    import json
    for i,(t,g) in enumerate(frame(out,'state_space_validation').groupby('topology')):
        data=pd.read_csv(R/t/'roots.csv')
        for j,name in enumerate(['poles_rad_s','zeros_rad_s']):
            z=np.vstack([json.loads(x) for x in data[name]])/56e9
            ax[i].scatter(*z.T,s=5,alpha=.30,marker=['x','o'][j],label=['poles','zeros'][j])
        ax[i].set(title=f'{t}   /   order {g.order.iloc[0]}',xscale='symlog',yscale='symlog',xlabel='Real (1/UI)',ylabel='Imaginary (1/UI)')
        ax[i].legend()
    finish(fig,out,'roots')
    fig,ax=canvas('03    Equivalent continuous and sampled paths','20 GHz   /   seed 42   /   SD example   /   8 SPS   /   uncorrected amplitude and phase')
    f=frame(out,'freq_examples').query("fc==20 and topology=='SD-CTLE'")
    d=f[f.uid==f.uid.iloc[0]]
    for i,k in enumerate(['direct','state']):
        h=d[k+'_r']+1j*d[k+'_i']
        ax[0].semilogx(d.hz/1e9,20*np.log10(abs(h)),['-','--'][i],label=k)
        ax[1].semilogx(d.hz/1e9,np.unwrap(np.angle(h))*180/np.pi,['-','--'][i],label=k)
    f=frame(out,'trace').query("fc==20 and topology=='SD-CTLE'")
    d=f[f.uid==f.uid.iloc[0]]
    for k in ['analytic_pulse','discrete_pulse']:ax[2].plot(d.ui,d[k],label=k,ls='--' if k.startswith('discrete') else '-')
    ax[3].plot(d.ui,d.m3,label='recurrence')
    ax[3].plot(d.ui,d.fractional,'--',label='fractional evaluation')
    for i,k in enumerate(['Magnitude (dB)','Phase (deg)','1 UI pulse','PAM4 output']):
        ax[i].set(title=k,xlabel='Frequency (GHz)' if i<2 else 'Time (UI)')
        ax[i].legend()
    finish(fig,out,'equivalence')
    fig,ax=canvas('04    Memory and history','Worst over 3 channels   /   8 SPS   /   tail norm uses the infinite geometric sum   /   guard vs periodic state')
    for t,g in frame(out,'pulse_tail_summary').groupby('topology'):
        u=[k for k in g if k.startswith('L')]
        ax[0].loglog([int(k[1:]) for k in u],g[u].max().clip(lower=1e-18),'.-',label=t)
    for t,g in frame(out,'guard_convergence').groupby('topology'):
        x=g.groupby('L').nrmse.max().clip(lower=1e-18)
        ax[1].loglog(x.index[1:],x.values[1:],'.-',label=t)
    z=frame(out,'pulse_examples').query("topology=='CTLE-Path' and fc==20")
    u=frame(out,'pulse_tail_summary').query("topology=='CTLE-Path' and fc==20")
    q=z[z.uid==u.loc[u.time_ui.idxmax(),'uid']]
    ax[2].plot(q.ui,q.step,label='step')
    ax[2].plot(q.ui,q.pulse,label='pulse')
    ax[2].set_xlim(0,16)
    ax[3].semilogy(q.ui,abs(q.pulse),label='absolute pulse')
    for i,k in enumerate(['Relative tail norm','Guard NRMSE','Path   /   20 GHz','Path   /   late decay']):
        ax[i].set(title=k,xlabel='UI')
        ax[i].legend(fontsize=8)
    finish(fig,out,'memory')
    fig,ax=canvas('05    Timing, eyes and differentiability','Independent calibration   /   same hold   /   33 dense comparisons   /   runtime includes CPU process overhead')
    g=frame(out,'sps_convergence').query("rx=='own'")
    keys=['uid','fc','seed']
    w=g.merge(g[g.s==1024],on=keys,suffixes=('','_ref'))
    for t,d in w.groupby('topology'):
        ax[0].loglog(*[a for a in (d.groupby('s').nrmse.max().index,d.groupby('s').nrmse.max())],'.-',label=t)
    for k in ['eh','ew','isi']:
        v=abs(w[k]-w[k+'_ref']).groupby(w.s).max()
        ax[1].loglog(v.index[:-1],v.values[:-1],'.-',label=k)
    for t,d in frame(out,'gradient_validation').query('step==1e-5').groupby('topology'):
        ax[2].scatter(d.fd,d.autograd,s=14,label=t)
    ax[2].set(xscale='symlog',yscale='symlog')
    u=frame(out,'performance_benchmark').query("item=='periodic_forward' and n==16384")
    for t,q in u.groupby('topology'):ax[3].plot(q.s,q.ms,'.-',label=t)
    for i,k in enumerate(['Decision NRMSE vs 1024','Absolute metric error','Autograd vs finite difference','Forward latency (ms)']):
        ax[i].set(title=k,xlabel='SPS' if i!=2 else 'Central difference')
        ax[i].legend(fontsize=7)
    finish(fig,out,'precision')
    fig,ax=canvas('06    Cost of the differentiable path','CPU float64   /   batch 1   /   8 SPS   /   RSS is process-wide, not incremental GPU allocation',1,2,11,4.5)
    for t,g in frame(out,'performance_benchmark').query("item=='dynamic'").groupby('topology'):
        ax[0].plot(g.n,g.ms,'.-',label=t)
        ax[1].plot(g.n,g.rss_mib,'.-',label=t)
    for i,title in enumerate(['Forward + backward (ms)','Resident memory (MiB)']):
        ax[i].set(title=title,xlabel='Symbols')
        ax[i].legend(fontsize=8)
    finish(fig,out,'cost')


def stage_b(out,df):
    diagram(out,False)
    d=df[df.series=='pooled']
    fig,ax=canvas('02    Prediction vs AC reference','2,000 designs x 3 channels   /   8 SPS   /   independent receiver calibration   /   three-seed means')
    for i,k in enumerate(['eh','ew','isi','mse']):
        for t,g in d.groupby('topology'):
            ax[i].scatter(g['P3_own_'+k],g['P1_own_'+k],s=6,alpha=.43,label=t)
        v=d[['P3_own_'+k,'P1_own_'+k]].values
        lim=[v.min(),v.max()]
        ax[i].plot(lim,lim,'k--',lw=.8)
        ax[i].set(title=['Minimum eye height','Minimum eye width (UI)','ISI (energy ratio)','Decision MSE'][i],xlabel='P3 reference',ylabel='P1 prediction')
    ax[0].legend(fontsize=7)
    finish(fig,out,'scatter')
    fig,ax=canvas('03    Where errors occur','P1 vs P3   /   three-seed averages   /   no model correction   /   all OP labels retained')
    for j,(t,g) in enumerate(d.groupby('topology')):
        ax[0].semilogx(100*np.sort(g.wave),np.arange(1,len(g)+1)/len(g),label=t)
        ax[1].bar(np.arange(3)+j*.19,g.groupby('fc').wave.mean()*100,width=.18)
        ax[2].bar(np.arange(3)+j*.19,g[['13_fixed_sample','13_shared_sample','13_own_sample']].median()*100,width=.18)
        ax[3].bar(np.arange(3)+j*.19,[100*g[g.difficulty==k].wave.mean() for k in ['Regular','Difficult']]+[100*g.wave.mean()],width=.18)
    ax[0].set(title='Waveform NRMSE',xlabel='Error (%)',ylabel='Empirical CDF')
    ax[0].legend()
    for i,(title,labels) in enumerate([('Mean waveform error (%)',['10 GHz','20 GHz','40 GHz']),('Median sample NRMSE (%)',['Fixed','Shared','Own']),('Mean by circuit group (%)',['Regular','Difficult','Full'])],1):
        ax[i].set(title=title,xticks=np.arange(3)+.28,xticklabels=labels)
    finish(fig,out,'errors')
    fig,ax=canvas('04    Candidate selection under ties','OP pass   /   MSE   /   20 GHz   /   P1 calibration selection vs held-out P3 test   /   ties weighted fractionally')
    x=frame(out,'topk_regret')
    x=x[(x.pool=='Pass')&(x.rule=='cal')&(x.fc==20)&(x.metric=='mse')&(x.series=='pooled')]
    for t,g in x.groupby('topology'):
        g=g.sort_values('count')
        ax[0].semilogx(g['count'],g.recall,'o-',label=t,markersize=4)
        ax[1].semilogx(g['count'],g.regret,'o-',markersize=4)
    ax[0].legend(fontsize=7)
    ax[0].set(title='Expected Top-K recall',xlabel='K')
    ax[1].set(title='Regret after AC review',xlabel='K')
    x=frame(out,'ranking_metrics')
    x=x[(x.pool=='Pass')&(x.rule=='cal')&(x.fc==20)&(x.metric=='mse')&(x.series=='42')]
    for t,g in x.groupby('topology'):
        ax[2].plot(g.s,g.spearman,'o-',markersize=4)
        ax[3].semilogy(g.s,g.pred_best_rank,'o-',markersize=4)
    ax[2].set(title='Spearman rank correlation   /   seed 42',xlabel='SPS')
    ax[3].set(title='Reference rank of P1 pick   /   seed 42',xlabel='SPS')
    finish(fig,out,'rank')
    fig,ax=canvas('05    Frequency errors vs communication errors','Spearman coefficients   /   20 GHz   /   8 SPS   /   pooled by design   /   white cells indicate no rank variation',2,2,13,9)
    x=frame(out,'frequency_system_correlation')
    for i,(t,g) in enumerate(x.query("method=='spearman' and fc==20").groupby('topology')):
        m=g.pivot(index='freq',columns='metric',values='r')
        im=ax[i].imshow(m,cmap='RdBu_r',vmin=-1,vmax=1,aspect='auto')
        ax[i].set(title=t,xticks=range(len(m.columns)),yticks=range(len(m)))
        ax[i].set_xticklabels(m.columns,fontsize=7,rotation=25)
        ax[i].set_yticklabels(m.index,fontsize=7)
        ax[i].grid(False)
        fig.colorbar(im,ax=ax[i],shrink=.8)
    finish(fig,out,'correlations')
    x=frame(out,'path_patterns')
    fig,ax=canvas('06    Baseline drift under long alternating runs','20 GHz   /   8 SPS   /   periodic +3 and -3   /   common end sample, no gain or timing correction',1,2,12,4.6)
    for t,g in x[x.fc==20].groupby('uid'):
        ax[0].loglog(g.run_ui,g.nrmse*100,'o-',label=t.split('|')[-1])
        ax[1].semilogx(g.run_ui,g.absolute_end,'o-')
    ax[0].set(title='Waveform NRMSE (%)',xlabel='Run length (UI)')
    ax[1].set(title='Absolute end-level error',xlabel='Run length (UI)')
    ax[0].legend()
    finish(fig,out,'path')

