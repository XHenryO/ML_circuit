"""Plots use signed uncorrected amplitudes and reference-defined axes."""
from .common import *
from ..physical.plots import canvas,finish,plt,COL,FancyBboxPatch

def charts(v):
    (v/'figures').mkdir(exist_ok=True)
    def df(s):return csv(v/(s+'.csv'))
    def fig(label,sub,n=2,m=2,w=12,h=7.8):return canvas(label,sub,n,m,w,h)
    def end(name):
        finish(f,v,name)
    f,a=fig('01    Paired model validation   /   M3 and common AC band','56 GBd   /   3 seeds   /   4A + 4B only   /   identical periodic PAM4 symbols   /   no noise or alignment',1,1,12,5)
    a[0].axis('off')
    for j,(name,r) in enumerate([('V1','Continuous states'),('V2','Continuous states'),('F1   /   V1','Complex spline'),('F2   /   V2','Complex spline'),('AC   /   P3','Complex spline')]):
        for k,s in enumerate([name,'Butterworth',r,'Exact hold' if j<2 else 'Window + IFFT','R1 / R2 / R3']):
            x=.2*k;y=.83-j*.19
            a[0].add_patch(FancyBboxPatch((x+.006,y),.165,.14,boxstyle='round,pad=.004,rounding_size=.012',fc=COL[j] if k==0 else '#eaf1f6',lw=0))
            a[0].text(x+.089,y+.07,s,color='white' if k==0 else '#16384c',ha='center',va='center',weight='bold')
            if k<4:a[0].annotate('',(x+.202,y+.07),(x+.174,y+.07),arrowprops=dict(arrowstyle='->',color=COL[j]))
    end('paths')
    d=df('per_design_metrics/g64').query("numeric_op_pass")
    detail=df('frequency')
    detail=detail[detail.uid.isin(d.uid)].copy()
    detail['t']=detail.uid.str.split('|').str[0]
    for j,(table,ks,titles,name) in enumerate([(detail,['mag','phase','complex','gd'],['Magnitude RMSE (dB)','Phase RMSE (deg)','Complex NRMSE','Group delay RMSE (ps)'],'freq'),(d,['eh','ew','isi','mse'],['Eye height','Eye width (UI)','Normalized ISI','Decision MSE'],'metrics')]):
        f,a=fig(['02    Frequency errors against Spectre AC','03    Absolute communication errors'][j],
           '1,472 OP-pass designs   /   '+['100 kHz - 100 GHz   /   1,201 log-spaced points','64 SPS   /   independent calibration   /   all channels and seeds'][j])
        for i,k in enumerate(ks):
            for l,t in enumerate(['V1','V2']):
                w=table[table.version==t].groupby('t')[k].mean() if not j else table.groupby('topology')[t+'_'+k].mean()
                a[i].bar(np.arange(4)+l*.34,w.values,.34,color=COL[l],label=t)
            a[i].set(title=titles[i],xticks=np.arange(4)+.17,xticklabels=w.index)
            a[i].legend()
            if k=='gd':a[i].set_yscale('log')
        end(name)
    sub='64 SPS   /   3 seeds   /   OP pass   /   R3   /   10, 20 and 40 GHz'
    f,a=fig('04    Waveform errors and paired changes',sub)
    for j,(t,u) in enumerate(d.groupby('topology')):
        for i,k in enumerate(['V1','V2']):a[j].semilogx(np.sort(100*u[k+'_wave']),np.arange(1,len(u)+1)/len(u),label=k)
        a[j].set(title=t,xlabel='NRMSE (%)',ylabel='Empirical CDF')
        a[j].legend()
    end('cdf')
    f,a=fig('05    Model consistency against P3',sub)
    for j,k in enumerate(['eh','ew','mse','isi']):
        for name in ['V1','V2']:a[j].scatter(d['AC_own_'+k],d[name+'_own_'+k],s=6,alpha=.35,label=name)
        x=d['AC_own_'+k]
        a[j].plot([min(x),max(x)],[min(x),max(x)],'k--',lw=1)
        a[j].set(title=k.upper(),xlabel='P3',ylabel='Model')
        a[j].legend()
    end('scatter')
    f,a=fig('06    Paired improvement and spectral sensitivity',sub)
    for j,(t,u) in enumerate(d.groupby('topology')):
        a[0].hist((u.V2_wave-u.V1_wave)*100,bins=75,histtype='step',label=t)
        a[1].hist(u.V2_mse-u.V1_mse,bins=75,histtype='step')
    for j,title in enumerate(['Waveform delta (pp)','MSE error delta']):
        a[j].set(title=title,xlabel='V2 minus V1 error',yscale='log',ylabel='Count')
        a[j].axvline(0,ls='--',color='k',lw=.8)
    a[0].legend()
    for j,k in enumerate(['V1','V2']):
        for fc,w in d.groupby('fc'):
            q=w.merge(detail[detail.version==k],on='uid')
            a[2+j].scatter(q['weighted'+str(fc)],q[k+'_wave'],s=5,alpha=.36,label=str(fc)+' GHz')
        a[j+2].set(xscale='log',yscale='log',title=k,xlabel='Weighted complex NRMSE',ylabel='Waveform NRMSE')
        a[j+2].legend()
    end('changes')
    f,a=fig('07    Strict candidate ranks','P3 test vs proxy calibration MSE   /   OP pass   /   64 SPS   /   three-seed mean',2,3,13,8)
    for i,(fc,g) in enumerate(d.groupby('fc')):
        for k in ['V1','V2']:
            x=g.AC_own_mse.rank();y=g[k+'_cal_mse'].rank()
            for j in (0,3):
                q=x<=74 if j else x>0
                a[j+i].scatter(x[q],y[q],s=8,alpha=.5,label=k)
                L=74 if j else 1472
                a[j+i].plot([1,L],[1,L],color='k',lw=.5)
                a[j+i].set(title=f'{fc} GHz / '+('P3 top 5%' if j else 'Full pool'),xlabel='P3 rank',ylabel='Predicted rank')
        a[i].legend()
    end('ranks')
    rank=df('ranking_metrics').query("rule=='cal' and metric=='mse' and seed==0 and scope=='All'")
    top=df('topk').query("rule=='cal' and metric=='mse' and seed==0 and scope=='All' and s==64")
    f,a=fig('08    Shortlists and decision loss','Three-seed MSE   /   64 SPS   /   model calibration to AC test   /   dashed line = AC calibration',2,3,13,8)
    for j,(fc,u) in enumerate(top.groupby('fc')):
        for name in ['V1','V2','AC']:
            x=u[u.version==name].sort_values('slots')
            for c,k in enumerate(['recall','regret']):
                ax=a[j+3*c]
                ax.semilogx(x.slots,x[k],'o--' if name=='AC' else 'o-',label=name,ms=3)
                ax.set(title=f'{fc} GHz',xlabel='K',ylabel='Recall' if not c else 'Absolute regret')
                ax.ticklabel_format(axis='y',useOffset=False)
        a[j].legend()
    end('topk')
    f,a=fig('09    Grid sensitivity and topology','MSE   /   calibration selection   /   1,472 OP-pass candidates   /   16 and 32 SPS use seed 42 only')
    for j,(fc,u) in enumerate(rank.groupby('fc')):
        for name in ['V1','V2','AC']:
            x=u[u.version==name].sort_values('s')
            a[j].semilogy(x.s,x.pred_rank,'o-',label=name)
        a[j].set(title=f'{fc} GHz   /   AC rank of first choice',xlabel='SPS',xticks=[8,16,32,64])
        a[j].legend(fontsize=7)
    for j,(t,g) in enumerate(d.groupby('topology')):
        a[3].bar(np.arange(3)+.19*j,g.groupby('fc').AC_own_mse.min(),.18,label=t)
    a[3].set(title='Minimum AC MSE at 64 SPS',yscale='log',xticks=np.arange(3)+.28,xticklabels=['10 GHz','20 GHz','40 GHz'])
    a[3].legend(fontsize=7)
    end('grid')
    freq=df('representative_cases/frequency')
    wave=df('representative_cases/wave')
    pulse=df('representative_cases/pulse')
    for sid,fc in [('SD_4A_000354',40),('IND_4B_001662',40),('MP_4B_001097',20),('IND_4A_000467',10)]:
        g=freq[freq.id==sid]
        u=wave[(wave.id==sid)&(wave.fc==fc)]
        p=pulse[(pulse.id==sid)&(pulse.fc==fc)]
        if not len(u):continue
        f,a=fig('10    '+sid+f'   /   {fc} GHz','64 SPS waveform   /   128 SPS pulse   /   seed 42   /   raw normalized amplitude   /   same clock',3,3,14,10)
        for j,name in enumerate(['V1','V2','AC']):
            h=g[name+'_r']+1j*g[name+'_i']
            a[0].semilogx(g.hz/1e9,20*np.log10(abs(h)),label=name)
            a[1].semilogx(g.hz/1e9,np.unwrap(np.angle(h))*180/np.pi)
            a[2].semilogx(g.hz/1e9,g[name+'_gd'])
            a[3].plot(p.ui,p[name]);a[3].set_xlim(0,9)
            a[4].plot(u.ui[:800],u[name][:800])
            if j<2:a[5].plot(u.ui[:800],(u[name]-u.AC)[:800])
            a[6+j].plot(np.arange(128)/64,u[name].values.reshape(-1,128).T,color=COL[j],alpha=.32,lw=.85)
            a[6+j].set_ylim(u[['V1','V2','AC']].min().min()*1.05,u[['V1','V2','AC']].max().max()*1.05)
        a[0].legend()
        for j,title in enumerate(['Magnitude (dB)','Unwrapped phase (deg)','Group delay (ps)','Pulse and ringing','Raw waveform','Residual vs AC','V1 eye','V2 eye','AC eye']):
            a[j].set(title=title,xlabel='GHz' if j<3 else 'UI')
        end(sid)
    f,a=fig('11    Path baseline and long memory','20 GHz   /   repeated +/-3 levels   /   steady periodic 8 SPS   /   highlighted historical cases')
    for j,(uid,g) in enumerate(df('long_runs').query("fc==20").groupby('uid')):
        for v0 in ['V1','V2','AC']:a[j].semilogx(g.length,g[v0+'_drift'],'.-',label=v0)
        a[j].set(title=uid.split('|')[-1],xlabel='Run length (UI)',ylabel='End - early level')
        a[j].legend()
    end('path')
    f,a=fig('12    Differentiation and finite database secants','48 OP-pass centers   /   64 SPS   /   all channels   /   seed 42   /   no parameter updates')
    for name,g in df('gradient_validation').query('step==1e-5').groupby('objective'):
        a[0].scatter(g.fd,g.ad,label=name,s=7,alpha=.55)
    a[0].set(title='Centered log differences',xscale='symlog',yscale='symlog',xlabel='Finite difference',ylabel='Autograd')
    a[0].legend()
    for t,g in df('gradient_direction_validation').groupby('topology'):
        a[1].scatter(g.grad,g.model,label=t,s=7,alpha=.5)
        a[2].scatter(g.grad,g.ac,s=7,alpha=.5)
        a[3].scatter(g.distance,g.ac-g.grad,s=7,alpha=.5)
    a[1].legend()
    for i,k in enumerate(['V2 finite change','AC finite change','AC minus linear change']):
        a[i+1].set(title=k,xlabel='Gradient projection' if i<2 else 'Standardized log distance',ylabel='MSE change')
        a[i+1].axhline(0,color='#444',lw=.5)
    end('gradients')

    f,a=fig('13    Elite ranking reversals','40 GHz   /   MSE   /   64 SPS   /   three-seed means   /   each cell marks a reversed pair among the best 15 AC designs',1,3,13,5)
    g=d[d.fc==40].nsmallest(15,'AC_own_mse')
    from matplotlib.colors import ListedColormap
    for ax,name in zip(a,['V1','V2','AC']):
        z=g[name+'_cal_mse'].values
        mask=(z[:,None]>z[None,:])&np.triu(np.ones((15,15),bool),1)
        ax.imshow(mask|mask.T,cmap=ListedColormap(['#eaf1f6','#be4822']),vmin=0,vmax=1,extent=(.5,15.5,15.5,.5))
        ax.set(title=f'{name} calibration   /   {mask.sum()} of 105',xlabel='AC test rank',ylabel='AC test rank',xticks=[1,5,10,15],yticks=[1,5,10,15])
        ax.grid(False)
    end('elite')
    f,a=fig('14    Inductive CTLE   /   high-frequency residuals','40 GHz channel for pulses   /   128 SPS   /   raw output   /   no phase or gain alignment')
    for i,sid in enumerate(['IND_4B_001662','IND_4A_000383']):
        g=freq[freq.id==sid]
        u=pulse[(pulse.id==sid)&(pulse.fc==40)]
        for name in ['V1','V2','AC']:
            h=(g[name+'_r']+1j*g[name+'_i'])/(g.AC_r+1j*g.AC_i)
            a[i].plot(g.hz/1e9,np.angle(h,deg=True),label=name)
            a[i+2].plot(u.ui,u[name],label=name)
        a[i].axvline(28,color='grey',lw=.8,ls='--')
        a[i].set(xlim=(15,65),title=sid,xlabel='Frequency (GHz)',ylabel='Phase vs AC (deg)')
        a[i+2].set(xlim=(1.6,7),title='Pulse tail',xlabel='Time (UI)',ylabel='Amplitude')
        a[i].legend()
    end('ind')
    f,a=fig('15    Reference and timing sensitivity','128 SPS   /   three seeds   /   138 design-channel pairs incl. diagnostics   /   bottom row uses 9 selected cases, seed 42')
    u=df('reference_sensitivity')
    for ax,k in zip(a,['mse','ew']):
        for name in ['edge90','zero']:
            ax.plot(np.sort(u[name+'_delta_'+k]),np.arange(1,len(u)+1)/len(u),label=name)
        ax.set(xlabel='Absolute change',ylabel='CDF',title='Decision MSE' if k=='mse' else 'Min. width (UI)')
        ax.legend()
    grid=df('dense_grid')
    for ax,k in zip(a[2:],['eh','ew']):
        for name,b in grid.groupby('version'):
            z=b.pivot(index=['uid','fc'],columns='s',values=k)
            gap=z.sub(z[512],axis=0).abs().max()
            ax.plot(gap.index[:-1],gap.iloc[:-1],'o-',label=name)
        ax.set(title='Min. height' if k=='eh' else 'Min. width (UI)',xlabel='SPS',ylabel='Max. difference from 512 SPS',xticks=[64,128,256])
        ax.legend()
    end('sensitivity')
    f,a=fig('16    How many candidates to recheck?','40 GHz   /   64 SPS   /   3 seeds   /   OP pass   /   calibrated MSE   /   best possible P3 re-selection inside Top-K')
    u=df('topk').query("rule=='cal' and metric=='mse' and seed==0 and s==64 and fc==40 and scope!='All'")
    for ax,(scope,b) in zip(a,u.groupby('scope')):
        for name,w in b.groupby('version'):
            w=w.sort_values('slots')
            ax.plot(w.slots,w.regret,marker='.',label=name)
        ax.set(title=scope,xlabel='Candidates retained',ylabel='Absolute MSE regret',xticks=[1,5,10,15,20])
        ax.legend()
    end('recheck')
    f,a=fig('17    Path   /   pulse tail and zero-state transients','20 GHz   /   pulse at 128 SPS   /   steady periodic V2 vs zero-start V2 on repeated runs at 8 SPS')
    for i,(uid,g) in enumerate(df('long_runs').query("fc==20").groupby('uid')):
        sid=uid.split('|')[-1]
        q=pulse.query("id==@sid and fc==20 and ui>=8")
        for name in ['V1','V2','AC']:a[i].semilogx(q.ui,q[name],label=name)
        a[i].set(title=sid,xlabel='Time (UI)',ylabel='Pulse amplitude')
        a[i].legend(loc='upper right',fontsize=7)
        right=a[i].twinx()
        right.loglog(g.length,g.V2_zero_delta,'k.--',lw=1)
        right.set_ylabel('Startup NRMSE',fontsize=8)
        right.grid(False)
    f.subplots_adjust(wspace=.47,right=.92)
    end('tail')
