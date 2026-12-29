"""Offline figures. All traces and underlying tabular data stay in the run."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from .store import rows, atomic
from .equalizers import METHODS

COLORS = ['#486195','#c05620','#15866c','#943a82']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':9,
                     'axes.grid':True,'grid.alpha':.2,'axes.titleweight':'bold',
                     'axes.prop_cycle':plt.cycler(color=COLORS)})


def save(fig, path, title):
    fig.suptitle(title,fontsize=13,weight='bold',color='#17324d')
    fig.tight_layout()
    with atomic(path) as tmp:
        fig.savefig(tmp,format='png',dpi=125)
    plt.close(fig)


def eyes(base,results,c):
    s = c['sps']
    fig,axes = plt.subplots(len(results),3,figsize=(11,2.05*len(results)+.55),squeeze=False,
                            sharex=True,sharey=True)
    for k,r in enumerate(results):
        method = r['method']
        data = np.loadtxt(base/'methods'/method/'eyes.csv',delimiter=',',ndmin=2)
        t = np.arange(-s,s+1)/s
        for j,arr in enumerate(np.split(data,4,axis=1)[:3]):
            ax = axes[k,j]
            if not k:
                ax.set_title(['Input','FIR output','Frozen calibration'][j])
            if j==0:
                ax.set_ylabel(method+'\namplitude')
            if k==len(results)-1:
                ax.set_xlabel('Time (UI)')
            ax.add_collection(LineCollection(np.stack((np.tile(t,(len(arr),1)),arr),axis=-1),
                              colors=COLORS[METHODS.index(method)],lw=.52,alpha=.16))
            ax.set(xlim=(-1,1),ylim=(-6.5,6.5))
            if j==2:
                for thr in [-2,0,2]:
                    ax.axhline(thr,color='black',lw=.55,ls=':')
    save(fig,base/'eyes.png',f"2 UI   |   {r['case_id']}   |   seed {r['seed']}   |   {len(arr)} traces")


def checks_plot(path,c):
    fig,axes = plt.subplots(2,3,figsize=(13,7))
    a,b,d,e,g,h = axes.ravel()
    def data(name):
        raw = rows(path/'checks'/(name+'.csv'))
        return {k:np.array([float(r[k]) for r in raw]) for k in raw[0]}
    t = data('transient')
    for key in ['step','impulse']:
        a.plot(t['time_ps'][:48],t['exact_'+key][:48],label='analytic '+key)
        a.plot(t['time_ps'][:48],t[key][:48],'.',label='ZOH '+key,ms=4)
    a.set(title='20 GHz response',xlabel='Time (ps)',ylabel='Amplitude')
    t = data('channel')
    for ax,unit in [(b,'db'),(d,'deg')]:
        for kind in ['analog','zoh']:
            ax.semilogx(t['hz']/1e9,t[kind+'_'+unit],label=kind)
        ax.set(xlabel='Frequency (GHz)',ylabel=unit,title='Channel '+unit,xlim=(.1,100))
    t = data('awgn')
    for k in ['ber','ser']:
        e.semilogy(t['sigma'],t[k+'_theory'],label=k+' theory')
        valid = t[k]>0
        e.scatter(t['sigma'][valid],t[k][valid],s=20,label=k+' counted')
    e.set(title='Ideal Gray PAM4',xlabel='Noise sigma (amplitude)',ylabel='Probability')
    t = data('sps')
    for k in ['href_nrmse','frequency_rms']:
        g.plot(t['sps'],t[k],'o-',label=k)
    g.set(title='20 GHz + Href vs 40 GHz',ylabel='Relative / absolute RMS')
    for k in ['trained_mse','noisy_fixed_mse']:
        h.semilogy(t['sps'],t[k],'o-',label=k)
    h.set(title='Common band-limited noise',ylabel='MSE (different targets)')
    for ax in [g,h]:
        ax.set(xlabel='Samples per UI',xticks=t['sps'])
    for ax in axes.ravel():
        ax.legend(fontsize=7)
    save(fig,path/'report/validation.png',f"E1   |   Physical checks   |   {c['rs_hz']/1e9:g} GBd")


def training(path,base,r):
    fig,axes = plt.subplots(2,3,figsize=(13,7))
    a,b,d,e,g,h = axes.ravel()
    hist = rows(base/'methods/trainable_fir/history.csv')
    for name in ['train_mse','val_mse']:
        a.semilogy([float(v[name]) for v in hist],label=name)
    a.axhline(r['j_ls'],color='k',ls=':',label='train LS')
    a.axvline(r['best_epoch'],color='#666',ls='--',label='best val')
    a.set(title='Training',xlabel='Epoch',ylabel='Raw MSE')
    for i,name in enumerate(METHODS):
        folder = base/'methods'/name
        taps = np.loadtxt(folder/'taps.csv',delimiter=',',skiprows=1,ndmin=2)
        b.plot(*taps.T,label=name,lw=1.1)
        wave = np.loadtxt(folder/'wave.csv',delimiter=',',skiprows=1)
        if not i:
            d.step(wave[:,0],wave[:,1],where='post',c='k',label='TX')
            d.plot(wave[:,0],wave[:,3],c='gray',alpha=.6,label='RX')
        d.plot(wave[:,0],wave[:,5],label=name,lw=1)
        eq = np.loadtxt(folder/'Equalizer.csv',delimiter=',',skiprows=1)
        total = np.loadtxt(folder/'Overall.csv',delimiter=',',skiprows=1)
        for ax,u,col in [(e,eq,3),(g,eq,4),(h,total,3)]:
            ax.semilogx(u[:,0]/1e9,u[:,col],label=name,lw=1.2)
    b.set(title='Frozen FIR',xlabel='Tap index',ylabel='Coefficient')
    d.set(title='Aligned signals',xlim=(0,12),xlabel='Time (UI)',ylabel='Amplitude')
    for ax,title,y in [(e,'Equalizer','Gain (dB)'),(g,'Equalizer phase','Wrapped phase (deg)'),
                       (h,'Overall (ZOH x FIR)','Gain (dB)')]:
        ax.set(title=title,ylabel=y,xlabel='Frequency (GHz)',xlim=(.1,100))
    for ax in axes.ravel():
        ax.legend(fontsize=7,ncol=2)
    save(fig,path/'report/methods.png',f"Independent test   |   {r['case_id']}   |   seed {r['seed']}")


def scan(path, pooled, curves, main):
    fig,axes = plt.subplots(2,2,figsize=(11,7))
    for j,(x,fixed,val,label) in enumerate([('fc_ghz','snr_ref_db',main[1],'Bandwidth (GHz)'),
                                          ('snr_ref_db','fc_ghz',main[0],'Reference SNR (dB)')]):
        ax,b = axes[:,j]
        for k,method in enumerate(METHODS):
            sel = sorted([r for r in pooled if r[fixed]==val and r['method']==method and r['pattern']=='iid'],
                         key=lambda r:r[x])
            ax.plot([r[x] for r in sel],[r['ber'] for r in sel],marker=['o','s','^','x'][k],
                    label=method,ls=['-',':','--','-.'][k],ms=6)
            if k==3:
                for r in sel:
                    curve = curves[(r['fc_ghz'],r['snr_ref_db'])]
                    b.semilogx(curve[:,0]/1e9,curve[:,3],label=f"{r[x]}",
                               ls='-' if len(b.lines)<4 else '--')
        ax.set(xlabel=label,ylabel='Pooled BER',title=f'{fixed} = {val}   |   linear near zero')
        ax.set_yscale('symlog',linthresh=1e-5)
        ax.legend(fontsize=8)
        b.set(xlabel='Frequency (GHz)',ylabel='FIR gain (dB)',title='Trainable FIR   |   '+label,xlim=(.1,100))
        b.legend(fontsize=8,ncol=2)
    save(fig,path/'report/scan.png','IID   |   All seeds pooled for BER   |   First configured seed for responses')
