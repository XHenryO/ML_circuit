from .common import *
from .interpolation import sample,shift
from scipy.optimize import minimize_scalar
from scipy import fft
def search(y,x,base,gain):
    # Grid in delay, not a change in the waveform sampling rate.
    def costs(Y):
        xy=Y@x
        yy=np.einsum('ij,ij->i',Y,Y)
        a=xy/yy
        return np.where(a<0,(x@x-xy*a)/len(x),np.inf),(x@x-2*gain*xy+gain*gain*yy)/len(x),a
    grid=np.arange(577)/64
    v=np.empty((3,577))
    for j in range(8):
        b=shift(y,j/64)
        u=np.lib.stride_tricks.sliding_window_view(b[640:],73)[::8][:4096].T.copy()
        v[:,j::8]=np.array(costs(u))[:,:len(grid[j::8])]
    spec=fft.rfft(y);m=int(len(y)/8*100/56)+1
    w=2j*np.pi*fft.rfftfreq(len(y),1/8)[:m]
    def exact(t,fixed):
        z=fft.irfft(spec[:m]*np.exp(w*t),n=len(y))[640:33408:8]
        a=gain if fixed else (z@x)/(z@z)
        return (np.mean((a*z-x)**2) if a<0 else np.inf),a
    def opt(lo,hi,fixed):
        idx=np.flatnonzero((grid>=lo)&(grid<=hi))
        f=v[int(fixed),idx]
        pts=idx[(f<=np.r_[np.inf,f[:-1]])&(f<=np.r_[f[1:],np.inf])&np.isfinite(f)]
        results=[]
        for i in pts:
            t=grid[i]
            s=minimize_scalar(lambda a:exact(a,fixed)[0],method='bounded',bounds=(max(lo,t-1/64),min(hi,t+1/64)),options={'xatol':1e-11})
            for a in [t,s.x]:
                cost,g=exact(a,fixed);results.append((cost,a,g))
        return min(results)
    modes={'R0':(exact(base,True)[0],base,gain),'R1-local':opt(max(0,base-.125),min(9,base+.125),False),
          'R1':opt(0.,9.,False),'R1-G':opt(0.,9.,True)}
    assert modes['R1'][0]<=modes['R1-local'][0]+1e-10 and abs(np.argmin(v[0,::8])/8-base)<1e-8
    return modes,pd.DataFrame(dict(delay=grid,cost=np.where(np.isfinite(v[0]),v[0],np.nan),fixed=v[1],gain=v[2]))
def validate(y,k,label):
    rows=[]
    idx=np.arange(80,len(y)//8-80)
    for t in [-.501,-.1250001,-.001,0,.015625,.0625,.1249999,.125,.1250001,.4999,.9921875,1.001,1.634185]:
        x=shift(y,t)[8*idx]
        e=sample(y,idx+t)-x
        rows.append(dict(case=k,signal=label,delay=t,rms_rel=np.linalg.norm(e)/np.linalg.norm(x),max_abs=max(abs(e))))
    return rows
def phase(r,d):
    from ..e1b06a import noise as n
    from ..e1b04c.evaluation import waveform
    data=n.signal_data();bank=grid()
    cal=get(r/'baseline','baseline_regression').query("snr=='clean'").set_index('case')
    t=np.arange(16384)/8
    checks=validate(np.sin(2*np.pi*.75*t),'ideal','sin')
    checks+=validate(np.sin(2*np.pi*.75*t)+np.cos(2*np.pi*1.75*t)+.5*np.cos(2*np.pi*.125*t),'ideal','multi')
    w0=n.shape(n.white(n.TEST[0],0),'P3')
    def one(q):
        b=cal.loc[q.case];h=bank[q.job_id][1];wave=waveform(data,h=h)
        modes,c=search(wave(n.CAL),n.a.target(n.CAL),b.d/8,b.rx_gain)
        c['case']=q.case
        result=[];metrics=[];tests=[]
        noise=n.propagate(w0,n.transfer('P3',h))*noise_scale('20')
        for mode,(loss,time,gain) in modes.items():
            result.append(dict(case=q.case,receiver=mode,time=time,integer=int(time),phase=time%1,gain=gain,cal_mse=loss,
                change_ui=time-b.d/8,change_ps=(time-b.d/8)*UI,noise_gain=b.noise_gain))
        for seed in n.TEST:
            y=wave(seed);x=data[seed][80:16464]
            if seed==n.TEST[0] and q.case in REP:
                for sig,z in [('clean',y),('noisy',y+noise)]:tests+=validate(z,q.case,sig)
            for row in result:
                t,g=row['time'],row['gain']
                z=shift(y,t)[640:131712:8]*g
                clean=np.mean((z-x)**2)
                if seed==n.TEST[0]:
                    actual=sample(y+noise,np.arange(80,16464)+t)*g
                    ref=shift(y+noise,t)[640:131712:8]*g
                    tests.append(dict(case=q.case,signal=row['receiver'],delay=t,rms_rel=np.linalg.norm(ref-actual)/np.linalg.norm(ref),max_abs=max(abs(ref-actual)),
                        decision_diff=np.count_nonzero(np.digitize(actual,[-2,0,2])-np.digitize(ref,[-2,0,2])),
                        mse_ref=np.mean((ref-x)**2),mse_fast=np.mean((actual-x)**2)))
                for s in DB:
                    var=g*g*b.noise_gain*noise_scale(s)**2
                    be,se=n.conditional(z,x,var**.5)
                    metrics.append(dict(case=q.case,seed=seed,receiver=row['receiver'],snr=s,expected=clean+var,ber_theory=be,ser_theory=se,clean=clean,noise=var))
        return result,metrics,tests,c
    res=[];obs=[];curves=[]
    with ThreadPoolExecutor(5) as pool:
        for a,b,t,c in pool.map(one,index(r).itertuples()):
            res.extend(a);obs.extend(b);checks.extend(t);curves.append(c)
    dump(d,'phase_calibration',res);dump(d,'phase_scan',pd.concat(curves))
    chk=pd.DataFrame(checks);dump(d,'interpolation_validation',chk)
    print('max relative',chk.rms_rel.max(),'decision changes',chk.decision_diff.sum(),'max mse',(chk.mse_ref-chk.mse_fast).abs().max())
    assert chk.rms_rel.max()<1e-4
    tab=pd.DataFrame(obs).groupby(['case','receiver','snr'],as_index=False)[['expected','ber_theory','ser_theory','clean','noise']].mean()
    z=tab.query("receiver=='R0'").set_index(['case','snr'])
    org=get(r/'baseline','baseline_regression').set_index(['case','snr'])
    assert (z.expected-org.expected).abs().max()<1e-10
    tab=tab.join(z[['expected','ber_theory']].add_suffix('_0'),on=['case','snr'])
    tab['mse_delta']=tab.expected-tab.expected_0;tab['ber_delta']=tab.ber_theory-tab.ber_theory_0
    dump(d,'historical_phase_metrics',tab)
    print(tab.query("case in @REP and snr=='20'").pivot(index='case',columns='receiver',values='expected'))

