"""Post-freeze diagnostics only. Re-examine internal flags against each trajectory's own settled phase."""
from .common import *
from .signals import length,spectra,signal,symbols,noise,white,draw
from .cdr import track,COLS
from .simulation import trials,candidates
from .metrics import synchronize,SYNC
from .interpolation import sample
from numba import njit
@njit(cache=True,nogil=True)
def timings(t,period,lag,first,center,cap):
    count=cap//16
    last_far=-1
    reported=first//16
    at_first=np.nan
    flagged=0;deasserted=0;relock=0
    for i in range(count):
        gap=t[i,16]-64-16*i+lag-center
        if abs(gap)>.10:last_far=i
        if i==reported-1:at_first=gap
        if t[i,26] and abs(gap)>.10:flagged+=1
        if i and not t[i,26] and t[i-1,26]:deasserted=(i+1)*16
        if deasserted and t[i,26] and not relock:relock=(i+1)*16
    return (last_far+1)*16,at_first,flagged,deasserted,relock
@njit(cache=True,nogil=True)
def recover(votes,phase,period,kp,ki,cap):
    x=np.zeros((cap//16,30))
    p=f=0.
    for i in range(len(x)):
        q=int(np.floor(64*p+.5))
        x[i,16]=64+phase+(i*16+q/64)*period
        e=0. if not i else votes[i-1]/16.
        f=max(-.00045,min(.00045,f+ki*e))
        p+=16*f+kp*e
    return x
def collect(r,d):
    cfg=read(r/'freeze/cdr_configuration.json')
    h=grid();cases=case_map(r)
    cal=get(r/'phase','phase_calibration').set_index(['case','receiver'])
    scales={s:noise_scale(s) for s in DB+['10']}
    def work(task):
        label,k=task
        q=cases[k];gain=cal.loc[(k,'R0'),'gain']
        long=label in ['acquisition','frequency']
        cap,ss=cfg['long' if long else 'short'];n=length(cap,ss)
        if long:
            home=r/'pieces'/label/k
            votes=np.load(home/'votes.npy',allow_pickle=False)
            data=get(home,'trials')
        else:data=trials(r,k,label=='extra').query("receiver=='R2'")
        res=[];snap=[];events=[]
        g,psd,_=spectra(n,h[q.job_id])
        lastseed=lastpair=lastcall=None
        for i,row in enumerate(data.itertuples()):
            period=1/(1+row.ppm*1e-6)
            full=(not row.lock or row.capture_slip>0)
            if long and not full:
                t=recover(votes[i],row.initial,period,cfg['kp'],cfg['ki'],cap)
            else:
                if row.seed!=lastseed:
                    lastseed=row.seed
                    x=symbols(row.seed,n);y=signal(x,g)
                if (row.seed,row.rep)!=lastpair:
                    lastpair=row.seed,row.rep
                    u=noise(white(row.seed,row.rep,n),psd)
                if (row.seed,row.rep,row.snr)!=lastcall:
                    lastcall=row.seed,row.rep,row.snr
                    z=gain*(y+scales[row.snr]*u)
                t=track(z,cap+ss+48 if full else cap,row.initial,row.ppm,cfg['kp'],cfg['ki'])
                if full:
                    a,delta,v=synchronize(t,x,cap,ss,period,cal.loc[(k,'R1-G'),'time'])
                    np.testing.assert_allclose(a,[getattr(row,j) for j in SYNC],rtol=0,atol=1e-9)
                    if long:np.testing.assert_array_equal(votes[i],t[:,27])
            settle,err,bad,un,re=timings(t,period,row.lag,int(row.first_lock),row.time_unwrapped,cap)
            base=dict(panel=label,case=k,cohort=row.cohort,snr=row.snr,seed=row.seed,rep=row.rep,ppm=row.ppm,initial=row.initial)
            res.append(dict(**base,lock=row.lock,first=row.first_lock,settle=settle,first_error=err,
                 premature=int(abs(err)>.1),capture_crossings=row.capture_slip,deassert=un,reassert=re))
            if full:
                for j in range(cap//1024):
                    a=t[64*j:64*(j+1)]
                    dev=a[:,17]-np.r_[0.,np.cumsum(a[1:,18]*16)]
                    events.append(dict(**base,end=(j+1)*1024,locked=a[-1,26],valid=a[:,20:22].sum()/1024,
                      imbalance=abs(a[:,27].sum())/1024,fspan_ppm=np.ptp(a[:,18])*1e6,span=np.ptp(dev),saturation=a[:,25].mean(),
                      residual=a[-1,16]-64-16*(64*j+63)+row.lag-row.time_unwrapped))
                for j in range(0,cap//16,4):
                    snap.append(dict(**base,ui=j*16,locked=t[j,26],offset=t[j,16]-64-16*j+row.lag-row.time_unwrapped,frequency=t[j,18]*1e6))
        return res,snap,events
    allkeys=[(s,k) for s in ['acquisition','frequency'] for k in REP]+[('short',k) for k in candidates(r)]+[('extra',k) for k in get(r/'matrix','extra_parts').case]
    records=[];series=[];events=[]
    with ThreadPoolExecutor(5) as pool:
        for i,(a,b,e) in enumerate(pool.map(work,allkeys)):
            records+=a;series+=b;events+=e
            if i%20==0:print('timing',i,flush=True)
    t=pd.DataFrame(records)
    assert len(t)==106752
    dump(d,'alarm_trajectories',series);dump(d,'alarm_windows',events)
    dump(d,'early_flags',t[(t.premature>0)|(t.lock==0)|(t.capture_crossings>0)])
    dump(d,'settling',t.groupby(['panel','case','cohort','snr','ppm'],as_index=False).agg(n=('lock','size'),first=('first','mean'),settle=('settle','mean'),
          p95=('settle',lambda z:z.quantile(.95)),maximum=('settle','max'),premature=('premature','sum'),capture_crossings=('capture_crossings','sum')))
    print(t.groupby('panel')[['premature','capture_crossings']].sum(),flush=True)
    print(t[t.lock==0][['panel','case','first_error','settle','deassert','reassert']].to_string(index=False),flush=True)
def eyes(r,d):
    h=grid();cal=get(r/'phase','phase_calibration').set_index(['case','receiver']);c=read(r/'freeze/cdr_configuration.json')
    results=[]
    for k in REP:
        q=case_map(r)[k]
        x,y,u=draw(c['test'][0],0,*c['short'],h[q.job_id])
        z=cal.loc[(k,'R0'),'gain']*(y+noise_scale('20')*u)
        t=track(z,sum(c['short'])+48,0.,0,c['kp'],c['ki'])
        a,o,v=synchronize(t,x,*c['short'],1.,cal.loc[(k,'R1-G'),'time'])
        i=np.arange(c['short'][0],c['short'][0]+128)
        dt=np.arange(-8,9)/8
        for typ,origin in [('TX',np.full(len(i),np.floor(o[i].mean()))),('CDR',o[i])]:
            pos=80+i+origin
            val=sample(z,(pos[:,None]+dt[None,:]).ravel())
            results.append(pd.DataFrame(dict(case=k,fold=typ,idx=np.repeat(i,17),offset=np.tile(dt,len(i)),value=val,actual_offset=np.repeat(o[i]-origin,17),sample=np.repeat(v[i],17))))
    dump(d,'eye_source',pd.concat(results))

