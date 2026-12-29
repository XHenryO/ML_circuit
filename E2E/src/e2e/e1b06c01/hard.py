"""P3. Open-loop detector, phase coordinate is unwrapped delay in UI."""
from .common import *
from ..e1b06b.controller import decide,vote
from numba import njit
N=5120
X=a.tx(CAL)
VALID=slice(80,4176)
@njit(nogil=True,cache=True)
def detector(prev,cur,edge):
    net=count=0
    for i in range(len(cur)):
        val=vote(decide(prev[i]),decide(cur[i]),edge[i])
        net+=val;count+=abs(val)
    return net/len(cur),count/len(cur)
def roots(t,f,valid,refine=None):
    t=np.asarray(t);f=np.asarray(f);v=np.asarray(valid)
    assert len(t)==len(f) and np.all(np.isfinite(f)) and np.all(np.diff(t)>0)
    nz=np.flatnonzero(f!=0);out=[]
    for i,j in zip(nz[:-1],nz[1:]):
        if f[i]*f[j]>=0:continue
        slope=(f[j]-f[i])/(t[j]-t[i])
        root=t[i]-f[i]/slope if i+1==j else .5*(t[i+1]+t[j-1])
        if refine is not None:
            root=refine(t[i],t[j])
        activity=np.interp(root,t,v)
        out.append(dict(left=t[i],right=t[j],root=root,slope=slope,stable=slope<0,activity=activity,
             weak=abs(slope)<C['min_slope'] or j>i+2,sparse=activity<C['min_activity'],flat_codes=j-i-1))
    return out
def select(roots,center):
    good=[q for q in roots if q['stable']]
    q=min(good,key=lambda p:abs(p['root']-center)) if good else {}
    flags=[]
    if not q:flags.append('no_stable_root')
    if len(good)>1:flags.append('multiple')
    if q.get('weak'):flags.append('flat')
    if q.get('sparse'):flags.append('sparse')
    t=q.get('root',np.nan)
    return dict(tau=t,stable_count=len(good),unstable_count=len(roots)-len(good),slope=q.get('slope',np.nan),
        activity=q.get('activity',np.nan),cross_ui=bool(np.isfinite(t) and int(t)!=int(center)),risk='|'.join(flags))
@lru_cache(None)
def source(seed=CAL):
    u=X if seed==CAL else sig.symbols(seed,N)
    w=np.array([np.random.default_rng([C['white'],seed,N,j]).standard_normal(8*N) for j in range(8)])
    return u,w
class Bank:
    def __init__(self,h,gain,seed=CAL):
        x,w=source(seed);self.x=x[VALID]
        u,v,_=sig.spectra(N,h)
        raw=np.vstack([sig.signal(x,u),*[sig.noise(z,v) for z in w]])*gain
        self.n=len(v)
        self.freq=fft.rfft(raw)[:,:self.n]
        self.omg=2j*np.pi*np.arange(self.n)/N
        self.cache={}
    def wave(self,t):
        return fft.irfft(self.freq*np.exp(self.omg*t),n=N*8)
    def at(self,t,on_grid=True):
        j=round(t*8)
        rem=round((t-j/8)*64)
        if on_grid:
            if rem not in self.cache:self.cache[rem]=self.wave(rem/64)
            w=self.cache[rem]
        else:w=self.wave(t);j=0
        return w[:,632+j:33408+j:8],w[:,636+j:33404+j:8]
    def values(self,t,amp,on_grid=True):
        d,e=self.at(t,on_grid)
        def noisy(y):return y[:1]+amp*y[1:] if amp else y[:1]
        u=noisy(d)
        assert e.shape[-1]==u.shape[-1]-1==4096
        return tuple(np.ascontiguousarray(x).ravel() for x in (u[:,:-1],u[:,1:],noisy(e)))
    def losses(self,t,amp,var):
        if not np.isfinite(t):return np.nan,np.nan
        x=self.at(t,False)[0][:,1:]
        return np.mean((x[0]-self.x+amp*x[1:])**2),np.mean((x[0]-self.x)**2)+var
def curve(bank,center,gain,fac,s,method,det,full=False,seed=CAL):
    amp=sigmas(s);start=tick()
    count=34 if full else 16
    ts=(np.rint(center*64)+np.arange(-count,count+1))/64
    vals=np.array([det(*bank.values(t,amp)) for t in ts])
    def refine(x,y):
        from scipy.optimize import brentq
        return brentq(lambda u:det(*bank.values(u,amp,False))[0],x,y,xtol=1e-12)
    rr=roots(ts,*vals.T,refine if method=='Soft' else None)
    local=[p for p in rr if ts[count-16]<=p['root']<=ts[count+16]]
    for q in rr:q['local']=q in local
    result=select(local,center)
    if full:
        allr=[p for p in rr if ts[count-32]<=p['root']<ts[count+32]]
        result.update(full_count=sum(p['stable'] for p in allr),full_unstable=sum(not p['stable'] for p in allr),missed=sum(p['stable'] and not p['local'] for p in allr))
    runtime=(tick()-start)*1e3
    mc,analytic=bank.losses(result['tau'],amp,fac*(amp*gain)**2)
    return dict(result,center=center,gain=gain,mc=mc,expected=analytic,ms=runtime,grid=len(ts),sigma=abs(amp*gain)*np.sqrt(fac)),rr,ts,vals
def evaluate(d,method,det):
    bank=grid();cal=get(B,'phase_calibration').set_index(['case','receiver']);ref=reference()
    def one(q):
        g=cal.loc[(q.case,'R0')];center=cal.loc[(q.case,'R1-G'),'time']
        y=Bank(bank[q.job_id],g.gain)
        rows=[];rs=[];points=[]
        for s in ['20','25','15','clean']:
            k=dict(**meta(q),method=method,snr=s)
            out,rr,t,v=curve(y,center,g.gain,g.noise_gain,s,method,det,q.case in keys('focus'))
            if q.case in keys('focus'):
                points.extend(dict(**k,tau=u,vote=b,activity=c,expected=y.losses(u,sigmas(s),out['sigma']**2)[1]) for u,(b,c) in zip(t,v))
            rs.extend(dict(**k,**p) for p in rr)
            obs=ref.loc[q.case,'R2',s];dt=out['tau']-obs.time_unwrapped
            rows.append(dict(**k,**out,r2_time=obs.time_unwrapped,r2_mse=obs.mse,r2_lock=obs.lock,r2_ber=obs.ber,
               R1=ref.loc[q.case,'R1',s].mse,AG=ref.loc[q.case,'R1-G',s].mse,
               error_ui=diffphase(dt),abs_ui=abs(diffphase(dt)),integer_mismatch=abs(dt)>.5,
               error_mse=out['expected']-obs.mse,error_mc=out['mc']-obs.mse))
        return rows,rs,points
    vals=[];roots_out=[];samples=[]
    det(*[np.ones(10)]*3)
    one(next(uniq().itertuples()))
    with ThreadPoolExecutor(5) as pool:
        for x,y,z in pool.map(one,uniq().itertuples()):
            vals.extend(x);roots_out.extend(y);samples.extend(z)
    dump(d,'r3_'+method.lower()+'_lock_points',vals);dump(d,'scurve_samples',samples);dump(d,'scurve_roots',roots_out)
    table=pd.DataFrame(vals)
    print(table.groupby('snr').agg({'abs_ui':['mean','max'],'stable_count':'mean','error_mse':lambda x:x.abs().mean(),'error_mc':lambda x:x.abs().mean(),'missed':'sum'}).to_string())
    main=table.query("snr=='20'")
    return 'PASS' if main.tau.notna().all() and main.abs_ui.mean()<.02 else 'REVIEW'
def run(r,d):
    assert abs(detector(np.array([-1.,1.]),np.array([1.,1.]),np.array([-1.,1.]))[0]-.5)<1e-15
    return evaluate(d,'Hard',detector)

