"""Ordinal logistic memberships. Noise is sampled jointly before smoothing."""
from .hard import *
import math
from functools import partial
from scipy.optimize import brentq
@njit(inline='always')
def logistic(x):
    z=math.exp(-abs(x))
    return (1 if x>=0 else z)/(1+z)
@njit(inline='always')
def membership(x,T):
    a=logistic((x+2)/T);b=logistic(x/T);c=logistic((x-2)/T)
    return 1-a,a-b,b-c,c
@njit(nogil=True,cache=True)
def soft(p,q,e,T):
    net=cnt=0.
    for i in range(len(e)):
        a,b,c,d=membership(p[i],T)
        w,x,y,z=membership(q[i],T)
        rise=a*z+b*y;fall=d*w+c*x
        net+=(fall-rise)*math.tanh(.5*e[i]/T)
        cnt+=fall+rise
    return net/len(e),cnt/len(e)
def differentiable(p,q,e,T):
    def prob(u):
        a,b,c=(torch.sigmoid((u-v)/T) for v in (-2,0,2))
        return 1-a,a-b,b-c,c
    a,b,c,d=prob(p);w,x,y,z=prob(q)
    return ((d*w+c*x-a*z-b*y)*torch.tanh(.5*e/T)).mean()
def temp(r):return read(r/'soft/selection.json')['temperature']
def develop(d):
    gridbank=grid();cal=get(B,'phase_calibration').set_index(['case','receiver'])
    outs=[]
    def task(pair):
        key,seed=pair;q=core().loc[key];c=cal.loc[(key,'R0')];center=cal.loc[(key,'R1-G'),'time']
        hard=Bank(gridbank[q.job_id],c.gain,seed)
        new=Bank(gridbank[q.job_id],c.gain,seed)
        _,w=source(seed)
        alt=np.array([np.random.default_rng([60618,seed,N,j]).standard_normal(8*N) for j in range(8,16)])
        h=sig.spectra(N,gridbank[q.job_id])[1]
        hard.freq[1:]=fft.rfft(alt)[:,:len(h)]*h*c.gain
        base=curve(hard,center,c.gain,c.noise_gain,'20','Hard',detector)[0]
        rows=[]
        for T in C['temperature']:
            val=curve(new,center,c.gain,c.noise_gain,'20','Soft',partial(soft,T=T))[0]
            err=abs(diffphase(base['tau']-val['tau']))
            rows.append(dict(case=key,seed=seed,T=T,hard=base['tau'],soft=val['tau'],slope=val['slope'],score=err if np.isfinite(err) else 1))
        return rows
    with ThreadPoolExecutor(5) as pool:
        for rows in pool.map(task,[(k,s) for k in keys('focus') for s in C['dev']]):outs.extend(rows)
    dump(d,'temperature_development',outs)
    means=pd.DataFrame(outs).groupby('T').score.mean()
    T=float(means.idxmin());print(means,T,flush=True)
    write(d/'selection.json',dict(temperature=T,criterion='minimum paired development phase MAE vs unseen hard noise',sha=sha(d/'temperature_development.csv')))
    return T
def run(r,d):
    assert read(r/'hard/status.json')['status']=='PASS'
    gen=np.random.default_rng(11);u=gen.normal(size=(3,2000))
    st=tick();soft(*u,.045);write(d/'warmup.json',timers('Soft Numba first call',st))
    for T in C['temperature']:
        assert abs(differentiable(*torch.as_tensor(u),T).item()-soft(*u,T)[0])<1e-12
    T=develop(d)
    return evaluate(d,'Soft',partial(soft,T=T))

