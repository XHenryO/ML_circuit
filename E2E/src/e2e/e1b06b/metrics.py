"""Offline only. One preamble-based integer registration, no payload realignment."""
import numpy as np
from numba import njit
from .interpolation import at,W
from .common import diffphase
SYNC='lag frame_corr lock first_lock reloss sat slip lost duplicate capture_slip wraps internal false_lock timing_ok phase time_unwrapped phase_std phase_pp phase_p95 phase_p99 jitter residual_ppm compensated_ppm min_spacing transitions valid early late no_info max_gap pre_early pre_late phase_delta start_index end_index first_slip offset_end'.split()
@njit(cache=True,nogil=True)
def synchronize(t,x,cap,steady,period,reference):
    n=cap+steady;u=np.empty(n);values=np.empty(n)
    best=-1.;lag=0
    for j in range(-12,13):
        xy=xx=yy=0.
        for i in range(cap-2048,cap):
            k=i+16+j
            y=t[k//16,k%16];v=x[i+80]
            xy+=y*v;xx+=v*v;yy+=y*y
        corr=xy/np.sqrt(max(1e-30,xx*yy))
        if corr>best:best=corr;lag=j
    first=0;reloss=sat=wraps=0;lock=0;trans=ea=la=longest=pea=pla=0
    for b in range(n//16):
        row=t[b];trans+=int(row[22]);sat+=int(row[25])
        ea+=int(row[20]);la+=int(row[21]);longest=max(longest,int(row[23]))
        if b*16<cap:pea+=int(row[20]);pla+=int(row[21])
        if b and abs(row[19]%64-t[b-1,19]%64)>32:wraps+=1
        if row[26] and not first:first=(b+1)*16
        if lock and row[26]==0:reloss+=1
        lock=int(row[26])
    mn=2.
    for i in range(n):
        k=i+16+lag;b,j=divmod(k,16)
        u[i]=t[b,16]+j*period-80-i
        values[i]=t[b,j]
        if i:mn=min(mn,1.+u[i]-u[i-1])
    center=np.median(u[cap-2048:cap])
    # Hysteresis relative to the acquired frame. Walk backwards only to diagnose acquisition.
    loc=0;cs=0
    for i in range(cap-1,-1,-1):
        gap=u[i]-center-loc
        if abs(gap)>.58:
            loc+=1 if gap>0 else -1
            cs+=1
    lost=dup=0;fslip=-1;loc=0
    mid=(steady-1)/2
    ys=yy=xy=xx=slope=0.
    for i in range(cap,n):
        gap=u[i]-center-loc
        if abs(gap)>.58:
            if gap>0:lost+=1;loc+=1
            else:dup+=1;loc-=1
            if fslip<0:fslip=i
        ys+=u[i];slope+=u[i]*(i-cap-mid)
        xy+=values[i]*x[80+i];yy+=values[i]**2;xx+=x[80+i]**2
    corr=xy/np.sqrt(max(1e-30,xx*yy))
    slope/=steady*(steady**2-1)/12
    mean=ys/steady
    v=u[cap:]
    span=np.max(v)-np.min(v)
    rng=np.empty(steady);jitter=0.
    for i in range(steady):
        rng[i]=abs(v[i]-mean)
        jitter+=(v[i]-mean-slope*(i-mid))**2
    jitter=np.sqrt(jitter/steady)
    # Histogram quantiles to 0.0001 UI, overflows evaluated by exact order statistic.
    hist=np.zeros(2049,np.int64)
    for i in range(steady):hist[min(2048,int(rng[i]*10000+.5))]+=1
    pct=np.empty(2)
    for j in range(2):
        s=0
        for i in range(2049):
            s+=hist[i]
            if s>=steady*(.95+.04*j):
                pct[j]=i*.0001 if i<2048 else np.quantile(rng,.95+.04*j)
                break
    comps=t[cap//16:n//16,18].mean()*1e6
    internal=int(first>0 and first<=cap and reloss==0 and lock==1)
    timing=int(abs(slope*1e6)<=4 and span<=.32 and jitter<=.07 and corr>=.72 and lost+dup==0)
    flag=internal*timing
    a=np.array([float(lag),best,float(flag),float(first),float(reloss),sat/(n/16),float(lost+dup),float(lost),float(dup),
        float(cs),float(wraps),float(internal),float(internal*(1-timing)),float(timing),mean%1,mean,np.std(v),span,
        pct[0],pct[1],jitter,slope*1e6,comps,mn,float(trans),float(ea+la),float(ea),float(la),float(n-ea-la),
        float(longest),float(pea),float(pla),(mean-reference+.5)%1-.5,float(16+lag),float(n+15+lag),float(fslip),float(loc)])
    return a,u,values
def diagnose(a,n):
    z=dict(zip(SYNC,a,strict=True))
    tags=[]
    for key,v in [('no_capture',z['first_lock']==0),('late',z['first_lock']>6144),('false_lock',z['false_lock']),
        ('lost_lock',z['reloss']),('cycle_slip',z['slip']),('frequency_error',abs(z['residual_ppm'])>4),
        ('unstable',z['phase_pp']>.32 or z['jitter']>.07),('saturated',z['sat']>.1),('sparse',z['valid']<.05*n),
        ('frame',z['frame_corr']<.72)]:
        if v:tags.append(key)
    if not z['lock'] and not tags:tags.append('late_or_unverified')
    return '|'.join(tags)

