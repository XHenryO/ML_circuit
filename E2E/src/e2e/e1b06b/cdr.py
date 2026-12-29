"""Sampling test bench. Physical time is private to this scheduler."""
import numpy as np
from numba import njit
from .controller import decide,vote,update,monitor
from .interpolation import W,at
COLS='start phase_state freq word early late transitions longest silent saturation locked net previous_update first_edge'.split()
@njit(cache=True,nogil=True)
def clock(y,n,initial,period,kp,ki,enable,filtered,w):
    assert n%16==0
    out=np.empty((n//16,30))
    phase=freq=pending=0.
    last=63.+initial
    prev=0;run=ok=bad=locked=0
    valid=net=sat=0;fmin=lo=1.;fmax=hi=-1.;integral=0.
    for b in range(n//16):
        word=int(np.floor(phase*64+.5))
        start=64.+initial+(b*16+word/64)*period
        assert start>last and start>4 and start+19<len(y)/8
        early=late=changes=longest=0
        for j in range(16):
            pos=start+j*period
            edge=at(y,.5*(last+pos),w)
            dat=at(y,pos,w)
            if j==0:out[b,29]=edge
            cur=decide(dat)
            e=vote(prev,cur,edge,filtered)
            early+=int(e>0);late+=int(e<0)
            changes+=int(prev!=0 and prev!=cur)
            run=run+1 if e==0 else 0
            longest=max(longest,run)
            prev=cur;last=pos
            out[b,j]=dat
        if b%64==0:
            valid=net=sat=0;fmin=1.;fmax=-1.;lo=hi=phase;integral=0.
        out[b,16]=start;out[b,17]=phase;out[b,18]=freq;out[b,19]=word
        out[b,20]=early;out[b,21]=late;out[b,22]=changes;out[b,23]=longest
        out[b,24]=16-early-late;out[b,27]=early-late;out[b,28]=pending
        valid+=early+late;net+=early-late
        fmin=min(fmin,freq);fmax=max(fmax,freq)
        lo=min(lo,phase-integral);hi=max(hi,phase-integral)
        phase,freq,clip=update(phase,freq,pending,kp,ki)
        pending=(early-late)/16 if enable else 0.
        integral+=16*freq;sat+=clip
        out[b,25]=clip
        if b%64==63:ok,bad,locked=monitor(valid,net,fmin,fmax,lo,hi,sat,ok,bad,locked)
        out[b,26]=locked
    return out
def track(y,n,phase,ppm,kp,ki,active=True,filtered=True):
    return clock(y,n,phase,1./(1.+ppm*1e-6),kp,ki,active,filtered,W)
def ideal(x):
    # Finite raised cosine transition of duration 0.75 UI, zero crossing at symbol boundary.
    t=np.arange(len(x)*8)/8
    i=np.rint(t).astype(int)
    z=np.clip((t-i)/.75+.5,0,1)
    a=(1-np.cos(np.pi*z))*.5
    a[z==.5]=.5  # avoid cos(pi/2) residual deciding every exact tie
    return (1-a)*x[i-1]+a*x[i%len(x)]

