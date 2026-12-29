"""Only receiver decisions, edge voltage and internal state. No simulator or evaluator imports."""
from numba import njit
BLOCK=16
LIMIT=.00045
@njit(inline='always')
def decide(z):
    return -3+2*(int(z>=-2.)+int(z>=0.)+int(z>=2.))
@njit(inline='always')
def vote(prev,cur,edge,filtered=True):
    if prev*cur>=0 or (filtered and prev!=-cur) or edge==0:return 0
    return 1 if edge*cur<0 else -1
@njit(inline='always')
def update(state,freq,pending,kp,ki):
    raw=freq+pending*ki
    freq=min(LIMIT,max(-LIMIT,raw))
    return state+BLOCK*freq+kp*pending,freq,int(abs(raw)>=LIMIT)
@njit(inline='always')
def monitor(valid,net,fmin,fmax,lo,hi,sat,ok,bad,locked):
    good=(valid>=.05*1024 and abs(net)<=.16*1024 and fmax-fmin<=.00022 and hi-lo<=.145 and sat<.10*64)
    ok,bad=(ok+1,0) if good else (0,bad+1)
    return ok,bad,(1 if ok>=2 else 0 if bad>=2 else locked)

