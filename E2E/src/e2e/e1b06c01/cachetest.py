"""Run twice in fresh interpreters pointing to the same initially empty local cache."""
from .soft import soft,detector
from .feedback import *
def measure():
    out=[]
    x=np.ones(4096)
    bank=grid();q=core().iloc[0];h=bank[q.job_id]
    g=get(B,'phase_calibration').set_index(['case','receiver']).loc[(q['case'],'R0'),'gain']
    for name,fn in [('Hard',lambda:detector(x,x,x)),('Soft',lambda:soft(x,x,x,.08)),('R2',lambda:trials(h,g,1.2,[61001],1))]:
        t=tick();fn();first=1000*(tick()-t)
        t=tick();fn();next_=1000*(tick()-t)
        out.append(dict(method=name,first_ms=first,warm_ms=next_,increment_ms=first-next_,peak_MiB=peak()))
    print(json.dumps(out))
if __name__=='__main__':measure()
