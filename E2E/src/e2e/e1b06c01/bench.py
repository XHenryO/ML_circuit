"""One process per method. Isolate the process high water mark, use one compute thread."""
import time
start=time.perf_counter()
from .compare import *
from .autodiff import evaluate
from .hard import detector,curve,Bank
from .soft import soft,partial
from .feedback import trials
def test(q,m,T,bank,cal):
    x=params(q);k=q.case;g=cal.loc[(k,'R0')];ct=cal.loc[(k,'R1-G'),'time']
    source=bank[q.job_id];t=tick()
    if m in ['Hard','Soft']:
        y=Bank(source,g.gain);func=detector if m=='Hard' else partial(soft,T=T)
        pre=tick();r=curve(y,ct,g.gain,g.noise_gain,'20',m,func)[0]
        return dict(ms=(tick()-t)*1000,pre_ms=1000*(pre-t),success=not r['risk'])
    if m=='R1':
        p=Plant(x,T);pre=tick();_ = p.native
        return dict(ms=1000*(tick()-t),pre_ms=1000*(pre-t),success=True)
    if m=='R2':
        data=trials(source,g.gain,ct,C['test'],8)
        return dict(ms=1000*(tick()-t),success=data.lock.eq(1).all(),runs=len(data))
    p=Plant(x,T)
    loss=p.loss(m)
    mid=tick()
    a0=evaluate(p,m)
    gradtime=tick()
    def func(y):
        pole=max(np.roots(a.pair(y)[1]).real)*56e9
        if pole>=0:return np.nan,pole
        b=Plant(y,T)
        return b.loss(m),pole
    u,attempts=search(x,a0['gradient'],loss,q.iteration+1,func)
    return dict(ms=1000*(tick()-t),pre_ms=1000*(mid-t),back_ms=a0['backward_ms'],graph_ms=a0['forward_ms'],
         grad_ms=1000*(gradtime-t),attempts=len(attempts),accepted=attempts[-1]['accepted'],success=True,candidate=param_hash(u))
def measure(r,m):
    t=tick()
    bank=grid()
    cal=get(B,'phase_calibration').set_index(['case','receiver'])
    T=temp(r);qs=list(core().loc[keys('focus')].itertuples())
    dt=tick()-t
    before=peak()
    one=test(qs[0],m,T,bank,cal)
    data=[]
    for q in qs:data.append(dict(case=q.case,method=m,**test(q,m,T,bank,cal),peak_MiB=peak(),init_MiB=before,init_ms=(t-start+dt)*1e3,first_ms=one['ms']))
    print(json.dumps(data,default=lambda z:z.item()))
def cost(r,d):
    out=[]
    for m in ['R1','Hard','Soft','R2',*METH]:
        print('timing',m,flush=True)
        p=subprocess.run([sys.executable,'-B','-m','e2e.e1b06c01.bench',str(r),m],text=True,capture_output=True,cwd=ROOT)
        if p.returncode:raise RuntimeError(p.stderr)
        out.extend(json.loads(p.stdout))
    tab=pd.DataFrame(out);searches=get(r/'steps','one_step_candidates').set_index(['case','method'])
    for row in tab[tab.method.isin(METH)].itertuples():assert row.candidate==searches.loc[(row.case,row.method),'candidate']
    dump(d,'runtime_comparison',tab)
if __name__=='__main__':measure(Path(sys.argv[1]),sys.argv[2])
