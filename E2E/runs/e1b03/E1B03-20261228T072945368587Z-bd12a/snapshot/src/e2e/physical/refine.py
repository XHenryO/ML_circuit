"""Post-matrix diagnostic only. Shortlist fixed from calibration, never from test performance."""
from .study import *
from .reference import *
from .store import seal,now
from concurrent.futures import ThreadPoolExecutor
import sys,time
def one(job):
    uid,fc,f,h,pair,seed=job
    s=128
    U=system(pair,fc)
    W=rows(U,s)
    t0,s0=symbols(seed,0)
    x,s1=symbols(seed,1)
    n,m=len(t0),len(x)
    rec=dict(uid=uid,fc=fc,seed=seed,s=s)
    def evalpath(label,y0,y,p):
        fit=fits(y0,seed,s)
        rec[label+'_cal_mse']=capture(y0,p,t0[80:4176],s,fit)[5]
        q=capture(y,p,x[80:16464],s,fit)
        for k in OBJECTIVES+['time']:rec[label+'_'+k]=q[NAMES.index(k)]
    def sim(x):return (periodic_state(U,x)@W.T).ravel()
    evalpath('P1',sim(t0),sim(x),sim(np.r_[1.,np.zeros(m-1)]))
    for lo in [80,90]:
        g,w=grid(n,fc,lo,100)
        a=response_grid(f,h,g)*w
        g,w=grid(m,fc,lo,100)
        b=response_grid(f,h,g)*w
        evalpath('AC'+str(lo),synth(a,n,s,s0),synth(b,m,s,s1),synth(b,m,s))
    return rec

def main(rid):
    src=where(rid)
    verify(src)
    root=ROOT/'data/e1b02'/rid
    tables=root/('tables-'+sha(Path(__file__).with_name('study.py'))[:12])
    verify(tables)
    out=root/'diagnostic128'
    if out.exists():
        verify(out)
        return
    dest=root/('refine-'+now())
    dest.mkdir()
    df=pd.read_csv(tables/'per_design_metrics.csv',dtype={'series':str})
    frozen=[]
    for key,g in df[df.numeric_op_pass].groupby(['fc','s','series']):
        frozen.append(g.nsmallest(20,'P1_cal_mse')[['fc','s','series','uid','P1_cal_mse']])
    fixed=pd.concat(frozen)
    save(fixed,dest,'shortlist')
    v=fixed[['uid','fc']].drop_duplicates()
    print(len(v),'unique shortlist combinations',flush=True)
    jobs=[]
    tm=time.perf_counter()
    for t in read(DEP/'model_registry.json'):
        a,z=load(t)
        f,h,ids=ac_data(t)
        for uid,fc in v[v.uid.str.startswith(t+'|')].itertuples(index=False):
            i=np.flatnonzero(ids==uid)[0]
            for seed in C['seeds']:jobs.append((uid,fc,f,h[i].copy(),tf(z['n'][i],z['full_d'][i]),seed))
        del h
    with ThreadPoolExecutor(5) as pool:
        rec=list(pool.map(one,jobs))
    save(rec,dest,'sensitivity128')
    write(dest/'diagnostic.json',dict(parent=rid,source_sha=sha(Path(__file__)),seconds=time.perf_counter()-tm,n=len(rec),
        scope='union of calibration-only P1 MSE top20 at all main grids, Pass, 3 seeds, 128 SPS, 80/90 GHz taper starts, diagnostics only'))
    seal(dest)
    dest.rename(out)
    print(read(out/'diagnostic.json'))
if __name__=='__main__':main(sys.argv[1])

