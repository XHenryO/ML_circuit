from .feedback import *
from ..e1b06b.receiver import search as phase_search
from ..e1b06c01.hard import source
def seeds(d):
    data=[]
    for key in ['test','confirm','dev']:
        for seed in C[key]:
            for rep in range(8 if key!='dev' else 2):
                data.append(dict(source=key,N=N,seed=seed,rep=rep,symbols=digest(sig.symbols(seed,N)),white=digest(sig.white(seed,rep,N))))
    for seed in [CAL,*C['dev']]:
        x,w=source(seed)
        for i in range(8 if seed==CAL else 16):
            u=w[i] if i<8 else np.random.default_rng([60618,seed,len(x),i]).standard_normal(len(x)*8)
            data.append(dict(source='soft',N=len(x),seed=seed,rep=i,symbols=digest(x),white=digest(u)))
    for i in range(8):data.append(dict(source='loss',N=len(a.tx(GRAD)),seed=GRAD,rep=i,symbols=digest(a.tx(GRAD)),white=digest(noise06.white(GRAD,i))))
    dump(d,'streams',data)
def evaluate(q,path,bank,cal):
    x=params(q);key=q.origin;ct=None;h=None
    start=tick()
    if path=='P3':
        h=bank[core().loc[key].job_id];amp=cal.loc[(key,'R0'),'gain'];delay=cal.loc[(key,'R1-G'),'time']
    elif path=='P1':
        from .plant import Plant
        p=Plant(x,.08)
        ct=p.tf;amp=p.g;delay=p.ag[0]
    else:
        f=a.pair(x)
        assert max(np.roots(f[1]).real)<0 and param_hash(x)==q.parameter_hash
        h=(FREQ,a.ac(f,FREQ))
        u=a.reference(*h,CAL);m=choose(u)
        amp=m['gain'];delay=phase_search(u,a.target(CAL),m['time'],amp)[0]['R1-G'][1]
    t=tick()
    runs=trials(h,amp,delay,C['test']+C['confirm'],C['reps'],ct)
    runs['cohort']=np.where(runs.seed.isin(C['test']),'test','confirm')
    assert len(runs)==384 and runs.total_bits.eq(32768).all()
    return runs,dict(path=path,case=key,candidate=q.parameter_hash,gain=amp,ag_delay=delay,prep_ms=(t-start)*1e3,loop_ms=(tick()-t)*1e3)
def run(r,d):
    seeds(d)
    reg=get(r/'steps','candidate_registry')
    bank=grid();cal=get(B,'phase_calibration').set_index(['case','receiver'])
    sub=r/'pieces';sub.mkdir(exist_ok=True)
    stamp=sha(r/'steps/checksums.sha256')+sha(SRC/'closed.py')+sha(SRC/'feedback.py')
    records=[];draws=[];fail=[];logs=[]
    tasks=[(q,k) for q in reg.itertuples() if q.stable for k in (['P2','P1','P3'] if q.base else ['P2'])]
    def work(pair):
        q,path=pair
        here=sub/(path+'_'+q.parameter_hash[:24])
        if not here.exists():
            tmp=sub/('tmp_'+uuid.uuid4().hex[:6]);tmp.mkdir()
            raw,info=evaluate(q,path,bank,cal)
            dump(tmp,'trials',raw)
            write(tmp/'info.json',dict(info,stamp=stamp));seal(tmp);tmp.rename(here)
        verify(here)
        info=read(here/'info.json')
        assert info.pop('stamp')==stamp and info['candidate']==q.parameter_hash
        raw=get(here,'trials')
        small=[];reps=[];bad=raw[raw.lock==0].assign(**info)
        for label,g in raw.groupby('cohort'):
            m={k:g[k].mean() for k in ['mse','ber','ser','eye_height','eye_width','time_unwrapped','jitter','lock','first_lock','acq_mse','full_mse']}
            s={k:int(g[k].sum()) for k in ['bit_errors','symbol_errors','total_bits','slip','reloss','capture_slip']}
            small.append(dict(**info,cohort=label,runs=len(g),success=int(g.lock.sum()),**m,**s))
            for i,x in g.groupby('rep'):
                reps.append(dict(candidate=q.parameter_hash,path=path,cohort=label,rep=i,mse=x.mse.mean(),bit_errors=int(x.bit_errors.sum()),locks=int(x.lock.sum())))
        return small,reps,bad,dict(candidate=q.parameter_hash,path=path,receipt=sha(here/'checksums.sha256'))
    start=tick()
    def collect(res):
        s,p,f,k=res;records.extend(s);draws.extend(p);logs.append(k)
        if len(f):fail.append(f)
    for task in tasks[:3]:collect(work(task))
    print('P2 / P1 / P3 smoke',len(tasks),[x['mse'] for x in records],flush=True)
    with ThreadPoolExecutor(C['workers']) as pool:
        for i,res in enumerate(pool.map(work,tasks[3:])):
            collect(res)
            if (i+4)%25==0:print('closed',i+4,'/',len(tasks),round(tick()-start,1),flush=True)
    dump(d,'one_step_receiver_metrics',records);dump(d,'paired_draws',draws);dump(d,'parts',logs)
    dump(d,'r2_failures',pd.concat(fail) if fail else pd.DataFrame(columns=['candidate','path','cohort','seed','rep','initial']))
    print(pd.DataFrame(records).groupby('path')[['runs','success','slip']].sum(),flush=True)

