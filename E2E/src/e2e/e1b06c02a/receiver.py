"""Independent AC calibration followed by the unmodified 06C-01 feedback path."""
from concurrent.futures import ThreadPoolExecutor
from .common import *
from .ingest import load

SUM='bit_errors symbol_errors total_bits slip reloss capture_slip false_lock acq_bit_errors acq_total_bits full_bit_errors full_total_bits'.split()
MEAN='mse ber ser eh1 eh2 eh3 eye_height eye_width time_unwrapped jitter lock first_lock residual_ppm acq_mse full_mse acq_ber full_ber'.split()

def model(j):
    return a.ac(a.pair(params(j)),FREQ)

def calibrate(h,path):
    u=a.reference(FREQ,h,CAL)
    m=choose(u)
    g=m['gain']
    ag=search(u,a.target(CAL),m['time'],g)[0]['R1-G']
    z=noise06.factor(noise06.transfer(path,h),path)
    b=sig.spectra(noise06.L//8,(FREQ,h))[1]
    other=(np.sum(abs(b)**2)-.5*abs(b[0])**2)*2/noise06.L
    need(abs(z-other)<1e-10,'noise quadrature')
    return dict(gain=g,r0_d=m['d'],r0_gap=m['gap'],cal_mse=m['cal_mse'],ag_delay=ag[1],ag_mse=ag[0],
                noise_gain=z,noise_fft=other,noise_power=z*g*g*sigmas('20')**2)

def aggregate(g):
    m={k:g[k].mean() for k in MEAN}
    m.update({k:int(g[k].sum()) for k in SUM})
    m.update(runs=len(g),locks=int(g.lock.sum()),success=int(g.lock.sum()),phase_mod=m['time_unwrapped']%1)
    return m

def evaluate(d,j,path,h,regression):
    t=tick()
    info=dict(**ident(j),path=path,**calibrate(h,path))
    raw=trials((FREQ,h),info['gain'],info['ag_delay'],F['test']+F['confirm'],8)
    raw['cohort']=np.where(raw.seed.isin(F['test']),'test','confirm')
    need(len(raw)==384 and raw.total_bits.eq(32768).all(),'frame')
    need(not raw.duplicated(['seed','rep','initial']).any() and set(raw.initial)==set(conf['phases']),'pairing')
    key=path+'_'+j['candidate'][:24]
    dump(d/'trials',key,raw)
    if regression:
        old=get(ORUN/'pieces'/key,'trials')
        pd.testing.assert_frame_equal(get(d/'trials',key),old,check_dtype=False,rtol=0,atol=1e-12)
    failures=raw[(raw.lock!=1)|(raw.reloss!=0)|(raw.slip!=0)|(raw.false_lock!=0)|(raw.capture_slip!=0)]
    ms=[];ds=[]
    for label,g in raw.groupby('cohort'):
        meta=dict(info,cohort=label)
        need(len(g)==192 and set(g.seed)==set(F[label]),label)
        ms.append(dict(**meta,**aggregate(g)))
        for rep,b in g.groupby('rep'):
            need(len(b)==24,'phase count')
            ds.append(dict(**meta,rep=rep,**aggregate(b)))
    return ms,ds,failures.assign(**info),dict(**ident(j),path=path,seconds=tick()-t,starts=len(raw))

def batch(d,tasks,regression):
    (d/'trials').mkdir()
    m=[];draw=[];bad=[];runtime=[]
    def work(t):return evaluate(d,*t,regression)
    with ThreadPoolExecutor(F['workers']) as ex:
        for sm,sub,errors,log in ex.map(work,tasks):
            m.extend(sm);draw.extend(sub);bad.append(errors);runtime.append(log)
            print(log['path'],log['case'],log['method'],round(log['seconds'],2),flush=True)
    if not tasks:return
    dump(d,'receiver_metrics',m);dump(d,'paired_draws',draw)
    dump(d,'loop_failures',pd.concat(bad,ignore_index=True))
    dump(d,'runtime_summary',runtime)

def regression(r,d):
    streams=get(OLD,'streams').query("source in ['test','confirm']")
    need(len(streams)==48,'streams')
    for z in streams.itertuples():
        need(z.N==N and z.seed in F[z.source] and z.symbols==digest(sig.symbols(z.seed,N))
             and z.white==digest(sig.white(z.seed,z.rep,N)),'generator mismatch')
    dump(d,'streams',streams)
    tasks=[]
    for j in records(r):
        tasks.append((j,'P2',model(j)))
        if j['base']:tasks.append((j,'P3',load(r,j)[1].H_complex))
    batch(d,tasks,True)
    compare(d)

def compare(d):
    ix=['candidate','path','cohort']
    ref=get(OLD,'one_step_receiver_metrics').set_index(ix)
    draws=get(OLD,'paired_draws').set_index(ix+['rep'])
    replay=get(d,'paired_draws').set_index(ix+['rep'])
    cal=get(B,'phase_calibration').set_index(['case','receiver'])
    results=[]
    for z in get(d,'receiver_metrics').itertuples():
        key=z.candidate,z.path,z.cohort
        g=ref.loc[key]
        need(g['case']==z.case,z.case)
        errors={}
        for k in g.index.difference(['case','prep_ms','loop_ms']):
            diff=abs(g[k]-getattr(z,k))
            tol=0 if k in SUM+['runs','success','lock','ber','ser'] else 1e-10
            need(diff<=tol or (pd.isna(g[k]) and pd.isna(getattr(z,k))),[key,k,diff])
            errors['err_'+k]=diff
        n=cal.loc[(z.case,'R0'),'noise_gain'] if z.path=='P3' else z.noise_fft
        need(abs(n-z.noise_gain)<1e-10,'noise gain')
        if z.path=='P3':
            need(abs(z.gain-cal.loc[(z.case,'R0'),'gain'])<1e-10 and z.r0_d==8*cal.loc[(z.case,'R0'),'time'],'cal')
        for i in range(8):
            for k in ['mse','locks','bit_errors']:
                a0,b0=[t.loc[(*key,i),k] for t in (draws,replay)]
                need(abs(a0-b0)<=(1e-12 if k=='mse' else 0),[key,k,i])
        results.append(dict(case=z.case,method=z.method,candidate=z.candidate,cohort=z.cohort,path=z.path,
             status='PASS',mse=z.mse,reference_mse=g.mse,noise_gain=z.noise_gain,err_noise=abs(z.noise_gain-n),
             noise_reference='06B R0' if z.path=='P3' else '06B FFT integral',starts=192,paired_reps=8,**errors))
    need(len(results)==64,'regression size')
    dump(d,'baseline_regression',results)
    cmp=get(OLD,'one_step_comparison').query("mode=='unit' and scale==0.01 and alpha==0.01")
    pairs=get(OLD,'method_pairs').query("mode=='unit' and scale==0.01 and method=='C-B'")
    output=[]
    for (label,k),g in get(d,'paired_draws').query("path=='P2'").groupby(['cohort','case']):
        sub=g.pivot(index='rep',columns='method',values='mse')
        b=sub.base.mean()
        vals={}
        for method in ['B','C','C-B']:
            ref0=(pairs if method=='C-B' else cmp).query('case==@k and cohort==@label and method==@method').iloc[0]
            diff=sub.B-sub.C if method=='C-B' else sub.base-sub[method]
            pct=100*diff.mean()/b
            status=tag(diff.mean(),max(1e-6,.001*b),ci(diff))
            need(abs(pct-ref0['pp' if method=='C-B' else 'percent'])<1e-10 and status==ref0.result and
                 abs(ci(diff)-ref0.half95)<1e-12,[k,method,pct,status,ref0.result])
            vals[method]=pct
        output.append(dict(case=k,cohort=label,B=vals['B'],C=vals['C'],adv_pp=vals['C-B'],result=status))
    dump(d,'p2_reproduction',output)
    for label,g in pd.DataFrame(output).groupby('cohort'):
        print(label,g[['B','C','adv_pp']].mean().to_dict(),g.result.value_counts().to_dict())
        need(g.result.value_counts().to_dict()=={'improved':6,'tie':2},label)

