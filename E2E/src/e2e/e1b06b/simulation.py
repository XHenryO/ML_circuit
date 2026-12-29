"""C through F. One file per AC position, common random numbers within each design."""
from .common import *
from .metrics import synchronize,SYNC,diagnose
from .scoring import W,score,STATS,fixed,replay,REPLAY
from .cdr import track,COLS
from .signals import symbols,white,signal,noise,spectra,length
def add_stats(a):
    z=dict(zip(STATS,a,strict=True))
    for p in ['','acq_','full_']:
        z[p+'ber']=z[p+'bit_errors']/z[p+'total_bits']
        z[p+'ser']=2*z[p+'symbol_errors']/z[p+'total_bits']
    return z
def long_cases(stage,s,c):
    if s=='clean':return 1
    if stage=='frequency' and s=='15':return c['long_secondary_reps']
    return c['long_reps']
def detail(r,folder,stage,key,q,cal,bank,c):
    long=stage in ('acquisition','frequency')
    extra=stage=='extra'
    cap,steady=c['long' if long else 'short']
    n=length(cap,steady);size=cap+steady
    coeff,filt,bw=spectra(n,bank[q.job_id])
    amp=cal.loc[(key,'R0'),'gain']
    delay=cal.loc[(key,'R1-G'),'time']
    scales={s:noise_scale(s) for s in DB+['10']}
    tests=c['test']+([] if long or extra else c['confirm'])
    offsets=c['ppm'][1:] if stage=='frequency' else [0]
    records=[];blocks=[];trace_keys=[];seeds=[];times=[]
    for seed in tests:
        group='test' if seed in c['test'] else 'confirm'
        x=symbols(seed,n);y=signal(x,coeff);clean=y*amp
        for rep in range(8 if not extra else 32):
            if extra and rep<8:continue
            rng=white(seed,rep,n)
            u=noise(rng,filt)
            if key==REP[0] or extra:
                seeds.append(dict(length=n,cap=cap,steady=steady,seed=seed,rep=rep,symbol_hash=digest(x),noise_hash=digest(rng),bw_hz=bw))
            for s in (['20','25'] if extra else DB+(['10'] if stage=='noisy' and group=='test' else [])):
                if s=='clean' and rep:continue
                if long and rep>=long_cases(stage,s,c):continue
                if s=='10' and rep>=c['stress_reps']:continue
                noisy=y+u*scales[s];z=amp*noisy
                base=dict(case=key,cohort=group,seed=seed,rep=rep,snr=s)
                if not long:
                    for rec in ['R0','R1','R1-G']:
                        row=cal.loc[(key,rec)]
                        val=fixed(noisy*row.gain,x,row.time,cap,steady,W,True)
                        records.append(dict(**base,receiver=rec,ppm=0,initial=-1,**add_stats(val)))
                else:
                    oracle=fixed(z,x,delay,cap,steady,W,False)
                for ppm in offsets:
                    period=1/(1+ppm*1e-6)
                    for phase in c['phases']:
                        t=track(z,size+48,phase,ppm,c['kp'],c['ki'])
                        a,delta,dec=synchronize(t,x,cap,steady,period,delay)
                        stats=score(z,x,delta,dec,cap,steady,W,not long)
                        row=dict(**base,receiver='R2',ppm=ppm,initial=phase,**dict(zip(SYNC,a,strict=True)),**add_stats(stats))
                        row['failure']=diagnose(a,size)
                        if row['max_burst']>=4 and row['ber']<.001:row['failure']+='|burst'
                        if long:
                            row.update(oracle_mse=oracle[10],oracle_bits=oracle[13],oracle_errors=oracle[11],oracle_ber=oracle[11]/oracle[13])
                            # Store signed votes per block, sufficient to replay all quantized clock codes.
                            blocks.append(t[:,27].astype(np.int8))
                            trace_keys.append([seed,rep,DB.index(s),ppm,round(8*phase)])
                            if rep==0 and seed==tests[0] and (phase==0 or (s=='20' and ppm==0)):
                                sl=slice(0,size//16,1 if (s=='20' and phase==0 and ppm==0) else 8)
                                b=np.arange(size//16)[sl]
                                ex=t[sl,16:]
                                frame=pd.DataFrame(ex,columns=COLS)
                                frame['case']=key;frame['snr']=s;frame['ppm']=ppm;frame['initial']=phase
                                frame['ui']=b*16;frame['residual']=ex[:,0]-64-b*16-phase
                                frame['code']=ex[:,3]%64
                                frame['free']=b*16*(period-1)
                                times.append(frame)
                        elif q.slot==6:
                            ctr=replay(clean,z,x,delta,dec,cap,steady,delay,W)
                            row.update(zip(REPLAY,ctr))
                            assert abs(ctr[4:].sum()-row['mse'])<1e-10
                        records.append(row)
    out=pd.DataFrame(records)
    if not long:
        assert np.isfinite(out[STATS].to_numpy()).all()
    assert np.isfinite(out.mse).all() and out[out.receiver=='R2'].min_spacing.min()>0
    dump(folder,'trials',out)
    if long:
        np.save(folder/'votes.npy',np.asarray(blocks),allow_pickle=False)
        dump(folder,'trace_index',pd.DataFrame(trace_keys,columns=['seed','rep','snr_idx','ppm','phase_idx']))
        dump(folder,'traces',pd.concat(times,ignore_index=True))
    if seeds:dump(folder,'streams',seeds)
def execute(r,d,stage,keys):
    c=read(r/'freeze/cdr_configuration.json');cal=get(r/'phase','phase_calibration').set_index(['case','receiver'])
    bank=grid();q=case_map(r);start=time.perf_counter()
    part=r/'pieces'/stage;part.mkdir(parents=True,exist_ok=True)
    stamp=sha(r/'freeze/checksums.sha256')+sha(SRC/'scoring.py')+sha(SRC/'simulation.py')
    def worker(k):
        folder=part/k
        if not folder.exists():
            tmp=part/('work_'+uuid.uuid4().hex[:8]);tmp.mkdir()
            detail(r,tmp,stage,k,q[k],cal,bank,c)
            txt(tmp/'stamp',stamp);seal(tmp);tmp.rename(folder)
        assert (folder/'stamp').read_text()==stamp;verify(folder)
        return dict(stage=stage,case=k,h=sha(folder/'checksums.sha256'))
    out=[]
    with ThreadPoolExecutor(4 if stage in ['acquisition','frequency'] else c['workers']) as pool:
        for i,w in enumerate(pool.map(worker,keys)):
            out.append(w)
            if i%4==0 or i==len(keys)-1:print(stage,i+1,'/',len(keys),round(time.perf_counter()-start,1),flush=True)
    dump(d,stage+'_parts',out)
def acquisition(r,d):execute(r,d,'acquisition',REP)
def frequency(r,d):
    out=[]
    for ppm in config()['ppm']:
        x=np.ones((98304+2048)*8)
        a=track(x,98304,.25,ppm,0.,0.,False)
        k=np.arange(len(a))*16
        rate=np.polyfit(k,a[:,16]-64-.25-k,1)[0]*1e6
        expect=-ppm/(1+ppm*1e-6)
        assert abs(rate-expect)<1e-6
        out.append(dict(ppm=ppm,measured=rate,expected=expect,drift_per_10k=.01*rate))
    dump(d,'open_loop',out)
    execute(r,d,'frequency',REP)
def noisy(r,d):execute(r,d,'noisy',REP)
def folder(r,k,extra=False):
    return r/'pieces'/('extra' if extra else 'noisy' if k in REP else 'matrix')/k
def trials(r,k,extra=False):
    return get(folder(r,k,extra),'trials')
def candidates(r):
    sel=index(r)
    # Identical starts simulated once, shared by both reported arms.
    return [k for k in sel.case if not k.startswith('04C') or not k.endswith('_00')]
def matrix(r,d):
    keys=candidates(r)
    execute(r,d,'matrix',[k for k in keys if k not in REP])
    top=[];base=set(REP+['04C_005_15','04C_003_50','04C_005_50','04C_006_50'])
    for k in keys:
        z=trials(r,k).query("receiver=='R2' and cohort=='test' and snr in ['20','25']")
        top.extend(dict(case=k,snr=s,mse=m) for s,m in z.groupby('snr').mse.mean().items())
    for _,g in pd.DataFrame(top).groupby('snr'):
        for u in [g,g[g.case.str.endswith('_50')]]:base.update(u.nsmallest(2,'mse').case)
    execute(r,d,'extra',sorted(base))

