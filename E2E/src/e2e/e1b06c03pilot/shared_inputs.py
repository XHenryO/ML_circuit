"""Build once from the exact parent streams, then use the saved arrays as the contract."""
from .common import *
def audit(d):
    rows=[]
    def record(p,h):
        check(p,h);rows.append(dict(path=p.relative_to(ROOT.parent).as_posix(),sha256=h))
    for v,h in [(CV,P['parent_sha']),(HV,P['historical_sha']),(B,C['B_sha'])]:
        record(v/'checksums.sha256',h);verify(v)
    for row in get(CV,'source_manifest').itertuples():record(ROOT/row.path,row.sha256)
    for row in get(CV,'input_audit').itertuples():
        if row.path.startswith('E2E/src/') or row.source in ['frequency','V2'] or row.path.startswith('E2E/configs/') or row.path.endswith('/experiment_manifest.json'):
            record(ROOT.parent/row.path,row.sha256)
    record(D2/T/'coefficients.json',P['coefficients_sha'])
    need(T==P['topology'] and H['model']['run_id']==C['model']==P['model'] and H['model']['sha256']==P['coefficients_sha'],'model')
    need([H['model'][k] for k in ['version','architecture','epoch']]==['V2','C6',3],'model version')
    need((CAL,GRAD,N,CAP,STEADY)==(40401,40402,26624,8192,16384),'windows')
    need([conf[k] for k in ['kp','ki','code_count','block','sps']]==[1/32,1.2e-5,64,16,8],'controller')
    need(P['test']==C['test'] and P['confirm']==C['confirm'] and P['reps']==C['reps']==8 and C['ppm']==0,'split')
    need(HV.name==noise06.HV.name and H['bounds']==SPEC,'source')
    need(FREQ.dtype==np.float64 and len(FREQ)==1201 and np.all(np.diff(FREQ)>0),'frequency')
    need(abs(noise06.reference()[0]-PS)<1e-12,'power reference')
    dump(d,'input_audit',rows)
    reg=get(CV,'circuit_index').set_index('case',verify_integrity=True)
    init=get(HV,'initial_candidates').set_index('slot',verify_integrity=True)
    data=[]
    for slot,uid,group in zip(SLOTS,P['samples'],P['difficulty'],strict=True):
        k=case(slot);u=reg.loc[k];v=init.loc[slot]
        need(u['design']=='05' and u.iteration==0 and u.slot==slot and u.sample_id==v.sample_id==uid and v.difficulty==group,k)
        x=params(u);np.testing.assert_array_equal(x,params(v))
        need(legal(x) and param_hash(x)==u.parameter_hash==v.parameter_hash and v.topology==T,k)
        data.append(dict(slot=slot,case=k,sample_id=uid,difficulty=group,parameter_hash=u.parameter_hash,**vec(x)))
    old=get(HV,'optimization_trajectory').query('slot==6 and iteration in @CP').sort_values('iteration')
    need(list(old.iteration)==CP and old.iloc[0].parameter_hash==data[-1]['parameter_hash'],'006 historical')
    for q in old.itertuples():
        need(q.sample_id==P['samples'][-1] and q.parameter_hash==param_hash(params(q)) and legal(params(q)),q.iteration)
        need(q.parameter_hash==reg.loc[f'05_006_{q.iteration:02}','parameter_hash'],'historical mapping')
    dump(d,'old006',old[['iteration','slot','sample_id','parameter_hash',*ORDER]])
    return data

def build(v,data):
    table0=get(CV,'streams')
    streams=[];audit=[]
    dump(v,'initial_candidates',data)
    write(v/'controller.json',conf);write(v/'bounds.json',SPEC)
    write(v/'model.json',H['model'])
    np.save(v/'frequency.npy',FREQ);check(v/'frequency.npy',P['frequency_sha'])
    for label,seed,n,rng,valid in [('soft',CAL,5120,[CAL,1,501],[80,4176]),('loss',GRAD,18432,[GRAD,2,501],[80,16464])]+[
            (group,i,N,[60611,i,N],[80+CAP,80+CAP+STEADY]) for group in ['test','confirm'] for i in P[group]]:
        bits=np.random.default_rng(rng).integers(0,2,(n,2),dtype=np.uint8)
        x=np.array([-3.,-1.,3.,1.])[bits[:,0]*2+bits[:,1]]
        if seed==CAL:s,w=source()
        elif seed==GRAD:s,w=a.tx(seed),np.array([noise06.white(seed,i) for i in range(8)])
        else:s,w=sig.symbols(seed,N),np.array([sig.white(seed,i,N) for i in range(8)])
        np.testing.assert_array_equal(s,x)
        rows=table0[(table0.source==label)&(table0.seed==seed)].sort_values('rep')
        need(list(rows.rep)==list(range(8)) and len(x)==n and w.shape==(8,n*8),seed)
        for row in rows.itertuples():
            symbol=digest(x);white=digest(w[row.rep])
            need(symbol==row.symbols and white==row.white and row.N==n,(seed,row.rep))
            audit.append(dict(split=label,seed=seed,rep=row.rep,N=n,symbols=symbol,white=white,bits=digest(bits),byte_match=True))
        for key,x0 in [('bits',bits),('symbols',x),('white',w)]:np.save(v/f'{seed}_{key}.npy',x0)
        streams.append(dict(seed=seed,source=label,bits_rng=rng,length=n,valid=valid,guards=[valid[0] if n!=N else 80,n-valid[1]],
                            capture=[80,80+CAP] if n==N else None))
    for n in [5120,18432,N]:
        f=fft.rfftfreq(n*8,1/448e9);u=1j*f/20e9
        ch=1/(1+np.sqrt(2)*u+u**2)
        f2=np.arange(int(n*100/56)+1)/n*56e9
        z=1j*f2/20e9
        pre=(.5+.5*np.cos(np.pi*np.clip((f2-80e9)/20e9,0,1)))/(1+np.sqrt(2)*z+z*z)
        signal,noise,bw=sig.spectra(n,(FREQ,np.ones_like(FREQ,dtype=complex)))
        for name,x0 in [('frequency_hz',f),('butterworth',ch),('p2_band',pre),('p2_signal',signal),('p2_noise',noise),('p2_hz',f2)]:
            np.save(v/f'{n}_{name}.npy',x0)
    np.save(v/'p1_noise_weights.npy',noise06.band('P1')[2])
    dump(v,'streams',audit)
    write(v/'manifest.json',dict(id=P['dataset'],version=1,topology=T,sources=[P['parent'],P['historical']],
        parent_sha=P['parent_sha'],historical_sha=P['historical_sha'],model=H['model'],samples=data,streams=streams,
        cal=CAL,optimization=GRAD,test=P['test'],confirm=P['confirm'],noise_reps=8,
        baud=56e9,sps=8,ppm=0,hold='periodic NRZ',mapping=[-3,-1,3,1],bit_order='2*b0+b1',
        channel='Butterworth LP2',fc_hz=20e9,pass_hz=80e9,cut_hz=100e9,dc='real first',interpolation='cubic',
        phases=conf['phases'],controller='controller.json',window='zero-based half-open UI',extra_track_ui=48,
        noise=dict(position='before CTLE',snr_ref_db=20,Ps=PS,power_seed=noise06.N['power_ref'],sigma=sigmas('20'),
                   soft_root=C['white'],loss_root=noise06.N['noise_root'],eval_root=60612,shape='P2 bandwidth-normalized front end',
                   train='analytic integrated power',temperature=.08),numpy=np.__version__,python=platform.python_version()))
    shutil.copyfile(SRC/'load_shared.py',v/'load_shared.py')
    shutil.copyfile(DOC/'shared.md',v/'README.md')
    seal(v);verify(v)

def prepare(r,d):
    data=audit(d)
    if not SHARED.exists():
        SHARED.parent.mkdir(exist_ok=True,parents=True)
        tmp=SHARED.parent/('stage_'+r.name);tmp.mkdir()
        build(tmp,data);tmp.rename(SHARED)
    check(SHARED/'load_shared.py',sha(SRC/'load_shared.py'))
    io=shared();m=io.verify()
    need(m['samples']==data and m['model']==H['model'] and read(SHARED/'controller.json')==conf and read(SHARED/'bounds.json')==SPEC,'shared')
    check(SHARED/'frequency.npy',P['frequency_sha'])
    for seed in [CAL,GRAD,*P['test'],*P['confirm']]:
        bits,x,w=io.stream(seed)
        np.testing.assert_array_equal(x,np.array([-3.,-1.,3.,1.])[bits[:,0]*2+bits[:,1]])
        np.testing.assert_array_equal(x,a.tx(seed) if seed in [CAL,GRAD] else sig.symbols(seed,N))
        for rep in range(8):
            ref=source()[1][rep] if seed==CAL else noise06.white(seed,rep) if seed==GRAD else sig.white(seed,rep,N)
            need(digest(w[rep])==digest(ref),[seed,rep])
    write(d/'inputs.json',dict(shared_sha256=sha(SHARED/'checksums.sha256'),manifest_sha256=sha(SHARED/'manifest.json'),samples=data))
    print('Verified shared arrays',sha(SHARED/'checksums.sha256'),flush=True)

