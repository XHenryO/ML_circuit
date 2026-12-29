from .noise import *
from ..physical.rx import measures

@njit(nogil=True,cache=True)
def capture(y,t,p,d0,g0,d1,g1):
    m,z=measures(y,t,p,8,((d0,g0,0.),(d1,g1,0.)))
    stats=np.zeros((2,8))
    for i in range(2):
        for j in range(len(t)):
            k=int((t[j]+3)/2)
            u=z[i,j]
            stats[i,k]+=u
            stats[i,4+k]+=u*u
    return m,stats

FIELDS=['seed','rep','db','mode','input_ms','output_ms','sample_ms','mc_mse','bit_errors','symbol_errors',
        'noisy_eh','noisy_ew','eh1','eh2','eh3','ew1','ew2','ew3','noisy_interp','m3','m1','p1','p3','sd_m3','sd_m1','sd_p1','sd_p3']
def mc(r):
    ps=read(r/'manifest/experiment_manifest.json')['Ps']
    data=signal_data();refs=freqs()
    cal=get(r/'analytic','receiver_calibration')
    cal=cal[cal.candidate_uid.isin(MATRIX)]
    cases=get(r/'manifest','circuit_index')
    # A single cached standard realization per data seed, noise repetition and physical passband.
    bank={}
    for k in ['P1','P3']:
        for seed in SEEDS:
            for rep in range(N['base_reps'] if k=='P1' else N['focus_reps']):
                spec=shape(white(seed,rep),k)
                bank[k,seed,rep]=(spec,np.mean(fft.irfft(spec)[VALID]**2))
    cache=r/'mc_parts'
    cache.mkdir(exist_ok=True)
    stamp=sha(SRC/'monte.py')+sha(r/'analytic/checksums.sha256')
    tasks=[]
    for (arm,c,path),tab in cal.groupby(['design','candidate_uid','path']):
        if arm=='05' and tab.iteration.iloc[0]==0:continue
        q=cases[(cases.design==arm)&(cases.candidate_uid==c)].iloc[0].to_dict()
        pars={(x.rx,x.snr):(int(x.d),float(x.gain)) for x in tab.itertuples()}
        tasks.append((q,path,pars))
    assert len(tasks)==86*3
    def one(item):
        q,path,pars=item
        cid0=q['candidate_uid'];arm=q['design']
        key=arm+'_'+cid0+'_'+path
        sig=hashlib.sha256((stamp+key+q['job_id']).encode()).hexdigest()
        file=cache/(sig+'.npy')
        if file.exists() and file.with_suffix('.json').exists():
            check(file,read(file.with_suffix('.json'))['sha256'])
            return q,path,file
        w,model=source_waves(q,path,data,refs);h=transfer(path,model)
        p=w(None);records=[]
        for seed in SEEDS:
            y=w(seed);t=data[seed][80:16464];counts=np.array([(t==k).sum() for k in LEVEL])
            for rep in range(repeats(q['slot'],q['iteration'],path)):
                spec,input_ms=bank['P1' if path=='P1' else 'P3',seed,rep]
                u=propagate(spec,h)
                output_ms=np.mean(u[VALID]**2)
                for s in (SNR if not rep else SNR[1:]):
                    v=ps*ratio(s)
                    i,g=pars['RX0',s];j,b=pars['RX1',s]
                    z=y+np.sqrt(v)*u
                    vals,pop=capture(z,t,p,i,g,j,b)
                    for mode,dt in enumerate([i,j]):
                        m=vals[mode];f=pop[mode,:4]/counts
                        sd=np.sqrt(np.maximum(pop[mode,4:]/counts-f*f,0))
                        interp=min(1.,min(m[28:31]+m[31:34]))
                        records.append([seed,rep,0 if s=='clean' else int(s),mode,v*input_ms,v*output_ms,
                            v*np.mean(a.sampled(u,(dt,))**2),m[5],m[8],m[9],m[11],m[12],*m[22:28],interp,*f,*sd])
        values=np.array(records)
        assert np.isfinite(values).all() and values.shape[1]==len(FIELDS)
        tmp=cache/(uuid.uuid4().hex+'.npy')
        np.save(tmp,values,allow_pickle=False)
        if file.exists():
            assert sha(tmp)==sha(file)
        else:tmp.rename(file)
        write(file.with_suffix('.json'),dict(sha256=sha(file),ID=key))
        return q,path,file
    parts=[]
    with ThreadPoolExecutor(N['workers']) as pool:
        for i,(q,path,file) in enumerate(pool.map(one,tasks),1):
            for arm in (['04C','05'] if q['iteration']==0 else [q['design']]):
                part=pd.DataFrame(np.load(file,allow_pickle=False),columns=FIELDS)
                part=part.assign(design=arm,slot=q['slot'],iteration=q['iteration'],path=path)
                parts.append(part)
            if i%20==0:print('MC checkpoints/path',i,'/',len(tasks),flush=True)
    with stage(r,'mc') as d:
        t=pd.concat(parts,ignore_index=True)
        for k in ['seed','rep','db','mode','bit_errors','symbol_errors']:t[k]=t[k].astype(int)
        t['snr']=t.pop('db').astype(str).replace('0','clean')
        t['rx']=t.pop('mode').map({0:'RX0',1:'RX1'})
        t['cohort']=t.seed.map(LABEL)
        t['ber_mc']=t.bit_errors/32768
        t['ser_mc']=t.symbol_errors/16384
        assert not t.duplicated(KEY+['seed','rep']).any()
        for path in ['P1','P2','P3']:
            dump(d,'random_'+path,t[t.path==path])
        dump(d,'per_seed_metrics',t.groupby(KEY+['cohort','seed'],as_index=False).agg(
              repeats=('rep','size'),mc_mse=('mc_mse','mean'),mc_sd=('mc_mse','std'),mc_ber=('ber_mc','mean'),
              mc_ser=('ser_mc','mean'),bit_errors=('bit_errors','sum'),symbol_errors=('symbol_errors','sum'),
              input_ms=('input_ms','mean'),output_ms=('output_ms','mean'),noisy_eh=('noisy_eh','mean'),noisy_ew=('noisy_ew','mean')))
        print('records',len(t))
        dump(d,'mc_inventory',[dict(file=p.name,**read(p)) for p in cache.glob('*.json')])

