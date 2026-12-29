"""One phase convention across P1 (exact M3) and P2/P3 (matched-band reconstruction)."""
from .common import *
from scipy.interpolate import CubicSpline

def waveforms(x=None,h=None):
    assert (x is None)!=(h is None)
    if x is not None:
        state=a.system(a.pair(x),20)
    def wave(seed):
        u=stream(seed) if seed is not None else None
        n=len(u) if u is not None else B['period'][1]
        if x is not None:
            return a.periodic(state,u if u is not None else np.r_[1.,np.zeros(n-1)],8)
        f,w=a.grid(n,20)
        return a.synth(a.response_grid(FREQ,h,f)*w,n,8,None if u is None else np.fft.fft(u))
    return wave

def signals(meta,path,wave,seeds,eyes=None):
    fixed=(int(round(meta['time']*8)),meta['gain'],meta['bias'])
    cal=wave(CAL)
    target=stream(CAL)[80:4176]
    recal=a.calibrate(cal,target,8)
    y=cal[640+fixed[0]:640+fixed[0]+4096*8:8]
    ab=np.linalg.lstsq(np.c_[y,np.ones_like(y)],target,rcond=None)[0]
    impulse=wave(None)
    out=[]
    for seed in seeds:
        raw=wave(seed)
        x=stream(seed)[80:16464]
        if eyes is not None and seed==TEST[0]:
            eyes[meta['candidate_uid']]=raw[640:640+256*8].copy()
        aff=np.mean((a.sampled(raw,fixed)*ab[0]+ab[1]-x)**2)
        for mode,fit in [('F',fixed),('R',recal)]:
            values=a.measures(raw,x,impulse,8,(fit,))[0][0]
            metrics=dict(zip(a.NAMES,values))
            must(np.isfinite(values).all(),'metrics '+meta['candidate_uid'])
            out.append(dict(**identity(meta),path=path,seed=seed,mode=mode,affine_only_mse=aff,**metrics))
    return out

def historical_metrics(meta,path,wave):
    source=OLD/'prediction_metrics.csv' if path=='P1' else PRE/'communication_metrics.csv'
    k=hist(meta['slot'],meta['iteration'])
    before=csv(source).query('candidate_uid==@k').set_index(['mode','seed'])
    results=[]
    for x in signals(meta,path,wave,PAST):
        old=before.loc[(x['mode'],x['seed'])]
        err={field+'_diff':x[field]-old[field] for field in ['mse','eh','eh1','eh2','eh3','ew','raw_eh','isi','ber','time','gain','bias']}
        results.append(dict(**identity(meta),path=path,prior=k,mode=x['mode'],seed=x['seed'],mse=x['mse'],prior_mse=old.mse,**err))
    return results

def spectrum_table(meta,h,raw=None):
    return pd.DataFrame(dict(**identity(meta),frequency_hz=FREQ,frequency_raw_hz=raw if raw is not None else FREQ,
        H_real=h.real,H_imag=h.imag,magnitude_db=20*np.log10(abs(h)),phase_deg=np.angle(h,deg=True)))

def spectrum_stats(h):
    p=np.unwrap(np.angle(h))
    gd=-np.gradient(p,FREQ)/(2*np.pi)*1e12
    q=CubicSpline(FREQ,h)(28e9)
    return dict(low_db=20*np.log10(abs(h[0])),gain28_db=20*np.log10(abs(q)),phase28_deg=np.angle(q,deg=True),
        gd28_ps=np.interp(28e9,FREQ,gd),peak_hz=FREQ[abs(h).argmax()],peak_db=20*np.log10(max(abs(h))))

def validate_plan(p,r,rec):
    assert p['action']=='plan' and p['experiment_id']==r.name and p['candidate_id']==rec['candidate_uid']
    assert set(p['parameters'])==set(ORDER) and p['parameters']==vec(sample(rec))
    assert p['parameter_hash']==param_hash(sample(rec))==rec['parameter_hash']
    expected=hashlib.sha256(('ctle-spectre/v1/'+r.name+'/'+p['candidate_id']).encode()).hexdigest()[:32]
    assert expected==p['job_id']

def plan(r):
    tr=r/'trajectories'
    d=r/'checkpoints'
    d.mkdir()
    for sub in ['parameters','plans']:(d/sub).mkdir()
    states=csv(tr/'optimization_trajectory.csv')
    cp=states[states.iteration.isin(CP)].sort_values(['iteration','slot'])
    jobs=[]; hlist=[]; records=[]; replay=[]; specs=[]; eyes={}
    with np.load(tr/'trajectory_frequency.npz',allow_pickle=False) as z:
        freq=dict(zip(z['candidate_uid'],z['H_real']+1j*z['H_imag']))
    for rec in cp.to_dict('records'):
        c=rec['candidate_uid']
        params=vec(sample(rec))
        p=d/'parameters'/(c+'.json')
        write(p,params)
        args=cli(['plan','--experiment',r.name,'--candidate',c,'--params',p])
        res=subprocess.run(args,capture_output=True,text=True)
        write(d/'plans'/(c+'.json'),dict(utc=now(),args=args,status=res.returncode,stdout=res.stdout,stderr=res.stderr))
        res.check_returncode()
        obj=json.loads(res.stdout)
        validate_plan(obj,r,rec)
        job=dict(**identity(rec),job_id=obj['job_id'],parameters=params,deck_sha256=deck(params),
            fixed=[int(rec['time']*8),rec['gain'],rec['bias']],duplicate=any(j['parameter_hash']==rec['parameter_hash'] for j in jobs))
        jobs.append(job)
        specs.append(spectrum_table(job,freq[c]))
        hlist.append(freq[c])
    assert len(set(j['job_id'] for j in jobs))==len(jobs)==30
    print('30 offline CLI plans verified',flush=True)
    by_id={j['candidate_uid']:j for j in jobs}
    for rec in states.to_dict('records'):
        c=rec['candidate_uid']
        wave=waveforms(x=sample(rec))
        if c in by_id:rec.update(identity(by_id[c]))
        records.extend(signals(rec,'P1',wave,TEST,eyes))
        if c in by_id:
            records.extend(signals(rec,'P2',waveforms(h=freq[c]),TEST))
        if rec['iteration']<=1:replay.extend(historical_metrics(rec,'P1',wave))
    prev=pd.DataFrame(replay)
    assert prev.mse_diff.abs().max()<1e-10 and len(prev)==72
    save(prev,d/'model_replay.csv')
    save(pd.concat(specs),d/'model_c_frequency.csv')
    np.savez_compressed(d/'prediction_frequency.npz',candidate_uid=list(by_id),job_id=[j['job_id'] for j in jobs],
                      frequency=FREQ,H_real=np.real(hlist),H_imag=np.imag(hlist))
    np.savez_compressed(d/'model_eyes.npz',**eyes)
    t=pd.DataFrame(records)
    save(t[t.path=='P1'],d/'trajectory_prediction_metrics.csv')
    save(t[t.iteration.isin(CP)],d/'checkpoint_prediction_metrics.csv')
    save([identity(j) for j in jobs],d/'candidate_mapping.csv')
    save([{**identity(j),**j['parameters'],'duplicate':j['duplicate'],'deck_sha256':j['deck_sha256']} for j in jobs],d/'checkpoint_parameters.csv')
    write(d/'checkpoint_manifest.json',dict(experiment_id=r.name,run_id=r.name,created=now(),limit=30,jobs=jobs,
        trajectory_sha256=sha(tr/'checksums.sha256'),predictions_sha256=sha(d/'checkpoint_prediction_metrics.csv')))
    seal_stage(r,'checkpoints')

