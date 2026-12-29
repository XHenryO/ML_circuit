"""Post-freeze only. All 306 P1 states, paired check points for matched-band P2/P3."""
from .common import *
from .paths import calibration,spectrum_stats,spectrum_table
from ..e1b04b.spectre_import import checked,complete_op
from numpy import fft

def waveform(data,x=None,h=None):
    assert (x is None)!=(h is None)
    if x is not None:state=a.system(a.pair(x),20)
    def wave(k):
        u=data[k] if k else None
        n=len(u) if k else 18432
        if x is not None:return a.periodic(state,u if k else np.r_[1.,np.zeros(n-1)],8)
        f,w=a.grid(n,20)
        return a.synth(a.response_grid(FREQ,h,f)*w,n,8,None if not k else fft.fft(u))
    return wave

def metrics(meta,path,wave,ac0,data,receivers,sense,eyes):
    fit=tuple(meta['fixed'])
    cal=wave(CAL)
    rex=calibration(cal)
    anchor=tuple(ac0[str(meta['slot'])])
    settings=[fit,rex,anchor]
    key=dict(**identity(meta),source=meta['source'],path=path)
    for mode,(t,g,bias) in zip(MODES,settings):
        receivers.append(dict(**key,mode=mode,time=t/8,integer=t//8,phase=t%8/8,gain=g,bias=bias,
                              polarity=np.sign(g),low=-2,mid=0,high=2,calibration_seed=CAL))
    if meta['slot']==5:
        sub=cal[640+fit[0]:640+fit[0]+4096*8:8]
        ab=np.linalg.lstsq(np.column_stack([sub,np.ones_like(sub)]),data[CAL][80:4176],rcond=None)[0]
    impulse=wave(None)
    for seed in TEST+CONFIRM:
        y=wave(seed)
        target=data[seed][80:16464]
        pack=dict(**key,seed=seed,cohort='test' if seed in TEST else 'confirm')
        if seed==TEST[0] and path=='P3' and meta['iteration'] in (0,20,50):
            eyes.append(pd.DataFrame(dict(candidate_uid=meta['candidate_uid'],seed=seed,ui=np.arange(2048)/8,raw_v=y[640:2688])))
        m=a.measures(y,target,impulse,8,tuple(settings))[0]
        assert np.isfinite(m).all()
        if meta['slot']==5:
            def loss(d,g,b):
                return np.mean((y[640+d:640+d+16384*8:8]*g+b-target)**2)
            f,r,e=m[:,5]
            gain=loss(rex[0],rex[1],fit[2])
            timing=loss(rex[0],fit[1],fit[2])
            aff=loss(fit[0],*ab)
            sense.append(dict(**pack,A_fixed=f,B_affine_only=aff,C_time_only=timing,D_refit=r,E_AC0=e,
                time_gain_mse=gain,time_effect=f-timing,gain_after_time=timing-gain,bias_after_gain=gain-r,
                affine_only_effect=f-aff,ac0_effect=f-e,F_time=fit[0]/8,R_time=rex[0]/8,AC0_time=anchor[0]/8,
                R_gain=rex[1],R_bias=rex[2],isi_model=5*(fit[1]*m[0,14])**2*(m[0,17]+m[0,20]),
                main_model=5*(fit[1]*m[0,14]-1)**2,bias_model=fit[2]**2))
        for mode,values in zip(MODES,m):
            z=dict(zip(a.NAMES,values))
            for k in (1,2,3):z[f'ew_interp{k}']=min(1.,z[f'left{k}']+z[f'right{k}'])
            z['ew_interp']=min(z[f'ew_interp{k}'] for k in (1,2,3))
            yield dict(**pack,mode=mode,**z)

def evaluate(r):
    for k,h in read(r/'returns/evidence.json').items():check(r/k,h)
    with stage(r,'evaluation') as d:
        collect(r,d)

def collect(r,d):
    (d/'spectre_receipts').mkdir()
    jobs=load_jobs(r)
    ids={j['candidate_uid']:j for j in jobs}
    ac0=read(r/'replay/ac0.json')
    data={k:stream(k) for k in [CAL,*TEST]}
    data.update({k:a.sequence(k,1) for k in CONFIRM})
    manifest=read(r/'manifest/experiment_manifest.json')
    manifest['streams'].update({str(k):hash_stream(data[k]) for k in CONFIRM})
    manifest['frozen_matrix_sha256']=sha(r/'checkpoints/checksums.sha256')
    manifest['confirmation_generated']=now()
    assert len(set(manifest['streams'].values()))==11
    write(d/'experiment_manifest.json',manifest)
    records={q['job_id']:q for folder in [R,r] for q in read(folder/'returns/verified.json')}
    states=csv(r/'trajectories/optimization_trajectory.csv')
    with np.load(r/'trajectories/trajectory_frequency.npz',allow_pickle=False) as z:
        model=dict(zip(z['candidate_uid'],z['H_real']+1j*z['H_imag']))
    status=[];params=[];op=[];mos=[];validations=[];freq=[];spec=[];pred=[];refs={};eyes=[]
    for j in jobs:
        c=j['candidate_uid']
        key=dict(**identity(j),source=j['source'])
        rec=records[j['job_id']]
        home=r if j['source']=='new_04C' else R
        if rec['failed']:
            status.append(dict(**key,status='FAILED',reason=json.dumps(rec['error'])))
            continue
        folder=home/rec['folder']
        raw=home/'spectre/raw'/c
        res=checked(home,j,folder,raw)
        assert res.status==rec['result']['status']=='SUCCEEDED'
        shutil.copyfile(folder/'receipt.json',d/'spectre_receipts'/(c+'.json'))
        devices,checks=complete_op(j,res,raw)
        validations.append(dict(checks,source=j['source']))
        mos.extend(dict(q,source=j['source']) for q in devices)
        fields='status worker_instance_id worker_version backend protocol_version deck_sha256 code_sha256 submit_time start_time finish_time spectre_time ocean_time total_time spectre_exit ocean_exit extraction_pass points warning_count numeric_status electrical_feasibility power_w spectre_version ocean_version'.split()
        status.append(dict(**key,worker_run_id=res.run_id,folder=folder.relative_to(ROOT).as_posix(),
             new_simulation=home==r,accepted=sum(e['state']=='ACCEPTED' for e in res.events),
             **{k:getattr(res,k) for k in fields}))
        params.append(dict(**key,**j['parameters']))
        circuit=res.circuit_op
        op.append(dict(**key,**circuit,upper_mV=1e3*(circuit['vdd_v']-circuit['vout_cm_v']),
            lower_mV=1e3*circuit['vout_cm_v'],power_mW=res.power_w*1e3,min_margin_mV=min(x['margin_v'] for x in devices)*1e3,
            region='/'.join(str(int(x['region'])) for x in devices),op_ok=res.numeric_op_pass and checks['legacy_numeric_pass']))
        h=refs[c]=res.H_complex
        p=model[c]
        spec.append(spectrum_table(j,h,res.frequency_hz).assign(source=j['source']))
        pred.append(spectrum_table(j,p).assign(source=j['source']))
        freq.append(dict(**key,complex_nrmse=a.err(p,h),mag_rmse_db=np.mean((20*np.log10(abs(p/h)))**2)**.5,
            phase_rmse_deg=np.mean(np.angle(p/h,deg=True)**2)**.5,**spectrum_stats(h),**{'model_'+k:v for k,v in spectrum_stats(p).items()}))
    for n,t in [('spectre_status',status),('spectre_parameters',params),('spectre_op_data',op),('spectre_mos_op',mos),
                ('spectre_validation',validations),('frequency_comparison',freq),('spectre_frequency',pd.concat(spec)),
                ('model_c_frequency',pd.concat(pred))]:
        save(t,d/(n+'.csv'))
    save(pd.DataFrame(status).merge(pd.DataFrame(params),on=JID+['source'],how='left',validate='1:1'),d/'spectre_job_manifest.csv')
    for k,original in [('spectre_frequency',refs),('model_c_frequency',model)]:
        for c,g in csv(d/(k+'.csv')).groupby('candidate_uid'):
            np.testing.assert_array_equal(original[c],g.H_real+1j*g.H_imag)
    for slot in range(1,7):
        actual=calibration(waveform(data,h=refs[cid(slot,0)])(CAL))
        assert list(actual)==ac0[str(slot)]
    settings=[];rows=[];sense=[]
    for q in states.to_dict('records'):
        c=q['candidate_uid']
        j=ids.get(c,dict(**identity(q),source='model_only',fixed=[int(8*q['time']),q['gain'],q['bias']]))
        waves={'P1':waveform(data,x=sample(q))}
        if c in refs:waves.update(P2=waveform(data,h=model[c]),P3=waveform(data,h=refs[c]))
        for path,w in waves.items():rows.extend(metrics(j,path,w,ac0,data,settings,sense,eyes))
        if q['iteration']==50:print('evaluated slot',q['slot'],flush=True)
    save(settings,d/'receiver_settings.csv')
    save(sense,d/'receiver_sensitivity.csv')
    save(pd.concat(eyes),d/'eye_samples.csv')
    allrows=pd.DataFrame(rows)
    assert not allrows.duplicated(['candidate_uid','seed','mode','path']).any()
    assert len(allrows)==(306+len(refs)*2)*18
    save(allrows[allrows.path=='P1'],d/'trajectory_prediction_metrics.csv')
    test=allrows[allrows.candidate_uid.isin(refs)]
    save(test[test.path!='P3'],d/'checkpoint_prediction_metrics.csv')
    save(test[test.path=='P3'],d/'per_seed_metrics.csv')
    keys=JID+['source','cohort','mode','path']
    g=test.groupby(keys,as_index=False)
    mean=g[a.NAMES+['ew_interp','ew_interp1','ew_interp2','ew_interp3']].mean()
    counts=g.agg(test_mse_sd=('mse','std'),total_errors=('bit_errors','sum'),total_bits=('bits','sum'))
    mean=mean.merge(counts,on=keys,validate='1:1')
    assert len(mean)==len(refs)*18
    save(mean,d/'communication_metrics.csv')
    print(len(refs),'validated. P3 rows',len(test[test.path=='P3']))

