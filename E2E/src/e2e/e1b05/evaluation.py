from .common import *
from .ingest import checked,complete_op
from .receiver import choose,verify_ls,windows
from .paths import spectrum_table,spectrum_stats
from ..e1b04c.evaluation import waveform

def collect(r,d,design,jobs,tables,transfer):
    (d/'spectre_receipts'/design).mkdir(parents=True)
    records={q['job_id']:q for folder in [R,CR,r] for q in read(folder/'returns/verified.json')}
    model={}
    status=[];params=[];op=[];mos=[];validations=[];freq=[];spec=[];pred=[];refs={};eyes=[]
    for j in jobs:
        c=j['candidate_uid']
        x=sample(j['parameters'])
        model[c],_=a.frequency(x,FREQ)
        transfer.append(dict(design=design,candidate_uid=c,**{k:json.dumps(w.tolist()) for k,w in zip(['num','den'],a.pair(x))}))
        key=dict(**identity(j),source=j['source'])
        rec=records[j['job_id']]
        home=origin(j,r)
        if rec['failed']:
            status.append(dict(**key,status='FAILED',reason=json.dumps(rec['error'])))
            continue
        folder=home/rec['folder']
        raw=home/'spectre/raw'/c
        res=checked(home,j,folder,raw)
        assert res.status==rec['result']['status']=='SUCCEEDED'
        shutil.copyfile(receipt_path(folder),d/'spectre_receipts'/design/(c+'.json'))
        devices,checks=complete_op(j,res,raw)
        validations.append(dict(checks,source=j['source']))
        mos.extend(dict(q,source=j['source']) for q in devices)
        fields='status worker_instance_id worker_version backend protocol_version deck_sha256 code_sha256 submit_time start_time finish_time spectre_time ocean_time total_time spectre_exit ocean_exit extraction_pass points warning_count numeric_status electrical_feasibility power_w spectre_version ocean_version'.split()
        status.append(dict(**key,worker_run_id=res.run_id,folder=folder.relative_to(ROOT).as_posix(),
             receipt_hash=sha(receipt_path(folder)),new_simulation=home==r,accepted=sum(e['state']=='ACCEPTED' for e in res.events),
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
        tables.setdefault(n,[]).append(pd.DataFrame(t).assign(design=design))
    tables.setdefault('spectre_job_manifest',[]).append(pd.DataFrame(status).merge(pd.DataFrame(params),on=JID+['source'],how='left',validate='1:1').assign(design=design))
    assert len(refs)==46
    return model,refs

def metrics(design,j,path,wave,data,ac0,settings,calibrations,eyes,sense,transfer=None):
    key=dict(**identity(j),design=design,path=path,source=j['source'])
    y=wave(CAL)
    rec=choose(y)
    d=rec['d']
    Y=windows(y)
    x=a.target(CAL)
    fixed=tuple(j['fixed'])
    refit=a.calibrate(y,x,8)
    tg=(d,rec['gain'],0.)
    anchor=tuple(ac0[str(j['slot'])])
    if j['iteration']==0 and path=='P3':np.testing.assert_allclose(anchor,refit,rtol=1e-12,atol=1e-13)
    fits=dict(zip(MODES,[fixed,tg,refit,anchor]))
    if path=='P3':fits['C_TRANSFER']=transfer
    calibrations.append(dict(**key,**rec,ls_error=verify_ls(y,rec)))
    f,g,b=fixed
    best_time=int(np.argmin(np.mean((g*Y+b-x)**2,axis=1)))
    gain=(x@Y[f])/(Y[f]@Y[f])
    assert gain<0
    around=[]
    for i in range(d-1,d+2):
        u=Y[i]
        gi=(x@u)/(u@u)
        assert gi<0
        around.append((i,gi,0.))
    for name,(i,ag,bias) in fits.items():
        settings.append(dict(**key,mode=name,time=i/8,integer=i//8,phase=i%8/8,gain=ag,bias=bias,gain_abs=abs(ag),
            gain_db=20*np.log10(abs(ag)),cal_mse=np.mean((ag*Y[i]+bias-x)**2),calibration_seed=CAL))
    p=wave(None)
    out=[]
    for cohort,seeds in COHORTS.items():
        for seed in seeds:
            y=wave(seed)
            t=data[seed][80:16464]
            ix=dict(**key,cohort=cohort,seed=seed)
            values,z=a.measures(y,t,p,8,tuple(fits.values()))
            assert np.isfinite(values).all()
            if path=='P3' and seed==TEST[0] and j['iteration'] in [0,15,20,50]:
                raw=y[640+d:640+d+256*8]
                eyes.append(pd.DataFrame(dict(design=design,candidate_uid=j['candidate_uid'],seed=seed,
                    ui=np.arange(len(raw))/8,raw=raw,corrected=raw*tg[1])))
            def mse(i,ag,b0):return np.mean((ag*y[640+i:131712+i:8]+b0-t)**2)
            left,center,right=[mse(*fit) for fit in around]
            assert abs(center-values[1,5])<1e-10
            sense.append(dict(**ix,F=values[0,5],C_TG=center,R=values[2,5],F_AC0=values[3,5],
                time_only=mse(best_time,g,b),time_only_ui=best_time/8,gain_only=mse(f,gain,0.),gain_only_a=gain,
                left=left,right=right,time=d/8,left_gain=around[0][1],right_gain=around[2][1]))
            cache={}
            for (mode,(i,ag,b0)),row,symbols in zip(fits.items(),values,z):
                if i not in cache:
                    raw=a.sampled(y,(i,))
                    cache[i]=dict(sample_rms=np.mean(raw**2)**.5,**{'level_'+name:np.mean(raw[t==k])
                        for k,name in zip([-3,-1,1,3],['m3','m1','p1','p3'])})
                m=dict(zip(a.NAMES,row))
                for l in [1,2,3]:m[f'ew_interp{l}']=min(1.,m[f'left{l}']+m[f'right{l}'])
                m['ew_interp']=min(m[f'ew_interp{l}'] for l in [1,2,3])
                out.append(dict(**ix,mode=mode,**m,**cache[i],corrected_rms=np.mean(symbols**2)**.5,
                    gain_abs=abs(ag),gain_db=20*np.log10(abs(ag)),main_abs=abs(m['main']),
                    pre1=p[i-8],post1=p[i+8]))
    return out,tg

def evaluate(r):
    for home in [R,CR,r]:
        for k,h in read(home/'returns/evidence.json').items():check(home/k,h)
    verify_stage(r,'checkpoints')
    verify_stage(r,'trajectories')
    with stage(r,'evaluation') as d:
        manifest=read(r/'manifest/experiment_manifest.json')
        data={k:a.sequence(k,int(k!=CAL)) for k in [CAL,*TEST,*CONFIRM,*H['fresh']]}
        manifest['streams'].update({str(k):hash_stream(v) for k,v in data.items()})
        manifest.update(frozen_matrix_sha256=sha(r/'checkpoints/checksums.sha256'),fresh_generated=now())
        assert len(set(manifest['streams'].values()))==14 and manifest['fresh_generated']>read(r/'checkpoints/checkpoint_manifest.json')['created']
        write(d/'experiment_manifest.json',manifest)
        ac0=read(CR/'replay/ac0.json')
        anchors={str(j['slot']):j['fixed'] for j in load_jobs(CR) if j['iteration']==0}
        write(d/'anchors.json',dict(F=anchors,F_AC0=ac0))
        tables={};transfer=[];rows=[];settings=[];cal=[];eyes=[];sense=[]
        for design,home in [('04C',CR),('05',r)]:
            jobs=load_jobs(home)
            model,refs=collect(r,d,design,jobs,tables,transfer)
            ids={j['candidate_uid']:j for j in jobs}
            states=csv(home/'trajectories/optimization_trajectory.csv')
            for q in states.to_dict('records'):
                c=q['candidate_uid']
                j=ids.get(c,dict(**identity(q),source='model_only',fixed=anchors[str(q['slot'])]))
                assert j['fixed']==anchors[str(q['slot'])]
                waves={'P1':waveform(data,x=sample(q))}
                if c in refs:
                    assert j['parameters']==vec(sample(q))
                    waves.update(P2=waveform(data,h=model[c]),P3=waveform(data,h=refs[c]))
                param=None
                for path,w in waves.items():
                    part,tg=metrics(design,j,path,w,data,ac0,settings,cal,eyes,sense,param)
                    if path=='P1':
                        param=tg
                        if design=='05':np.testing.assert_allclose([tg[0]/8,*tg[1:]],[q['time'],q['gain'],q['bias']],rtol=1e-12,atol=1e-13)
                    rows.extend(part)
                if q['iteration']==50:print('Evaluated',design,q['slot'],flush=True)
        for n,parts in tables.items():save(pd.concat(parts),d/(n+'.csv'))
        save(transfer,d/'model_transfer_function.csv')
        save(settings,d/'receiver_settings.csv')
        save(cal,d/'receiver_calibration.csv')
        save(pd.concat(eyes),d/'eye_samples.csv')
        save(sense,d/'receiver_sensitivity.csv')
        allrows=pd.DataFrame(rows)
        assert len(allrows)==2*9*(306*4+46*9)
        save(allrows[allrows.path=='P1'],d/'trajectory_prediction_metrics.csv')
        t=allrows[allrows.candidate_uid.isin(MATRIX)]
        save(t[t.path!='P3'],d/'checkpoint_prediction_metrics.csv')
        save(t[t.path=='P3'],d/'per_seed_metrics.csv')
        keys=['design']+JID+['source','cohort','mode','path']
        g=t.groupby(keys,as_index=False)
        means=g[[k for k in t if k not in keys+['seed']]].mean()
        counts=g.agg(mse_sd=('mse','std'),total_errors=('bit_errors','sum'),total_bits=('bits','sum'))
        stats=means.merge(counts,on=keys,validate='1:1')
        assert len(stats)==2*46*13*3 and (stats.total_bits==98304).all()
        save(stats,d/'communication_metrics.csv')
        save(stats[(stats.path=='P3')&(stats['mode']=='C_TG')],d/'gain_diagnostics.csv')
        print('AC verified, per-seed observations',len(t),flush=True)

