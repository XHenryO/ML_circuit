"""DC, AC, and transfer errors. Failed exports never become P3 waveforms."""
from .common import *
from .ingest import load,paths
from .receiver import model,batch
from .bridge import status
import shutil

def trace(h):
    p=np.unwrap(np.angle(h))
    return 20*np.log10(np.maximum(abs(h),1e-15)),np.degrees(p),-np.gradient(p,FREQ)/(2*np.pi)*1e12

def errors(j,p,s):
    db,phase,gd=trace(p)
    ds,ps,gs=trace(s)
    phase-=360*round((phase[0]-ps[0])/360)
    angle=phase-ps
    circular=(angle+180)%360-180
    def rms(x):return np.mean(x*x)**.5
    rows=[]
    for band,lo,hi in [('all',1e5,100e9),('low',1e5,28e9),('middle',28e9,56e9),('high',56e9,100e9)]:
        k=(FREQ>=lo)&(FREQ<=hi)
        delta=db[k]-ds[k]
        rows.append(dict(**ident(j),band=band,n=int(k.sum()),lo_hz=lo,hi_hz=hi,rmse_db=rms(delta),
            mae_db=np.mean(abs(delta)),max_db=max(abs(delta)),phase_rmse_deg=rms(circular[k]),
            unwrapped_rmse_deg=rms(angle[k]),phase_mae_deg=np.mean(abs(circular[k])),
            complex_relative=np.linalg.norm(p[k]-s[k])/max(np.linalg.norm(s[k]),1e-12*np.sqrt(k.sum())),
            gd_rmse_ps=rms(gd[k]-gs[k]),gd_mae_ps=np.mean(abs(gd[k]-gs[k]))))
    return rows

def measure(r,d,offline):
    if not offline:
        states=status(r)
        need(not set(states)&{'PENDING','INTENT'},'remaining jobs, resume simulate using the same run')
    targets=[j for j in records(r) if j['base']]+jobs(r)
    (d/'spectre_receipts').mkdir()
    rows=[];dc=[];mos=[];ac=[];info=[];est=[];freq=[];par=[];bank={};tasks=[]
    for j in targets:
        q=official(j);uid=q['candidate_uid']
        key=dict(case=j['case'],method=j['method'],candidate=j['candidate'],job_id=q['job_id'],candidate_uid=uid)
        folder,_=paths(r,j)
        manifest=dict(**key,run_id=r.name,experiment_id=q['experiment_id'],parent_parameter_hash=j['parent_parameter_hash'],
            candidate_parameter_hash=j['candidate'],deck_sha256=q['deck_sha256'],conditions=json.dumps(F['conditions']),
            folder=folder.relative_to(ROOT).as_posix(),new=not j['base'])
        param=dict(**key,**vec(params(j)),requested_parameters=json.dumps(q['parameters']))
        p=model(j)
        sp=spectrum_stats(p)
        freq.append(dict(**key,path='P2',**sp,peaking_db=sp['peak_db']-sp['low_db']))
        if offline and not j['base']:
            rows.append(dict(manifest,status='PLANNED'));par.append(param);continue
        rp=receipt_path(folder);rc=read(rp)
        shutil.copyfile(rp,d/'spectre_receipts'/(uid+'.json'))
        wd=f"$HOME/.local/share/ctle-spectre/state/work/{rc['run_id']}/{q['job_id']}"
        rows.append(dict(manifest,status=rc['status'],worker_run_id=rc['run_id'],vm_directory=wd,
                         receipt_sha256=sha(rp),worker_version=rc['worker_version'],conditions=json.dumps(rc.get('conditions')),
                         spectre_s=rc.get('spectre_time'),ocean_s=rc.get('ocean_time')))
        par.append(dict(param,effective_parameters=json.dumps(rc.get('effective_parameters'))))
        if rc['status']!='SUCCEEDED':
            info.append(dict(**key,simulation_success=rc['simulation_success'],extraction_pass=False,numeric_op_pass=False,
                             physical_valid=False,ac_valid=False,reason=str(rc.get('failure_type'))+' '+str(rc.get('failure_reason'))))
            continue
        rc,res,devices,checks=load(r,j)
        info.append(dict(checks,**key))
        mos.extend(dict(x,**key) for x in devices)
        dc.append(dict(**key,**res.circuit_op,power_mw=1000*res.power_w,min_margin_mv=min(x['margin_v'] for x in devices)*1000))
        h=res.H_complex
        bank[j['candidate']]=h
        spec=spectrum_stats(h)
        freq.append(dict(**key,path='P3',**spec,peaking_db=spec['peak_db']-spec['low_db']))
        est.extend(errors(j,p,h))
        db,phase,delay=trace(h)
        ac.append(pd.DataFrame(dict(**key,frequency_hz=FREQ,frequency_raw_hz=res.frequency_hz,H_real=h.real,H_imag=h.imag,
                                    magnitude_db=db,phase_deg=phase,group_delay_ps=delay,P2_real=p.real,P2_imag=p.imag)))
        if not j['base']:tasks.append((j,'P3',h))
    dump(d,'spectre_ac_complex',pd.concat(ac,ignore_index=True))
    for name,data in [('spectre_job_manifest',rows),('spectre_parameters',par),('spectre_validation',info),('spectre_dc',dc),
                      ('spectre_mos_op',mos),('frequency_response_metrics',freq),('model_vs_spectre',est)]:dump(d,name,data)
    if tasks:batch(d,tasks,False)
    for name in ['receiver_metrics','paired_draws','loop_failures','runtime_summary']:
        parts=[get(r/'regress',name)]
        if tasks:parts.append(get(d,name))
        g=pd.concat(parts,ignore_index=True)
        if name=='receiver_metrics':
            values=pd.DataFrame(info).set_index('candidate').physical_valid
            g['physical_valid']=g.candidate.map(values)
            g['power_mw']=g.candidate.map(pd.DataFrame(dc).set_index('candidate').power_mw)
            g['eligible']=g.path.eq('P2')|g.physical_valid.eq(True)
            for k in ['time_unwrapped','gain','r0_d','noise_gain','power_mw','mse','bit_errors','jitter','eye_height','eye_width']:
                base=g[g.method=='base'].set_index(['path','cohort','case'])[k]
                g['delta_'+k]=g[k]-base.reindex(pd.MultiIndex.from_frame(g[['path','cohort','case']])).to_numpy()
            g['circular_shift']=(g.delta_time_unwrapped+.5)%1-.5
            g['ber_share']=g.bit_errors/g.groupby(['path','cohort','method']).bit_errors.transform('sum').replace(0,np.nan)
            dump(d,'lock_point_comparison',g)
            val=pd.DataFrame(dc)
            for col in ['power_mw','min_margin_mv']:
                val['delta_'+col]=val[col]-val.case.map(val[val.method=='base'].set_index('case')[col])
            dump(d,'power_comparison',val)
        dump(d,name,g)
    t=pd.DataFrame(info)
    failures=t[~t.physical_valid][['case','method','candidate','reason']].assign(kind='circuit')
    loop=get(d,'loop_failures').assign(kind='loop')
    dump(d,'failure_records',pd.concat([failures,loop],ignore_index=True))
    return bank

