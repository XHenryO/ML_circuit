"""Collect the original CLI exports; only the 30 checkpoints enter paired statistics."""
from .spectre_import import *

def evaluate(r):
    from .diagnostics import analyze
    for k,h in read(r/'returns/evidence.json').items():check(r/k,h)
    d=r/('draft_'+uuid.uuid4().hex[:6])
    d.mkdir()
    (d/'spectre_receipts').mkdir()
    jobs=snapshots(r)
    receipts={x['job_id']:x for x in read(r/'returns/verified.json')}
    pred=csv(r/'checkpoints/checkpoint_prediction_metrics.csv')
    tr=csv(r/'trajectories/optimization_trajectory.csv')
    with np.load(r/'checkpoints/prediction_frequency.npz',allow_pickle=False) as z:
        model=dict(zip(z['candidate_uid'],z['H_real']+1j*z['H_imag']))
    status=[]; params=[]; op=[]; mos=[]; val=[]; ref=[]; eyes={}; comparisons=[]; spectra=[]; freq=[]; gates=[]; ids=[]; raw_f=[]
    for j in jobs:
        c=j['candidate_uid']
        key=identity(j)
        row=receipts[j['job_id']]
        if row['failed']:
            status.append(dict(**key,status='FAILED',error=json.dumps(row['error'])))
            continue
        folder=r/row['folder']
        raw=r/'spectre/raw'/c
        res=checked(r,j,folder,raw)
        assert row['result']['status']==res.status and row['result']['job_id']==res.job_id
        shutil.copyfile(folder/'receipt.json',d/'spectre_receipts'/(c+'.json'))
        dev,valid=complete_op(j,res,raw)
        if j['iteration']<=1:gates.extend(old_gate(j,res,valid))
        fields='status worker_instance_id worker_version backend protocol_version deck_sha256 code_sha256 submit_time start_time finish_time spectre_time ocean_time total_time spectre_exit ocean_exit extraction_pass points warning_count numeric_status electrical_feasibility power_w spectre_version ocean_version'.split()
        status.append(dict(**key,worker_run_id=res.run_id,folder=row['folder'],**{k:getattr(res,k) for k in fields}))
        params.append({**key,**res.parameters})
        val.append(valid)
        mos.extend(dev)
        circuit=res.circuit_op
        op.append(dict(**key,**circuit,upper_mV=1e3*(circuit['vdd_v']-circuit['vout_cm_v']),
            lower_mV=1e3*circuit['vout_cm_v'],power_mW=res.power_w*1e3,min_margin_mV=min(x['margin_v'] for x in dev)*1e3,
            region='/'.join(str(int(x['region'])) for x in dev),op_ok=res.numeric_op_pass and valid['legacy_numeric_pass']))
        h=res.H_complex
        ids.append(c)
        raw_f.append(res.frequency_hz)
        freq.append(h)
        spectra.append(spectrum_table(j,h,res.frequency_hz))
        p=model[c]
        comparisons.append(dict(**key,complex_nrmse=a.err(p,h),mag_rmse_db=np.mean((20*np.log10(abs(p/h)))**2)**.5,
            phase_rmse_deg=np.mean(np.angle(p/h,deg=True)**2)**.5,**spectrum_stats(h),**{'model_'+k:v for k,v in spectrum_stats(p).items()}))
        ref.extend(signals(meta_for(j),'P3',waveforms(h=h),TEST,eyes))
    for n,t in [('spectre_status',status),('spectre_parameters',params),('spectre_op_data',op),('spectre_mos_op',mos),
                ('spectre_validation',val),('historical_replay',pd.concat([csv(r/'checkpoints/model_replay.csv'),pd.DataFrame(gates)])),
                ('frequency_comparison',comparisons),('spectre_frequency',pd.concat(spectra)),('per_seed_metrics',ref)]:
        save(t,d/(n+'.csv'))
    assert len(ref)==len(ids)*6 and len(set(ids))==len(ids)
    np.save(d/'frequency.npy',FREQ,allow_pickle=False)
    np.save(d/'frequency_raw.npy',np.array(raw_f),allow_pickle=False)
    np.savez_compressed(d/'spectre_ac_response.npz',candidate_uid=ids,job_id=[j['job_id'] for j in jobs if j['candidate_uid'] in ids],
                         frequency=FREQ,H_real=np.real(freq),H_imag=np.imag(freq))
    np.savez_compressed(d/'eye_samples.npz',**eyes)
    raw=pd.concat([pred,pd.DataFrame(ref)],ignore_index=True)
    assert set(raw.seed)==set(TEST)
    assert not raw.duplicated(['candidate_uid','path','seed','mode']).any()
    keys=JID+['mode','path']
    fields=['affine_only_mse',*a.NAMES]
    avg=raw.groupby(keys,as_index=False)[fields].mean()
    counts=raw.groupby(keys,as_index=False).agg(test_mse_sd=('mse','std'),total_errors=('bit_errors','sum'),total_bits=('bits','sum'))
    avg=avg.merge(counts,on=keys,validate='one_to_one')
    save(avg,d/'communication_metrics.csv')
    save(avg[keys+['time','integer','phase','gain','bias','polarity']].assign(low=-2,mid=0,high=2),d/'receiver_settings.csv')
    analyze(r,d,tr,raw,avg,pd.DataFrame(op),pd.DataFrame(comparisons))
    d.rename(r/'evaluation')
    seal_stage(r,'evaluation')
    print('AC records',len(ref),'checkpoints',len(ids))

