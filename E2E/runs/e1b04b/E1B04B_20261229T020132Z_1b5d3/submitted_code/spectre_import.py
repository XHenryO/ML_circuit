"""Validate immutable worker exports by ID, not by directory order."""
from .paths import *
import io

def checked(r,j,folder,raw):
    receipt=read(folder/'receipt.json')
    uid=j['job_id']
    for k in ('job_id','experiment_id','candidate_id','parameter_hash','parameters','deck_sha256'):
        must(receipt[k]==j[k],'receipt '+k)
    assert receipt['status']=='SUCCEEDED' and receipt['backend']=='spectre' and receipt['topology']==T
    assert receipt['worker_version']=='2.1.0' and receipt['protocol_version']==2 and receipt['code_sha256']==B['release']
    assert receipt['simulation_success'] and receipt['audit'] and receipt['extraction_pass']
    assert receipt['spectre_exit']==receipt['ocean_exit']==0 and receipt['points']==1201
    assert receipt['requested_parameters']==receipt['effective_parameters']==j['parameters']
    assert all(receipt['conditions'][k]==v for k,v in dict(mos='nmos_rf_ulvt_nw',corner='top_tt',temperature_c=27,
        tnom_c=27,vdd_v=.9,vin_cm_v=.5,input_ac_v=[.5,.5],input_phase_deg=[0,180],cl_f=4e-14,
        ac_hz=[1e5,1e11],dec=200,points=1201).items())
    assert all(k in receipt['psf'] for k in ['acResp.ac','dcOp.dc','dcOpInfo.info','logFile'])
    sys.path.insert(0,str(CLI.parent))
    from spectre_client import parse_result
    sys.path.pop(0)
    result=parse_result(receipt,{k:(raw/k).read_bytes() for k in ('dc.tsv','ac.tsv','response.csv')})
    assert result.H_real[0]<0
    for name in ('frequency','frequency_raw'):
        f=np.load(folder/(name+'.npy'),allow_pickle=False)
        assert f.shape==(1201,) and np.allclose(f,FREQ,rtol=1e-8,atol=0)
        if name.endswith('raw'):np.testing.assert_array_equal(f,result.frequency_hz)
    with np.load(folder/'ac_response.npz',allow_pickle=False) as z:
        assert z['sample_ids'].tolist()==[uid] and z['H_real'].shape==z['H_imag'].shape==(1,1201)
        np.testing.assert_array_equal(z['H_real'][0]+1j*z['H_imag'][0],result.H_complex)
    def table(name,n=1):
        t=csv(folder/(name+'.csv'))
        assert len(t)==n and set(t.sample_id)=={uid}
        return t
    q=table('sampling_manifest').iloc[0]
    assert q.candidate_uid==j['candidate_uid'] and q.parameter_hash==j['parameter_hash'] and q.deck_sha256==j['deck_sha256']
    assert vec(sample(table('parameters').iloc[0]))==j['parameters']
    op=table('circuit_op').iloc[0]
    for k,v in result.circuit_op.items():assert op[k]==v
    assert np.isclose(op.vdd_v*op.i_vdd_a,result.power_w,atol=1e-15,rtol=1e-12)
    assert table('validation').iloc[0].numeric_op_pass==result.numeric_op_pass
    mos=table('mos_op',2).set_index('device_name')
    assert set(mos.index)=={'M2','M3'}
    for m,v in result.mos_op.items():
        for k,n in zip('vgs vds vth vdsat id gm gds region'.split(),'vgs_v vds_v vth_v vdsat_v id_a gm_s gds_s region_raw'.split()):
            assert v[k]==mos.loc[m,n]
    return result

def complete_op(j,res,raw):
    # Old Stage4B numerical checks, with bulk voltages reconstructed as in its collector.
    dc=dict(line.split() for line in (raw/'dc.tsv').read_text().splitlines() if line.strip())
    c=res.circuit_op
    ib=j['parameters']['ibias_a']
    tol=max(1e-6,.01*ib)
    dev=[]
    for m,x in res.mos_op.items():
        d={k:float(v) for k,v in ((k.split('.',1)[1],v) for k,v in dc.items() if k.startswith(m+'.') and not k.endswith('.path'))}
        g,s,b,dr=[d['ext_'+k] for k in 'gsbd']
        volt=[x['vgs'],x['vds'],x['vgs']-x['vds'],x['vgs']-d['vbs'],g-s,dr-s,g-dr,g-b]
        bulk=[d['vbs'],d['vbs']-x['vds'],b-s,b-dr]
        dev.append(dict(**identity(j),device_name=m,**x,region_raw=x['region'],overdrive_v=x['vgs']-x['vth'],
                        margin_v=x['vds']-x['vdsat'],voltage_ok=max(map(abs,volt))<=.9,body_ok=max(bulk)<=.01,
                        bias_ok=abs(x['id']-ib)<=tol and x['gm']>0))
    checks=dict(node=all(-.001<=v<=.901 for k,v in c.items() if k in ['vdd_v','vin_p_v','vin_n_v','vout_p_v','vout_n_v','vsource1_v','vsource2_v'])
        and min(c['vsource1_v'],c['vsource2_v'])>=0,
        bias=all(abs(c[k]-ib)<=tol for k in ('i_bias1_a','i_bias2_a')) and all(m['bias_ok'] for m in dev),
        power=abs(c['i_vdd_a']-2*ib)<=2*tol and res.power_w>0,
        saturation=all(m['margin_v']>0 for m in dev),voltage=all(m['voltage_ok'] for m in dev),
        body=all(m['body_ok'] for m in dev),
        symmetry=max(abs(c['vout_diff_dc_v']),abs(c['vsource1_v']-c['vsource2_v']))<=.001)
    return dev,dict(**identity(j),**checks,legacy_numeric_pass=all(checks.values()),numeric_op_pass=res.numeric_op_pass,
        electrical_feasibility=res.electrical_feasibility,region_label='UNKNOWN',release='NOT_ASSESSED',
        warning_count=res.warning_count,warning_codes=json.dumps(res.warning_codes,sort_keys=True))

def meta_for(j):
    return dict(**identity(j),time=j['fixed'][0]/8,gain=j['fixed'][1],bias=j['fixed'][2])

def old_gate(j,result,validation):
    k=hist(j['slot'],j['iteration'])
    prev=csv(PRE/'spectre_status.csv').set_index('candidate_uid').loc[k]
    assert prev.deck_sha256==result.deck_sha256
    prior_power=csv(PRE/'power_op_summary.csv').set_index('candidate_uid').loc[k]
    with np.load(PRE/'spectre_ac_response.npz',allow_pickle=False) as z:
        i=z['sample_ids'].tolist().index(prev.simulation_uid)
        old=z['H_real'][i]+1j*z['H_imag'][i]
    h=result.H_complex
    sel=csv(OLD/'candidate_parameters.csv').set_index('candidate_uid').loc[k]
    assert vec(sample(sel))==j['parameters']
    rows=historical_metrics(meta_for(j),'P3',waveforms(h=h))
    q=pd.DataFrame(rows)
    lim=a.C['baseline']
    for _,g in q.groupby('mode'):
        must(abs(g.mse_diff.mean())<=max(lim['mse_abs'],lim['mse_rel']*g.prior_mse.mean()),'historical MSE')
    diff=dict(complex=a.err(h,old),mag_db=np.mean((20*np.log10(abs(h/old)))**2)**.5,
              phase_deg=np.mean(np.angle(h/old,deg=True)**2)**.5,power_rel=abs(result.power_w/prior_power.power_w-1))
    must(all(v<=lim[n] for n,v in diff.items()),'historical mismatch')
    assert prior_power.op_ok==validation['legacy_numeric_pass']==result.numeric_op_pass
    for row in rows:row.update(**diff,op_match=True,deck_match=True,parameter_match=True,
            gain28_diff_db=spectrum_stats(h)['gain28_db']-spectrum_stats(old)['gain28_db'],
            phase28_diff_deg=spectrum_stats(h)['phase28_deg']-spectrum_stats(old)['phase28_deg'])
    return rows

