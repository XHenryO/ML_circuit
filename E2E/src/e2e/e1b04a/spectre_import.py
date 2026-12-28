"""Bind returned data to original (not re-generated) signed run. No simulator API calls."""
from .common import *
from .spectre_export import folder,prepare_offline,PLAN,DRIVER

def validate_return(r,data):
    must(data.is_dir() and not data.is_symlink() and not any(p.is_symlink() for p in data.iterdir()),'missing or redirected incoming/data')
    script=folder(r)
    core,driver,rows=prepare_offline(script)
    must(core.RUN==r.name and len(rows)==24,'run mismatch')
    summary=core.verify_data(driver,rows,data)
    must(summary['run_id']==r.name and summary['driver_sha256']==sha(script/DRIVER),'incorrect driver')
    must(sha(script/PLAN)==sha(r/'predictions/candidate_manifest.json'),'changed candidate freeze')
    expected=set(driver.data_names())|{'summary.json','candidate_mapping.json','ac_polar.npz'}
    must({p.name for p in data.iterdir()}==expected,'unexpected return contents')
    frozen=csv(r/'spectre_export/deck_audit.csv').set_index('simulation_uid')
    state=core.base.csv_rows(data,'sampling_manifest')
    valid=core.base.csv_rows(data,'validation')
    accepted=[m for m in state if not m['technical_reason']]
    assert len(rows)==len(state)==24
    for a,m in zip(rows,state):
        uid=a['simulation_uid']
        must(m['deck_sha256']==frozen.loc[uid,'deck_sha256'] and
             m['actual_uid']==m['frozen_uid']==m['simulation_uid']==uid and m['candidate_ids']==a['candidate_uid'] and
             m['stage']=='e1b04a' and m['sampling_config_version']=='E1-B-04A','deck or origin '+uid)
    for a,b in zip(valid,accepted):
        must((str(a['numeric_op_pass']).lower() in core.base.TRUE)==driver.adapter.core.numeric_op_ok(a) and
             a['frequency_grid_pass']=='pass' and b['spectre_status']=='completed','OP or frequency flags')
    for q in core.base.csv_rows(data,'circuit_op'):
        v,i,p=[float(q[k]) for k in ['vdd_v','i_vdd_a','p_vdd_w']]
        must(np.isfinite([v,i,p]).all() and abs(v-.9)<.001 and np.isclose(p,v*i,rtol=1e-9,atol=1e-15),'supply or power')
    for q in core.base.csv_rows(data,'mos_op'):
        must(np.isfinite([float(q[k]) for k in ['region_raw','vgs_v','vds_v','vth_v','vdsat_v','id_a','gm_s','gds_s']]).all(),'MOS fields')
    with np.load(data/'ac_response.npz',allow_pickle=False) as x,np.load(data/'ac_polar.npz',allow_pickle=False) as z:
        h=x['H_real']+1j*x['H_imag']
        must(np.array_equal(x['sample_ids'],z['sample_ids']) and (abs(h)>0).all(),'polar linkage')
        for k in ['magnitude_db','phase_deg']:must(z[k].shape==h.shape and np.isfinite(z[k]).all(),k)
        np.testing.assert_allclose(20*np.log10(abs(h)),z['magnitude_db'],atol=1e-8,rtol=0)
        np.testing.assert_allclose(np.angle(h*np.exp(-1j*np.deg2rad(z['phase_deg']))),0,atol=1e-8)
    return rows,summary
def ingest(r):
    data=r/'incoming/data'
    out=r/'spectre_import'
    rows,summary=validate_return(r,data)
    shutil.copytree(data,out/'data')
    validate_return(r,out/'data')
    w=csv(data/'sampling_manifest.csv')
    w['candidate_uid']=w.candidate_ids
    with np.load(data/'ac_response.npz',allow_pickle=False) as z:
        signs=dict(zip(z['sample_ids'],np.sign(z['H_real'][:,0])))
    w['lf_polarity']=w.simulation_uid.map(signs)
    w['polarity_review']=w.lf_polarity.ne(-1)
    save(w,out/'spectre_status.csv')
    write(out/'return_signatures.json',{p.name:sha(p) for p in data.iterdir()})
    print('Returned',summary['technical_success'],'valid extractions,',summary['numeric_op_pass'],'OP Pass')

