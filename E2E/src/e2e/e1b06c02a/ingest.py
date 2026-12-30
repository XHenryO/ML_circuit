"""Validate authenticated worker exports and re-evaluate legacy DC criteria."""
from .common import *

def client():
    sys.path.insert(0,str(LIVE/'client'))
    try:
        import spectre_client as cl
        import ctle_protocol as pr
        for mod in [cl,pr]:need(Path(mod.__file__).resolve().parent==LIVE/'client','unexpected client module')
        return cl
    finally:sys.path.pop(0)

def paths(r,j):
    if not j['base']:
        p=r/'spectre/results'/j['candidate_uid']
        return p,p
    h=j['history']
    src='e1b04b' if h['source']=='historical_04B' else 'e1b05'
    return ROOT/h['folder'],ROOT/'runs'/src/h['experiment_id']/'spectre/raw'/h['candidate_id']

def match(j,rc):
    q=official(j)
    for k in ['job_id','experiment_id','candidate_id','parameters','parameter_hash','worker_version','code_sha256']:
        need(rc[k]==q[k],k)
    need(rc['parameter_hash']==j['candidate']==param_hash(params(j)) and rc['parameters']==vec(params(j)),j['case'])
    need(rc['backend']=='spectre' and rc['protocol_version']==2 and rc['topology']==T and rc['audit'],'backend')

def load(r,j,folder=None):
    folder,raw=paths(r,j) if folder is None else (folder,folder)
    rc=read(receipt_path(folder))
    match(j,rc)
    q=official(j)
    need(rc['status']=='SUCCEEDED' and rc['simulation_success'] and rc['extraction_pass'],'simulation')
    need(rc['spectre_exit']==rc['ocean_exit']==0 and rc['points']==1201,'tools')
    need(rc['requested_parameters']==rc['effective_parameters']==q['parameters'],'parameter change')
    need(rc['deck_sha256']==q['deck_sha256']==deck(q['parameters']),'deck hash')
    need(all(rc['conditions'][k]==v for k,v in F['conditions'].items()),'conditions')
    need(all(k in rc['psf'] for k in ['acResp.ac','dcOp.dc','dcOpInfo.info','logFile']),'psf')
    res=client().parse_result(rc,{n:(raw/n).read_bytes() for n in ('ac.tsv','dc.tsv','response.csv')})
    h=res.H_complex
    need(h.shape==(1201,) and np.isfinite(h).all() and h.real[0]<0 and rc['ac_data_valid'],'AC polarity')
    need(np.all(np.diff(res.frequency_hz)>0) and rc['op_data_valid'],'export')
    for n in ['frequency','frequency_raw']:
        f=np.load(folder/(n+'.npy'),allow_pickle=False)
        np.testing.assert_allclose(f,FREQ,rtol=1e-8,atol=0)
        if n=='frequency_raw':np.testing.assert_array_equal(f,res.frequency_hz)
    with np.load(folder/'ac_response.npz',allow_pickle=False) as z:
        need(z['sample_ids'].tolist()==[q['job_id']],'sample')
        np.testing.assert_array_equal(z['H_real']+1j*z['H_imag'],h[None,:])
    def exported(name,n=1):
        g=get(folder,name)
        need(len(g)==n and g.sample_id.eq(q['job_id']).all(),name)
        return g
    m=exported('sampling_manifest').iloc[0]
    need(m.candidate_uid==j['candidate_uid'] and m.parameter_hash==j['candidate'] and m.deck_sha256==j['deck_sha256'],'sample id')
    need(vec(params(exported('parameters').iloc[0]))==q['parameters'],'parameters')
    op=exported('circuit_op').iloc[0]
    for k,v in res.circuit_op.items():need(op[k]==v,k)
    need(np.isclose(op.vdd_v*op.i_vdd_a,res.power_w,rtol=1e-12,atol=1e-15),'power')
    need(res.numeric_op_pass==rc['numeric_op_pass']==exported('validation').iloc[0].numeric_op_pass,'OP status')
    mos=exported('mos_op',2).set_index('device_name')
    dev,checks=complete_op(q,res,raw)
    dc=dict(x.split() for x in (raw/'dc.tsv').read_text().splitlines() if x.strip())
    for z in dev:
        m=z['device_name']
        for k,n in zip('vgs vds vth vdsat id gm gds region'.split(),'vgs_v vds_v vth_v vdsat_v id_a gm_s gds_s region_raw'.split()):
            need(np.isfinite(z[k]) and z[k]==mos.loc[m,n],k)
        for k in ['vbs','ext_g','ext_s','ext_b','ext_d']:z[k]=float(dc[m+'.'+k])
        z['vbd_v']=z['vbs']-z['vds']
    bad=[k for k in ['node','bias','power','saturation','voltage','body','symmetry','numeric_op_pass'] if not checks[k]]
    checks.update(physical_valid=not bad,simulation_success=True,extraction_pass=True,ac_valid=True,reason='|'.join(bad))
    return rc,res,dev,checks

