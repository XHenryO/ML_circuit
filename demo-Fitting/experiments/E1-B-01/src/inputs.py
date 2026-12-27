from response import *
import numpy as np,pandas as pd,json,hashlib,yaml,zipfile
from datetime import datetime,timezone
E=Path(__file__).resolve().parents[1]
REPO=PROJECT.parent
D=REPO/'demo/dataset'
H=PROJECT/'results/forward'
REG=models.REGISTRY
CFG=E/'configs/experiment_config.yaml'
cfg=yaml.safe_load(CFG.read_bytes())
T.set_num_threads(2)
def now():return datetime.now(timezone.utc).isoformat()
def sha(p):
    with open(p,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(p):return json.loads(p.read_text('utf-8-sig'))
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist()),'utf8')
def csv(p):return pd.read_csv(p,float_precision='round_trip',low_memory=False)
def table(p,x):pd.DataFrame(x).to_csv(p,index=False)
def uidframe(path,ids):
    h=csv(path).set_index('uid',verify_integrity=True)
    assert set(h.index)==set(ids),path
    return h.loc[ids]
def load(t,validate=False):
    reg=REG[t];names=reg['order'];s=D/t
    a=np.load(s/'ac_response.npz',allow_pickle=False)
    ids=a['sample_ids']
    assert len(ids)==len(set(ids))==5000
    b=csv(D/'splits.csv')
    b=b[b.topology==t].set_index('uid',verify_integrity=True).loc[ids]
    par=uidframe(s/'dataset.csv',ids)
    hist=uidframe(H/t/'per_uid.csv',ids)
    x=par[names].to_numpy()
    f=a['frequency']
    h=a['H_real']+1j*a['H_imag']
    info=b[['sample_id','topology','stage','split','numeric_op_pass','sampling_group']].copy()
    info['difficulty']=np.where(hist.difficult,'Difficult','Regular')
    info['old_mag']=hist[reg['model']+'_full']
    info['peak_db']=par.peak_gain_db
    info['cutoff_hz']=par.post_peak_3db_frequency_hz
    info['peak_hz']=par.peak_frequency_hz
    info[names]=par[names]
    info['drop_v']=par.rl_ohm*(par.ibias_a+(par.ibiass_a/2 if t=='CTLE-Path' else 0))
    if t=='CTLE-Path':info['cancel_ratio']=hist.cancel_ratio
    if validate:
        design=read(s/'design.json')
        assert design['order']==names and design['fixed']==yaml.safe_load((s/'values.yaml').read_bytes())==dict(Vdd=.9,Vin=.5,Vdc=.5,CL=4e-14)
        assert design['response_definition']=='(out_p-out_n)/(in_p-in_n)' and design['ports']==dict(in_p='net3',in_n='net4',out_p='Vout+',out_n='Vout-')
        assert sha(s/'template.scs')==design['template_sha256']
        assert np.isfinite(x).all() and (x>0).all() and not par[names].duplicated().any()
        np.testing.assert_allclose(x,hist[names],rtol=1e-12,atol=0)
        assert b.split.value_counts().to_dict()==dict(train=4000,val=500,test=500)
        assert b.split.equals(hist.split) and b.numeric_op_pass.equals(hist['pass' if t=='SD-CTLE' else 'passed'])
        assert b.duplicate_group.is_unique and b.index.str.startswith(t+'|').all()
        assert b.ac_valid.all() and hist.difficult.notna().all()
        idx=csv(D/'sample_index.csv').set_index('uid',verify_integrity=True).loc[ids]
        ident=uidframe(H/t/'identity.csv',ids)
        for obj in [par,idx,ident]:
            for key in ['topology','global_row','stage','source','merged_row','sample_id','duplicate_group','npz_row']:
                assert obj[key].equals(b[key]),(t,key)
        assert ident.split.equals(b.split) and ident.position.equals(b.position)
        assert par.numeric_op_pass.equals(b.numeric_op_pass) and idx.numeric_op_pass.equals(b.numeric_op_pass)
        sp=np.load(D/'data_splits.npz')
        for k,v in b.groupby('split'):assert np.array_equal(sp[k][v.position],v.global_row)
        op=uidframe(s/'op_data.csv',ids)
        mos=csv(s/'mos_op.csv')
        dev=['M2','M3']+(['M6','M7'] if t=='CTLE-Path' else [])
        assert len(mos)==5000*len(dev) and not mos.duplicated(['uid','device_name']).any()
        for name in dev:
            m=mos[mos.device_name==name].set_index('uid').loc[ids]
            assert m.sample_id.equals(b.sample_id)
            assert np.isfinite(m.select_dtypes('number').drop(columns='region_label',errors='ignore')).all().all()
        assert op.sample_id.equals(b.sample_id) and np.isfinite(op.select_dtypes('number').drop(columns='i_ibiass2_a',errors='ignore')).all().all()
        assert np.allclose(op.vdd_v,.9) and np.allclose(op.vout_p_v,.9-info.drop_v,atol=1e-5)
        for i in ['1','2']:np.testing.assert_allclose(op[('i_ibias' if t=='CTLE-Path' else 'i_bias')+i+'_a'],par.ibias_a,rtol=1e-8)
        if t=='CTLE-Path':np.testing.assert_allclose(op.i_ibiass1_a,par.ibiass_a,rtol=1e-8)
        spec={p['field']:p for p in design['parameters']}
        for j,k in enumerate(names):
            q=spec[k]
            assert q['unit']==dict(m='m',a='A',f='F',h='H',ohm='ohm')[k.split('_')[-1]]
            if q.get('step'):assert abs(x[:,j]/q['step']-np.rint(x[:,j]/q['step'])).max()<1e-7
            for (st,g),rows in b.groupby(['stage','sampling_group']):
                lo,hi=design['sampling'][st]['groups'][g]['bounds_si'].get(k,[q['min'],q['max']])
                assert par.loc[rows.index,k].between(lo*(1-1e-10),hi*(1+1e-10)).all()
        oof=csv(H/t/'oof.csv').set_index('uid')
        cut=oof['e' if t=='SD-CTLE' else 'rmse'].quantile(.9)
        for split,v in b.groupby('split'):
            err=oof.loc[v.index,'e' if t=='SD-CTLE' else 'rmse'] if split=='train' else hist.loc[v.index,'C0_full']
            assert np.array_equal(err>cut,hist.loc[v.index,'difficult'])
        assert np.allclose(f,np.logspace(5,11,1201),rtol=1e-10,atol=0) and np.all(np.diff(f)>0)
        for key in ['H_real','H_imag','magnitude_db','phase_deg']:
            z=a[key]
            assert z.shape==(5000,1201) and np.isfinite(z).all()
        return dict(topology=t,model=reg['model'],n=len(b),op_pass=int(b.numeric_op_pass.sum()),mos=len(mos),difficult=int(hist.difficult.sum()),cut=cut,units=[spec[q]['unit'] for q in names],order=names,optional_missing={s:{k:int(v) for k,v in obj.isna().sum().items() if v} for s,obj in [('op',op),('mos',mos),('parameters',par)]}),f
    return info.reset_index(),x,f,h,a
def audit():
    manifest=read(D/'manifest.json')
    assert manifest['version']=='ctle-2.5.1' and manifest['stages']==['4A','4B']
    assert len(csv(D/'splits.csv'))==len(csv(D/'sample_index.csv'))==20000
    sp=np.load(D/'data_splits.npz')
    assert str(sp['manifest_sha'])==sha(D/'manifest.json') and sp['seed'].item()==42
    version=csv(PROJECT/'version_manifest.csv').set_index('path').sha256.to_dict()
    hashes={}
    def pin(p):
        p=p.resolve()
        k=p.relative_to(REPO).as_posix()
        if k not in hashes:
            assert p.is_file(),p
            hashes[k]=sha(p)
            if PROJECT in p.parents and E not in p.parents:
                assert version[p.relative_to(PROJECT).as_posix()]==hashes[k],k
        return hashes[k]
    for k,v in manifest['files'].items():assert pin(D/k)==v,k
    for p in list(base.glob('*.py'))+[base/'model_registry.json',PROJECT/'reports/forward/summary/report.md']:pin(p)
    for p in (REPO/'Inverse-main/script').glob('*.py'):
        if p.stem.endswith(('stage4a','stage4b')) or p.stem in ['sd_ctle_five','ctle_multi_path_lhs']:pin(p)
    pin(REPO/'E2E/docs/e1_cascade/design_v1.0.md')
    checks=[]
    assert list(REG)==['SD-CTLE','CTLE-IND','CTLE-RC','CTLE-Path']
    for t,c,d,n,num in zip(REG,['C8','C6','C6','C6'],[6,7,8,11],[68,91,91,168],[3804,3393,3659,3857]):
        reg=REG[t]
        assert (reg['model'],len(reg['order']),reg['count'])==(c,d,n)
        assert pin(base/t/'coefficients.json')==reg['sha256']
        p=models._load(t,T.device('cpu'))
        assert p.numel()==n and not p.requires_grad and T.isfinite(p).all()
        for fn in ['report.md','formula.md']:pin(PROJECT/'reports/forward'/t/fn)
        for fn in ['identity.csv','metrics.csv','per_uid.csv','oof.csv','freeze.json']:pin(H/t/fn)
        path=H/t/('source_sha.json' if c=='C8' else 'audit.json')
        pin(path)
        vv=read(path)
        for s,v in vv.get('hashes',vv).items():
            s=s.replace(chr(92),'/').removeprefix('../demo/dataset/')
            assert pin(D/s)==v,s
        for fn in ['netlist','values.yaml','template.scs']:pin(D/t/fn)
        assert zipfile.is_zipfile(D/t/'ac_response.npz')
        r,f=load(t,True)
        assert r['op_pass']==num
        if checks:assert np.array_equal(f,f0)
        f0=f
        checks.append(r)
        print('UID / AC / OP / model PASS',t,r['op_pass'],flush=True)
    return dict(files=hashes,checks=checks,model_paths=[str(Path(m.__file__).resolve()) for m in [models,models.sd,models.three]],registry=REG)
if __name__=='__main__':audit()
