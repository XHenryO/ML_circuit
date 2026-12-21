import numpy as np, pandas as pd, json, hashlib, yaml, sys, time
from pathlib import Path
from datetime import datetime
D=Path('../demo/dataset')
S=D/'SD-CTLE'
order='w_finger_m l_m rl_ohm rs_ohm cs_f ibias_a'.split()
cols='gm_s gds_s cgs_f cgd_f cdb_f'.split()
idx=np.rint(np.linspace(0,1200,200)).astype(int)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,d):Path(p).write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist()),encoding='utf8')
def stamp():return datetime.now().astimezone().isoformat()
def identity():
    m=read(D/'manifest.json')
    assert m['version']=='ctle-2.5.1' and m['stages']==['4A','4B']
    fields='global_row uid sample_id topology stage merged_row source npz_row duplicate_group'.split()
    def load(file,extra=[]):
        a=pd.read_csv(D/file,usecols=fields+extra)
        return a[a.topology=='SD-CTLE'].sort_values('merged_row').reset_index(drop=True)
    a,b=load('sample_index.csv'),load('splits.csv',['split','position'])
    assert a[fields].equals(b[fields]) and not b.isna().any().any()
    assert len(b)==5000 and np.array_equal(b.merged_row,np.arange(5000))
    for c in ['uid','global_row','duplicate_group','sample_id']:assert b[c].is_unique
    for k in m['blocks']:
        if '/SD-CTLE/' in k['path']:
            assert sorted(b[b.source==k['path']+'/ac_response.npz'].npz_row)==list(range(k['rows']))
    z=np.load(D/'data_splits.npz')
    assert str(z['manifest_sha'])==sha(D/'manifest.json') and int(z['seed'].item())==42
    for k,n in zip(['train','val','test'],[800,100,100]):
        u=b[b.split==k]
        assert u.stage.value_counts().to_dict()=={'4A':n,'4B':4*n}
        assert np.array_equal(z[k][u.position],u.global_row)
    ac=np.load(S/'ac_response.npz')
    assert np.array_equal(ac['sample_ids'],b.uid)
    return b
def design():
    d=read(S/'design.json')
    assert d['order']==order and sha(S/'template.scs')==d['template_sha256']
    assert yaml.safe_load((S/'values.yaml').read_text())==d['fixed']==dict(Vdd=.9,Vin=.5,Vdc=.5,CL=4e-14)
    return d
def rows(file,u,fields=None,mos=False):
    # Resolve row locations by UID alone, skip other records before numeric parsing.
    ids=pd.read_csv(S/file,usecols=['uid'])
    assert len(ids)==5000*(1+mos)
    skip=1+np.flatnonzero(~ids.uid.isin(u.uid))
    a=pd.read_csv(S/file,skiprows=skip.tolist(),usecols=fields,float_precision='round_trip')
    assert len(a)==len(u)*(1+mos)
    if mos:
        assert set(a.device_name)=={'M2','M3'} and not a.duplicated(['uid','device_name']).any()
        return [a[a.device_name==q].set_index('uid').loc[u.uid].reset_index() for q in ('M2','M3')]
    return a.set_index('uid').loc[u.uid].reset_index()
def inputs(k):
    if k=='test':assert Path('freeze.json').exists()
    if k=='val':assert Path('candidates.json').exists()
    a=identity()
    u=a[a.split==k].reset_index(drop=True)
    x=rows('dataset.csv',u,['uid','merged_row','sample_id']+order)
    assert x.merged_row.equals(u.merged_row) and x.sample_id.equals(u.sample_id)
    return u,x[order].values
def labels(u,x):
    k=u.split.unique().item()
    if k!='train': assert Path('pred_'+k+'.npz').exists()
    d=design()
    t=rows('dataset.csv',u)
    for c in ['ac_valid','response_numeric_valid','frequency_grid_pass','ac_data_pass','parameter_valid']:assert t[c].isin([True,"pass"]).all(),c
    for c in ['global_row','stage','source','npz_row','duplicate_group']:assert t[c].equals(u[c]),c
    assert t.numeric_op_pass.notna().all() and np.isfinite(x).all() and not t[order].duplicated().any()
    lo,hi=np.array([[d['sampling'][s]['groups'][g]['bounds_si'][v] for v in order] for s,g in zip(u.stage,t.sampling_group)]).transpose(2,0,1)
    assert ((x>=lo*(1-1e-10))&(x<=hi*(1+1e-10))).all()
    for i in [0,1]:
        r=x[:,i]/d['parameters'][i]['step']
        assert abs(r-r.round()).max()<1e-7
    ac=np.load(S/'ac_response.npz')
    f=ac['frequency']
    assert np.allclose(f,np.logspace(5,11,1201),rtol=1e-10) and np.all(np.diff(f)>0)
    re,im,y=[ac[c][u.merged_row.values] for c in ['H_real','H_imag','magnitude_db']]
    err=abs(20*np.log10(np.hypot(re,im))-y).max()
    assert err<1e-12 and np.isfinite(y).all()
    a,b=rows('mos_op.csv',u,mos=True)
    o=rows('op_data.csv',u)
    for h in [a,b,o]:
        assert h.sample_id.equals(u.sample_id)
        assert np.isfinite(h.select_dtypes(include='number').drop(columns=['region_label'],errors='ignore')).all().all()
    assert np.allclose(o.vdd_v,.9) and np.allclose(o.vin_p_v,.5) and np.allclose(o.vin_n_v,.5)
    for c in [o.i_bias1_a,o.i_bias2_a]:assert np.allclose(c,x[:,5])
    op=(a[cols].values+b[cols].values)/2
    audit=dict(time=stamp(),n=len(u),ac_points=y.size,max_magnitude_diff_db=err,op_pass=int(t.numeric_op_pass.sum()),mos_rows=2*len(u),nonfinite_required=0,optional_missing={n:h.isna().sum().loc[lambda x:x>0].to_dict() for n,h in zip(['dataset','M2','M3','circuit'],[t,a,b,o])})
    if k=='train':
        audit.update(op_ranges={c:[r.min(),np.median(r),r.max(),abs(a[c]-b[c]).max(),int((r<0).sum())] for c,r in zip(cols,op.T)},max_dc_drop_diff=abs(.9-x[:,2]*x[:,5]-o.vout_p_v).max())
    save('audit_'+k+'.json',audit)
    print(k,err,audit['op_pass'])
    return dict(x=x,y=y,f=f,uid=u.uid.to_numpy(str),passed=t.numeric_op_pass.values,group=t.sampling_group.to_numpy(str),lo=lo,hi=hi,op=op if k=='train' else np.empty(0))
if __name__=='__main__':
    b=identity()
    b.to_csv('identity.csv',index=False)
    print(b.groupby(['stage','split']).size())
    tr=labels(*inputs('train'))
    np.savez('train.npz',**tr)
    print(read('audit_train.json'),tr['f'][[600,1000,1120]])
    save('source_sha.json',{str(p):sha(p) for p in [D/i for i in ['manifest.json','sample_index.csv','splits.csv','data_splits.npz']]+[S/i for i in ['template.scs','values.yaml','design.json','dataset.csv','mos_op.csv','op_data.csv','ac_response.npz']]})


