import numpy as np, pandas as pd, json, hashlib, yaml, sys, time
from pathlib import Path
from datetime import datetime
import os,re
root=Path(__file__).resolve().parent
top=sys.argv[1]
assert top in ('IND','RC','Path')
name='CTLE-'+top
(root/name).mkdir(exist_ok=True)
os.chdir(root/name)
D=root.parent/'demo'/'dataset'
S=D/name
devices_list=['M2','M3']+(['M6','M7'] if top=='Path' else [])
order=json.loads((S/'design.json').read_text())['order']
ri=4 if top=='Path' else 2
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
        return a[a.topology==name].sort_values('merged_row').reset_index(drop=True)
    a,b=load('sample_index.csv'),load('splits.csv',['split','position'])
    assert a[fields].equals(b[fields]) and not b.isna().any().any()
    assert len(b)==5000 and np.array_equal(b.merged_row,np.arange(5000))
    for c in ['uid','global_row','duplicate_group','sample_id']:assert b[c].is_unique
    for k in m['blocks']:
        if '/'+name+'/' in k['path']:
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
    assert len(ids)==5000*(len(devices_list) if mos else 1)
    skip=1+np.flatnonzero(~ids.uid.isin(u.uid))
    a=pd.read_csv(S/file,skiprows=skip.tolist(),usecols=fields,float_precision='round_trip')
    assert len(a)==len(u)*(len(devices_list) if mos else 1)
    if mos:
        assert set(a.device_name)==set(devices_list) and not a.duplicated(['uid','device_name']).any()
        return [a[a.device_name==q].set_index('uid').loc[u.uid].reset_index() for q in devices_list]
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
    default={p['field']:[p['min'],p['max']] for p in d['parameters']}
    lo,hi=np.array([[d['sampling'][s]['groups'][g]['bounds_si'].get(v,default[v]) for v in order] for s,g in zip(u.stage,t.sampling_group)]).transpose(2,0,1)
    assert ((x>=lo*(1-1e-10))&(x<=hi*(1+1e-10))).all()
    for i in range(ri):
        r=x[:,i]/d['parameters'][i]['step']
        assert abs(r-r.round()).max()<1e-7
    ac=np.load(S/'ac_response.npz')
    f=ac['frequency']
    assert np.allclose(f,np.logspace(5,11,1201),rtol=1e-10) and np.all(np.diff(f)>0)
    re,im,y=[ac[c][u.merged_row.values] for c in ['H_real','H_imag','magnitude_db']]
    err=abs(20*np.log10(np.hypot(re,im))-y).max()
    assert err<1e-12 and np.isfinite(y).all()
    assert t.topology.eq(name).all() and u.uid.str.startswith(name+'|').all()
    assert t.response_exact_key.is_unique and t.parameter_exact_key.is_unique
    devs=rows('mos_op.csv',u,mos=True)
    o=rows('op_data.csv',u)
    for h in devs+[o]:
        assert h.sample_id.equals(u.sample_id)
        assert np.isfinite(h.select_dtypes(include='number').drop(columns=['region_label','i_ibiass2_a'],errors='ignore')).all().all()
    assert np.allclose(o.vdd_v,.9) and np.allclose(o.vin_p_v,.5) and np.allclose(o.vin_n_v,.5)
    I=x[:,ri+3]
    for j in [1,2]:assert np.allclose(o[('i_ibias' if ri==4 else 'i_bias')+str(j)+'_a'],I)
    if ri==4:assert np.allclose(o.i_ibiass1_a,x[:,10])
    dr=x[:,ri]*(I+(x[:,10]/2 if ri==4 else 0))
    audit=dict(time=stamp(),topology=name,n=len(u),mos_rows=len(u)*len(devs),ac_points=y.size,op_pass=int(t.numeric_op_pass.sum()),max_magnitude_diff_db=err,max_drop_error=abs(.9-dr-o.vout_p_v).max(),nonfinite_required=0,groups=t.sampling_group.value_counts().to_dict(),exceptions={v:int(((x[:,j]<default[v][0]*(1-1e-10))|(x[:,j]>default[v][1]*(1+1e-10))).sum()) for j,v in enumerate(order)},missing={n:h.isna().sum().loc[lambda x:x>0].to_dict() for n,h in zip(['dataset','circuit']+devices_list,[t,o]+devs)})
    ops=[]
    if k=='train':
        for j in range(0,len(devs),2):
            a,b=devs[j:j+2]
            z=(a[cols].values+b[cols].values)/2
            cur=I if j==0 else x[:,10]/2
            key=['main','aux'][j//2]
            w=x[:,j]
            audit[key]={c:[r.min(),np.median(r),r.max(),abs(a[c]-b[c]).max(),int((r<0).sum())] for c,r in zip(cols,z.T)}
            audit[key]['id_over_ideal']=np.quantile(a.id_a/cur,[0,.5,1])
            op=pd.DataFrame(dict(uid=u.uid,Vd=a.vd_v,Vgs=a.vgs_v,Vds=a.vds_v,margin=a.saturation_margin_v,gm_Id=a.gm_over_id_per_v,density=cur/(8*w),I=cur,Id=a.id_a,drop=dr))
            for c in cols:op[c]=a[c]
            op.to_csv('op_'+key+'.csv',index=False)
            z[:,2:]*=-1
            ops.append(z)
        print('train',name,audit['main']['id_over_ideal'],audit.get('aux',{}).get('id_over_ideal'),np.percentile(y[:,0],[0,1,50,100]),(re[:,0]<0).sum(),audit['exceptions'])
    save('audit_'+k+'.json',audit)
    return dict(x=x,y=y,f=f,uid=u.uid.to_numpy(str),passed=t.numeric_op_pass.values,group=t.sampling_group.to_numpy(str),lo=lo,hi=hi,op=np.hstack(ops) if ops else np.empty(0),lf=re[:,0] if k=='train' else np.empty(0))
def audit():
    assert not Path('freeze.json').exists()
    b=identity()
    assert b.uid.str.startswith(name+'|').all() and b.source.str.contains('/'+name+'/').all()
    d=design()
    graph=read(S/'graph.json')
    assert set(order)==set(graph['bindings'])
    for file in ['netlist','template.scs']:
        lines=(S/file).read_text().replace(chr(92),'').splitlines()
        for line in lines:
            if '(' not in line: continue
            item=graph['instances'][line.split()[0]]
            assert line.split('(')[1].split(')')[0].split()==item['terminals']
    save('structure.json',dict(design=d,bindings=graph['bindings'],netlist=(S/'netlist').read_text().splitlines()))
    b.to_csv('identity.csv',index=False)
    tr=labels(*inputs('train'))
    np.savez('train.npz',**tr)
    hashes={str(p.relative_to(D)):sha(p) for p in [D/i for i in ['manifest.json','sample_index.csv','splits.csv','data_splits.npz']]+[S/i for i in ['template.scs','netlist','graph.json','values.yaml','design.json','dataset.csv','mos_op.csv','op_data.csv','ac_response.npz']]}
    save('audit.json',dict(version='ctle-2.5.1',topology=name,inputs=order,foreign_rows=0,duplicate_design_groups=0,split=b.groupby(['split','stage']).size().unstack().to_dict(),hashes=hashes,source=[m for m in read(D/'manifest.json')['blocks'] if '/'+name+'/' in m['path']],cache=sha('train.npz')))
if __name__=='__main__':audit()

