"""Independent checks for ctle-2.5.1. Run with python -B, never -O."""
from pathlib import Path
import sys,json,hashlib,ast,re,time,collections
import numpy as np, pandas as pd, yaml
A=Path(__file__).resolve().parent
D=A.parent
R=D/'dataset'
I=D.parent/'Inverse-main'
F=D.parent/'falcon_code'
O=D/'reports/independent_audit'
T=['SD-CTLE','CTLE-IND','CTLE-RC','CTLE-Path']
if not __debug__:raise RuntimeError('Assertions required')
def j(p):return json.loads(p.read_text(encoding='utf8'))
def y(p):return yaml.safe_load(p.read_text(encoding='utf8'))
def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,data):
    with (O/name).open('x',encoding='utf8') as f:json.dump(data,f,indent=2,default=lambda x:x.item(),allow_nan=False)
def eq(a,b,msg=''):
    if not np.array_equal(a,b):raise AssertionError((msg,str(np.asarray(a).shape),str(np.asarray(b).shape),str(a)[:140],str(b)[:140]))
def table(a,b,exclude=()):
    for k in a:
        if k not in exclude:
            assert k in b,k
            if not np.array_equal(a[k],b[k]):
                m=a[k].to_numpy()!=b[k].to_numpy()
                raise AssertionError((k,m.sum(),a[k].to_numpy()[m][:3],b[k].to_numpy()[m][:3]))
def truth(v):
    assert set(v.str.lower())<={'true','false','pass','fail'}
    return v.str.lower().isin(['pass','true']).to_numpy()
def error(t,k,a,b,ids,tol=0):
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    e=np.abs(a-b)
    if k=='phase_circular':e=np.minimum(e,abs(e-360))
    mx=e.max(1)
    bad=mx>tol
    stats.append(dict(topology=t,field=k,records=len(a),points=a.size,exact=(mx==0).sum(),max_abs=e.max(),mae=e.mean(),rmse=np.sqrt(np.mean(e**2)),max_relative_nonzero=np.divide(e,abs(a),out=np.zeros_like(e),where=a!=0).max(),atol=tol,failed=bad.sum(),bad_uid='|'.join(ids[bad][:20])))
    assert not bad.any(),stats[-1]
def raw():
    meta=j(R/'manifest.json')
    assert meta['classes']==dict(zip(T,range(4)))
    ix=read(R/'sample_index.csv')
    sp=read(R/'splits.csv')
    table(ix,sp)
    eq(ix.global_row.astype(int),np.arange(len(ix)))
    assert ix.uid.is_unique
    hist=read(I/'dataset/analysis/stage4ab/validation/dataset_index.csv').set_index('uid',verify_integrity=True)
    assert set(hist.index[hist.stage.isin(['4A','4B'])])==set(ix.uid)
    eq(hist.loc[ix.uid].data_quality,ix.step1_quality)
    eq(hist.loc[ix.uid].response_exact_key,ix.response_exact_key)
    q=np.load(R/'data_splits.npz')
    parts={k:q[k] for k in ('train','val','test')}
    assert q['seed']==42 and q['manifest_sha']==sha(R/'manifest.json')
    eq(np.sort(np.concatenate(list(parts.values()))),np.arange(len(ix)))
    for k,r in parts.items():
        assert r.dtype==np.int64 and sp.split.iloc[r].eq(k).all()
        eq(sp.position.iloc[r].astype(int),np.arange(len(r)))
    details=dict(fields={k:[str(q[k].dtype),list(q[k].shape)] for k in q.files},version=meta['version'],blocks=[],topologies={},ties=[])
    X=[];pars={};names={};offset=0
    for label,t in enumerate(T):
        folder=R/t
        target=read(folder/'dataset.csv')
        merged=np.load(folder/'ac_response.npz')
        op=read(folder/'op_data.csv')
        mos=read(folder/'mos_op.csv')
        spec=j(folder/'design.json')
        table(ix.iloc[offset:offset+len(target)],target)
        eq(merged['sample_ids'],target.uid)
        eq(target.merged_row.astype(int),np.arange(len(target)))
        eq(op.uid,target.uid)
        assert mos.uid.isin(target.uid).all() and not mos.duplicated(['uid','device_name']).any()
        assert len(mos)==len(target)*len(spec['devices'])
        freq=merged['frequency']
        assert freq.shape==(1201,) and np.all(np.diff(freq)>0) and np.allclose(freq,10**(5+np.arange(1201)/200),rtol=1e-8,atol=0)
        ii=np.array([round(1200*i/199) for i in range(200)])
        assert freq[0]>=1e5 and freq[-1]<=1e11
        full={k:merged[k] for k in ['H_real','H_imag','magnitude_db','phase_deg']}
        for m in full.values():assert m.dtype==np.float64 and m.shape==(len(target),1201)
        arr=[];ph=[];row=0;power_err=0;peak_err=0
        for stage in ['4A','4B']:
            base=I/'dataset/setup/stage4'/t/('stage'+stage.lower())
            top=j(base/'topology.json')
            cfg=j(base/'config.json')
            assert top['response_definition']==spec['response_definition']=='(out_p-out_n)/(in_p-in_n)'
            assert top['ports']==spec['ports']
            assert sha(base/'template.scs')==top['template_sha256']==spec['source_template_sha256']
            for k,v in spec['conditions'].items():assert v==cfg[k]
            for k,v in spec['mos'].items():assert v==cfg[k]
            for k,v in dict(Vdd='vdd_v',Vin='vin_cm_v',Vdc='vac_per_side_v',CL='cl_per_output_f').items():assert cfg[v]==spec['fixed'][k]
            groups=j(base/'sampling_plan.json')['groups']
            if isinstance(groups,list):groups={g['name']:g for g in groups}
            files=sorted(base.rglob('ac_response.npz'))
            assert len(files)==(2 if t==T[0] and stage=='4A' else 1)
            for path in files:
                src=path.parent
                z=np.load(path)
                ids=z['sample_ids'];n=len(ids)
                assert len(set(ids))==n
                uid=np.array([f'{t}|{stage}|{src.relative_to(I/"dataset/setup").as_posix()}|{i}' for i in ids])
                sl=slice(row,row+n)
                dst=target.iloc[sl]
                eq(dst.uid,uid);eq(dst.sample_id,ids);eq(dst.npz_row.astype(int),np.arange(n))
                assert dst.source.eq(path.relative_to(I).as_posix()).all() and dst.stage.eq(stage).all() and dst.topology.eq(t).all() and dst.label.eq(str(label)).all()
                def aligned(name):
                    a=read(src/(name+'.csv')).set_index('sample_id',drop=False,verify_integrity=True)
                    assert set(a.index)==set(ids)
                    return a.loc[ids]
                par=aligned('parameters');sam=aligned('sampling_manifest');val=aligned('validation');met=aligned('response_metrics');circ=aligned('circuit_op')
                assert sam.stage.eq(base.name).all() and sam.topology.eq(t).all() and truth(sam.include_in_formal_stage4).all()
                table(par,dst);table(val,dst,['numeric_op_pass']);table(met,dst);table(circ,op.iloc[sl])
                table(sam,dst,['stage','numeric_op_pass','diagnostics_path',*list(par.columns[1:])])
                mo=read(src/'mos_op.csv')
                keys=['sample_id','device_name']
                assert len(mo)==n*len(top['devices']) and set(mo.device_name)=={d['name'] for d in top['devices']}
                sub=mos.loc[mos.uid.isin(uid)]
                eq(sub.uid,sub.sample_id.map(dict(zip(ids,uid))))
                table(mo.sort_values(keys),sub.sort_values(keys))
                for frame in [circ,mo]:
                    for col in frame:
                        if col.endswith(('_a','_v','_w','_s','_f')):
                            a=frame[col]
                            assert np.isfinite(a[a!=''].astype(float)).all()
                            if (a=='').any():assert col=='i_ibiass2_a' and t=='CTLE-Path'
                p=circ.p_vdd_w.to_numpy(float)
                power_err=max(power_err,abs(dst.power_w.to_numpy(float)-p).max())
                np.testing.assert_allclose(p,abs(circ.i_vdd_a.to_numpy(float))*cfg['vdd_v'],rtol=1e-10,atol=1e-15)
                flags='parameter_valid dc_success op_data_pass saturation_pass voltage_pass bias_pass node_pass symmetry_pass power_pass body_junction_pass'.split()
                gate=val[flags].eq('pass').all(axis=1)&val.region_pass.isin(['pass','unknown'])&val.run_status.eq('completed')&~val.failure_reason.str.contains('MODEL_RANGE')
                for frame in [sam,val,dst]:eq(gate,truth(frame.numeric_op_pass))
                assert truth(dst.ac_valid).all() and truth(val.ac_data_pass).all() and truth(dst.frequency_grid_pass).all()
                order=list(par)[1:];names[t]=order
                assert order==spec['order']==list(dst)[:len(order)]==[v['field'] for v in spec['parameters']]
                assert len(order)==[6,7,8,11][label]
                a=par[order].to_numpy(float)
                np.testing.assert_allclose(a,sam[order].to_numpy(float),atol=0,rtol=1e-12)
                error(t,'parameters',a,dst[order].to_numpy(float),uid)
                arr.append(a)
                for param in top['parameters']:
                    k=param['field'];c=order.index(k);v=spec['parameters'][c]
                    for key in ('field','min','max','step','netlist'):assert v.get(key)==param.get(key)
                    assert v['unit']==dict(m='m',f='F',ohm='ohm',a='A',h='H')[k.split('_')[-1]]
                    if param.get('step'):
                        steps=(a[:,c]-param['min'])/param['step']
                        assert abs(steps-np.rint(steps)).max()<1e-6
                    for g in sam.sampling_group.unique():
                        plan=groups[g]
                        limits={b['field']:[b['min'],b['max']] for b in plan.get('bounds_and_steps',[])}
                        for field in ['bounds','overrides','bounds_si']:limits.update(plan.get(field,{}))
                        lo,hi=limits.get(k,(param['min'],param['max']))
                        vals=a[sam.sampling_group.to_numpy()==g,c]
                        assert vals.min()>=lo*(1-1e-10) and vals.max()<=hi*(1+1e-10),(t,g,k)
                f=np.load(src/'frequency.npy')
                error(t,'frequency',f[None],freq[None],uid[:1])
                re0,im=z['H_real'],z['H_imag']
                h=re0+1j*im
                mag=20*np.log10(abs(h));phase=np.angle(h,deg=True)
                for key,ref in zip(full,[re0,im,mag,phase]):
                    error(t,key,ref,full[key][sl],uid,0 if key.startswith('H') else 1e-12)
                error(t,'phase_circular',phase,full['phase_deg'][sl],uid,1e-12)
                ph.extend(phase[:,0]);X.append(mag[:,ii])
                peak_err=max(peak_err,abs(mag.max(1)-met.peak_gain_db.to_numpy(float)).max())
                grid=f[full['magnitude_db'][sl].argmax(1)]
                eq(grid,dst.grid_peak_hz.to_numpy(float))
                ties=~np.isclose(grid,met.peak_frequency_hz.to_numpy(float),rtol=1e-8)
                eq(ties,truth(dst.peak_tie_review))
                for i in np.flatnonzero(ties):
                    recorded=float(met.peak_frequency_hz.iloc[i])
                    delta=mag[i].max()-mag[i,abs(f-recorded).argmin()]
                    details['ties'].append(dict(uid=str(uid[i]),recorded=recorded,grid=grid[i],delta=delta))
                    assert delta<1e-10
                details['blocks'].append(dict(path=path.relative_to(I).as_posix(),rows=n,op=gate.sum(),batch=sam.batch_id.value_counts().to_dict()))
                row+=n
            st=target[target.stage==stage]
            assert st.sampling_group.value_counts().to_dict()=={k:v['count'] for k,v in groups.items()}
            assert st.batch_id.value_counts().eq(500).all()
        assert row==len(target) and power_err<1e-15 and peak_err<1e-8
        pars[t]=np.vstack(arr)
        assert len(np.unique(pars[t],axis=0))==len(np.unique(pars[t].astype('f'),axis=0))==row
        details['topologies'][t]=dict(rows=row,op=truth(target.numeric_op_pass).sum(),mos=len(mos),median_phase=np.median(ph),power_max=power_err,peak_max=peak_err,order=order,missing_3db=target.post_peak_3db_frequency_hz.eq('').sum(),split=sp.split.iloc[offset:offset+row].value_counts().to_dict())
        print(t,details['topologies'][t],flush=True)
        offset+=row
    assert offset==len(ix) and ix.response_exact_key.is_unique
    dist=sp.groupby(['topology','stage','sampling_group','numeric_op_pass','split']).size().unstack(fill_value=0)
    return ix,parts,pars,names,np.vstack(X),freq,ii,details,dist
def graph(t,slots,pars,names):
    d=R/t
    p=I/'dataset/setup/stage4'/t/'stage4a'
    top=j(p/'topology.json')
    fixed=y(d/'values.yaml')
    assert fixed==j(d/'design.json')['fixed']==dict(Vdd=.9,Vin=.5,Vdc=.5,CL=40e-15)
    pins={v['name']:[v[k] for k in 'dgsb'] for v in top['devices']}
    symbols={v['netlist']:v['field'] for v in top['parameters']}
    g=j(d/'graph.json')
    assert g['ports']==top['ports']
    expected={};bind=collections.defaultdict(list);nets=set()
    canonical={line.split()[0]:line for line in (d/'netlist').read_text().splitlines()}
    lines=re.sub(r'\\\s*\n',' ',(p/'template.scs').read_text()).replace('\\','')
    for name,nodes,model,tail in re.findall(r'^(\S+)\s+\(([^)]+)\)\s+(\S+)(.*)$',lines,re.M):
        nodes=nodes.split()
        assert g['instances'][name]==dict(model=model,terminals=nodes)
        props=dict(re.findall(r'(\w+)=([^\s]+)',tail))
        if name in pins:
            assert model=='nmos_rf_ulvt_nw' and pins[name]==nodes and nodes[2]==nodes[3]
            assert float(props['nr'])==8 and float(props['multi'])==1
            model='nmos'
            props=dict(l=props['lr'],w=props['wr'],m=props['multi'],nf=props['nr'])
            pairs=[('nmos_DG',0,1),('nmos_DS',0,2),('nmos_GS',1,2)]
        else:
            assert len(nodes)==2
            pairs=[(model,0,1)]
            if model=='vsource':
                props.setdefault('mag','0');props.setdefault('phase','0')
        line=canonical[name]
        assert line.startswith(f"{name} ({' '.join(nodes)}) {model} ")
        assert dict(re.findall(r'(\w+)=([^\s]+)',line))=={k:symbols.get(v,v) for k,v in props.items()}
        numeric={};variable={}
        for k,v in props.items():
            if v in symbols:
                variable[k]=symbols[v];bind[symbols[v]].append(f'{name}.{k}')
            elif k=='type':numeric[k]=v
            else:numeric[k]=fixed[v] if v in fixed else float(v)
        assert sorted(set(props)-{'type'})==slots[model]
        for kind,i,h in pairs:
            ends=sorted('GND' if nodes[u]=='0' else nodes[u] for u in (i,h))
            nets.update(ends)
            expected[name,kind]=(ends,numeric,variable)
    assert set(canonical)==set(g['instances'])=={k[0] for k in expected}
    assert dict(bind)==g['bindings'] and set(bind)==set(names)
    lookup={v:k for k,v in g['node_mapping'].items()}
    assert set(lookup.values())==nets and set(lookup)==set(range(len(nets)))
    eq(g['x'],np.arange(len(nets))[:,None])
    idx=[];mat=[];counts=collections.Counter();types=[]
    for key,e in g['edge_attr_dict'].items():
        i,h,_=ast.literal_eval(key)
        idx.append([i,h])
        typ=e['component']
        ends,num,var=expected.pop((e['name'],typ))
        assert ends==sorted([lookup[i],lookup[h]]) and e['numeric_attrs']==num and e['parametric_attrs']==var and not e['computing_attrs']
        types.append((typ,num.get('type','none')))
        for k in slots[typ.split('_')[0]]:
            if k in var:
                mat.append(pars[:,names.index(var[k])]);counts[var[k]]+=1
            else:mat.append(np.full(len(pars),num[k]))
    assert not expected
    eq(np.transpose(idx),g['edge_index'])
    return dict(nodes=len(nets),edges=len(idx),instances=len(canonical),bindings=bind,edge_gradient_multiplicity=[counts[k] for k in names]),g,types,np.stack(mat,axis=1).astype('f')

def validate_models(result):
    ix,parts,pars,names,X,f,ii,details,dist=result
    sys.path.insert(0,str(D))
    import torch,joblib,torch_geometric
    from torch_geometric.loader import DataLoader
    from torch_geometric.data import Data
    from models.circuit_gnn import CircuitGNN
    from models.mlp_classifier import MLPClassifier
    from utils.data_utils import masked_mse_loss,fit_performance_scaler,scale
    from data_modules.circuit_dataset import regenerate_edge_features
    from utils.encoders import element_to_idx
    from sklearn.preprocessing import StandardScaler
    torch.set_num_threads(2);torch.manual_seed(42)
    for path in ['models/circuit_gnn.py','models/mlp_classifier.py','data_modules/graph_convertor.py']:
        assert sha(D/path)==sha(F/path)
    for path in ['data_modules/netlist2graph.py','utils/encoders.py']:
        funcs=lambda r:{o.name:ast.dump(o) for o in ast.parse((r/path).read_text(encoding='utf8')).body if isinstance(o,(ast.ClassDef,ast.FunctionDef))}
        a,b=funcs(F),funcs(D)
        details[path]=[k for k in a if a[k]==b.get(k)]
    mlp={};gnn=dict(graphs={},batches=[],gradient={})
    train=X[parts['train']].T.copy()
    mu=train.mean(1);var=train.var(1);sd=np.sqrt(var)
    Z=(X-mu)/sd
    assert np.isfinite(Z).all() and sd.min()>0
    assert len(set(map(bytes,Z.astype('f'))))==len(ix)
    rows=[];cfg=y(D/'config.yaml')
    for kind,report in [('mlp',mlp),('gnn',gnn)]:
        m=j(R/f'{kind}_config.json')
        assert m['signature']['config']==cfg[kind] and m['signature']['seed']==cfg['seed']==42
        assert m['classes']==dict(zip(T,range(4))) and m['order']==['magnitude_db'] and m['dimension']==200
        eq(m['indices'],ii);eq(m['frequency_hz'],f[ii])
        for path,digest in m['files'].items():assert sha(R/path)==digest
        sc=joblib.load(R/f'performance_scaler_{kind}.pkl')
        assert len(sc)==len(ii)
        for i,v in enumerate(sc):
            assert type(v)==StandardScaler and v.n_features_in_==1 and v.n_samples_seen_==len(train[i]) and v.with_mean and v.with_std
            vals=np.array([v.mean_[0],v.var_[0],v.scale_[0]])
            refs=np.array([mu[i],var[i],sd[i]])
            np.testing.assert_allclose(vals,refs,rtol=1e-12,atol=1e-12)
            rows.append(dict(model=kind,feature=i,index=ii[i],hz=f[ii[i]],n=int(v.n_samples_seen_),n_features=1,mean=vals[0],variance=vals[1],scale=vals[2],mean_error=abs(vals[0]-refs[0]),var_error=abs(vals[1]-refs[1]),scale_error=abs(vals[2]-refs[2]),all_mean_delta=abs(X[:,i].mean()-vals[0])))
        report.update(train_zero_count=(train==0).sum(),min_scale=sd.min(),all_mean_diff_max=abs(X.mean(0)-mu).max(),splits={})
        if kind=='mlp':sm=sc
        else:sg=sc
    # Real relative phase at the reference bin is zero. Also exercise a nonconstant column including zero.
    zz=np.array([[0.,0.],[0.,1.],[0.,2.]])
    testsc=fit_performance_scaler(zz,[0,1])
    eq(scale(zz,testsc),[[0,-1],[0,1],[0,3]])
    assert masked_mse_loss(torch.ones(1),torch.zeros(1),torch.ones(1))==1
    subset=fit_performance_scaler(X,parts['train'][:100])
    np.testing.assert_allclose([v.mean_[0] for v in subset],train[:,:100].mean(1),atol=1e-12)
    ms=torch.load(R/'performance_class_data.pt',weights_only=True,map_location='cpu')
    gs=torch.load(R/'gnn_data.pt',weights_only=False,map_location='cpu')
    assert set(gs)=={'train','val'}
    gs.update(torch.load(R/'gnn_test_data.pt',weights_only=False,map_location='cpu'))
    assert ms.keys()==gs.keys()==parts.keys() and not (R/'gnn_heldout_data.pt').exists()
    slots=y(R/'param_templates.yaml');st=y(R/'str_params_templates.yaml')
    graphs={}
    merged_y=np.vstack([np.load(R/t/'ac_response.npz')['magnitude_db'][:,ii] for t in T])
    pairs=np.argwhere(merged_y.astype('f')!=X.astype('f'))
    gnn['rounding']=[dict(uid=ix.uid.iloc[i],index=ii[c],complex_abs=X[i,c],hypot=merged_y[i,c],difference_float32=abs(np.float32(X[i,c])-np.float32(merged_y[i,c]))) for i,c in pairs]
    gnn['raw_max_error']=abs(merged_y.astype('f')-X).max()
    assert (abs(merged_y.astype('f')-X)<=np.abs(np.spacing(X.astype('f')))+1e-12).all()
    for t in T:
        v,g,types,mat=graph(t,slots,pars[t],names[t])
        assert all(k in element_to_idx and s in st['source_type'] for k,s in types)
        gnn['graphs'][t]=v
        graphs[t]=(torch.Tensor(g['x']),torch.LongTensor(g['edge_index']),list(g['edge_attr_dict'].values()),types,mat)
    classifier=MLPClassifier(200,256,4)
    model=CircuitGNN(256,200,slots,st)
    def check_z(u,r,sc):
        assert u.dtype==np.float32 and u.shape==(len(r),200) and np.isfinite(u).all()
        np.testing.assert_allclose(u,Z[r],rtol=1e-7,atol=1e-10)
        inv=np.stack([s.inverse_transform(col.astype(float)[:,None]).ravel() for s,col in zip(sc,u.T)],1)
        np.testing.assert_allclose(inv,X[r],atol=5e-6,rtol=1e-7)
        return dict(rows=len(r),max_abs64=abs(u-Z[r]).max(),unequal_float32=int((u!=Z[r].astype('f')).sum()),max_inverse_error_db=abs(inv-X[r]).max())
    for k,r in parts.items():
        assert len(ms[k])==len(gs[k])==len(r)
        xx,yy=zip(*ms[k])
        assert all(type(i)==int for i in yy)
        eq(yy,ix.label.to_numpy(int)[r])
        batch=next(iter(DataLoader(ms[k],batch_size=256,shuffle=k=='train')))
        assert batch[1].dtype==torch.long and batch[1].shape==(256,)
        classifier.train(k=='train')
        pred=classifier(batch[0])
        loss=torch.nn.functional.cross_entropy(pred,batch[1])
        assert pred.shape==(256,4) and torch.isfinite(pred).all() and torch.isfinite(loss)
        if k=='train':
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in classifier.parameters())
        mlp['splits'][k]=dict(**check_z(torch.stack(xx).numpy(),r,sm),loss=loss.item(),shape=list(pred.shape))
        print('mlp',k,mlp['splits'][k],flush=True)
        eq(gs[k].indices,r)
        for a,b in zip(gs[k].scaler,sg,strict=True):
            for key in ('mean_','var_','scale_','n_samples_seen_','n_features_in_'):eq(getattr(a,key),getattr(b,key))
        out=[];selection={t:[] for t in T}
        labels=ix.iloc[r]
        for pos,m in enumerate(labels.itertuples()):
            data=gs[k][pos]
            t=m.topology;loc=int(m.merged_row)
            assert isinstance(data,Data) and data.sample_id==m.uid and data.global_row==r[pos] and data.circuit_type==t and data.circuit_type_code==yy[pos] and data.ac_valid and data.numeric_op_pass==(m.numeric_op_pass=='True'),m.uid
            nodes,edges,attrs,types,mat=graphs[t]
            assert torch.equal(data.x,nodes) and torch.equal(data.edge_index,edges) and data.edge_index.dtype==torch.long
            assert data.param_names==names[t] and data.x_params.dtype==torch.float32
            eq(data.x_params.numpy(),pars[t][loc].astype('f'),m.uid)
            assert data.y_performance.shape==data.y_normalized.shape==data.performance_mask.shape==(1,200)
            assert data.y_performance.dtype==torch.float32 and torch.all(data.performance_mask==1)
            eq(data.y_performance.numpy()[0],merged_y[r[pos]].astype('f'),m.uid)
            out.append(data.y_normalized)
            assert [(a['type'],a['source_type']) for a in data.edge_features]==types
            eq(torch.cat([a['params'] for a in data.edge_features]).numpy(),mat[loc],m.uid)
            if k=='test':assert data.flat_edge_attrs==attrs
            else:assert 'flat_edge_attrs' not in data
            if len(selection[t])<2:selection[t].append(data)
        gnn['splits'][k]=check_z(torch.cat(out).numpy(),r,sg)
        print('gnn',k,gnn['splits'][k],flush=True)
        model.train(k=='train')
        for subset in [[v[0] for v in selection.values()],*selection.values()]:
            B=len(subset)
            b=next(iter(DataLoader(subset,batch_size=B)))
            assert b.y_normalized.shape==b.performance_mask.shape==b.y_performance.shape==(B,200)
            assert b.sample_id==[v.sample_id for v in subset]
            for key in ['x','x_params','performance_mask','y_performance','y_normalized','global_row','circuit_type_code']:
                eq(b[key],np.concatenate([np.atleast_1d(v[key]) for v in subset]))
            sizes=[len(v.x) for v in subset]
            eq(b.batch,np.repeat(np.arange(B),sizes))
            eq(b.edge_index,torch.cat([v.edge_index+int(n) for n,v in zip(np.cumsum([0]+sizes),subset)],1))
            for group,v in zip(b.edge_features,subset,strict=True):
                for a,c in zip(group,v.edge_features,strict=True):
                    assert a['type']==c['type'] and a['source_type']==c['source_type'] and torch.equal(a['params'],c['params'])
            pred=model(b)
            loss=masked_mse_loss(pred,b.y_normalized,b.performance_mask)
            assert pred.shape==(B,200) and torch.isfinite(pred).all() and torch.isfinite(loss)
            torch.testing.assert_close(loss,torch.nn.functional.mse_loss(pred,b.y_normalized))
            if k=='train' and B==4:
                loss.backward()
                missing=[n for n,p in model.named_parameters() if p.grad is None]
                gnn['unused_parameters']=missing
                assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            gnn['batches'].append(dict(split=k,types=b.circuit_type,nodes=len(b.x),edges=b.edge_index.shape[1],params=b.x_params.numel(),shape=list(pred.shape),loss=loss.item()))
        if k=='test':
            for t in T:
                sample=selection[t][0]
                x=sample.x_params.detach().clone().requires_grad_()
                v=regenerate_edge_features(sample,x,param_templates=slots)
                mult=torch.autograd.grad(sum(e['params'].sum() for e in v.edge_features),x,retain_graph=True)[0]
                eq(mult,gnn['graphs'][t]['edge_gradient_multiplicity'])
                dx=torch.autograd.grad(model(v).square().mean(),x)[0]
                assert torch.isfinite(dx).all()
                gnn['gradient'][t]=dict(uid=v.sample_id,nonzero=int((dx!=0).sum()),num=len(dx))
    return mlp,gnn,rows

def main():
    global O
    result=raw()
    mlp,gnn,scalers=validate_models(result)
    if (O/'raw_validation.json').exists():O=O/str(time.time_ns())
    O.mkdir(exist_ok=True,parents=True)
    save('raw_validation.json',result[-2])
    save('mlp_validation.json',mlp)
    save('gnn_validation.json',gnn)
    pd.DataFrame(stats).to_csv(O/'data_integrity.csv',index=False,mode='x')
    result[-1].to_csv(O/'split_validation.csv',mode='x')
    pd.DataFrame(scalers).to_csv(O/'scaler_validation.csv',index=False,mode='x')
    print('PASS',O)
stats=[]

if __name__=='__main__':
    main()
