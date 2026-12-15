"""Real rows only. Exercise both model writers on independent temporary directories."""
import tempfile,shutil,sys,json,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from audit_step25 import A,D,R,T,O,y,j,eq
sys.path.insert(0,str(D))
from preprocess import response_matrix,save_mlp_data,save_gnn_data,fit_performance_scaler,scale
from models.circuit_gnn import CircuitGNN
from models.mlp_classifier import MLPClassifier
from torch_geometric.loader import DataLoader
torch.manual_seed(42);torch.set_num_threads(2)
index=pd.read_csv(R/'sample_index.csv')
sub=[];blocks=[]
for t in T:
    z=np.load(R/t/'ac_response.npz')
    ids=np.arange(0,5000,250)
    sub.append(index[index.topology==t].iloc[ids])
    blocks.append({k:z[k] if k=='frequency' else z[k][ids] for k in z.files})
mini=pd.concat(sub,ignore_index=True)
parts={k:np.concatenate([np.arange(i*20+a,i*20+b) for i in range(4)]) for k,a,b in [('train',0,16),('val',16,18),('test',18,20)]}
reports=[]
# Exercise serialization against real parameters from all four topologies.
for mode,n,low,high in [('magnitude',200,1e5,1e11),('raw',200,1e5,1e11),('relative',200,1e5,1e11),('magnitude',1201,1e5,1e11),('magnitude',None,1e10,4e10),('relative',None,1e10,4e10),('unwrapped',400,1e5,1e11),('complex',1201,1e5,1e11)]:
    arrays=[];ref=[];prev=None
    cfg=dict(min_hz=low,max_hz=high,points=n,mode=mode)
    for z in blocks:
        x,meta=response_matrix(z,cfg)
        assert prev is None or meta==prev
        prev=meta
        f=z['frequency']
        lo,hi=f.searchsorted(low),f.searchsorted(high,side='right')-1
        num=n or hi-lo+1
        ii=np.array([lo+round(i*(hi-lo)/(num-1)) for i in range(num)])
        eq(ii,meta['indices']);eq(f[ii],meta['frequency_hz'])
        assert np.all(np.diff(ii)>0)
        h=z['H_real']+1j*z['H_imag']
        mag=20*np.log10(abs(h[:,ii]))
        phase=np.angle(h)
        if mode=='complex':u=np.c_[h.real[:,ii],h.imag[:,ii]]
        elif mode=='magnitude':u=mag
        else:
            if mode!='raw':phase=np.unwrap(phase,axis=-1)
            if mode=='relative':
                assert meta['reference_hz']==f[0]
                phase=phase-phase[:,[0]]
                shifted=response_matrix(dict(z,phase_deg=z['phase_deg']+127),cfg)[0]
                np.testing.assert_allclose(x,shifted,atol=1e-10,rtol=0)
            u=np.c_[mag,np.degrees(phase[:,ii])]
        assert u.shape[1]==meta['dimension']
        ref.append(u);arrays.append(x)
    raw=np.vstack(arrays);ref=np.vstack(ref)
    np.testing.assert_allclose(raw,ref,atol=1e-10,rtol=0)
    sc=fit_performance_scaler(raw,parts['train'])
    norm=torch.tensor(scale(raw,sc),dtype=torch.float32)
    assert torch.isfinite(norm).all()
    report=dict(cfg=cfg,width=raw.shape[1],points=num,first=f[ii[0]],last=f[ii[-1]],rows=len(ref),max_error=abs(raw-ref).max(),reference=meta['reference_hz'])
    with tempfile.TemporaryDirectory(dir=A) as tmp:
        out=Path(tmp)
        if mode!='complex':
            save_mlp_data(out,mini,parts,norm)
            ms=torch.load(out/'performance_class_data.pt',weights_only=True)
            for k,r in parts.items():
                xx,yy=zip(*ms[k]);eq(torch.stack(xx),norm[r]);eq(yy,mini.label.to_numpy()[r])
            pred=MLPClassifier(raw.shape[1],256,4).eval()(norm[:4])
            assert pred.shape==(4,4) and torch.isfinite(pred).all()
            report['mlp']=list(pred.shape)
        # Use the 80-row sample index, retaining original per-topology UID checks via an isolated directory.
        small=out/'input';small.mkdir()
        for t in T:
            dest=small/t;dest.mkdir()
            for file in ('design.json','values.yaml','template.scs'):shutil.copyfile(R/t/file,dest/file)
            frame=pd.read_csv(R/t/'dataset.csv',dtype=str,keep_default_na=False).iloc[::250]
            frame.to_csv(dest/'dataset.csv',index=False)
        sample=mini.copy()
        sample['merged_row']=sample.groupby('topology').cumcount()
        save_gnn_data(small,out,sample,parts,raw,norm,sc)
        gs=torch.load(out/'gnn_data.pt',weights_only=False)
        gs.update(torch.load(out/'gnn_test_data.pt',weights_only=False))
        for k,r in parts.items():
            eq(torch.cat([v.y_normalized for v in gs[k]]),norm[r])
            eq(torch.cat([v.y_performance for v in gs[k]]),raw[r].astype('f'))
            assert all(torch.all(v.performance_mask==1) for v in gs[k])
        b=next(iter(DataLoader(gs['test'],batch_size=8)))
        pred=CircuitGNN(256,raw.shape[1],y(out/'param_templates.yaml'),y(out/'str_params_templates.yaml')).eval()(b)
        assert pred.shape==b.y_normalized.shape==(8,raw.shape[1]) and torch.isfinite(pred).all()
        report['gnn']=list(pred.shape)
    print(report,flush=True);reports.append(report)
dst=O/'mode_tests.json'
if dst.exists():dst=A/('modes-%d.json'%time.time_ns())
with dst.open('x') as file:json.dump(reports,file,indent=2,default=lambda x:x.item())

