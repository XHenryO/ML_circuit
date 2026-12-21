from pathlib import Path
import sys,os,json,importlib.util,tempfile,shutil,subprocess
import numpy as np
import torch
root=Path(__file__).resolve().parents[1]
os.chdir(root)
A=Path('archive/migration')
reg=json.loads(Path('models/model_registry.json').read_text())
torch.set_num_threads(3)
mode=sys.argv[1]
def measure(tag,t):
    sd=t=='SD-CTLE'
    base=root.parent/('demo-ModelC' if sd else 'demo-ModelC-Step2')
    if tag=='old':
        spec=importlib.util.spec_from_file_location('original_'+t,base/'forward.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        fn=mod.forward if sd else lambda x,f:mod.forward(x,f,t[5:])
        src=base if sd else base/t
    else:
        sys.path.insert(0,sys.argv[2])
        from models import predict_response
        fn=lambda x,f:predict_response(t,x,f)
        src=root/'results/forward'/t
    a=dict(np.load(src/'curves_test.npz'))
    results={}
    for device in ['cpu','cuda']:
        x=torch.tensor(a['x'],device=device)
        f=torch.tensor(a['f'],device=device)
        i=torch.as_tensor(a['idx'],device=device)
        full=fn(x,f)
        some=fn(x,f[i])
        single=torch.cat([fn(q,f) for q in (x if device=='cpu' else x[:5])])
        inp=x[::37].clone().requires_grad_()
        jac=torch.stack([torch.autograd.grad(fn(inp,f[j:j+1]).sum(),inp)[0] for j in [0,413,1000,1080,1120,1200]])
        for key,v in dict(full=full,sub=some,single=single,grad=jac).items():
            assert torch.isfinite(v).all()
            results[device+key]=v.cpu().numpy()
    np.savez(A/(tag+t+'.npz'),**results)
def diff(a,b):
    delta=abs(a-b)
    rel=delta/np.maximum(abs(a),1e-12)
    assert np.allclose(a,b,rtol=2e-8,atol=1e-6),(delta.max(),rel.max())
    return dict(absmax=float(delta.max()),relmax=float(rel.max()))
if mode in ('new','old'):
    for t in reg:measure(mode,t)
else:
    if mode=='before':subprocess.run([sys.executable,'-B',__file__,'old'],check=True)
    with tempfile.TemporaryDirectory() as td:
        shutil.copytree('models',Path(td)/'models')
        subprocess.run([sys.executable,'-B','-I',__file__,'new',td],check=True)
    out={}
    for t,v in reg.items():
        a=dict(np.load(A/('old'+t+'.npz')))
        b=dict(np.load(A/('new'+t+'.npz')))
        z=dict(np.load(Path('results/forward',t,'curves_test.npz')))
        u={k:diff(a[k],b[k]) for k in a}
        for k in ['full','sub','grad']:u['devices_'+k]=diff(b['cpu'+k],b['cuda'+k])
        u['archived']=diff(b['cpufull'],z[v['model']])
        u['single']=diff(b['cpufull'],b['cpusingle'])
        u['sub']=diff(b['cpufull'][:,z['idx']],b['cpusub'])
        err=b['cpufull']-z['y']
        u['full_rmse']=np.sqrt((err**2).mean(1)).mean()
        u['core_rmse']=np.sqrt((err[:,1000:1121]**2).mean(1)).mean()
        out[t]=u
        print(t,u['cpufull'],u['cpugrad'],u['devices_full'],u['full_rmse'])
    (A/(mode+'.json')).write_text(json.dumps(out,indent=2))

