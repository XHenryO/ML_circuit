import numpy as np, pandas as pd, torch as T
from forward import *
from data import *
import tempfile,subprocess,shutil
T.set_num_threads(4)
def circuit():
    assert list(ORDER)==order==design()['order']
    for c,h in read('freeze.json')['hashes'].items():assert sha(c)==h
    b=identity()
    for k in ['train','val','test']:
        assert np.array_equal(b[b.split==k].uid,np.load('curves_'+k+'.npz')['uid'])
    assert b.groupby('duplicate_group').split.nunique().max()==1
    assert np.array_equal(idx,np.load('project200_test.npz')['idx'])
    x=T.from_numpy(np.load('train.npz')['x'][::31])
    f=T.from_numpy(np.load('train.npz')['f'])
    g=T.from_numpy(np.load('train.npz')['op'][::31,0])
    g=g[:,None]
    r,s,c=x[:,2:5].split(1,1)
    jw=2j*np.pi*f
    H=-g*r*(1+jw*s*c)/((1+g*s/2+jw*s*c)*(1+jw*r*40e-15))
    z=g[:,0]*0
    ideal=response(poly(x,g[:,0],z,z,z,z),f)
    diff=abs(20*T.log10(H.abs())-ideal).max()
    assert diff<1e-10
    assert T.allclose(1/(2/s+2*jw*c),s/2/(1+jw*s*c))
    assert T.allclose(response(poly(x,g[:,0],z,z,z,z),T.zeros(1)),20*T.log10(g*r/(1+g*s/2)))
    q=T.tensor(read('coefficients.json')['theta']['C8'],dtype=x.dtype)
    g,d,a,b,e,_,o,h,t=[u[:,None] for u in devices(x,q,'C8')]
    Y=d+jw*e
    U=2/s+jw*(2*c+h)
    G=g-jw*t
    A=1/r+jw*(40e-15+o+b)+Y
    B=-G-Y
    C=-Y
    D=U+Y+G+jw*a
    H=((jw*b-G)*D-B*(G+jw*a))/(A*D-B*C)/(1+jw*tau(x,q)[:,None])
    dd=abs(20*T.log10(H.abs())-forward(x,f)).max()
    assert dd<1e-10
    return dict(ideal_max=diff,complex_max=dd)
def gradcheck():
    t=np.load('train.npz')
    lo,hi=t['lo'],t['hi']
    unit=hi-lo
    z=(t['x']-lo)/unit
    ids=np.random.default_rng(4107).permutation(np.where(((z>.001)&(z<.999)).all(1))[0])[:40]
    X,H,L=map(T.from_numpy,[z[ids],unit[ids],lo[ids]])
    X.requires_grad_()
    f=t['f'][np.unique(np.r_[np.arange(0,1201,40),1000,1080,1120])]
    run=lambda u:forward(L+H*u,f)
    values=run(X)
    grad=T.stack([T.autograd.grad(a.sum(),X,retain_graph=True)[0] for a in values.T],1)
    records=[]
    with T.no_grad():
        for i,c in enumerate(order):
            for step in [1e-4,1e-5,1e-6]:
                h=T.zeros_like(X)
                h[:,i]=step
                assert ((X-h>0)&(X+h<1)).all()
                fd=(run(X+h)-run(X-h))/(2*step)
                ad=grad[:,:,i]
                assert T.isfinite(fd).all() and T.isfinite(ad).all()
                err=(fd-ad).abs()
                m=ad.abs()>1e-6
                rel=err[m]/ad[m].abs()
                r,j=np.unravel_index(err.argmax().item(),err.shape)
                records.append(dict(field=c,h=step,n=ad.numel(),abs_max=err.max().item(),rel_max=rel.max().item(),rel_p95=rel.quantile(.95).item(),near_zero=int((~m).sum()),near_zero_abs_max=float(err[~m].max()) if (~m).any() else 0,nonfinite=0,worst_uid=t['uid'][ids[r]],hz=f[j],ad=float(ad[r,j]),fd=float(fd[r,j])))
    pd.DataFrame(records).to_csv('gradients.csv',index=False)
    print(pd.DataFrame(records).query('h==1e-5').iloc[:,:9].to_string(index=False))
    assert max(r['abs_max'] for r in records if r['h']==1e-5)<1e-4
def isolated():
    with tempfile.TemporaryDirectory() as temp:
        for f in ['forward.py','coefficients.json']:shutil.copy(f,temp)
        a=np.load('curves_test.npz')
        np.savez(Path(temp)/'inputs.npz',x=a['x'],f=a['f'],idx=idx)
        subprocess.run([sys.executable,'-c',"""
import sys,os,torch,numpy as np
def audit(ev,args):
    if ev=='open' and any(n in str(args[0]).lower() for n in ['dataset','train.npz','curves_','pred_','per_uid','mos_op','op_data','demo-modelc']): raise PermissionError(str(args[0]))
sys.addaudithook(audit)
from forward import forward
torch.set_num_threads(4)
a=np.load('inputs.npz')
x,f=a['x'],a['f']
np.savez('result.npz',batch=forward(x,f),single=torch.cat([forward(v,f) for v in x]),sub=forward(x,f[a['idx']]))
"""],cwd=temp,check=True)
        with np.load(Path(temp)/'result.npz') as z:
            result=dict(reload=abs(z['batch']-a['C8']).max(),single=abs(z['batch']-z['single']).max(),sub=abs(z['batch'][:,idx]-z['sub']).max())
    assert max(result.values())<1e-10
    return result
if __name__=='__main__':
    d=circuit()
    gradcheck()
    d.update(isolated())
    save('tests.json',d)
    print(d)

