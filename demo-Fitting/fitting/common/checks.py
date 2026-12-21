from fit import *
import shutil,tempfile,subprocess
def matrix(x,f,m,aux=None,sd=False):
    # independent nodal solution, in SI, no polynomial coefficients
    w=2j*np.pi*f
    g,d,a,b,c,h,t,o,tau=[v[:,None].numpy() for v in m]
    R,rs,cs=[v[:,None].numpy() for v in x[:,ri:ri+3].T]
    S=2/rs+w*(2*cs+h)
    if top=='RC' and not sd:
        r,cf=[v[:,None].numpy() for v in x[:,6:8].T]
        S=S+2*w*cf/(1+w*r*cf)
    G=1/(R+w*x[:,6:7].numpy()) if top=='IND' and not sd else 1/R
    Y=d+w*c
    gm=g-w*t
    sz=2+(top=='Path')
    M=np.zeros((len(x),len(f),sz,sz),complex)
    B=np.zeros(M.shape[:-1]+(1,),complex)
    M[:,:,0,0]=G+w*(40e-15+b+o)+Y
    M[:,:,0,1]=-gm-Y
    M[:,:,1,0]=-Y
    M[:,:,1,1]=S+Y+gm+w*a
    B[:,:,0,0]=w*b-gm
    B[:,:,1,0]=gm+w*a
    if top=='Path':
        B*=-1
        ga,da,aa,ba,ca,_,ta,_,_=[v[:,None].numpy() for v in aux]
        r,cm=[v[:,None].numpy() for v in x[:,8:10].T]
        M[:,:,0,0]+=da+w*(ca+ba)
        M[:,:,0,2]=ga-w*(ta+ba)
        M[:,:,2,0]=-w*ba
        M[:,:,2,2]=1/r+w*(2*cm+aa+ba)
        B[:,:,2,0]=1/r
    return np.linalg.solve(M,B)[:,:,0,0]/(1+w*tau)
def physics(tr,k,p):
    x=T.from_numpy(tr['x'][::25])
    f=tr['f']
    m,a=parts(x,p,k)
    def cmp(x,m,a=None,sd=False,ref=None):
        H=matrix(x,f,m,a,sd)
        y=response(poly(x,m,a),T.from_numpy(f)*(2*T.pi)).numpy()
        return abs(y-20*np.log10(abs(H if ref is None else ref))).max()
    results={'node_max_db':cmp(x,m,a)}
    g=m[0][:,None].numpy()
    R,rs,cs=[v[:,None].numpy() for v in x[:,ri:ri+3].T]
    w=2j*np.pi*f
    L=x[:,6:7].numpy() if top=='IND' else 0
    Y=1/rs+w*cs
    if top=='RC':Y+=w*x[:,7:8].numpy()/(1+w*x[:,6:7].numpy()*x[:,7:8].numpy())
    Z=(R+w*L)/(1+w*40e-15*(R+w*L))
    ideal=-g*Z/(1+g/(2*Y))
    zero=[m[0]*0]*8
    if a is not None:ideal=-ideal-Z*a[0][:,None].numpy()/(1+2*w*x[:,8:9].numpy()*x[:,9:10].numpy())
    z=[m[0]]+zero
    za=[a[0]]+zero if a is not None else None
    results['ideal_db']=cmp(x,z,za,ref=ideal)
    results['ideal_complex']=abs(matrix(x,f,z,za)-ideal).max()
    if top=='IND':
        q=x.clone();q[:,6]=0
        results['zero_L']=cmp(q,m,sd=True)
    if top=='RC':
        for j,val,key in [(7,0.,'openC'),(6,1e24,'openR'),(6,0.,'shortR')]:
            q=x.clone();q[:,j]=val
            v=q.clone()
            if not val and j==6:v[:,4]+=x[:,7]
            results[key]=cmp(q,m,ref=matrix(v,f,m,sd=True))
    if top=='Path':
        q=x.clone()
        none=[a[0]*0]*9
        results['no_aux']=cmp(q,m,none)
        ideal0=R*(g/(1+g*rs/2)-a[0][:,None].numpy())
        results['dc_sign']=abs(matrix(x,np.array([0.]),z,za)-ideal0).max()
    assert max(results.values())<1e-8,results
    for split in ['train','val','test']:
        z=np.load('curves_'+split+'.npz')
        X=T.from_numpy(z['x'])
        M,A=parts(X,p,k)
        co=poly(X,M,A).numpy()
        den=co[:,4:8]
        margin=1-den[:,0]*den[:,3]/(den[:,1]*den[:,2])
        assert (den>0).all() and (margin>0).all() and (co[:,-1]>0).all()
        hf=response(T.from_numpy(co),T.tensor([1e15,1e16])*2*T.pi)
        assert T.isfinite(hf).all()
        mat=np.vstack([matrix(X[i:i+100],f,[a[i:i+100] for a in M],None if A is None else [a[i:i+100] for a in A]) for i in range(0,len(X),100)])
        diff=abs(20*np.log10(abs(mat))-z['C'+str(k)]).max()
        assert diff<1e-7
        results[split]=dict(min_routh=margin.min(),min_gain=abs(mat).min(),nonfinite=0,matrix_diff_db=diff,asymptote_db_dec=np.median((hf[:,1]-hf[:,0]).numpy()))
    return results
def grads(tr):
    z=(tr['x']-tr['lo'])/(tr['hi']-tr['lo'])
    ids=np.random.default_rng(4107).permutation(np.where(((z>.001)&(z<.999)).all(1))[0])
    ff=tr['f'][np.arange(0,1201,40)]
    records=[]
    for group,ii in [('regular_probe',ids[:40])]+([('near_cancel',ids[np.argsort(abs(tr['lf'][ids]))[:16]])] if top=='Path' else []):
        X,H,L=map(T.from_numpy,[z[ii],(tr['hi']-tr['lo'])[ii],tr['lo'][ii]])
        X.requires_grad_()
        run=lambda v:forward(L+H*v,ff,top)
        values=run(X)
        grad=T.stack([T.autograd.grad(a.sum(),X,retain_graph=True)[0] for a in values.T],1)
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
                    records.append(dict(group=group,field=c,h=step,n=ad.numel(),abs_max=err.max().item(),rel_max=rel.max().item(),rel_p95=rel.quantile(.95).item(),near_zero_pct=float((~m).double().mean()*100),nonfinite=0,worst_uid=tr['uid'][ii[r]],hz=ff[j],ad=float(ad[r,j]),fd=float(fd[r,j])))
    pd.DataFrame(records).to_csv('gradients.csv',index=False)
def benchmark():
    a=np.load('curves_test.npz')
    records=[]
    for device in ['cpu']+(['cuda'] if T.cuda.is_available() else []):
        for n in [1,64]:
            X=T.tensor(a['x'][:n],device=device,requires_grad=True)
            F=T.tensor(a['f'],device=device)
            for back in [False,True]:
                times=[]
                for j in range(15):
                    if device=='cuda':T.cuda.synchronize()
                    st=time.perf_counter()
                    with T.set_grad_enabled(back):
                        y=forward(X,F,top)
                        if back:g=T.autograd.grad(y.sum(),X)[0]
                    if device=='cuda':T.cuda.synchronize()
                    times.append(1e3*(time.perf_counter()-st))
                delta=abs(y.cpu().tolist()-a['C6'][:n]).max()
                assert delta<1e-7 and (not back or T.isfinite(g).all())
                records.append(dict(device=device,batch=n,backward=back,ms=np.median(times[3:]),max_diff=delta))
    pd.DataFrame(records).to_csv('timing.csv',index=False)
def isolated():
    with tempfile.TemporaryDirectory() as d:
        shutil.copy(root/'forward.py',d)
        (Path(d)/name).mkdir()
        shutil.copy('coefficients.json',Path(d)/name)
        a=np.load('curves_test.npz')
        np.savez(Path(d)/'in.npz',x=a['x'],f=a['f'],i=idx)
        subprocess.run([sys.executable,'-I','-c',"""
import sys,os,numpy as np,torch
sys.path.insert(0,os.getcwd())
def guard(ev,arg):
    if ev=='open' and any(t in str(arg[0]).lower() for t in ['dataset','train.npz','curves_','pred_','per_uid','mos_op','op_data','demo-modelc']):raise PermissionError(arg[0])
sys.addaudithook(guard)
from forward import forward
torch.set_num_threads(4)
z=np.load('in.npz')
x,f=z['x'],z['f']
fn=lambda x,f:forward(x,f,sys.argv[1])
np.savez('out.npz',batch=fn(x,f),single=torch.cat([fn(r,f) for r in x]),sub=fn(x,f[z['i']]),extra=fn(x,[1.22345e8,1.012345e5]))
""",top],cwd=d,check=True)
        with np.load(Path(d)/'out.npz') as v:
            r=dict(reload=abs(v['batch']-a['C6']).max(),single=abs(v['batch']-v['single']).max(),sub=abs(v['sub']-v['batch'][:,idx]).max())
            assert max(r.values())<1e-9 and np.isfinite(v['extra']).all()
    return r
if __name__=='__main__':
    cfg=read('coefficients.json')
    t,_=get()
    r=physics(t,cfg['selected'],T.tensor(cfg['theta']))
    grads(t)
    benchmark()
    r.update(isolated())
    save('tests.json',r)
    print(r)

