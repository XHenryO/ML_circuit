from data import *
from forward import *
from sklearn.model_selection import StratifiedKFold
import math
T.set_num_threads(4)
T.set_default_dtype(T.float64)
dev='cuda' if T.cuda.is_available() else 'cpu'
def get():
    meta=read('audit.json')
    assert meta['topology']==name and sha('train.npz')==meta['cache']
    t=dict(np.load('train.npz'))
    b=identity().query("split=='train'")
    assert np.array_equal(t['uid'],b.uid) and b.duplicate_group.is_unique and len(b)==4000
    fold=np.empty(4000,int)
    for j,(_,v) in enumerate(StratifiedKFold(5,shuffle=True,random_state=4107).split(b,[f'{s}/{g}/{o}' for s,g,o in zip(b.stage,t['group'],t['passed'])])):fold[v]=j
    return t,fold
def initial(x,op,k):
    res=[]
    for aux in range(1+(top=='Path')):
        B,S=features(x,k,aux)
        for j,b in enumerate(B):
            v=(op[:,j+aux*5]/S[j]).log()
            res.append(T.linalg.solve(b.T@b+.0001*T.eye(b.shape[1]),b.T@v))
        if k>=3:res.append(T.tensor([-.4] if aux else [0.,-.4,0.,-1.6,1.,.5]))
        if k>=6 and not aux:res.append(T.zeros(5))
    return T.cat(res)
def normal(X,Y,w,p,k,eps):
    P=p.expand(len(X),-1).requires_grad_()
    Z=poly(X,*parts(X,P,k))
    J=T.stack([T.autograd.grad(t.sum(),P,retain_graph=True)[0] for t in Z.T],1)
    with T.no_grad():
        n,m,p,q,d,e,r,s,t=Z.split(1,1)
        u=w*w
        a,b=n-p*u,m-q*u
        c,h=d-r*u,e-s*u
        N,D,H=a*a+u*b*b,c*c+u*h*h,1+u*t*t
        power=N/D/H
        R=10*T.log10(power+eps)-Y
        L=T.stack([a/N,u*b/N,-u*a/N,-u*u*b/N,-c/D,-u*h/D,u*c/D,u*u*h/D,-u*t/H],1)*(20/math.log(10))
        if eps:L*= (power/(power+eps))[:,None]
        A=J.mT@(L@L.mT)@J
        B=J.mT@(L@R[:,:,None])
        return A.sum(0)/Y.numel(),B.sum(0).flatten()/Y.numel(),R.square().mean()
def stats(y):
    if isinstance(y,T.Tensor): y=y.cpu().numpy()
    e=np.sqrt((y*y).mean(1))
    assert np.isfinite(e).all()
    return dict(mean=e.mean(),core=np.sqrt((y[:,1000:1121]**2).mean(1)).mean(),low=np.sqrt((y[:,:601]**2).mean(1)).mean(),p95=np.quantile(e,.95),worst=e.max(),pooled=np.mean(e**2)**.5)
def train(t,mask,k,label,seed=0,mode='standard'):
    start=time.time()
    x,y,op=[T.from_numpy(t[n][mask]) for n in ['x','y','op']]
    prior=initial(x,op,k).to(dev)
    p=prior.clone()
    if seed:p+=T.randn(len(p),generator=T.Generator().manual_seed(seed)).to(dev)*.04
    log=dict(start=stamp(),top=top,label=label,k=k,seed=seed,n=len(x),uid_sha=hashlib.sha256('\n'.join(t['uid'][mask]).encode()).hexdigest(),mode=mode,init=p.tolist(),prior=prior.tolist(),history=[],stops=[])
    X,F=x.to(dev),T.from_numpy(t['f']).to(dev)
    target=y.to(dev)
    ridge=1e-5
    eye=T.eye(len(p),device=dev)
    schedule=[(0.,65)]
    if top=='Path' and mode!='raw':schedule=[(.04,20),(.005,18),(0.,55)]
    for amp,steps in schedule:
        eps=amp**2
        Y=10*T.log10(10**(target/10)+eps) if eps else target
        lam=.001
        reason='limit'
        for it in range(steps):
            A,B,mse=normal(X,Y,F*(2*T.pi),p,k,eps)
            loss=mse+ridge*(p-prior).square().sum()
            ok=False
            for trial in range(14):
                step=T.linalg.solve(A+ridge*eye+lam*T.diag(A.diag()+.0001),B+ridge*(p-prior))
                cand=p-step
                out=evaluate(X,F,cand,k)
                if eps:out=10*T.log10(10**(out/10)+eps)
                new=(out-Y).square().mean()+ridge*(cand-prior).square().sum()
                if new<loss:
                    ok=True
                    break
                lam*=6
            log['history'].append([amp,it,float(mse),float(loss),lam,trial,float(step.norm())])
            if not ok:
                reason='no_decrease'
                break
            p=cand
            lam=max(lam*.35,1e-10)
            if loss-new<1e-10:
                reason='delta<1e-10'
                break
        log['stops'].append(reason)
    pred=evaluate(X,F,p,k)
    log.update(theta=p.tolist(),seconds=time.time()-start,end=stamp(),train=stats(pred-target))
    p=p.cpu()
    if (~mask).any():
        X=T.from_numpy(t['x'][~mask])
        Y=T.from_numpy(t['y'][~mask])
        f=F.cpu()
        res=evaluate(X,f,p,k)-Y
        log.update(hold=stats(res),worst_uid=t['uid'][~mask][res.square().mean(1).argmax().item()],init_stats=stats(evaluate(X,f,prior.cpu(),k)-Y))
        if label.startswith('inner'):
            np.savez('logs/'+label+'_C'+str(k)+'.npz',err=res.numpy(),uid=t['uid'][~mask])
    print(top,label,k,len(p),log['stops'],len(log['history']),round(log['seconds'],2),np.round(list(log.get('hold',log['train']).values()),5),flush=True)
    save(f'logs/{label}_C{k}.json',log)
    return p
def explore(ts):
    assert not Path('freeze.json').exists()
    Path('logs').mkdir(exist_ok=True)
    t,fold=get()
    for k in ts:
        for seed in [0,71]:
            train(t,fold!=0,k,'inner'+str(seed),seed)
        if top=='Path' and k in [0,4,5,6,7]:train(t,fold!=0,k,'raw',mode='raw')
if __name__=='__main__':explore(list(map(int,sys.argv[2:])))


