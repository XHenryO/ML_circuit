from diagnose import *
import math
T.set_default_dtype(T.float64)
dev='cuda' if T.cuda.is_available() else 'cpu'
def initial(X,O,k):
    parts=[]
    for j,B in enumerate(basis(X,k)):
        target=(O[:,j]/scales(X)[:,j]).log()
        parts.append(T.linalg.solve(B.T@B+1e-4*T.eye(B.shape[1]),B.T@target))
    if k in ['C3']: parts.append(T.tensor([.32,1.3]))
    if k=='C4':parts.append(T.tensor([1.]))
    if k in ['C5','C6','C7','C8']:parts.append(T.tensor([1.,-.4,1.]))
    if k in ['C6','C7','C8']:parts.append(T.tensor([-1.6,1.,.5]))
    return T.cat(parts)
def normal(X,Y,w,p,k):
    # Chain derivatives via six polynomial coefficients. No per-curve fit.
    P=p.expand(len(X),-1).requires_grad_()
    Z=poly(X,*devices(X,P,k))
    pole=k in ['C6','C7','C8']
    if pole: Z=T.cat([Z,tau(X,P)[:,None]],1)
    J=T.stack([T.autograd.grad(t.sum(),P,retain_graph=True)[0] for t in Z.T],1)
    with T.no_grad():
        n,m,r,d,e,q=Z[:,:6].split(1,1)
        a,b=n-r*w*w,d-q*w*w
        N,D=a*a+(m*w)**2,b*b+(e*w)**2
        R=10*T.log10(N/D)-Y
        L=T.stack([a/N,m*w*w/N,-w*w*a/N,-b/D,-e*w*w/D,b*w*w/D],1)*(20/math.log(10))
        if pole:
            t=Z[:,6:]
            den=1+(w*t)**2
            R-=10*T.log10(den)
            L=T.cat([L,(-20/math.log(10)*w*w*t/den)[:,None]],1)
        A=J.mT@(L@L.mT)@J
        B=J.mT@(L@R[:,:,None])
        return A.sum(0)/Y.numel(),B.sum(0).flatten()/Y.numel(),R.square().mean()
def train(k,mask,label,seed=0,steps=65):
    start=time.time()
    X,Y,O=x[mask],y[mask],op[mask]
    p0=initial(X,O,k).to(dev)
    p=p0.clone()
    if seed:p+=T.randn(len(p),generator=T.Generator().manual_seed(seed)).to(dev)*.06
    log=dict(start=stamp(),label=label,k=k,seed=seed,n=len(X),init=p.tolist(),prior=p0.tolist(),history=[],exit='iteration_limit')
    X,Y,F=X.to(dev),Y.to(dev),f.to(dev)
    lam=.001
    ridge=1e-5
    eye=T.eye(len(p),device=dev)
    for it in range(steps):
        A,B,mse=normal(X,Y,F*(2*T.pi),p,k)
        loss=mse+ridge*(p-p0).square().sum()
        ok=False
        for trial in range(14):
            step=T.linalg.solve(A+ridge*eye+lam*T.diag(A.diag()+.0001),B+ridge*(p-p0))
            cand=p-step
            new=(evaluate(X,F,cand,k)-Y).square().mean()+ridge*(cand-p0).square().sum()
            if new<loss:
                ok=True
                break
            lam*=6
        log['history'].append([it,float(mse),float(loss),lam,trial,float(step.norm())])
        if not ok:
            log['exit']='no_decrease'
            break
        p=cand
        lam=max(lam*.35,1e-10)
        if loss-new<1e-10:
            log['exit']='delta<1e-10'
            break
    p=p.cpu()
    log.update(theta=p.tolist(),seconds=time.time()-start,end=stamp())
    print(label,k,len(p),log['exit'],it,round(float(mse),7),round(log['seconds'],2),flush=True)
    save(f'logs/{label}_{k}.json',log)
    return p
def folds():
    from sklearn.model_selection import StratifiedKFold
    a=identity().query("split=='train'")
    assert np.array_equal(a.uid,tr['uid']) and a.duplicate_group.is_unique
    ids=np.empty(len(a),int)
    for i,(_,v) in enumerate(StratifiedKFold(5,shuffle=True,random_state=4107).split(x,[f'{s}/{g}/{o}' for s,g,o in zip(a.stage,tr['group'],tr['passed'])])):
        ids[v]=i
    return ids
def inner(k,fold,seed=0):
    mask=fold!=0
    v=~mask
    p=train(k,mask,'inner'+str(seed),seed)
    pred=evaluate(x[v],f,p,k)
    r=pred-y[v]
    d=summary(r)
    print(k,seed,{a:round(b,5) for a,b in d.items()},flush=True)
    ablate={}
    V=x[v]
    values=list(devices(V,p,k))
    if k!='C0':
        for j,n in enumerate(['gm','gds','gs','gd','db','drive','output','ground','transfer']):
            temp=values.copy()
            temp[j]=temp[j]*0 if j else op[v,0]
            ablate[n]=summary(response(poly(V,*temp),f)-response(poly(V,*values),f)+r)
    if k in ['C6','C7','C8']:ablate['pole']=summary(response(poly(V,*values),f)-y[v])
    pre=initial(x[mask],op[mask],k)
    init=summary(evaluate(V,f,pre,k)-y[v])
    save(f'logs/check{seed}_{k}.json',dict(metrics=d,op_init=init,ablate=ablate,residual_by_length={str(t):r[m][:,[0,800,1000,1080,1120,1200]].median(0).values.numpy() for t,m in [('short',V[:,1]<60e-9),('long',V[:,1]>150e-9)]}))
    return p,pred
if __name__=='__main__':
    Path('logs').mkdir(exist_ok=True)
    fold=folds()
    for k in sys.argv[1:]:
        p,a=inner(k,fold)
        q,b=inner(k,fold,71)
        save('logs/stability_'+k+'.json',dict(theta_max=abs(p-q).max(),delta_rms=(a-b).square().mean().sqrt(),pred_max=abs(a-b).max()))




