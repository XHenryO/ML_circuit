from base01 import *
C=read(ROOT/'configs/plan.json')
DEV='cuda' if T.cuda.is_available() else 'cpu'
A,P,K=C['scales']
G=20/math.log(10)
def data(t,device=DEV,small=False):
    b,x,f,r,_=load(t)
    out=[]
    for name in ['train','val']:
        ix=b.index[b.split==name].to_numpy()
        if small:ix=ix[np.linspace(0,len(ix)-1,24,dtype=int)]
        out.append(tuple(T.as_tensor(q,device=device) for q in (x[ix],f,r[ix],b.numeric_op_pass.values[ix])))
    return out
def weights(r,f,band=False):
    a=r.abs().square()
    rel=a/(a+1e-4*a.amax(1,keepdim=True))
    w=0;u=0;v=0
    for mask in ([T.ones_like(f),((f>=1e9)&(f<=60e9)).double()] if band else [T.ones_like(f)]):
        m=mask/(2 if band else 1)
        w=w+m/mask.sum()
        u=u+rel*m/(rel*mask).sum(1,keepdim=True)
        v=v+m/((a*mask).sum(1,keepdim=True)+C['complex_eps'])
    return w,u,v
def losses(h,r,W,p,p0,ab):
    w,u,v=W
    mag=G*(h.abs()/r.abs()).log()
    q=h/h.abs()-r/r.abs()
    m=(mag.square()*w).sum(1).mean()
    a=(q.abs().square()*u).sum(1).mean()
    c=((h-r).abs().square()*v).sum(1).mean()
    reg=C['ridge']*(p-p0).square().sum()
    total=(m+reg)/A**2+ab[0]*a/P**2+ab[1]*c/K**2
    return T.stack([m,a,c,reg,total])
def parts(t,x,p):
    return arrays(t,x,p)
def legal(d,tau):
    # Exact Hurwitz conditions for degree 2/3 and a separate positive pole.
    ok=(tau>0)&(d>0).all(1)&T.isfinite(d).all(1)&T.isfinite(tau)
    if d.shape[1]==4:ok=ok&(d[:,1]*d[:,2]>d[:,0]*d[:,3])
    return ok
def call(t,x,f,p):
    n,d,tau=parts(t,x,p)
    s=2j*T.pi*f
    h=poly(n,s)/(poly(d,s)*(1+s*tau[:,None]))
    return h,legal(d,tau).all()&T.isfinite(h).all()&(h.abs().amin()>C['zero_guard'])
def normal(t,x,f,r,W,p,p0,ab,chunk):
    # Gauss Newton in unnormalized dB² units. Local radial and angular derivatives of log H.
    aa=ab[0]*(A/P)**2
    cc=ab[1]*(A/K)**2
    s=2j*T.pi*f
    w,u,v=W
    mat=0;vec=0
    for start in range(0,len(x),chunk):
        sl=slice(start,start+chunk)
        X=x[sl];ref=r[sl]
        param=p.expand(len(X),-1).requires_grad_()
        n,d,tau=parts(t,X,param)
        z=T.cat([n,d,tau[:,None]],1)
        J=T.stack([T.autograd.grad(l.sum(),param,retain_graph=True)[0] for l in z.T],1)
        with T.no_grad():
            num,den,pole=poly(n,s),poly(d,s),1+s*tau[:,None]
            h=num/(den*pole)
            gamma=cc*v[sl]
            beta=aa*u[sl]
            common=gamma*h.abs().square()
            radial=G*G*w+common
            angular=beta+common
            dot=(h-ref)*h.conj()
            ratio=h*ref.conj()
            r1=G*G*w*(h.abs()/ref.abs()).log()+gamma*dot.real
            r2=beta*ratio.imag/ratio.abs()+gamma*dot.imag
            powers=T.stack([s**k for k in range(n.shape[1])])
            L=T.cat([powers/num[:,None,:],-powers/den[:,None,:],(-s/pole)[:,None,:]],1)
            U=L.real.contiguous();V=L.imag.contiguous()
            gram=(U*radial[:,None,:])@U.mT+(V*angular[:,None,:])@V.mT
            grad=(U*r1[:,None,:]+V*r2[:,None,:]).sum(2)
            mat=mat+(J.mT@gram@J).sum(0)
            vec=vec+(J.mT@grad[:,:,None]).sum(0).flatten()
            del L,U,V
    return mat/len(x),vec/len(x)
def describe(h,r,f,op,loss):
    ph=(h*r.conj()).angle()
    def rms(y):return y.square().mean(1).sqrt().mean()
    def pct(h,r):return 100*((h-r).abs().square().sum(1)/r.abs().square().sum(1)).sqrt()
    def delay(z):
        diff=(z[:,1:]*z[:,:-1].conj()).angle()
        angle=T.cat([T.zeros_like(diff[:,:1]),diff.cumsum(1)],1)
        return -T.gradient(angle,spacing=(2*T.pi*f,),dim=(1,),edge_order=2)[0]*1e12
    m=rms(G*(h.abs()/r.abs()).log())
    pa=T.rad2deg(ph.square().mean(1).sqrt())
    c=pct(h,r)
    ix=(f>=1e9)&(f<=60e9)
    vals=[m,pa.mean(),c.mean(),rms(delay(h)-delay(r)),pct(h[op][:,ix],r[op][:,ix]).mean(),pa[op].mean(),T.quantile(c,.95),T.quantile(c,.99),c.max(),ph.abs().max()*180/math.pi,h.abs().min(),*loss]
    return dict(zip('mag phase complex_pct delay link_pass phase_pass p95 p99 worst max_angle min_abs L_mag L_phase L_complex L_regularization L_total'.split(),T.stack(vals).tolist()))
def inspect(t,d,W,p,p0,ab,detail=True):
    x,f,r,op=d
    h,ok=call(t,x,f,p)
    L=losses(h,r,W,p,p0,ab)
    if not ok or not T.isfinite(L).all():return None
    if not detail:return L[-1].item()
    return describe(h,r,f,op,L)
def step(t,d,W,p,p0,ab,mu,old,chunk):
    x,f,r,_=d
    mat,b=normal(t,x,f,r,W,p,p0,ab,chunk)
    ridge=C['ridge']
    b=b+ridge*(p-p0)
    grad=2*b.norm().item()/A**2
    eye=T.eye(len(p),device=p.device,dtype=p.dtype)
    for trial in range(C['trials']):
        delta=T.linalg.solve(mat+ridge*eye+mu*T.diag(mat.diag()+.0001),b)
        q=p-delta
        y=inspect(t,d,W,q,p0,ab,False)
        if y is not None and y<old:
            return q,max(mu*C['down'],1e-10),grad,trial+1,(old-y)*A**2
        mu*=C['up']
    return p,mu,grad,C['trials'],0.
