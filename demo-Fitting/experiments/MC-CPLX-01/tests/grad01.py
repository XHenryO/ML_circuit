from score01 import *
def check_grad(t,b,x,f,r,p,ab,band):
    lo,hi,m=inside(t,b,x)
    # Keep both sides strictly within the individual continuous sampling box.
    ok=b.index[(m>1e-5)&(b.split=='val')]
    sel={}
    for key,mask in [('boundary',np.ones(len(b),bool)),('Regular',b.difficulty=='Regular'),('Difficult',b.difficulty=='Difficult'),('OP_Pass',b.numeric_op_pass)]:
        ix=ok[np.asarray(mask)[ok]]
        ix=ix[~ix.isin(sel.values())]
        sel[key]=int(ix[m[ix].argmin()] if key=='boundary' else ix[np.argsort(m[ix])[len(ix)//2]])
    rows=[]
    def log(target,label,auto,fd,h,field):
        err=abs(auto-fd)/T.maximum(T.ones_like(auto),abs(auto))
        assert T.isfinite(err).all() and auto.abs().max()>0
        for j,k in enumerate(field):
            rows.append(dict(uid=b.uid[i],case=name,target=target,output=label,variable=k,auto=float(auto[j]),fd=float(fd[j]),step=float(h[j]),scaled_error=float(err[j])))
    for name,i in sel.items():
        a=T.tensor(x[i],requires_grad=True)
        freq=T.tensor(f[[0,600,800,1000,1089,1120,1200]])
        def calc(z):
            v=evaluate(t,z,freq,p)
            return {**{k:v[k].mean(1) for k in ['magnitude_db','H_real','H_imag']},**{k+str(j):q for k in ['numerator_coefficients','denominator_coefficients'] for j,q in enumerate(v[k].T)}}
        y=calc(a[None])
        eps=np.minimum(1e-5,.4*np.minimum(x[i]-lo[i],hi[i]-x[i])/x[i])
        dx=T.tensor(eps)
        pert=T.diag(dx*a.detach())
        plus=calc(a.detach()+pert);minus=calc(a.detach()-pert)
        for k,z in y.items():
            norm=abs(z.detach()).clamp_min(1e-100) if 'coeff' in k else 1.
            actual=T.autograd.grad(z.sum(),a,retain_graph=True)[0]*a.detach()/norm
            approx=(plus[k]-minus[k])/(2*dx)/norm
            if not actual.abs().max() and not approx.abs().max():continue
            log('log_input',k,actual,approx,dx,REG[t]['order'])
        w=weights(T.tensor(r[i:i+1]),T.tensor(f),band)
        v=p.clone().requires_grad_()
        def obj(v):
            h=evaluate(t,T.tensor(x[i:i+1]).expand(len(v),-1),T.tensor(f),v)['H_complex']
            z=T.tensor(r[i:i+1])
            return ((G*(h.abs()/z.abs()).log()).square()*w[0]).sum(1)/A**2+ab[0]*(((h/h.abs()-z/z.abs()).abs().square())*w[1]).sum(1)/P**2+ab[1]*((h-z).abs().square()*w[2]).sum(1)/K**2+C['ridge']*((v-prior(t))**2).sum(1)/A**2
        auto=T.autograd.grad(obj(v[None]).sum(),v)[0]
        dx=1e-6*p.abs().clamp_min(1)
        delta=T.diag(dx)
        fd=(obj(p+delta)-obj(p-delta))/(2*dx)
        log('theta','loss',auto,fd,dx,list(range(len(p))))
    return pd.DataFrame(rows)
