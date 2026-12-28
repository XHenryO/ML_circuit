from score2 import *
def gradients(t,b,x,f,r,p,p0,a,root,alias):
    lo,hi=bounds(t,b)
    valid=(b.margin>1e-5)&(b.split=='val')
    pick={}
    def select(key,z,m=1,which='median'):
        ix=b.index[valid&np.asarray(m,dtype=bool)]
        ix=ix[~ix.isin(pick.values())]
        h=ix[np.argsort(np.asarray(z)[ix])]
        pick[key]=h[{'median':len(h)//2,'min':0,'max':-1}[which]]
    select('boundary',b.margin,True,'min')
    for dom in ['AB','C']:
        for tag in ['Regular','Difficult']:select(dom+'_'+tag,b.margin,(b.domain==dom)&(b.difficulty==tag))
    select('OP_Pass',b.margin,b.numeric_op_pass)
    select('high_error',a.complex_pct,True,'max')
    if t=='CTLE-Path':select('cancellation',b.cancel_ratio,True,'min')
    if t=='CTLE-RC':select('near_pair',root.nearest_pz_rel,True,'min')
    if t=='CTLE-IND':select('low_damping',root.min_damping,True,'min')
    out=[]
    for name,i in pick.items():
        def record(key,auto,fd,h,fields):
            err=abs(auto-fd)
            scaled=err/auto.abs().clamp_min(1)
            assert T.isfinite(scaled).all()
            j=int(scaled.argmax());l=int(err.argmax())
            out.append([t,alias,b.uid[i],b.sample_id[i],name,key,len(auto),fields[j],float(auto[j]),float(fd[j]),float(h[j]),float(scaled[j]),fields[l],float(err[l]),int((scaled>1e-4).sum())])
        z=T.tensor(x[i],requires_grad=True)
        dx=T.tensor(np.minimum(1e-5,.4*np.minimum(x[i]-lo[i],hi[i]-x[i])/x[i]))
        delta=T.diag(dx*z.detach())
        freq=T.tensor(f[[0,600,800,1000,1089,1120,1200]])
        def calc(X):
            v=evaluate(t,X,freq,p)
            return {**{k:v[k].mean(1) for k in ['H_real','H_imag','magnitude_db']},**{k+str(j):a for k in ['numerator_coefficients','denominator_coefficients'] for j,a in enumerate(v[k].T)}}
        plus,minus=calc(z.detach()+delta),calc(z.detach()-delta)
        for k,q in calc(z[None]).items():
            norm=q.detach().abs().clamp_min(1e-100) if 'coeff' in k else 1
            auto=T.autograd.grad(q.sum(),z,retain_graph=True)[0]*z.detach()/norm
            fd=(plus[k]-minus[k])/(2*dx)/norm
            record(k,auto,fd,dx,REG[t]['order'])
        y=T.tensor(r[i:i+1]);F=T.tensor(f);w=weights(y,F)
        def loss(v):
            h=evaluate(t,z.detach()[None].expand(len(v),-1),F,v)['H_complex']
            return ((G*(h.abs()/y.abs()).log()).square()*w[0]).sum(1)/A**2+((h-y).abs().square()*w[2]).sum(1)/K**2+C['ridge']*((v-p0)**2).sum(1)/A**2
        v=p.clone().requires_grad_()
        auto=T.autograd.grad(loss(v[None]).sum(),v)[0]
        dx=1e-6*p.abs().clamp_min(1)
        pert=T.diag(dx)
        fd=(loss(p+pert)-loss(p-pert))/(2*dx)
        record('theta_A4',auto,fd,dx,list(range(len(p))))
    return out

