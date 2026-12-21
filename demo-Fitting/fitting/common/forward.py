"""Float64 circuit models. Only torch, this module and CTLE-*/coefficients.json are needed."""
import torch as T
from pathlib import Path
import json,functools
def features(x,k,aux=False,off=''):
    path=x.shape[1]==11
    r=4 if path else 2
    w,l=x[:,2:4].T if aux else x[:,:2].T
    i=x[:,10]/2 if aux else x[:,r+3]
    drop=x[:,r]*(x[:,r+3]+(x[:,10]/2 if path else 0))
    j=(i/(30e-6 if aux else .0005)/(w*1e6)).log()
    t=(l/80e-9).log()
    h=drop/.3
    one=T.ones_like(w)
    z=1e-6/w
    u=T.sigmoid((47e-9-l)/5e-9)
    v=T.nn.functional.softplus((drop-(.57 if aux else .66)-.042*j+.045*t)/.052)
    if off=='headroom':v=0*v
    if off=='edge':u,z=0*u,0*z
    g=[one,j,t,j*t,j*j,t*t,h,h*t]
    d=[one,j,t,t*t,h,h*t]
    a=[one,t,j]
    b=[one,t,h]
    c=[one,t,j]
    if k>=2:
        g += [j**3,t**3,j*j*t,j*t*t,h*j,h*h,v,v*t,v*j]
        d += [j*t,j*j,t**3,h*j,h*h,v,v*t,v*j]
        a += [j*t,t*t]
        b += [v,j]
        c += [j*t]
    if k>=4:
        g += [j**4,t**4,j*j*t*t,z,z*j,u,u*j,t**5]
        d += [u,u*j,z]
        a += [j*j,h,z]
        b += [j*t,t*t,z]
    if k>=5:
        g += [t**3*j,t*j**3,t*t*z,u*t,u*t*j,h*t*t,h*j*t]
        d += [u*t,h*t*t,v*t*t]
        if not aux:
            b += [j*j,h*t]
            c += [t*t,j*j]
    if k>=6:
        g += [z*u,z*j*t,z**2,j*j*u]
        if aux and k==7:
            # Tail pair operates at lower current density; compress weakly observable parasitics
            d=d[:6]+[v,v*t]
            a=a[:3]
            b=b[:3]
            c=c[:3]
    return [T.stack(col,1) for col in ([g] if k==0 else [g,d,a,b,c])], [i,i]+[w*1e-9]*3
def device(x,p,k,aux=False,off=''):
    B,scales=features(x,k,aux,off)
    sizes=[v.shape[1] for v in B]
    n=sum(sizes)
    vals=[(a*q).sum(1).exp()*s for a,q,s in zip(B,p[...,:n].split(sizes,-1),scales)]
    z=x[:,0]*0.
    g,d,a,b,c=vals+[z]*(5-len(vals))
    h=tr=o=tau=z
    w=x[:,2 if aux else 0]*1e6
    l=x[:,3 if aux else 1]/80e-9
    if k>=3:
        if aux:
            tr=a*p[...,n].sigmoid()
            n+=1
        else:
            h=w*1e-15*p[...,n].exp()
            tr=a*p[...,n+1].sigmoid()
            o=w*1e-15*p[...,n+2].exp()
            tau=1e-12*(p[...,n+3]+p[...,n+4]*w.log()+p[...,n+5]*l.log()).exp()
            n+=6
            if k>=6:
                j=(x[:,7 if x.shape[1]==11 else 5]/(.0005*w)).log()
                if off!='dispersion':
                    tr=a*T.sigmoid(p[...,n-5]+p[...,n]*j+p[...,n+1]*l.log())
                    tau=tau*(p[...,n+2]*j+p[...,n+3]*j*l.log()+p[...,n+4]*w.log()**2).exp()
                n+=5
    vals=[g,d,a,b,c,h,tr,o,tau]
    for j,s in enumerate(['gm','gds','gs','gd','db','ground','transfer','out','pole']):
        if off==('aux_' if aux else '')+s:
            vals[j]=z
            if j==2:vals[6]=z
    return vals,n
def parts(x,p,k,off=''):
    a,n=device(x,p,k,False,off)
    if x.shape[1]==11:
        b,m=device(x,p[...,n:],k,True,off)
        assert n+m==p.shape[-1]
        return a,b
    assert n==p.shape[-1]
    return a,None
def poly(x,main,aux=None,off=''):
    path=x.shape[1]==11
    i=4 if path else 2
    R,Rs,C=x[:,i:i+3].T
    g,d,a,b,c,h,t,o,tau=main
    G=1/R
    U=2/Rs
    V=2*C+h
    L=40e-15+b+o
    P=U+d+g
    Q=V+c+a-t
    n0=-g*U
    n1=-g*V+a*d+b*P+t*U
    n2=a*c+b*Q+t*V
    d0=G*P+d*U
    d1=G*Q+L*P+d*(V+a)+c*U
    d2=L*Q+c*(V+a)
    if path:
        ga,da,aa,ba,ca,_,ta,_,_=aux
        r,cm=x[:,8:10].T
        fl=r*(2*cm+aa+ba)
        fb=r*ba if off!='feedback' else r*0
        ka=-ta-ba
        d0,d1,d2=d0+da*P,d1+da*Q+(ca+ba)*P,d2+(ca+ba)*Q
        N=[-n0-ga*P,-n1-fl*n0-ga*Q-ka*P,-n2-fl*n1-ka*Q,-fl*n2]
        D=[d0,d1+fl*d0+fb*ga*P,d2+fl*d1+fb*(ga*Q+ka*P),fl*d2+fb*ka*Q]
    elif x.shape[1]==7:
        v=x[:,6]/R
        N=[n0,n1+v*n0,n2+v*n1,v*n2]
        D=[d0,d1+v*d*U,d2+v*(L*P+d*(V+a)+c*U),v*d2]
    else:
        r,cf=x[:,6:8].T
        v=r*cf
        N=[n0,n1+v*n0-2*cf*g,n2+v*n1+2*cf*(t+b),v*n2]
        D=[d0,d1+v*d0+2*cf*(G+d),d2+v*d1+2*cf*(L+c),v*d2]
    return T.stack(N+D+[tau],1)
def response(z,w):
    n,m,p,q,d,e,r,s,t=z.split(1,1)
    u=w*w
    return 10*T.log10((((n-p*u)**2+u*(m-q*u)**2)/((d-r*u)**2+u*(e-s*u)**2))/(1+u*t*t))
def evaluate(x,f,p,k,off=''):
    return response(poly(x,*parts(x,p,k,off),off),f*(2*T.pi))
@functools.lru_cache(None)
def parameters(top):
    cfg=json.loads((Path(__file__).resolve().parent/('CTLE-'+top)/'coefficients.json').read_text('utf8'))
    assert cfg['top']==top
    return cfg['selected'],cfg['theta']
def forward(x,f,top):
    x=T.as_tensor(x,dtype=T.float64)
    if x.ndim==1:x=x[None]
    f=T.as_tensor(f,dtype=T.float64,device=x.device).reshape(-1)
    if x.ndim!=2 or x.shape[1]!={'IND':7,'RC':8,'Path':11}[top]:raise ValueError('SI [B,D] required')
    if not T.isfinite(x).all() or (x<=0).any() or not T.isfinite(f).all() or (f<1e5).any() or (f>1e11).any():raise ValueError('positive inputs, 100 kHz to 100 GHz')
    k,p=parameters(top)
    return evaluate(x,f,x.new_tensor(p),k)
def forward_ind(x,f_Hz):return forward(x,f_Hz,'IND')
def forward_rc(x,f_Hz):return forward(x,f_Hz,'RC')
def forward_path(x,f_Hz):return forward(x,f_Hz,'Path')


